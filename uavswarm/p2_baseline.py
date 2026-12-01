"""Re-implementation of Paper 2's MA-DQN-PPO controller (Saini & Gautam, AEI 77 (2027) 105377).

Followed from the paper:
  - one central controller seeing the whole swarm state
  - DQN picks a fleet action D = {0 deactivate one, 1 hold, 2 activate one};
    valid(S) = {1} + {0 if s > k} + {2 if a standby UAV exists}   (P2 Sec. 3)
  - Double-DQN target, epsilon 1.0 -> 0.05 over 15 000 steps, target update 250, batch 64, lr 1e-4 (P2 Table 4)
  - PPO picks the continuous pair (balancing intensity lambda_b, power scaling eta);
    lr 3e-4, GAE 0.95, clip 0.2, 8 epochs, minibatch 128 (P2 Table 4)
  - shared critical-state-aware reward with P2 Table 5 weights, hold penalty c_H = 0.035 (P2 Eq. 34 and Sec. 4)
  - workload split w_i = lambda_b W/s + (1 - lambda_b) p_i W, p ~ Dirichlet(alpha = 1.5)  (P2 Eq. 5)
  - no shield: availability is only encouraged through the reward

Assumptions where P2 is silent (marked in the Stage 4 doc):
  - which UAV is deactivated: the active UAV with the lowest battery; which is activated: lowest-id standby
  - dropped-workload threshold tau_D = 0.10 for the critical state
  - one swarm-wide eta applied to every active UAV (as in P2)
"""
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from .env import UAVSwarmEnv, A, D, S
from .features import global_features, GLOBAL_DIM

torch.set_num_threads(1)

W_CRIT = dict(A=0.42, C=0.22, E=0.16, S=0.12, U=0.08)
W_NORM = dict(A=0.27, C=0.19, E=0.34, S=0.12, U=0.08)
W_R, W_D, C_H, TAU_D, ALPHA_DIR = 0.80, 0.30, 0.035, 0.10, 1.5


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def p2_reward(env, m, a_d, sigma_u):
    c = env.cfg
    s_before = m["s_before"]
    crit = (m["A"] == 0) or (m["DR"] > TAU_D)
    w = W_CRIT if crit else W_NORM
    safe = s_before > c.k and env.W_tot <= (s_before - 1) * float(env.C.mean())
    hold_pen = C_H if (a_d == 1 and safe) else 0.0
    comp = m["W_comp"] / (c.n * float(env.C.mean()))
    return (w["A"] * m["A"] + w["C"] * comp + w["E"] * m["EG"] + w["S"] * m["SR"] - w["U"] * sigma_u
            - W_R * (1 - m["A"]) - W_D * m["DR"] - hold_pen)


class P2Controller:
    def __init__(self, cfg, seed=0):
        torch.manual_seed(seed)
        random.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.q, self.q_tgt = mlp(GLOBAL_DIM, 3), mlp(GLOBAL_DIM, 3)
        self.q_tgt.load_state_dict(self.q.state_dict())
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=1e-4)
        self.pi, self.v = mlp(GLOBAL_DIM, 2), mlp(GLOBAL_DIM, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        self.p_opt = torch.optim.Adam(list(self.pi.parameters()) + list(self.v.parameters()) + [self.log_std], lr=3e-4)
        self.replay, self.cap = [], 50_000
        self.steps, self.eps = 0, 1.0

    # ---------------------------------------------------------------- acting
    @staticmethod
    def valid(env):
        v = [False, True, False]
        v[0] = env.s() > env.cfg.k
        v[2] = bool(np.any(env.mode == S))
        return np.array(v)

    def choose(self, env, greedy=False):
        g = global_features(env)
        valid = self.valid(env)
        gt = torch.from_numpy(g)
        if not greedy and self.rng.random() < self.eps:
            a_d = int(self.rng.choice(np.where(valid)[0]))
        else:
            with torch.no_grad():
                qv = self.q(gt).numpy()
            qv[~valid] = -1e9
            a_d = int(qv.argmax())
        with torch.no_grad():
            mu = self.pi(gt)
            raw = mu if greedy else mu + self.log_std.exp() * torch.randn(2)
        return g, valid, a_d, raw.numpy()

    def to_env(self, env, a_d, raw):
        c = self.cfg
        lam_b = 1 / (1 + np.exp(-raw[0]))
        eta = c.eta_min + (1 - c.eta_min) / (1 + np.exp(-raw[1]))
        act_idx = np.where(env.mode == A)[0]
        acts = {i: (0, eta, 0.0) for i in range(c.n)}
        if len(act_idx):
            p = self.rng.dirichlet(np.full(len(act_idx), ALPHA_DIR))
            share = lam_b / len(act_idx) + (1 - lam_b) * p
            for i, sh in zip(act_idx, share):
                acts[i] = (0, eta, float(np.log(max(sh, 1e-9))))
        if a_d == 0 and len(act_idx):
            j = act_idx[np.argmin(env.e[act_idx])]
            acts[j] = (-1, eta, acts[j][2])
        elif a_d == 2:
            j = int(np.where(env.mode == S)[0][0])
            acts[j] = (+1, eta, 0.0)
        return acts

    def __call__(self, env, obs):
        _, _, a_d, raw = self.choose(env, greedy=True)
        return self.to_env(env, a_d, raw)

    # -------------------------------------------------------------- training
    def _dqn_step(self):
        if len(self.replay) < 1000:
            return
        batch = random.sample(self.replay, 64)
        g, a, r, g2, v2, d = map(np.array, zip(*batch))
        g, g2 = torch.from_numpy(g), torch.from_numpy(g2)
        with torch.no_grad():
            q_next_online = self.q(g2).numpy()
            q_next_online[~v2] = -1e9
            a_star = torch.from_numpy(q_next_online.argmax(1))
            y = torch.from_numpy(r).float() + 0.99 * (1 - torch.from_numpy(d).float()) * \
                self.q_tgt(g2).gather(1, a_star.unsqueeze(1)).squeeze(1)
        q = self.q(g).gather(1, torch.from_numpy(a).long().unsqueeze(1)).squeeze(1)
        loss = Fn.smooth_l1_loss(q, y)
        self.q_opt.zero_grad()
        loss.backward()
        self.q_opt.step()

    def _ppo_update(self, G, RAW, R, END):
        G = torch.from_numpy(np.array(G))
        RAW = torch.from_numpy(np.array(RAW)).float()
        R, END = np.array(R), np.array(END)
        with torch.no_grad():
            V = self.v(G).squeeze(-1).numpy()
            dist = torch.distributions.Normal(self.pi(G), self.log_std.exp())
            lp_old = dist.log_prob(RAW).sum(-1)
        T = len(R)
        adv, last = np.zeros(T), 0.0
        for t in reversed(range(T)):
            nv = 0.0 if END[t] else V[t + 1]
            delta = R[t] + 0.99 * nv - V[t]
            last = delta + 0.99 * 0.95 * (0.0 if END[t] else 1.0) * last
            adv[t] = last
        ret = torch.from_numpy(adv + V).float()
        adv = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8)).float()
        idx_all = np.arange(T)
        for _ in range(8):
            self.rng.shuffle(idx_all)
            for s in range(0, T, 128):
                idx = torch.from_numpy(idx_all[s:s + 128])
                dist = torch.distributions.Normal(self.pi(G[idx]), self.log_std.exp())
                ratio = torch.exp(dist.log_prob(RAW[idx]).sum(-1) - lp_old[idx])
                a = adv[idx]
                pl = -torch.min(ratio * a, torch.clamp(ratio, 0.8, 1.2) * a).mean()
                vl = Fn.mse_loss(self.v(G[idx]).squeeze(-1), ret[idx])
                loss = pl + 0.5 * vl - 0.01 * dist.entropy().sum(-1).mean()
                self.p_opt.zero_grad()
                loss.backward()
                self.p_opt.step()

    def train(self, make_cfg, episodes=500, ppo_every=2048, seed0=0, log=None):
        G, RAW, R, END = [], [], [], []
        for ep in range(episodes):
            env = UAVSwarmEnv(make_cfg())
            env.reset(seed=int(seed0 + ep))
            done, tot = False, 0.0
            while not done:
                g, valid, a_d, raw = self.choose(env)
                s_before = env.s()
                acts = self.to_env(env, a_d, raw)
                _, _, _, done, info = env.step(acts)
                m = dict(info["metrics"], s_before=s_before)
                ua = env.u_bar[env.mode == A]
                r = p2_reward(env, m, a_d, float(ua.std()) if len(ua) else 0.0)
                g2 = global_features(env)
                self.replay.append((g, a_d, r, g2, self.valid(env), float(done)))
                if len(self.replay) > self.cap:
                    self.replay.pop(0)
                G.append(g); RAW.append(raw); R.append(r); END.append(done)
                self.steps += 1
                self.eps = max(0.05, 1.0 - 0.95 * self.steps / 15_000)
                self._dqn_step()
                if self.steps % 250 == 0:
                    self.q_tgt.load_state_dict(self.q.state_dict())
                if len(R) >= ppo_every and done:
                    self._ppo_update(G, RAW, R, END)
                    G, RAW, R, END = [], [], [], []
                tot += r
            if log and ep % 50 == 0:
                log(f"episode {ep:4d}  reward/step {tot / env.t:.4f}  eps {self.eps:.2f}")

    def save(self, path):
        torch.save({"q": self.q.state_dict(), "pi": self.pi.state_dict(), "v": self.v.state_dict(),
                    "log_std": self.log_std.data}, path)

    def load(self, path):
        d = torch.load(path)
        self.q.load_state_dict(d["q"])
        self.pi.load_state_dict(d["pi"])
        self.v.load_state_dict(d["v"])
        self.log_std.data = d["log_std"]
