"""Shielded graph-attention MAPPO with a PPO-Lagrangian cost term (Stage 2, Section 6).

- One actor shared by all UAVs; it sees only its own state and neighbour messages (decentralized).
  Neighbour messages are combined by one attention layer, so the same weights work for any n.
- The shield is applied as an action mask (pre-shielding): 'rest' is only offered when the token holder
  passes the Theorem 1 check, so every executed rest carries the epsilon guarantee and PPO's ratios use
  the executed action.
- Two central critics (training only) see a swarm-level summary: one for reward, one for the cost 1{s<k}.
- The Lagrange multiplier ell is raised when the average cost exceeds the budget d_A.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from .env import UAVSwarmEnv, A
from .features import agent_features, global_features, own_dim, nb_dim, GLOBAL_DIM

torch.set_num_threads(1)
MODE_TO_Z = (-1, 0, +1)          # rest, stay, wake


class Actor(nn.Module):
    def __init__(self, d_own, d_nb, h=64):
        super().__init__()
        self.own = nn.Sequential(nn.Linear(d_own, h), nn.Tanh())
        self.nb = nn.Sequential(nn.Linear(d_nb, h), nn.Tanh())
        self.q, self.k, self.v = nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, h)
        self.trunk = nn.Sequential(nn.Linear(2 * h, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.mode_head = nn.Linear(h, 3)
        self.cont_head = nn.Linear(h, 2)          # eta (pre-sigmoid), phi (bid)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        self.h = h

    def forward(self, own, nb, nbm, mmask):
        ho = self.own(own)                                     # [B, h]
        hn = self.nb(nb)                                       # [B, deg, h]
        q = self.q(ho).unsqueeze(1)                            # [B, 1, h]
        att = (q * self.k(hn)).sum(-1) / math.sqrt(self.h)     # [B, deg]
        att = att.masked_fill(nbm == 0, -1e9)
        w = torch.softmax(att, -1) * (nbm.sum(-1, keepdim=True) > 0)
        ctx = (w.unsqueeze(-1) * self.v(hn)).sum(1)
        z = self.trunk(torch.cat([ho, ctx], -1))
        logits = self.mode_head(z).masked_fill(mmask == 0, -1e9)
        return logits, self.cont_head(z), self.log_std.expand(z.shape[0], 2)


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


def dist_logp(actor, own, nb, nbm, mmask, mode, raw, is_act):
    logits, mu, log_std = actor(own, nb, nbm, mmask)
    cat = torch.distributions.Categorical(logits=logits)
    gauss = torch.distributions.Normal(mu, log_std.exp())
    lp = cat.log_prob(mode) + is_act * gauss.log_prob(raw).sum(-1)
    ent = cat.entropy() + is_act * gauss.entropy().sum(-1)
    return lp, ent


class ShieldedMAPPO:
    def __init__(self, cfg, eps=0.01, H=1.0, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=8,
                 minibatch=1024, ent_coef=0.01, d_A=0.005, lr_ell=0.05,
                 psi=dict(SR=0.3, EG=0.5, J=0.1, DR=0.3), seed=0):
        torch.manual_seed(seed)
        self.cfg, self.eps, self.H = cfg, eps, H
        self.actor = Actor(own_dim(cfg), nb_dim(cfg))
        self.vr, self.vc = mlp(GLOBAL_DIM, 1), mlp(GLOBAL_DIM, 1)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.vr.parameters())
                                    + list(self.vc.parameters()), lr=lr)
        self.gamma, self.lam, self.clip, self.epochs = gamma, lam, clip, epochs
        self.minibatch, self.ent_coef = minibatch, ent_coef
        self.ell, self.d_A, self.lr_ell = 0.0, d_A, lr_ell
        self.psi = psi
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ acting
    def act(self, env, obs, greedy=False):
        own, nb, nbm, mm, _ = agent_features(env, obs, self.eps, self.H)
        with torch.no_grad():
            logits, mu, log_std = self.actor(torch.from_numpy(own), torch.from_numpy(nb),
                                             torch.from_numpy(nbm), torch.from_numpy(mm))
            if greedy:
                mode = logits.argmax(-1)
                raw = mu
            else:
                mode = torch.distributions.Categorical(logits=logits).sample()
                raw = mu + log_std.exp() * torch.randn_like(mu)
        acts = self._to_env(env, mode.numpy(), raw.numpy())
        return acts, (own, nb, nbm, mm, mode.numpy(), raw.numpy())

    def _to_env(self, env, mode, raw):
        c = env.cfg
        eta = c.eta_min + (1 - c.eta_min) / (1 + np.exp(-raw[:, 0]))
        return {i: (MODE_TO_Z[mode[i]], float(eta[i]), float(np.clip(raw[i, 1], -5, 5))) for i in range(c.n)}

    def __call__(self, env, obs):             # greedy controller for evaluation
        return self.act(env, obs, greedy=True)[0]

    def reward(self, m):
        p = self.psi
        return p["SR"] * m["SR"] + p["EG"] * m["EG"] + p["J"] * m["J"] - p["DR"] * m["DR"]

    # ---------------------------------------------------------------- training
    def collect(self, make_cfg, n_episodes, seed0):
        buf = {k: [] for k in ["own", "nb", "nbm", "mm", "mode", "raw", "isact", "g", "r", "c", "ep_end"]}
        stats = []
        for ep in range(n_episodes):
            env = UAVSwarmEnv(make_cfg())
            obs = env.reset(seed=int(seed0 + ep))
            done, R, C = False, 0.0, 0.0
            while not done:
                g = global_features(env)
                acts, (own, nb, nbm, mm, mode, raw) = self.act(env, obs)
                isact = (np.array([obs[i]["mode"] for i in range(env.cfg.n)]) == A).astype(np.float32)
                obs, _, cost, done, info = env.step(acts)
                r = self.reward(info["metrics"])
                for k, v in zip(["own", "nb", "nbm", "mm", "mode", "raw", "isact", "g", "r", "c", "ep_end"],
                                [own, nb, nbm, mm, mode, raw, isact, g, r, cost, done]):
                    buf[k].append(v)
                R += r
                C += cost
            stats.append((R / env.t, C / env.t))
        return buf, stats

    def update(self, buf):
        T = len(buf["r"])
        g = torch.from_numpy(np.stack(buf["g"]))
        with torch.no_grad():
            vr = self.vr(g).squeeze(-1).numpy()
            vc = self.vc(g).squeeze(-1).numpy()
        r, c, end = np.array(buf["r"]), np.array(buf["c"]), np.array(buf["ep_end"])

        def gae(rew, val):
            adv = np.zeros(T)
            last = 0.0
            for t in reversed(range(T)):
                nv = 0.0 if end[t] else val[t + 1]
                nonterm = 0.0 if end[t] else 1.0
                delta = rew[t] + self.gamma * nv - val[t]
                last = delta + self.gamma * self.lam * nonterm * last
                adv[t] = last
            return adv, adv + val

        adv_r, ret_r = gae(r, vr)
        adv_c, ret_c = gae(c, vc)
        adv = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8) - self.ell * (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
        adv = adv / (1.0 + self.ell)

        n = self.cfg.n
        own = torch.from_numpy(np.stack(buf["own"]).reshape(T * n, -1))
        nb = torch.from_numpy(np.stack(buf["nb"])).reshape(T * n, *buf["nb"][0].shape[1:])
        nbm = torch.from_numpy(np.stack(buf["nbm"]).reshape(T * n, -1))
        mm = torch.from_numpy(np.stack(buf["mm"]).reshape(T * n, -1))
        mode = torch.from_numpy(np.stack(buf["mode"]).reshape(-1)).long()
        raw = torch.from_numpy(np.stack(buf["raw"]).reshape(T * n, 2)).float()
        isact = torch.from_numpy(np.stack(buf["isact"]).reshape(-1))
        adv_t = torch.from_numpy(np.repeat(adv, n)).float()
        with torch.no_grad():
            lp_old, _ = dist_logp(self.actor, own, nb, nbm, mm, mode, raw, isact)
        ret_r_t, ret_c_t = torch.from_numpy(ret_r).float(), torch.from_numpy(ret_c).float()
        idx_all = np.arange(T * n)
        for _ in range(self.epochs):
            self.rng.shuffle(idx_all)
            for s in range(0, T * n, self.minibatch):
                idx = torch.from_numpy(idx_all[s:s + self.minibatch])
                lp, ent = dist_logp(self.actor, own[idx], nb[idx], nbm[idx], mm[idx], mode[idx], raw[idx], isact[idx])
                ratio = torch.exp(lp - lp_old[idx])
                a = adv_t[idx]
                pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a).mean()
                tidx = idx // n
                vl = Fn.mse_loss(self.vr(g[tidx]).squeeze(-1), ret_r_t[tidx]) + \
                    Fn.mse_loss(self.vc(g[tidx]).squeeze(-1), ret_c_t[tidx])
                loss = pl + 0.5 * vl - self.ent_coef * ent.mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.opt.step()
        mean_cost = float(c.mean())
        self.ell = max(0.0, self.ell + self.lr_ell * (mean_cost - self.d_A) * 100)
        return mean_cost

    def train(self, make_cfg, episodes=500, per_update=4, seed0=0, log=None):
        hist = []
        for u in range(episodes // per_update):
            buf, stats = self.collect(make_cfg, per_update, seed0 + u * per_update)
            mc = self.update(buf)
            R = float(np.mean([s[0] for s in stats]))
            hist.append((u, R, mc, self.ell))
            if log and u % 10 == 0:
                log(f"update {u:4d}  reward/step {R:.4f}  cost/step {mc:.4f}  ell {self.ell:.3f}")
        return hist

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "vr": self.vr.state_dict(), "vc": self.vc.state_dict(),
                    "ell": self.ell}, path)

    def load(self, path):
        d = torch.load(path)
        self.actor.load_state_dict(d["actor"])
        self.vr.load_state_dict(d["vr"])
        self.vc.load_state_dict(d["vc"])
        self.ell = d["ell"]
