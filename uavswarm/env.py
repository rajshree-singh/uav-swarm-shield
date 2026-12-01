"""Multi-agent environment for the heterogeneous k-out-of-n UAV swarm (Stage 2 model).

API (PettingZoo-parallel style, no dependency):
    obs = env.reset(seed)
    obs, reward, cost, done, info = env.step(actions)
where actions = {i: (z_i, eta_i, phi_i)}, z in {-1 rest, 0 stay, +1 wake}.

Step order (all within one decision step of length dt):
    1. apply mode actions (rest A->D, wake S->W); force wake of all S if s < k
    2. split workload among active UAVs by softmax of bids (Stage 2 Eq. 3.2)
    3. power and battery (P2 Eqs. 15-17)
    4. failures with hazard lambda_i (Stage 2 Eq. 3.4) and battery exits
    5. timers: D->S, W->A, repair progress and start (single FIFO facility)
    6. demand update (P2 Eq. 3)
    7. messages: broadcast, delay tau_d, loss p_loss
"""
import math
import numpy as np
from .config import EnvConfig

A, D, S, W, F, R = 0, 1, 2, 3, 4, 5
MODE_NAMES = "ADSWFR"


class UAVSwarmEnv:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        n = cfg.n
        T = [cfg.types[j] for j in cfg.type_of]
        self.lam0 = np.array([t.lam0 for t in T])
        self.C = np.array([t.C for t in T])
        self.P_act = np.array([t.P_act for t in T])
        self.P_sb = np.array([t.P_sb for t in T])
        self.B_max = np.array([t.B_max for t in T])
        self.neigh = self._build_graph()
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ setup
    def _build_graph(self):
        n, c = self.cfg.n, self.cfg
        if c.graph == "full":
            return [[j for j in range(n) if j != i] for i in range(n)]
        if c.graph == "ring":
            return [sorted({(i + o) % n for o in range(-c.ring_k, c.ring_k + 1)} - {i}) for i in range(n)]
        raise ValueError(c.graph)

    def reset(self, seed=None, init_active=None):
        c, n = self.cfg, self.cfg.n
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.mode = np.full(n, S, dtype=int)
        act = list(range(n)) if init_active is None else list(init_active)
        self.mode[act] = A
        self.timer = np.zeros(n)              # remaining time in D or R (h)
        self.sigma = np.zeros(n)              # elapsed time in current D/W/R mode (h)
        self.B = self.B_max.copy()
        self.eta = np.ones(n)
        self.phi = np.zeros(n)
        self.w = np.zeros(n)
        self.u_bar = np.zeros(n)
        self.queue = []                       # FIFO of failed UAV ids waiting for repair
        self.in_repair = None
        self.W_tot = float(self.rng.uniform(c.W_min, c.W_max))
        self.last_rest_time = -1e9            # carried by the token (shield cool-down)
        self.pending = []                     # (deliver_step, receiver, sender, payload, sent_step)
        self.latest = [dict() for _ in range(n)]
        self._broadcast()
        self._deliver()
        return self._observations()

    # ------------------------------------------------------------- helpers
    @property
    def e(self):
        return self.B / self.B_max

    def s(self):
        return int(np.sum(self.mode == A))

    def token_holder(self):
        return self.t % self.cfg.n

    def hazard(self):
        c = self.cfg
        h = 1.0 + c.kappa * (1.0 - np.clip(self.e, 0.0, 1.0)) ** 2
        return self.lam0 * (1.0 + c.beta * self.u_bar) ** c.nu * h

    def _repair_duration(self):
        c = self.cfg
        if c.system_repair and self.s() < c.k:
            return (-math.log(1.0 - self.rng.random())) ** (1.0 / c.wb_shape) / c.wb_scale
        if c.repair_dist == "exp":
            return self.rng.exponential(1.0 / c.alpha_exp)
        return self.rng.exponential(1.0 / c.alpha1) + self.rng.exponential(1.0 / c.alpha2)

    # ------------------------------------------------------------------ step
    def step(self, actions):
        c, n, dt = self.cfg, self.cfg.n, self.cfg.dt
        info = {"rests": [], "wakes": []}

        # 1. mode actions
        for i, (z, eta, phi) in actions.items():
            if z == -1 and self.mode[i] == A:
                self.mode[i] = D
                self.sigma[i] = 0.0
                self.timer[i] = 1.0 / c.d if c.deact_dist == "det" else self.rng.exponential(1.0 / c.d)
                self.last_rest_time = self.t * dt
                info["rests"].append(i)
            elif z == +1 and self.mode[i] == S:
                self.mode[i] = W
                self.sigma[i] = 0.0
                info["wakes"].append(i)
            if self.mode[i] == A:
                self.eta[i] = float(np.clip(eta, c.eta_min, 1.0))
                self.phi[i] = float(phi)
        if self.s() < c.k:                                  # forced wake (Stage 2, 3.1)
            for i in np.where(self.mode == S)[0]:
                self.mode[i] = W
                self.sigma[i] = 0.0

        # 2. workload
        act = self.mode == A
        self.w[:] = 0.0
        self.u_bar[:] = 0.0
        W_comp = 0.0
        if act.any():
            z = self.phi[act] - self.phi[act].max()
            pi = np.exp(z) / np.exp(z).sum()
            w = pi * self.W_tot
            C_eff = self.eta[act] * self.C[act]
            self.w[act] = w
            self.u_bar[act] = np.minimum(w / C_eff, 1.0)
            W_comp = float(np.minimum(w, C_eff).sum())
        W_drop = self.W_tot - W_comp

        # 3. power and battery
        P = np.zeros(n)
        P[act] = self.eta[act] * (self.P_sb[act] + (self.P_act[act] - self.P_sb[act])
                                  * (c.hover_frac + (1.0 - c.hover_frac) * self.u_bar[act] ** c.gamma_P))
        dm = self.mode == D
        P[dm] = (self.P_sb if c.d_power == "standby" else self.P_act)[dm]
        rest_like = (self.mode == S) | (self.mode == W)
        P[rest_like] = self.P_sb[rest_like]
        E = float(P.sum() * dt)
        self.B = np.maximum(0.0, self.B - P * dt)

        # 4. failures and battery exits (hazard uses this step's load and battery)
        lam = self.hazard()
        fail = act & (self.rng.random(n) < 1.0 - np.exp(-lam * dt))
        if c.e_min > 0:
            fail |= act & (self.e <= c.e_min)
        for i in np.where(fail)[0]:
            self.mode[i] = F
            self.queue.append(int(i))

        # 5. timers
        for i in range(n):
            if self.mode[i] in (D, W, R):
                self.sigma[i] += dt
        for i in np.where(self.mode == D)[0]:
            if c.deact_dist == "det":
                self.timer[i] -= dt
                if self.timer[i] <= 1e-12:
                    self.mode[i] = S
            elif self.rng.random() < 1.0 - math.exp(-c.d * dt):
                self.mode[i] = S
        for i in np.where(self.mode == W)[0]:
            if self.rng.random() < 1.0 - math.exp(-c.gamma_c * dt):
                self.mode[i] = A
        if self.in_repair is not None:
            i = self.in_repair
            self.timer[i] -= dt
            if self.timer[i] <= 1e-12:
                self.mode[i] = A
                if c.reset_battery_on_repair:
                    self.B[i] = self.B_max[i]
                self.in_repair = None
        if self.in_repair is None and self.queue:
            i = self.queue.pop(0)
            self.mode[i] = R
            self.sigma[i] = 0.0
            self.timer[i] = self._repair_duration()
            self.in_repair = i

        # 6. demand (P2 Eq. 3)
        self.W_tot = max(0.0, c.rho_W * self.W_tot + (1 - c.rho_W) * self.rng.uniform(c.W_min, c.W_max)
                         + self.rng.normal(0.0, c.sigma_W))

        # metrics for this step (Stage 2, Section 4)
        s_after = self.s()
        wa = self.w[act]
        E_max = float(self.P_act.sum() * dt)
        m = {
            "s": s_after,
            "A": float(s_after >= c.k),
            "SR": W_comp / max(W_comp + W_drop, 1e-9),
            "DR": W_drop / max(W_comp + W_drop, 1e-9),
            "E": E,
            "EG": (E_max - E) / E_max,
            "TP": W_comp / float(self.C.mean()),
            "SE": W_comp * dt / max(E, 1e-12),
            "J": float(wa.sum() ** 2 / (len(wa) * (wa ** 2).sum())) if len(wa) and (wa ** 2).sum() > 0 else 1.0,
            "W_comp": W_comp,
        }
        info["metrics"] = m

        # 7. messages
        self.t += 1
        self._broadcast()
        self._deliver()

        reward = m["SR"] * 0.3 + m["EG"] * 0.3 + m["J"] * 0.2 - m["DR"] * 0.2   # placeholder weights (psi), Stage 2 5.7
        cost = float(s_after < c.k)
        done = self.t >= c.horizon_steps
        return self._observations(), reward, cost, done, info

    # ------------------------------------------------------------ messages
    def _broadcast(self):
        c = self.cfg
        if c.tau_d == 0 and c.p_loss == 0.0:          # fast path: perfect, instant messages
            for i in range(c.n):
                payload = (int(self.mode[i]), float(self.e[i]), float(self.u_bar[i]), int(c.type_of[i]))
                for j in self.neigh[i]:
                    self.latest[j][i] = (payload, self.t)
            return
        for i in range(c.n):
            payload = (int(self.mode[i]), float(self.e[i]), float(self.u_bar[i]), int(self.cfg.type_of[i]))
            for j in self.neigh[i]:
                if c.p_loss > 0 and self.rng.random() < c.p_loss:
                    continue
                self.pending.append((self.t + c.tau_d, j, i, payload, self.t))

    def _deliver(self):
        keep = []
        for item in self.pending:
            step, recv, send, payload, sent = item
            if step <= self.t:
                old = self.latest[recv].get(send)
                if old is None or old[1] <= sent:
                    self.latest[recv][send] = (payload, sent)
            else:
                keep.append(item)
        self.pending = keep

    def _observations(self):
        obs = {}
        for i in range(self.cfg.n):
            obs[i] = {
                "id": i,
                "type": self.cfg.type_of[i],
                "mode": int(self.mode[i]),
                "e": float(self.e[i]),
                "u_bar": float(self.u_bar[i]),
                "w": float(self.w[i]),
                "W_tot": self.W_tot,
                "t": self.t,
                "neighbours": {j: (p, self.t - sent) for j, (p, sent) in self.latest[i].items()},
                "holds_token": self.token_holder() == i,
                "time_since_last_rest": self.t * self.cfg.dt - self.last_rest_time,
            }
        return obs
