"""Exact optimum for the small swarm over a FINITE mission (200 steps from a fully healthy start),
using the simulator's own discrete-time step rules. Replaces the long-run LP for the optimality gap,
because missions are short and start healthy, so their time below k is far below the long-run value.

Fleet-level controller with full knowledge; per step it may: rest one, hold, wake one, wake all,
with a swarm-wide power scaling eta from a grid. Simultaneous events within a step are independent,
as in env.py: failures ~ Bin(a, p_fail), deactivation ends ~ Bin(d, p_d), activations ~ Bin(w, p_w),
the UAV already in repair finishes with p_r. If s < k after the action, all standby UAVs are woken
(the simulator's forced wake). Reward per step is the learner's reward  0.3 SR + 0.5 EG + 0.1 J - 0.3 DR
(J = 1, equal shares); cost per step is 1[s < k] after the step.

Constrained problem solved through its Lagrangian: for each mu, backward induction maximizes
E[sum r - mu * sum cost]; a forward pass then gives the exact expected reward and time below k.
Sweeping mu traces the upper frontier (reward vs time below k) of all fleet-level policies.
"""
import itertools
import math
import numpy as np
from scipy.stats import binom


def _model(cfg, etas):
    n, k, t, dt = cfg.n, cfg.k, cfg.types[0], cfg.dt
    W = cfg.W_min
    states = [s for s in itertools.product(range(n + 1), repeat=5) if sum(s) == n]
    idx = {s: i for i, s in enumerate(states)}
    p_d, p_w, p_r = 1 - math.exp(-cfg.d * dt), 1 - math.exp(-cfg.gamma_c * dt), 1 - math.exp(-cfg.alpha_exp * dt)

    def apply(x, m):
        a, d, s, w, f = x
        if m == "rest":
            if a == 0:
                return None
            y = (a - 1, d + 1, s, w, f)
        elif m == "wake1":
            if s == 0:
                return None
            y = (a, d, s - 1, w + 1, f)
        elif m == "wakeall":
            if s < 2:
                return None
            y = (a, d, 0, w + s, f)
        else:
            y = x
        if y[0] < k and y[2] > 0:                                   # forced wake
            y = (y[0], y[1], 0, y[3] + y[2], y[4])
        return y

    def step_dist(y, eta):
        a, d, s, w, f = y
        u = min(W / (a * eta * t.C), 1.0) if a else 0.0
        lam = t.lam0 * (1 + cfg.beta * u) ** cfg.nu
        p_f = 1 - math.exp(-lam * dt)
        out = {}
        pr_list = [(0, 1.0)] if f == 0 else [(0, 1 - p_r), (1, p_r)]
        for i in range(a + 1):
            pi = binom.pmf(i, a, p_f)
            for j in range(d + 1):
                pj = binom.pmf(j, d, p_d)
                for l in range(w + 1):
                    pl = binom.pmf(l, w, p_w)
                    for r, pr in pr_list:
                        z = (a - i + l + r, d - j, s + j, w - l, f + i - r)
                        out[z] = out.get(z, 0.0) + pi * pj * pl * pr
        return out

    def reward(y, eta):
        a, d, s, w, f = y
        if a:
            u = min(W / (a * eta * t.C), 1.0)
            P = a * eta * (t.P_sb + (t.P_act - t.P_sb) * (cfg.hover_frac + (1 - cfg.hover_frac) * u ** cfg.gamma_P))
            comp = min(W, a * eta * t.C)
        else:
            P, comp = 0.0, 0.0
        P += (d + s + w) * t.P_sb
        EG = (n * t.P_act - P) / (n * t.P_act)
        SR = comp / W
        return 0.3 * SR + 0.5 * EG + 0.1 - 0.3 * (1 - SR), EG

    acts = []      # per state: list of (reward, EG, next-state index array, prob array, cost prob)
    for x in states:
        opts = []
        for m in ("hold", "rest", "wake1", "wakeall"):
            y = apply(x, m)
            if y is None:
                continue
            for eta in etas:
                if y[0] == 0 and eta != etas[-1]:
                    continue
                dist = step_dist(y, eta)
                nxt = np.array([idx[z] for z in dist])
                pr = np.array(list(dist.values()))
                cost = float(sum(p for z, p in dist.items() if z[0] < k))
                r, EG = reward(y, eta)
                opts.append((r, EG, nxt, pr, cost))
        acts.append(opts)
    return states, idx, acts


def frontier(cfg, mus=None, etas=None, T=None):
    T = T or cfg.horizon_steps
    etas = etas or [cfg.eta_min, 0.9, 1.0]
    mus = mus if mus is not None else [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 30, 100]
    states, idx, acts = _model(cfg, etas)
    S = len(states)
    start = idx[(cfg.n, 0, 0, 0, 0)]
    out = []
    for mu in mus:
        V = np.zeros(S)
        policy = []
        for _ in range(T):
            newV = np.empty(S)
            pol = np.empty(S, dtype=int)
            for i, opts in enumerate(acts):
                vals = [r - mu * c + pr @ V[nxt] for (r, EG, nxt, pr, c) in opts]
                j = int(np.argmax(vals))
                newV[i], pol[i] = vals[j], j
            V = newV
            policy.append(pol)
        policy.reverse()
        dist = np.zeros(S)
        dist[start] = 1.0
        R = EGs = C = 0.0
        for tstep in range(T):
            nd = np.zeros(S)
            for i in np.nonzero(dist > 1e-15)[0]:
                r, EG, nxt, pr, c = acts[i][policy[tstep][i]]
                R += dist[i] * r
                EGs += dist[i] * EG
                C += dist[i] * c
                np.add.at(nd, nxt, dist[i] * pr)
            dist = nd
        out.append(dict(mu=mu, reward=R / T, EG=EGs / T, time_below_k=C / T))
    return out
