"""Exact optimum for a small swarm (optimality-gap benchmark).

Reduced setting (switches in small_config): one UAV type, constant demand, exponential deactivation,
activation and repair, no battery effects, load-driven hazard (beta) and hover share kept.

The best fleet-level controller with FULL knowledge of the swarm is found by linear programming over
state-action frequencies of the uniformized chain (constrained average-reward MDP):

    maximize   sum_x,a  q(x,a) r(x,a)
    subject to sum_a q(y,a) = sum_x,a q(x,a) P(y | x,a)     for all y      (stationarity)
               sum_x,a  q(x,a) = 1,   q >= 0
               sum_x,a  q(x,a) 1[a_count(x,a) < k] <= delta                  (time below k)

State x = (a, d, s, w, f): active, deactivating, standby, waking, failed (waiting or in repair).
Action = (mode change, eta): mode in {rest one, hold, wake one}, eta from a small grid, same for all active.
Rewards are the Stage 4 learner's reward  0.3 SR + 0.5 EG + 0.1 J - 0.3 DR  (J = 1 with equal shares).
Because this controller sees everything and decides centrally, it upper-bounds any decentralized one.
"""
import itertools
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from .config import EnvConfig, UAVType

SMALL_TYPE = UAVType("one", lam0=0.02, C=100.0, P_act=245.0, P_sb=8.0, B_max=1e9)


def small_config(beta=1.0, **kw):
    base = dict(n=6, k=4, types=[SMALL_TYPE], type_of=[0] * 6, horizon_steps=200,
                beta=beta, nu=2.0, kappa=0.0, e_min=0.0, hover_frac=0.6, gamma_P=2.0,
                deact_dist="exp", d=1.0, gamma_c=1.0, repair_dist="exp", alpha_exp=1.2, system_repair=False,
                W_min=250.0, W_max=250.0, sigma_W=0.0)
    base.update(kw)
    return EnvConfig(**base)


def solve(cfg, deltas=(0.0, 0.001, 0.01), etas=None, Lam=60.0, psi=(0.3, 0.5, 0.1, 0.3)):
    n, k = cfg.n, cfg.k
    t = cfg.types[0]
    W = cfg.W_min
    etas = etas or [cfg.eta_min, 0.9, 1.0]
    states = [s for s in itertools.product(range(n + 1), repeat=5) if sum(s) == n]
    idx = {s: i for i, s in enumerate(states)}
    acts = [(m, e) for m in (-1, 0, 1) for e in etas]

    def apply(x, m):
        a, d, s, w, f = x
        if m == -1 and a > 0:
            return (a - 1, d + 1, s, w, f)
        if m == +1 and s > 0:
            return (a, d, s - 1, w + 1, f)
        if m != 0:
            return None
        return x

    def rates(y, eta):
        a, d, s, w, f = y
        out = []
        if a > 0:
            u = min(W / (a * eta * t.C), 1.0)
            lam = t.lam0 * (1 + cfg.beta * u) ** cfg.nu
            out.append((a * lam, (a - 1, d, s, w, f + 1)))
        if d > 0:
            out.append((d * cfg.d, (a, d - 1, s + 1, w, f)))
        if w > 0:
            out.append((w * cfg.gamma_c, (a + 1, d, s, w - 1, f)))
        if f > 0:
            out.append((cfg.alpha_exp, (a + 1, d, s, w, f - 1)))
        return out

    def reward(y, eta):
        a, d, s, w, f = y
        if a > 0:
            u = min(W / (a * eta * t.C), 1.0)
            P_act = a * eta * (t.P_sb + (t.P_act - t.P_sb) * (cfg.hover_frac + (1 - cfg.hover_frac) * u ** cfg.gamma_P))
            comp = min(W, a * eta * t.C)
        else:
            P_act, comp = 0.0, 0.0
        P = P_act + (d + s + w) * t.P_sb
        EG = (n * t.P_act - P) / (n * t.P_act)
        SR = comp / W
        return psi[0] * SR + psi[1] * EG + psi[2] * 1.0 - psi[3] * (1 - SR), EG, SR

    cols, rew, below, info = [], [], [], []
    for x in states:
        for (m, e) in acts:
            y = apply(x, m)
            if y is None:
                continue
            cols.append((idx[x], y, e))
            r, EG, SR = reward(y, e)
            rew.append(r)
            below.append(1.0 if y[0] < k else 0.0)
            info.append((EG, SR))
    N, S = len(cols), len(states)
    A_eq = lil_matrix((S + 1, N))
    for j, (xi, y, e) in enumerate(cols):
        A_eq[xi, j] += 1.0                       # outflow from x
        out = rates(y, e)
        tot = sum(r for r, _ in out)
        assert tot <= Lam
        for r, z in out:
            A_eq[idx[z], j] -= r / Lam
        A_eq[idx[y], j] -= 1.0 - tot / Lam       # self-loop of the uniformized chain
        A_eq[S, j] = 1.0
    b_eq = np.zeros(S + 1)
    b_eq[S] = 1.0
    rew, below = np.array(rew), np.array(below)
    results = []
    for delta in deltas:
        res = linprog(-rew, A_ub=below[None, :], b_ub=[delta], A_eq=A_eq.tocsr(), b_eq=b_eq,
                      bounds=(0, None), method="highs")
        if res.status != 0:
            results.append(dict(delta=delta, feasible=False))
            continue
        q = res.x
        EG = float(sum(q[j] * info[j][0] for j in range(N)))
        SR = float(sum(q[j] * info[j][1] for j in range(N)))
        results.append(dict(delta=delta, feasible=True, reward=float(-res.fun), EG=EG, SR=SR,
                            time_below_k=float(below @ q)))
    # the smallest time below k any controller can reach (keep everyone flying), for reference
    res = linprog(below, A_eq=A_eq.tocsr(), b_eq=b_eq, bounds=(0, None), method="highs")
    return results, float(res.fun), len(states)
