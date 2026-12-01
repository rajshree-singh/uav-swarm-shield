"""Exact continuous-time Markov chain for a simplified swarm, used to validate the simulator.

Simplifications (all switchable in EnvConfig): one UAV type, exponential deactivation,
exponential repair (single server), no system (Weibull) repair, beta = kappa = 0,
no battery exits, Paper 1's fixed rule (one rest at a time while s > k; standby wakes at once).

State (a, dflag, w, f): active, deactivating (0/1), waking, failed (waiting or in repair).
After every event the rule is applied instantly: if a > k and dflag == 0, one active UAV starts resting.
"""
import itertools
import numpy as np


def p1_rule_ctmc(n, k, lam, d, gamma, alpha, P_act, P_sb):
    def settle(a, dd, w, f):
        if a > k and dd == 0:
            return a - 1, 1, w, f
        return a, dd, w, f

    states = sorted({settle(a, dd, w, n - a - dd - w)
                     for a, dd, w in itertools.product(range(n + 1), (0, 1), range(n + 1))
                     if a + dd + w <= n})
    idx = {s: i for i, s in enumerate(states)}
    Q = np.zeros((len(states), len(states)))
    for (a, dd, w, f) in states:
        i = idx[(a, dd, w, f)]
        moves = []
        if a > 0:
            moves.append((a * lam, (a - 1, dd, w, f + 1)))
        if dd == 1:
            moves.append((d, (a, 0, w + 1, f)))          # D -> S, standby wakes at once
        if w > 0:
            moves.append((w * gamma, (a + 1, dd, w - 1, f)))
        if f > 0:
            moves.append((alpha, (a + 1, dd, w, f - 1)))
        for rate, nxt in moves:
            j = idx[settle(*nxt)]
            if j != i:
                Q[i, j] += rate
                Q[i, i] -= rate
    # stationary distribution: pi Q = 0, sum pi = 1
    M = np.vstack([Q.T, np.ones(len(states))])
    b = np.zeros(len(states) + 1)
    b[-1] = 1.0
    pi = np.linalg.lstsq(M, b, rcond=None)[0]
    avail = sum(p for p, (a, dd, w, f) in zip(pi, states) if a >= k)
    power = sum(p * (a * P_act + dd * P_act + w * P_sb) for p, (a, dd, w, f) in zip(pi, states))
    mean_active = sum(p * a for p, (a, dd, w, f) in zip(pi, states))
    return {"availability": avail, "mean_power_W": power, "mean_active": mean_active,
            "energy_gain": 1.0 - power / (n * P_act), "n_states": len(states)}
