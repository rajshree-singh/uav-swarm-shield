"""Reliability shield (proof doc, Theorem 1 with A7 and Corollaries 1-3).

A proposed rest of UAV j is allowed only if
    U = P( sum_{i in A'} Bernoulli(p_i) >= m - k + 1 ) <= eps,
with A' = UAVs believed active except j, m = |A'|, and
    lambda_hat_i = lam0_i (1 + beta)^nu h(e_i - P_act_i * H_i / B_i),   H_i = H + age_i,
    p_i = 1 - exp(-lambda_hat_i * H_i), or p_i = 1 if the battery could reach e_min within H_i.
Plus: only the token holder may rest (Corollary 3, q = 1), and no rest within H of the last
rest anywhere in the swarm (A6 cool-down; the last-rest time travels with the token).
"""
import math
import numpy as np
from .env import A


def poisson_binomial_tail(p, r):
    """P(sum of independent Bernoulli(p_i) >= r). O(m^2) dynamic programme."""
    if r <= 0:
        return 1.0
    p = list(p)
    if r > len(p):
        return 0.0
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for pi in p:
        dist[1:] = dist[1:] * (1.0 - pi) + dist[:-1] * pi
        dist[0] *= (1.0 - pi)
    return float(min(1.0, max(0.0, dist[r:].sum())))


def worst_case_p(env, i, e_i, age_h, H):
    """Shield's worst-case failure probability for UAV i over its (extended) window."""
    c = env.cfg
    Hi = H + age_h
    e_low = e_i - env.P_act[i] * Hi / env.B_max[i]
    if c.e_min > 0 and e_low <= c.e_min:
        return 1.0                                          # A7 battery rule
    h = 1.0 + c.kappa * (1.0 - min(1.0, max(0.0, e_low))) ** 2
    lam_hat = env.lam0[i] * (1.0 + c.beta) ** c.nu * h      # u_bar <= 1 (Lemma 1)
    return 1.0 - math.exp(-lam_hat * Hi)


def rest_bound(env, obs_j, H):
    """U for UAV j resting, computed from j's own observation only (decentralized)."""
    c, dt = env.cfg, env.cfg.dt
    ps = []
    for i, (payload, age_steps) in obs_j["neighbours"].items():
        mode_i, e_i = payload[0], payload[1]
        if mode_i == A:                       # UAVs not heard of, or not active, are not counted
            ps.append(worst_case_p(env, i, e_i, age_steps * dt, H))
    m = len(ps)
    if m < c.k:
        return 1.0, m
    return poisson_binomial_tail(ps, m - c.k + 1), m


class Shield:
    def __init__(self, env, eps=0.01, H=1.0, use_token=True, use_cooldown=True):
        self.env, self.eps, self.H = env, eps, H
        self.use_token, self.use_cooldown = use_token, use_cooldown
        self.log = []                         # (step, uav, U, allowed)

    def filter(self, obs, actions):
        out, blocked = {}, 0
        for j, (z, eta, phi) in actions.items():
            if z == -1 and obs[j]["mode"] == A:
                ok_token = (not self.use_token) or obs[j]["holds_token"]
                ok_cool = (not self.use_cooldown) or obs[j]["time_since_last_rest"] >= self.H
                U, _ = rest_bound(self.env, obs[j], self.H)
                allowed = ok_token and ok_cool and U <= self.eps
                self.log.append((obs[j]["t"], j, U, allowed))
                if not allowed:
                    z = 0
                    blocked += 1
            out[j] = (z, eta, phi)
        return out, blocked
