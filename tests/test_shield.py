"""Unit tests for the shield maths (proof doc, Section 3 and Corollaries 1-3)."""
import itertools
import math
import numpy as np
import pytest
from uavswarm.config import EnvConfig
from uavswarm.env import UAVSwarmEnv, A
from uavswarm.shield import poisson_binomial_tail, worst_case_p, rest_bound, Shield


def brute_force_tail(p, r):
    tot = 0.0
    for bits in itertools.product((0, 1), repeat=len(p)):
        if sum(bits) >= r:
            tot += math.prod(pi if b else 1 - pi for pi, b in zip(p, bits))
    return tot


@pytest.mark.parametrize("seed", range(20))
def test_poisson_binomial_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 0.6, rng.integers(1, 9))
    for r in range(0, len(p) + 2):
        assert abs(poisson_binomial_tail(p, r) - brute_force_tail(p, r)) < 1e-12


def test_tail_monotone_in_each_p():            # Corollary 1 coupling argument
    p = [0.1, 0.2, 0.05, 0.3]
    base = poisson_binomial_tail(p, 2)
    for i in range(len(p)):
        q = list(p)
        q[i] += 0.1
        assert poisson_binomial_tail(q, 2) >= base


def test_binomial_special_case():
    m, p, r = 8, 0.07, 3
    exact = sum(math.comb(m, j) * p ** j * (1 - p) ** (m - j) for j in range(r, m + 1))
    assert abs(poisson_binomial_tail([p] * m, r) - exact) < 1e-12


def test_battery_rule_forces_certain_failure():   # A7
    env = UAVSwarmEnv(EnvConfig(e_min=0.1))
    env.reset(seed=0)
    assert worst_case_p(env, 0, e_i=0.15, age_h=0.0, H=1.0) == 1.0   # 245 W * 1 h / 1000 Wh = 0.245 drop
    assert worst_case_p(env, 0, e_i=0.9, age_h=0.0, H=1.0) < 1.0


def test_stale_messages_raise_the_bound():      # Corollary 2
    env = UAVSwarmEnv(EnvConfig(beta=1.0))
    env.reset(seed=0)
    fresh = worst_case_p(env, 0, 0.9, age_h=0.0, H=1.0)
    stale = worst_case_p(env, 0, 0.9, age_h=0.5, H=1.0)
    assert stale > fresh


def test_rest_blocked_when_it_would_leave_fewer_than_k():
    cfg = EnvConfig()
    env = UAVSwarmEnv(cfg)
    obs = env.reset(seed=0, init_active=range(cfg.k))    # exactly k active
    j = 0
    U, m = rest_bound(env, obs[j], H=1.0)
    assert m == cfg.k - 1 and U == 1.0


def test_shield_only_touches_rest_actions():
    cfg = EnvConfig()
    env = UAVSwarmEnv(cfg)
    obs = env.reset(seed=0, init_active=range(cfg.k))
    sh = Shield(env, eps=0.01, H=1.0)
    acts = {i: (0, 0.9, 0.3) for i in range(cfg.n)}
    acts[0] = (-1, 0.9, 0.3)
    out, blocked = sh.filter(obs, acts)
    assert blocked == 1 and out[0] == (0, 0.9, 0.3)
    assert all(out[i] == acts[i] for i in range(1, cfg.n))


def test_token_allows_only_one_rest_per_step():
    cfg = EnvConfig()
    env = UAVSwarmEnv(cfg)
    obs = env.reset(seed=0)                               # all 10 active
    sh = Shield(env, eps=1.0, H=0.0, use_cooldown=False)  # eps=1: only the token can block
    out, blocked = sh.filter(obs, {i: (-1, 1.0, 0.0) for i in range(cfg.n)})
    assert sum(z == -1 for z, _, _ in out.values()) == 1 and blocked == cfg.n - 1
