"""Validation: the simulator, reduced to Paper 1's setting with exponential laws, must match
the exact CTMC solution (uavswarm/ctmc.py) for availability and mean power.

Several independent runs give a standard error (SE); a case passes if the simulated mean is
within 3 SE of the exact value, plus 0.005 allowed for the discrete time step (dt = 30 s).
"""
import numpy as np
import pytest
from uavswarm.config import EnvConfig, UAVType
from uavswarm.env import UAVSwarmEnv
from uavswarm.policies import P1Rule
from uavswarm.ctmc import p1_rule_ctmc

CASES = [
    # n, k, lam, d, gamma, alpha
    (6, 4, 0.10, 1.0, 0.5, 0.8),
    (6, 4, 0.30, 2.0, 1.0, 1.5),
    (8, 5, 0.05, 0.5, 0.25, 0.5),
]
SEEDS = 6
HOURS = 1000.0


def simulate(n, k, lam, d, gamma, alpha, hours=HOURS, dt=1 / 120, seed=1):
    t = UAVType("one", lam0=lam, C=100.0, P_act=245.0, P_sb=8.0, B_max=1e9)
    cfg = EnvConfig(n=n, k=k, types=[t], type_of=[0] * n, dt=dt, horizon_steps=10 ** 9,
                    d=d, deact_dist="exp", gamma_c=gamma, repair_dist="exp", alpha_exp=alpha,
                    system_repair=False, beta=0.0, kappa=0.0, e_min=0.0, gamma_P=0.0,
                    d_power="active")   # the CTMC charges a deactivating UAV at P_act
    env = UAVSwarmEnv(cfg)
    obs = env.reset(seed=seed)
    pol = P1Rule(k)
    A = P = 0.0
    steps = int(hours / dt)
    for _ in range(steps):
        obs, _, _, _, info = env.step(pol(obs))
        A += info["metrics"]["A"]
        P += info["metrics"]["E"] / dt
    return A / steps, P / steps


@pytest.mark.parametrize("case", CASES)
def test_simulator_matches_ctmc(case):
    exact = p1_rule_ctmc(*case, P_act=245.0, P_sb=8.0)
    r = np.array([simulate(*case, seed=s) for s in range(SEEDS)])
    for col, key, slack in [(0, "availability", 0.005), (1, "mean_power_W", 0.005 * exact["mean_power_W"])]:
        mean, se = r[:, col].mean(), r[:, col].std(ddof=1) / np.sqrt(SEEDS)
        assert abs(mean - exact[key]) < 3 * se + slack, (key, mean, se, exact[key])
