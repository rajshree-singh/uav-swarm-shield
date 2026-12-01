"""End-to-end check of Theorem 1 / Corollary 4 inside the full simulator.

Every rest the shield allows comes with its bound U. Over many rests, the number of windows
(length H after a rest) in which the swarm dips below k must not exceed sum(U), up to Poisson
noise. The simulator here has everything switched on: two UAV types, load- and battery-dependent
hazard, battery exits, hypoexponential and Weibull repair, demand noise.
"""
import numpy as np
from uavswarm.config import EnvConfig, UAVType
from uavswarm.env import UAVSwarmEnv
from uavswarm.policies import GreedyRest
from uavswarm.shield import Shield


def run(eps, H, beta, seed, hours=600.0):
    light = UAVType("light", lam0=0.15, C=100.0, P_act=245.0, P_sb=8.0, B_max=1000.0)
    heavy = UAVType("heavy", lam0=0.08, C=160.0, P_act=400.0, P_sb=8.0, B_max=1500.0)
    cfg = EnvConfig(types=[light, heavy], beta=beta, nu=2.0, kappa=3.0, e_min=0.1,
                    horizon_steps=10 ** 9, alpha1=2.0, alpha2=3.0)
    env = UAVSwarmEnv(cfg)
    obs = env.reset(seed=seed)
    pol, sh = GreedyRest(cfg.k), Shield(env, eps=eps, H=H)
    win_steps = int(round(H / cfg.dt))
    open_windows = []            # [steps_left, U, dipped]
    closed = []
    for _ in range(int(hours / cfg.dt)):
        acts, _ = sh.filter(obs, pol(obs))
        U_now = {j: U for (t, j, U, ok) in sh.log if ok and t == obs[0]["t"]}
        obs, _, _, _, info = env.step(acts)
        for j in info["rests"]:
            open_windows.append([win_steps, U_now.get(j, 0.0), False])
        dip = info["metrics"]["s"] < cfg.k
        for w in open_windows:
            w[2] |= dip
            w[0] -= 1
        closed += [w for w in open_windows if w[0] <= 0]
        open_windows = [w for w in open_windows if w[0] > 0]
    U = np.array([w[1] for w in closed])
    dips = sum(w[2] for w in closed)
    return len(closed), dips, U.sum()


def test_shield_caused_dips_within_bound():
    rests = dips = Usum = 0
    for seed in range(3):
        r, d, u = run(eps=0.3, H=0.25, beta=1.0, seed=seed)
        rests, dips, Usum = rests + r, dips + d, Usum + u
    assert rests > 40, "not enough rests to test"
    print(f"rests={rests} windows_with_dip={dips} sum_of_bounds={Usum:.1f}")
    assert dips <= Usum + 3 * np.sqrt(max(Usum, 1.0)), (rests, dips, Usum)
