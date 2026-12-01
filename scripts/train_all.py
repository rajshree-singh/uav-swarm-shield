"""Stage 4 driver.

python train_all.py ours  <beta> <seed> [episodes]     train + evaluate the shielded MAPPO
python train_all.py p2    <beta> <seed> [episodes]     train + evaluate the Paper 2 re-implementation
python train_all.py fixed <beta>                         evaluate the non-learning Stage 3 policies

All methods are evaluated on the same 100 test missions (seeds 50 000-50 099), main setting (3.3 h).
Outputs go to results/stage4/.
"""
import csv
import json
import os
import sys
import time
from uavswarm.config import main_config
from uavswarm.evaluate import evaluate, summarize
from uavswarm.policies import AllActive, P1Rule, GreedyRest
from uavswarm.shield import Shield

OUT = "results/stage4"
EVAL_EPISODES = int(os.environ.get("EVAL_EPISODES", 100))


def write(name, rows, extra):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    s = summarize(rows)
    s.update(extra)
    with open(f"{OUT}/{name}_summary.json", "w") as f:
        json.dump(s, f, indent=1)
    print(name, {k: round(v[0], 4) if isinstance(v, tuple) else v for k, v in s.items()}, flush=True)


class ObsPolicy:
    """Wrap a Stage 3 policy (obs -> actions), optionally behind the shield."""
    def __init__(self, make, shielded, eps=0.01, H=1.0):
        self.make, self.shielded, self.eps, self.H = make, shielded, eps, H

    def reset(self, env):
        self.pol = self.make()
        self.sh = Shield(env, eps=self.eps, H=self.H) if self.shielded else None

    def __call__(self, env, obs):
        a = self.pol(obs)
        return self.sh.filter(obs, a)[0] if self.sh else a


if __name__ == "__main__":
    method, beta = sys.argv[1], float(sys.argv[2])
    SETTING = os.environ.get("SETTING", "main")      # 'main' or 'high' (failure rates x10)
    if SETTING == "high":
        from uavswarm.config import UAVType
        hl = UAVType("light", lam0=0.10, C=100.0, P_act=245.0, P_sb=8.0, B_max=1000.0)
        hh = UAVType("heavy", lam0=0.05, C=160.0, P_act=400.0, P_sb=8.0, B_max=1500.0)
        mk = lambda: main_config(beta=beta, types=[hl, hh])
    elif SETTING == "small":
        from uavswarm.optimum import small_config
        mk = lambda: small_config(beta=beta)
    else:
        mk = lambda: main_config(beta=beta)
    PFX = "" if SETTING == "main" else f"{SETTING}_"
    if method == "fixed":
        k = mk().k
        for name, ctrl in [("all_active", ObsPolicy(AllActive, False)),
                           ("p1_rule", ObsPolicy(lambda: P1Rule(k), False)),
                           ("greedy_no_shield", ObsPolicy(lambda: GreedyRest(k), False)),
                           
                           ("greedy_shield", ObsPolicy(lambda: GreedyRest(k), True))]:
            write(f"{PFX}{name}_beta{beta}", evaluate(mk, ctrl, EVAL_EPISODES), {"method": name, "beta": beta})
        sys.exit()

    seed = int(sys.argv[3])
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    t0 = time.time()
    if method == "ours":
        from uavswarm.mappo import ShieldedMAPPO
        agent = ShieldedMAPPO(mk(), seed=seed)
        hist = agent.train(mk, episodes=episodes, seed0=seed * 100_000, log=print)
    else:
        from uavswarm.p2_baseline import P2Controller
        agent = P2Controller(mk(), seed=seed)
        hist = agent.train(mk, episodes=episodes, seed0=seed * 100_000, log=print)
    train_min = (time.time() - t0) / 60
    os.makedirs(f"{OUT}/models", exist_ok=True)
    agent.save(f"{OUT}/models/{PFX}{method}_beta{beta}_seed{seed}.pt")
    if method == "ours" and hist:
        with open(f"{OUT}/{PFX}{method}_beta{beta}_seed{seed}_curve.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["update", "reward_per_step", "cost_per_step", "lagrange_ell"])
            w.writerows(hist)
    write(f"{PFX}{method}_beta{beta}_seed{seed}", evaluate(mk, agent, EVAL_EPISODES),
          {"method": method, "setting": SETTING, "beta": beta, "seed": seed, "train_episodes": episodes, "train_minutes": train_min})
