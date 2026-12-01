"""Optimality gap on the small swarm (n = 6, k = 4, beta = 1, 200-step missions from a healthy start).

The exact frontier (uavswarm/optimum_fh.py) gives, for each allowed time below k, the best expected
reward any fleet-level controller with full knowledge can reach. Each trained/fixed controller is
compared with the frontier at its own measured time below k (upper hull, linear interpolation).
Reward = 0.3 SR + 0.5 EG + 0.1 J - 0.3 DR per step (the learner's reward).
Validation: the exact model with eta fixed at 1 and no resting gives reward 0.5670 / EG 0.3341,
against 0.5672 / 0.3343 simulated for 'all active' over 100 missions.
Writes results/stage4/optimum_frontier.csv and results/stage4/optimality_gap.csv.
"""
import csv
import glob
import json
import re
import numpy as np
from uavswarm.optimum import small_config
from uavswarm.optimum_fh import frontier

cfg = small_config(beta=1.0)
mus = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 100, 1000]
F = sorted(frontier(cfg, mus=mus), key=lambda f: f["time_below_k"])
with open("results/stage4/optimum_frontier.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["mu", "reward", "EG", "time_below_k"])
    w.writeheader()
    w.writerows([{k: float(v) for k, v in r.items()} for r in F])

# upper hull: best reward reachable at time below k <= x (mixing two policies is allowed)
xs = np.array([f["time_below_k"] for f in F])
ys = np.maximum.accumulate(np.array([f["reward"] for f in F]))
eg = np.array([f["EG"] for f in F])


def opt_at(v):
    if v <= xs[0]:
        return ys[0], eg[0]
    return float(np.interp(v, xs, ys)), float(np.interp(v, xs, eg))


rows = []
for path in sorted(glob.glob("results/stage4/small_*_summary.json")):
    d = json.load(open(path))
    name = re.sub(r"_seed\d+", "", path.split("/")[-1].replace("_summary.json", "").replace("small_", ""))
    m = {k: d[k][0] for k in ["SR", "EG", "J", "DR", "violation_rate"]}
    r = 0.3 * m["SR"] + 0.5 * m["EG"] + 0.1 * m["J"] - 0.3 * m["DR"]
    r_opt, eg_opt = opt_at(m["violation_rate"])
    rows.append(dict(controller=name, seed=d.get("seed", -1), time_below_k=m["violation_rate"], reward=r,
                     EG=m["EG"], opt_reward_same_safety=r_opt, opt_EG_same_safety=eg_opt,
                     reward_gap_pct=100 * (r_opt - r) / r_opt))
with open("results/stage4/optimality_gap.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("frontier:")
for f_ in F:
    print({k: round(float(v), 5) for k, v in f_.items()})
print("controllers:")
for r in rows:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
