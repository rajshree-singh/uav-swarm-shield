"""First comparison of non-learning policies in the full Stage 2 model.

Not the paper's results: no learning yet. It shows (1) the simulator runs end to end with all
features on, and (2) what the shield does to a greedy energy-saver.
Writes results/demo_policies.csv.
"""
import csv
import os
import sys
import numpy as np
from uavswarm.config import main_config, stress_config
from uavswarm.env import UAVSwarmEnv
from uavswarm.policies import AllActive, P1Rule, GreedyRest, RandomPolicy
from uavswarm.shield import Shield

EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 20
H = 1.0
EPS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
HOVER = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6


MISSION = sys.argv[4] if len(sys.argv) > 4 else "main"     # 'main' (3.3 h) or 'stress' (16.7 h)
STEPS = 200 if MISSION == "main" else 1000


def make_cfg(beta):
    f = main_config if MISSION == "main" else stress_config
    return f(beta=beta, hover_frac=HOVER)


def run_policy(name, beta, make_policy, shielded):
    out = []
    for ep in range(EPISODES):
        env = UAVSwarmEnv(make_cfg(beta))
        obs = env.reset(seed=1000 + ep)
        pol = make_policy()
        sh = Shield(env, eps=EPS, H=H) if shielded else None
        acc = {k: 0.0 for k in ["A", "EG", "TP", "J", "SR", "E"]}
        rests = blocked = 0
        first_fail = None
        rest_steps, dip_steps = [], []
        done = False
        while not done:
            acts = pol(obs)
            if sh:
                acts, b = sh.filter(obs, acts)
                blocked += b
            obs, _, cost, done, info = env.step(acts)
            m = info["metrics"]
            for key in acc:
                acc[key] += m[key]
            rests += len(info["rests"])
            rest_steps += [env.t] * len(info["rests"])
            if cost > 0:
                dip_steps.append(env.t)
                if first_fail is None:
                    first_fail = env.t * env.cfg.dt
        win = int(H / env.cfg.dt)
        caused = sum(any(r < d <= r + win for d in dip_steps) for r in rest_steps)
        row = {k: v / STEPS for k, v in acc.items()}
        row.update(policy=name, beta=beta, episode=ep, rests=rests, blocked=blocked,
                   TTF_h=first_fail if first_fail is not None else STEPS * env.cfg.dt,
                   rest_windows_with_dip=caused)
        out.append(row)
    return out


POLICIES = [
    ("All active", lambda: AllActive(), False),
    ("Paper 1 rule", lambda: P1Rule(6), False),
    ("Greedy rest, no shield", lambda: GreedyRest(6), False),
    ("Greedy rest + shield", lambda: GreedyRest(6), True),
    ("Random + shield", lambda: RandomPolicy(seed=7), True),
]

if __name__ == "__main__":
    rows = []
    for beta in (0.0, 1.0):
        for name, mk, sh in POLICIES:
            rows += run_policy(name, beta, mk, sh)
            print(f"done beta={beta} {name}", flush=True)
    os.makedirs("results", exist_ok=True)
    with open(f"results/demo_policies_{MISSION}_eps{EPS}_hover{HOVER}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    keys = ["A", "TTF_h", "EG", "TP", "J", "rests", "blocked", "rest_windows_with_dip"]
    print(f"\n{'policy':26s} beta " + " ".join(f"{k:>10s}" for k in keys))
    for beta in (0.0, 1.0):
        for name, _, _ in POLICIES:
            sel = [r for r in rows if r["policy"] == name and r["beta"] == beta]
            print(f"{name:26s} {beta:4.1f} " + " ".join(f"{np.mean([r[k] for r in sel]):10.3f}" for k in keys))
