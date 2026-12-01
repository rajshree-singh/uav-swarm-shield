"""Stage 4b sweeps (test-time only, no retraining). Writes results/stage4/sweeps/*.csv

python sweeps.py eps      risk limit epsilon: ours (3 seeds), greedy+shield, Paper 2+shield
python sweeps.py hover    hover share: fixed policies (energy value of resting depends on it)
python sweeps.py comms    message delay tau_d and loss p_loss: ours (3 seeds), greedy+shield
"""
import csv
import glob
import os
import sys
from uavswarm.config import main_config
from uavswarm.evaluate import evaluate, summarize
from uavswarm.mappo import ShieldedMAPPO
from uavswarm.p2_baseline import P2Controller
from uavswarm.policies import AllActive, P1Rule, GreedyRest
from uavswarm.shield import Shield
from train_all import ObsPolicy

OUT = "results/stage4/sweeps"
EP = 50
BETA = 1.0
KEYS = ["A", "violation_rate", "rest_windows_with_dip", "EG", "TP", "SR", "J", "rests"]


def ours_agents(mk):
    out = []
    for path in sorted(glob.glob(f"results/stage4/models/ours_beta{BETA}_seed[0-2].pt")):
        ag = ShieldedMAPPO(mk(), seed=0)
        ag.load(path)
        out.append((int(path.split("seed")[-1].split(".")[0]), ag))
    return out


class ShieldedP2:
    def __init__(self, p2, eps):
        self.p2, self.eps = p2, eps

    def reset(self, env):
        self.sh = Shield(env, eps=self.eps, H=1.0, use_token=False)

    def __call__(self, env, obs):
        return self.sh.filter(obs, self.p2(env, obs))[0]


def rec(rows, sweep, param, value, method, seed, res):
    s = summarize(res, KEYS)
    rows.append(dict(sweep=sweep, param=param, value=value, method=method, seed=seed,
                     **{k: round(s[k][0], 6) for k in KEYS}))
    print(rows[-1], flush=True)


if __name__ == "__main__":
    which = sys.argv[1]
    rows = []
    mk = lambda **kw: main_config(beta=BETA, **kw)
    if which == "eps":
        p2s = []
        for path in sorted(glob.glob(f"results/stage4/models/p2_beta{BETA}_seed[0-2].pt")):
            p = P2Controller(mk(), seed=0)
            p.load(path)
            p2s.append((int(path.split("seed")[-1].split(".")[0]), p))
        for eps in [0.001, 0.005, 0.01, 0.05, 0.1]:
            for seed, ag in ours_agents(mk):
                ag.eps = eps
                rec(rows, "eps", "epsilon", eps, "ours", seed, evaluate(mk, ag, EP))
            for seed, p in p2s:
                rec(rows, "eps", "epsilon", eps, "p2_plus_shield", seed, evaluate(mk, ShieldedP2(p, eps), EP))
            rec(rows, "eps", "epsilon", eps, "greedy_shield", -1,
                evaluate(mk, ObsPolicy(lambda: GreedyRest(6), True, eps=eps), EP))
    elif which == "hover":
        for h in [0.0, 0.3, 0.6, 0.8]:
            m = lambda h=h: mk(hover_frac=h)
            for name, ctrl in [("all_active", ObsPolicy(AllActive, False)),
                               ("p1_rule", ObsPolicy(lambda: P1Rule(6), False)),
                               ("greedy_shield", ObsPolicy(lambda: GreedyRest(6), True))]:
                rec(rows, "hover", "hover_frac", h, name, -1, evaluate(m, ctrl, EP))
            for seed, ag in ours_agents(m):
                rec(rows, "hover", "hover_frac", h, "ours (trained at 0.6)", seed, evaluate(m, ag, EP))
    elif which == "comms":
        for tau in [0, 1, 5]:
            for pl in [0.0, 0.1, 0.3]:
                m = lambda tau=tau, pl=pl: mk(tau_d=tau, p_loss=pl)
                for seed, ag in ours_agents(m):
                    rec(rows, "comms", f"tau{tau}_loss{pl}", tau + pl, "ours", seed, evaluate(m, ag, 30))
                rec(rows, "comms", f"tau{tau}_loss{pl}", tau + pl, "greedy_shield", -1,
                    evaluate(m, ObsPolicy(lambda: GreedyRest(6), True), 30))
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{which}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
