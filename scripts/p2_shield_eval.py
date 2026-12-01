"""Paper 2's trained controller with our shield added at test time only (no retraining).
P2 makes at most one deactivation per step, so the token is not needed (Corollary 3, q = 1);
the cool-down (A6) and the Theorem 1 check are applied.  python p2_shield_eval.py <beta>
"""
import glob
import sys
from uavswarm.config import main_config
from uavswarm.evaluate import evaluate
from uavswarm.p2_baseline import P2Controller
from uavswarm.shield import Shield
from train_all import write


class ShieldedP2:
    def __init__(self, p2):
        self.p2 = p2

    def reset(self, env):
        self.sh = Shield(env, eps=0.01, H=1.0, use_token=False)

    def __call__(self, env, obs):
        return self.sh.filter(obs, self.p2(env, obs))[0]


beta = float(sys.argv[1])
mk = lambda: main_config(beta=beta)
for path in sorted(glob.glob(f"results/stage4/models/p2_beta{beta}_seed*.pt")):
    seed = int(path.split("seed")[-1].split(".")[0])
    p2 = P2Controller(mk(), seed=seed)
    p2.load(path)
    write(f"p2_plus_shield_beta{beta}_seed{seed}", evaluate(mk, ShieldedP2(p2), 100),
          {"method": "p2_plus_shield", "beta": beta, "seed": seed})
