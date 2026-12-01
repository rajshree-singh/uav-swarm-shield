"""Paper 2 + our shield (test-time only, no retraining) in the settings where the learner might matter:
  high   - failure rates x10 (3 seeds, 100 missions each)
  t20    - transfer to n = 20, k = 12 (5 seeds, 50 missions each); plain Paper 2 at n = 20 too
  small  - six-unit swarm used for the exact optimum (3 seeds, 100 missions each)
python p2_shield_extra.py high|t20|small
"""
import sys
from uavswarm.config import main_config, UAVType
from uavswarm.evaluate import evaluate
from uavswarm.optimum import small_config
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


which, beta = sys.argv[1], 1.0
if which == "high":
    hl = UAVType("light", lam0=0.10, C=100.0, P_act=245.0, P_sb=8.0, B_max=1000.0)
    hh = UAVType("heavy", lam0=0.05, C=160.0, P_act=400.0, P_sb=8.0, B_max=1500.0)
    mk, models, EP, pfx = (lambda: main_config(beta=beta, types=[hl, hh])), "high_p2", 100, "high_"
    seeds = range(3)
elif which == "small":
    mk, models, EP, pfx, seeds = (lambda: small_config(beta=beta)), "small_p2", 100, "small_", range(3)
else:
    mk = lambda: main_config(beta=beta, n=20, k=12, type_of=[0] * 12 + [1] * 8, W_min=240.0, W_max=1040.0,
                             sigma_W=40.0)
    models, EP, pfx, seeds = "p2", 50, "transfer20_", range(5)

for seed in seeds:
    p2 = P2Controller(mk(), seed=seed)
    p2.load(f"results/stage4/models/{models}_beta{beta}_seed{seed}.pt")
    write(f"{pfx}p2_plus_shield_beta{beta}_seed{seed}", evaluate(mk, ShieldedP2(p2), EP),
          {"method": "p2_plus_shield", "setting": which, "beta": beta, "seed": seed})
    if which == "t20":
        write(f"{pfx}p2_beta{beta}_seed{seed}", evaluate(mk, p2, EP),
              {"method": "p2", "setting": which, "beta": beta, "seed": seed})
