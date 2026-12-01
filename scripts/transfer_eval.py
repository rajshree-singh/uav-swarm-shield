"""Zero-shot transfer: actors trained at n = 10, k = 6 evaluated unchanged at n = 20, k = 12
(12 light + 8 heavy UAVs, same per-UAV demand scale: W range doubled). Compared with fixed policies.
python transfer_eval.py <beta>
"""
import glob
import sys
from uavswarm.config import main_config
from uavswarm.evaluate import evaluate
from uavswarm.mappo import ShieldedMAPPO
from uavswarm.policies import AllActive, GreedyRest
from train_all import write, ObsPolicy

beta = float(sys.argv[1])
mk20 = lambda: main_config(beta=beta, n=20, k=12, type_of=[0] * 12 + [1] * 8, W_min=240.0, W_max=1040.0,
                           sigma_W=40.0)
EP = 50
for path in sorted(glob.glob(f"results/stage4/models/ours_beta{beta}_seed*.pt")):
    seed = path.split("seed")[-1].split(".")[0]
    ag = ShieldedMAPPO(mk20(), seed=0)
    ag.load(path)
    write(f"transfer20_ours_beta{beta}_seed{seed}", evaluate(mk20, ag, EP),
          {"method": "ours (trained n=10)", "beta": beta, "seed": int(seed), "n": 20})
write(f"transfer20_all_active_beta{beta}", evaluate(mk20, ObsPolicy(AllActive, False), EP),
      {"method": "all_active", "beta": beta, "n": 20})
write(f"transfer20_greedy_shield_beta{beta}", evaluate(mk20, ObsPolicy(lambda: GreedyRest(12), True), EP),
      {"method": "greedy_shield", "beta": beta, "n": 20})
