"""Tightness test: simulator forced into the shield's worst case
(every active UAV at full capacity, battery draining at full power,
no repair, no wake-ups). Theorem says P_sim <= U; here it should be ~equal."""
import numpy as np, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shield_mc.py")).read().split("rows = []")[0]
ns = {}; exec(src, ns)
rng = np.random.default_rng(7)
def sim_worst(active, b0, H, beta, eta, runs=20000, dt=0.001):
    alive = np.ones((runs, len(active)), bool); dip = np.zeros(runs, bool)
    b = np.tile(b0[active], (runs, 1)).astype(float)
    for _ in range(int(round(H/dt))):
        b -= ns['Pmax'][active] / ns['Bcap'][active] * dt
        lam = ns['hazard'](ns['Ccap'][active], b, beta, eta, active)
        alive &= ~(rng.random(alive.shape) < lam*dt)
        dip |= alive.sum(1) < ns['K']
    return dip.mean()
print("beta  H    m    U        P_worst   ratio U/P")
for beta, eta in [(0,1),(1,2),(3,2)]:
    for H in [0.25, 0.5]:
        m = int(rng.integers(6, 10)); active = np.sort(rng.choice(10, m, replace=False))
        b0 = rng.uniform(0.4, 1.0, 10)
        U = ns['shield_bound'](active, b0, H, beta, eta); P = sim_worst(active, b0, H, beta, eta)
        print(f"{beta:4} {H:4} {m:3}  {U:.4f}   {P:.4f}   {U/max(P,1e-9):.3f}")
