"""Monte Carlo check of Theorem 1 (shield conservativeness).

For many start states we compare
  U   = shield bound (Poisson-binomial tail, worst-case hazards, no repair/activation)
  Pmc = simulated probability that s(tau) < k at some tau in [0, H] after the rest,
with load-dependent hazards, battery drain, demand noise, repairs (hypoexponential,
single facility) and standby activations all switched ON in the simulator.
The theorem predicts Pmc <= U in every case (up to Monte Carlo error).
"""
import numpy as np
import os

rng = np.random.default_rng(2026)

# ---- two UAV types (heterogeneous) --------------------------------------
TYPES = {
    "light": dict(lam0=0.08, C=100.0, mu=100.0, P=245.0, B=600.0),
    "heavy": dict(lam0=0.04, C=160.0, mu=160.0, P=400.0, B=1000.0),
}
N, K = 10, 6
type_of = ["light"] * 6 + ["heavy"] * 4
lam0 = np.array([TYPES[t]["lam0"] for t in type_of])
Ccap = np.array([TYPES[t]["C"] for t in type_of])
mu = np.array([TYPES[t]["mu"] for t in type_of])
Pmax = np.array([TYPES[t]["P"] for t in type_of])
Bcap = np.array([TYPES[t]["B"] for t in type_of])


def h(b):  # low-battery multiplier, non-increasing in b (A4)
    b = np.clip(b, 0.0, 1.0)
    return 1.0 + 3.0 * (1.0 - b) ** 2


def hazard(w, b, beta, eta, idx):
    return lam0[idx] * (1.0 + beta * w / mu[idx]) ** eta * h(b)


def poisson_binomial_tail(p, r):
    """P(sum Bernoulli(p_i) >= r), DP in O(m^2)."""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for pi in p:
        dist[1:] = dist[1:] * (1 - pi) + dist[:-1] * pi
        dist[0] *= (1 - pi)
    return dist[r:].sum()


def shield_bound(active, b, H, beta, eta):
    m = len(active)
    if m < K:
        return 1.0
    lam_hat = hazard(Ccap[active], b[active] - Pmax[active] * H / Bcap[active], beta, eta, active)
    p_hat = 1 - np.exp(-lam_hat * H)
    return poisson_binomial_tail(p_hat, m - K + 1)


def simulate(active0, b0, H, beta, eta, runs, dt=0.002, W_mean=520.0, W_sd=60.0,
             gamma_act=1.0, a1=2.0, a2=3.0):
    """Vectorised over runs. State per UAV: 0 standby, 1 active, 2 failed,
    3 in repair phase 1, 4 in repair phase 2 (hypoexponential = two exp phases)."""
    st = np.zeros((runs, N), dtype=np.int8)
    st[:, active0] = 1
    b = np.tile(b0, (runs, 1)).astype(float)
    dipped = np.zeros(runs, dtype=bool)
    steps = int(round(H / dt))
    for _ in range(steps):
        act = st == 1
        s = act.sum(1)
        dipped |= s < K
        # demand, split evenly over active UAVs, capped by capacity (A2)
        W = np.maximum(0.0, rng.normal(W_mean, W_sd, runs))
        share = np.where(s > 0, W / np.maximum(s, 1), 0.0)[:, None]
        w = np.where(act, np.minimum(share, Ccap[None, :]), 0.0)
        # battery drain proportional to load, never above P/B (A3)
        b -= act * (Pmax[None, :] * (0.5 + 0.5 * w / Ccap[None, :]) / Bcap[None, :]) * dt
        lam = np.where(act, lam0 * (1 + beta * w / mu) ** eta * h(b), 0.0)
        fail = act & (rng.random((runs, N)) < lam * dt)
        # standby wake-ups (only once someone is short) -- these HELP, the bound ignores them
        short = (s <= K)[:, None]
        wake = (st == 0) & short & (rng.random((runs, N)) < gamma_act * dt)
        # single repair facility, two-phase hypoexponential repair
        in_rep = (st == 3) | (st == 4)
        busy = in_rep.any(1)
        ph1 = (st == 3) & (rng.random((runs, N)) < a1 * dt)
        ph2 = (st == 4) & (rng.random((runs, N)) < a2 * dt)
        st[ph2] = 1
        st[ph1] = 4
        st[fail] = 2
        st[wake] = 1
        # start a repair on the first failed UAV if the facility is idle
        failed = st == 2
        start = (~busy) & failed.any(1)
        first = failed.argmax(1)
        st[np.where(start)[0], first[start]] = 3
    act = st == 1
    dipped |= act.sum(1) < K
    return dipped.mean()


rows = []
for beta, eta in [(0.0, 1.0), (1.0, 2.0), (3.0, 2.0)]:
    for H in [0.25, 0.5, 1.0]:
        for trial in range(6):
            s_after = rng.integers(K, N)  # active UAVs left after the rest: 6..9
            active = np.sort(rng.choice(N, s_after, replace=False))
            b0 = rng.uniform(0.25, 1.0, N)
            U = shield_bound(active, b0, H, beta, eta)
            P = simulate(active, b0, H, beta, eta, runs=4000)
            se = np.sqrt(max(P * (1 - P), 1e-12) / 4000)
            rows.append((beta, eta, H, s_after, U, P, se))

print("beta eta  H    m    U(bound)   P_sim    se       P<=U+2se")
ok = 0
for r in rows:
    beta, eta, H, m, U, P, se = r
    good = P <= U + 2 * se
    ok += good
    print(f"{beta:4.1f} {eta:3.1f} {H:4.2f} {m:3d}  {U:9.5f}  {P:8.5f} {se:7.5f}   {good}")
print(f"\n{ok}/{len(rows)} cases satisfy P_sim <= U (within 2 s.e.)")
ratios = [r[4] / r[5] for r in rows if r[5] > 0.002]
if ratios:
    print(f"bound / simulated, where P_sim > 0.002: median {np.median(ratios):.2f}, "
          f"min {np.min(ratios):.2f}, max {np.max(ratios):.2f}")
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.npy"), np.array(rows))
