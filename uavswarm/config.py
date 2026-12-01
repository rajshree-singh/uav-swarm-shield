"""Configuration for the heterogeneous k-out-of-n UAV swarm environment (Stage 2 model).

Symbols follow the Stage 2 notation table. P2 = Saini & Gautam, AEI 77 (2027) 105377.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class UAVType:
    name: str
    lam0: float      # base failure rate (1/h)            P2: delta
    C: float         # nominal capacity (tasks/h)         P2: C
    P_act: float     # active power (W)                   P2: P_active
    P_sb: float      # standby power (W)                  P2: P_standby
    B_max: float     # battery capacity (Wh)              P2: B_max


LIGHT = UAVType("light", lam0=0.05, C=100.0, P_act=245.0, P_sb=8.0, B_max=1000.0)
HEAVY = UAVType("heavy", lam0=0.025, C=160.0, P_act=400.0, P_sb=8.0, B_max=1500.0)


@dataclass
class EnvConfig:
    # swarm
    n: int = 10
    k: int = 6
    types: List[UAVType] = field(default_factory=lambda: [LIGHT, HEAVY])
    type_of: List[int] = field(default_factory=lambda: [0] * 6 + [1] * 4)
    dt: float = 1.0 / 60.0           # decision step (h), P2
    horizon_steps: int = 200         # episode length, P2 uses 200 steps

    # failure hazard  lambda_i = lam0 (1 + beta*u_bar)^nu * h(e),  h(e) = 1 + kappa (1-e)^2
    beta: float = 0.0
    nu: float = 2.0
    kappa: float = 0.0
    e_min: float = 0.0               # battery exit level (0 = never)

    # mode transition laws
    d: float = 1.0                   # deactivation rate (1/h)
    deact_dist: str = "det"          # 'det' (P1, P2) or 'exp' (for exact CTMC checks)
    gamma_c: float = 1.0             # activation rate (1/h), Exp
    repair_dist: str = "hypo"        # 'hypo' (P1, P2) or 'exp'
    alpha1: float = 2.0              # hypoexponential phase rates (1/h)
    alpha2: float = 3.0
    alpha_exp: float = 1.2           # rate when repair_dist == 'exp'
    system_repair: bool = True       # Weibull repair when s < k at repair start (P1, P2)
    wb_scale: float = 1.0            # P1/P2 beta_wb  (CDF 1 - exp(-(beta_wb t)^b_wb))
    wb_shape: float = 2.0            # P1/P2 b_wb
    reset_battery_on_repair: bool = True
    d_power: str = "standby"          # power while deactivating: 'standby' (P2 counts only active + standby) or 'active'

    # workload (P2 Eq. 3) and energy (P2 Eqs. 15-17)
    W_min: float = 120.0
    W_max: float = 520.0
    rho_W: float = 0.88
    sigma_W: float = 20.0
    gamma_P: float = 2.0
    hover_frac: float = 0.0           # share of (P_act - P_sb) spent just flying, whatever the load; 0 = P2 exactly
    eta_min: float = 0.7975

    # communication
    graph: str = "full"              # 'full' or 'ring'
    ring_k: int = 2                  # neighbours on each side for 'ring'
    tau_d: int = 0                   # message delay (steps)
    p_loss: float = 0.0

    def __post_init__(self):
        assert len(self.type_of) == self.n, "type_of must have n entries"
        assert 0 < self.k <= self.n


# ---------------------------------------------------------------------------
# Experiment presets (decided 30 Nov 2026)
#   MAIN:   Paper 2's episode length (200 steps = 3.3 h), hover share 0.6
#   STRESS: 1000 steps = 16.7 h, longer than one battery charge
# hover_frac = 0.6 is assumed; still to be sourced from multirotor power measurements.
EXP_LIGHT = UAVType("light", lam0=0.01, C=100.0, P_act=245.0, P_sb=8.0, B_max=1000.0)
EXP_HEAVY = UAVType("heavy", lam0=0.005, C=160.0, P_act=400.0, P_sb=8.0, B_max=1500.0)


def main_config(**overrides):
    kw = dict(types=[EXP_LIGHT, EXP_HEAVY], hover_frac=0.6, horizon_steps=200,
              nu=2.0, kappa=3.0, e_min=0.1)
    kw.update(overrides)
    return EnvConfig(**kw)


def stress_config(**overrides):
    return main_config(**{"horizon_steps": 1000, **overrides})
