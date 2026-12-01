# uav-swarm-shield

Code, data and trained models for the paper

> **A provable risk bound for safe activation–deactivation scheduling of k-out-of-n:G UAV swarms with load- and battery-dependent failures**
> Rajshree Singh, Pallavi Jain, Ila Naqvi.
> Submitted to *Reliability Engineering & System Safety* (2026). Journal reference and DOI will be added on acceptance.

| | |
|---|---|
| Authors | Rajshree Singh ([ORCID 0000-0002-0635-5115](https://orcid.org/0000-0002-0635-5115)), Pallavi Jain ([ORCID 0000-0003-2126-4446](https://orcid.org/0000-0003-2126-4446)), Ila Naqvi ([ORCID 0000-0002-0887-1906](https://orcid.org/0000-0002-0887-1906)) |
| Affiliation | Department of Computer Applications, Jaypee Institute of Information Technology, Noida–201309, Uttar Pradesh, India |
| Contact | Rajshree Singh (corresponding author), rajshree.singh07@gmail.com |
| Archived copy | Zenodo, DOI: `10.5281/zenodo.XXXXXXX` (replace after the DOI is reserved) |
| Licence | MIT for code; the result tables and trained models in `results/` are released under the same licence |

## What the paper does, in one paragraph

A swarm of n UAVs must keep at least k of them working (a k-out-of-n:G system). Switching a UAV off (deactivation) saves energy but removes a spare. The paper proves a bound (Theorem 1): before a UAV is deactivated, a Poisson-binomial tail over the worst-case hazards of the UAVs that stay active limits the probability that the swarm drops below k within a look-ahead window H. The bound holds for every scheduling policy and every repair and activation time law, with failure rates that grow with workload and falling battery. The bound is then used as an action mask inside a decentralized graph-attention MAPPO scheduler with a PPO-Lagrangian update, and compared with the rule of Saini & Gautam (RESS 275 (2026) 112808), a re-implementation of their multi-agent DQN–PPO controller (AEI 77 (2027) 105377), simple baselines and the exact finite-horizon optimum of a six-UAV swarm.

## Repository layout

| Path | Contents |
|---|---|
| `uavswarm/env.py` | Swarm simulator: modes active, deactivating, standby, waking, failed, repair (A/D/S/W/F/R); workload split; power model with hover share; load- and battery-dependent hazard; delayed and lost messages |
| `uavswarm/shield.py` | The risk-bound check of Section 4 (Eqs. 4–6): Poisson-binomial tail, battery rule, stale-message and token corollaries |
| `uavswarm/mappo.py` | Graph-attention MAPPO with the bound as an action mask and the PPO-Lagrangian update (Section 5) |
| `uavswarm/p2_baseline.py` | Re-implementation of the DQN–PPO controller of Saini & Gautam (2027); choices where the original is silent are listed in the file header |
| `uavswarm/policies.py` | All active, rule of Saini & Gautam (2026), greedy deactivation with and without the bound |
| `uavswarm/optimum_fh.py`, `optimum.py` | Exact finite-horizon dynamic programme for the six-UAV swarm (Section 7.6) |
| `uavswarm/ctmc.py` | Exact continuous-time Markov chain used to validate the simulator |
| `uavswarm/config.py`, `features.py`, `evaluate.py` | Settings of Table 2, observation features, evaluation metrics |
| `scripts/` | Training, evaluation, sweeps, transfer, Paper-2-plus-bound evaluation, aggregation, optimality gap |
| `proof_checks/` | Monte Carlo check of Theorem 1 (54 initial states, Section 4.5) and worst-case tightness test |
| `tests/` | 31 unit and validation tests (simulator against the exact CTMC, the bound, the bound inside the simulator) |
| `results/stage4/` | Result tables used in the paper, all per-run logs (`runs.zip`) and trained models (`models.zip`) |
| `paper_figures/make_figures.py` | Draws Figures 2 and 3 of the paper from the result tables |

## Where each table and figure comes from

| Paper item | File | Script that writes it |
|---|---|---|
| Table 3 (main setting) | `results/stage4/summary_table.csv`, rows without a prefix | `scripts/train_all.py`, `scripts/p2_shield_eval.py`, then `scripts/aggregate_stage4.py` |
| Table 4 (high-failure) | `summary_table.csv`, rows starting `high_` | same, with `SETTING=high` and `scripts/p2_shield_extra.py` |
| Table 5 (hover share) | `results/stage4/sweeps/hover.csv` | `scripts/sweeps.py hover` |
| Table 6 (delay and loss) | `results/stage4/sweeps/comms.csv` | `scripts/sweeps.py comms` |
| Table 7 (transfer to 20 UAVs) | `summary_table.csv`, rows starting `transfer20_` | `scripts/transfer_eval.py`, `scripts/p2_shield_extra.py` |
| Table 8 and Fig. 3 (exact optimum) | `results/stage4/optimum_frontier.csv`, `optimality_gap.csv` | `scripts/compare_optimum.py` (needs the `small_` runs) |
| Fig. 2 (risk limit) | `results/stage4/sweeps/eps.csv` | `scripts/sweeps.py eps` |
| Section 4.5 (bound check) | printed to screen | `proof_checks/shield_mc.py`, `proof_checks/worst_case.py` |

Column names in the CSV files use the short names of the code. They map to the paper as follows:

| Code name | Paper name |
|---|---|
| `rest`, `rests` | deactivation, number of deactivations |
| `violation_rate` | time below k (fraction of steps with fewer than k active UAVs) |
| `rest_windows_with_dip` | deactivation-induced dips per mission |
| `A`, `EG`, `TP`, `SR`, `J` | availability, energy gain, throughput, service ratio, Jain's fairness index |
| `ours` | proposed (shielded MAPPO) |
| `p1_rule` | rule of Saini & Gautam (2026) |
| `p2`, `p2_plus_shield` | re-implementation of Saini & Gautam (2027), without and with the bound |
| `greedy_shield`, `greedy_no_shield` | greedy deactivation with and without the bound |
| `beta0.0`, `beta1.0` | workload effect on the hazard off and on |
| `shield` | the risk-bound check of Theorem 1 |

## How to reproduce

Requirements: Python 3.10 or newer. The runs in the paper used CPU only.

```
pip install -r requirements.txt

# 1. Checks (about 5 minutes)
python -m pytest -q tests                  # 31 tests
python proof_checks/shield_mc.py           # Theorem 1 against simulation, about 25 s
python proof_checks/worst_case.py

# 2. Use the stored results
cd results/stage4 && unzip runs.zip && unzip models.zip && cd ../..
python scripts/aggregate_stage4.py         # rebuilds summary_table.csv
python scripts/compare_optimum.py          # rebuilds optimum_frontier.csv and optimality_gap.csv
python paper_figures/make_figures.py       # Figures 2 and 3

# 3. Retrain from scratch (hours on a CPU)
#    arguments: controller (ours | p2), beta (0.0 | 1.0), seed, [training episodes, default 500]
SETTING=main  python scripts/train_all.py ours 1.0 0
SETTING=main  python scripts/train_all.py p2   1.0 0
SETTING=high  python scripts/train_all.py ours 1.0 0
SETTING=small python scripts/train_all.py ours 1.0 0
python scripts/p2_shield_eval.py 1.0          # P2 + bound, main setting (beta)
python scripts/p2_shield_extra.py high        # P2 + bound: high | small | transfer
python scripts/transfer_eval.py 1.0           # 10 -> 20 UAVs without retraining (beta)
python scripts/sweeps.py eps; python scripts/sweeps.py hover; python scripts/sweeps.py comms
python scripts/run_demo.py                    # quick demo of all fixed policies (20 missions)
```

Run every command from the repository root. If Python cannot find `uavswarm`, set `PYTHONPATH=.` first (on Windows: `set PYTHONPATH=.`). On Windows set the setting with `set SETTING=high` on its own line before the command.

Seeds: learned controllers use seeds 0–4 (main setting) or 0–2 (other settings). Evaluation uses the same 100 missions per seed, fixed by common random numbers, for every controller.

## Not included

The two papers by Saini & Gautam are not redistributed. Get them from the publisher:

- L. Saini, A. Gautam, Markov regenerative process-based framework for reliability and energy efficiency evaluation of unmanned aerial vehicle swarms, Reliability Engineering & System Safety 275 (2026) 112808. https://doi.org/10.1016/j.ress.2026.112808
- L. Saini, A. Gautam, Multi-objective workload-aware scheduling of reliable and energy-efficient UAV swarms: A multi-agent DQN–PPO framework, Advanced Engineering Informatics 77 (2027) 105377. https://doi.org/10.1016/j.aei.2026.105377

## How to cite

Please cite the paper and this software. GitHub shows a "Cite this repository" button built from `CITATION.cff`.

```
R. Singh, P. Jain, I. Naqvi, uav-swarm-shield: code and data for "A provable risk bound for safe
activation-deactivation scheduling of k-out-of-n:G UAV swarms with load- and battery-dependent
failures", version 1.0.0, Zenodo, 2026. https://doi.org/10.5281/zenodo.XXXXXXX
```

## Licence

MIT. See `LICENSE`.
