"""Draw Figures 2 and 3 of the manuscript from the result CSVs (vector PDF, embedded fonts)."""
import collections
import csv
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9})
SIM = sys.argv[1] if len(sys.argv) > 1 else "results/stage4"
ACC, G1, G2 = "#1f5fbf", "#555555", "#9a9a9a"

# Figure 2: energy gain against the shield risk limit
d = collections.defaultdict(list)
for r in csv.DictReader(open(f"{SIM}/sweeps/eps.csv")):
    d[(r["method"], float(r["value"]))].append(float(r["EG"]))
names = {"ours": "Proposed (shielded MAPPO)", "p2_plus_shield": "[P2] re-implementation + shield",
         "greedy_shield": "Greedy deactivation + shield"}
sty = {"ours": dict(color=ACC, lw=2, marker="o"), "p2_plus_shield": dict(color=G1, lw=1.4, marker="s"),
       "greedy_shield": dict(color=G2, lw=1.4, marker="^", ls="--")}
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for m in ["ours", "p2_plus_shield", "greedy_shield"]:
    xs = sorted(e for (mm, e) in d if mm == m)
    ax.plot(xs, [sum(d[(m, e)]) / len(d[(m, e)]) for e in xs], label=names[m], ms=4, **sty[m])
ax.set_xscale("log")
ax.axvline(0.01, color="#bbbbbb", ls=":", lw=1)
ax.text(0.0108, 0.5135, "training value", fontsize=7, color="#666666")
ax.set_xticks([0.001, 0.005, 0.01, 0.05, 0.1])
ax.set_xticklabels(["0.001", "0.005", "0.01", "0.05", "0.1"])
ax.minorticks_off()
ax.set_xlabel(r"Risk limit $\varepsilon$ per deactivation")
ax.set_ylabel("Energy gain EG")
ax.set_ylim(0.40, 0.52)
ax.grid(axis="y", color="#e5e5e5")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig("paper_figures/Figure_2.pdf")
plt.close(fig)

# Figure 3: exact reward-safety frontier with each controller marked
F = sorted([(float(r["time_below_k"]), float(r["reward"])) for r in csv.DictReader(open(f"{SIM}/optimum_frontier.csv"))
            if float(r["time_below_k"]) < 0.5])
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot([f[0] * 100 for f in F], [f[1] for f in F], color=G2, lw=1.8, marker="o", ms=2.5,
        label="Exact optimum (finite-horizon DP)")
pts = [("Proposed", 0.21, 0.595, ACC, "o"), ("All active / greedy + shield", 0.21, 0.567, G1, "s"),
       ("[P2] + shield", 0.28, 0.577, G1, "D"), ("[P1] rule", 4.47, 0.623, G1, "^"), ("[P2]", 6.38, 0.627, G1, "v")]
off = {"Proposed": (6, -3), "All active / greedy + shield": (6, -9), "[P2] + shield": (6, 2), "[P1] rule": (-10, -14),
       "[P2]": (-5, 6)}
for n, x, y, c, mk in pts:
    ax.plot(x, y, mk, color=c, ms=6)
    ax.annotate(n, (x, y), xytext=off[n], textcoords="offset points", fontsize=7.5, color=c,
                ha="right" if n in ("[P1] rule", "[P2]") else "left")
ax.plot([0.40, 6.38], [0.627, 0.627], color="#bbbbbb", ls="--", lw=1)
ax.text(0.62, 0.6205, "same reward as [P2] at 0.40% below k", fontsize=7, color="#666666")
ax.set_xscale("log")
ax.set_xticks([0.2, 0.5, 1, 2, 5, 10])
ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10"])
ax.minorticks_off()
ax.set_xlabel("Time below k (% of mission, log scale)")
ax.set_ylabel("Mean reward per step")
ax.set_ylim(0.555, 0.675)
ax.grid(axis="y", color="#e5e5e5")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig("paper_figures/Figure_3.pdf")
plt.close(fig)
print("figures written")
