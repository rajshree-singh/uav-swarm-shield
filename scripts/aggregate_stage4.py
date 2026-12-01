"""Combine Stage 4 summaries: mean and standard error across training seeds (fixed policies: across episodes)."""
import csv, glob, json, re
import numpy as np
KEYS = ["A", "violation_rate", "rest_windows_with_dip", "EG", "TP", "SR", "J", "sigma_u", "rests"]
groups = {}
for f in glob.glob("results/stage4/*_summary.json"):
    name = re.sub(r"_seed\d+", "", f.split("/")[-1].replace("_summary.json", ""))
    groups.setdefault(name, []).append(json.load(open(f)))
rows = []
for name, ds in sorted(groups.items()):
    row = {"setting": name, "n_seeds": len(ds)}
    for k in KEYS:
        vals = np.array([d[k][0] for d in ds])
        if len(ds) > 1:
            row[k] = vals.mean(); row[k + "_se"] = vals.std(ddof=1) / np.sqrt(len(ds))
        else:
            row[k] = vals[0]; row[k + "_se"] = ds[0][k][1]
    rows.append(row)
with open("results/stage4/summary_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"{'setting':34s} seeds   A      viol   restdip  EG(se)          TP     SR     J      sig_u  rests")
for r in rows:
    print(f"{r['setting']:34s} {r['n_seeds']:3d}  {r['A']:.4f} {r['violation_rate']:.4f} {r['rest_windows_with_dip']:.3f}   "
          f"{r['EG']:.4f}({r['EG_se']:.4f})  {r['TP']:.3f}  {r['SR']:.4f} {r['J']:.3f}  {r['sigma_u']:.3f}  {r['rests']:.2f}")
