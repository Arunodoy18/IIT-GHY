"""Collect all Balabit experiment results into reports/data/ (small files, committed to git).

    .venv/bin/python scripts/collect_results.py

Writes
    reports/data/summary.csv     one row per (mode, variant, authenticator): mean ± std over repeats
    reports/data/overlap.csv     the window-overlap check (stride 160 vs 32, 1 run each)
    reports/data/histories/      training curves (loss, accuracy, gradient norms), seed 0
"""
import csv
import json
import shutil
from pathlib import Path

RES = Path("results")
OUT = Path("reports/data")
(OUT / "histories").mkdir(parents=True, exist_ok=True)

rows = {}


def add(mode, variant, auth, auc_mean, auc_std, eer_mean, eer_std, params, repeats, source):
    rows[(mode, variant, auth)] = dict(
        mode=mode, variant=variant, authenticator=auth,
        auc_mean=round(100 * auc_mean, 2), auc_std=round(100 * auc_std, 2),
        eer_mean=round(100 * eer_mean, 2), eer_std=round(100 * eer_std, 2),
        params=params, repeats=repeats, source=source,
    )


# 1) main matrix (iForest only), then 2) diagnostics with all authenticators (same numbers for iforest)
for folder in ["full", "diag", "diag_official", "fixB"]:
    for f in sorted((RES / folder).glob("result_*.json")):
        r = json.loads(f.read_text())
        if r.get("dataset", "balabit") != "balabit":
            continue
        add(r["mode"], r["variant"], "iforest", r["auc_mean"], r["auc_std"], r["eer_mean"], r["eer_std"],
            r["params"], r["repeats"], f"{folder}/{f.name}")
        for a, v in r.get("by_auth", {}).items():
            add(r["mode"], r["variant"], a, v["auc_mean"], v["auc_std"], v["eer_mean"], v["eer_std"],
                r["params"], r["repeats"], f"{folder}/{f.name}")

fields = ["mode", "variant", "authenticator", "auc_mean", "auc_std", "eer_mean", "eer_std", "params", "repeats", "source"]
with open(OUT / "summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    order = {"paper": 0, "session": 1, "official": 2}
    for key in sorted(rows, key=lambda k: (order[k[0]], k[1], k[2])):
        w.writerow(rows[key])

# window-overlap check: first run (stride 160) and the stride-32 rerun, paper mode, full model, seed 0
with open(OUT / "overlap.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["stride", "overlap_pct", "auc", "eer", "source"])
    for stride, path in [(160, RES / "result_paper_full.json"), (32, RES / "stride32" / "result_paper_full.json")]:
        r = json.loads(path.read_text())
        w.writerow([stride, round(100 * (1 - stride / 160)), round(100 * r["auc_mean"], 2), round(100 * r["eer_mean"], 2), str(path)])

# training histories used for the curves (paper mode, seed 0)
for v in ["full", "lstm", "no_mixconv", "no_slstm"]:
    shutil.copy(RES / "full" / f"history_paper_{v}_seed0.json", OUT / "histories" / f"paper_{v}_seed0.json")
for v in ["full_noskip"]:
    shutil.copy(RES / "diag" / f"history_balabit_paper_{v}_seed0.json", OUT / "histories" / f"paper_{v}_seed0.json")

print(f"{len(rows)} rows -> {OUT / 'summary.csv'}")
