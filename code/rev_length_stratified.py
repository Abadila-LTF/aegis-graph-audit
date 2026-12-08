"""
Revision (R1.1/R3.1/R4.2): length-stratified sensitivity analysis.

Restricts the AEGIS-vs-tuned-probe comparison to length-compliant pairs
(AI rewrite within [0.8, 1.2] of its source's word count, same criterion as
the compliance table) and recomputes paired delta-AUROC with the
source-clustered bootstrap. Uses only archived per-item scores.

Writes analysis/results/rev_length_stratified.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_edge_ablations import load_split_dfs, ROOT  # noqa: E402

PROMPT = "rewrite-lf"
SEEDS = [42, 123, 2024]
N_BOOT = 10000
RNG = np.random.default_rng(20261209)
PER_ITEM = ROOT / "analysis" / "results" / "rev_per_item"


def wc(t):
    return len(str(t).split())


def clustered_delta_ci(p_a, p_b, y, cl):
    uniq = np.unique(cl)
    members = {c: np.where(cl == c)[0] for c in uniq}
    deltas = np.empty(N_BOOT)
    for b in range(N_BOOT):
        cs = RNG.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[c] for c in cs])
        yb = y[idx]
        if yb.min() == yb.max():
            deltas[b] = np.nan
            continue
        deltas[b] = roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx])
    d = deltas[~np.isnan(deltas)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


out = {"prompt": PROMPT, "criterion": "AI word count within [0.8,1.2] of source",
       "aggregation": "AEGIS = mean prob over seeds", "models": {}}

for f in sorted(PER_ITEM.glob("*.csv")):
    m = f.stem
    per = pd.read_csv(f)
    test = load_split_dfs(m, PROMPT)["test"]
    if len(per) != len(test) or not (per["label"].values == test["label"].values).all():
        out["models"][m] = {"error": "order mismatch"}
        continue
    per = per.copy()
    per["wc"] = [wc(t) for t in test["text"]]
    hum_wc = per[per.label == 0].set_index("original_index")["wc"]
    def compliant(row):
        if row["label"] == 0:
            return True
        src = hum_wc.get(row["original_index"], np.nan)
        return bool(src and 0.8 <= row["wc"] / src <= 1.2)
    per["ok"] = per.apply(compliant, axis=1)
    ok_clusters = set(per[(per.label == 1) & per.ok]["original_index"])
    sub = per[per["original_index"].isin(ok_clusters) & per.ok]
    y = sub["label"].values
    cl = sub["original_index"].values
    aeg = sub[[f"aegis_prob_seed{s}" for s in SEEDS]].mean(axis=1).values
    prb = sub["probe_prob"].values
    a_full = per[[f"aegis_prob_seed{s}" for s in SEEDS]].mean(axis=1).values
    d_full = roc_auc_score(per.label, a_full) - roc_auc_score(per.label, per.probe_prob)
    lo, hi = clustered_delta_ci(aeg, prb, y, cl)
    rec = {
        "n_total": int(len(per)), "n_compliant_items": int(len(sub)),
        "n_compliant_clusters": int(len(ok_clusters)),
        "aegis_auroc": round(float(roc_auc_score(y, aeg)), 4),
        "probe_auroc": round(float(roc_auc_score(y, prb)), 4),
        "delta_compliant": round(float(roc_auc_score(y, aeg) - roc_auc_score(y, prb)), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "delta_full": round(float(d_full), 4),
    }
    out["models"][m] = rec
    print(f"{m:25s} n={rec['n_compliant_items']:4d}/{rec['n_total']} "
          f"d_full={rec['delta_full']:+.4f} d_compl={rec['delta_compliant']:+.4f} "
          f"CI=[{lo:+.4f},{hi:+.4f}]")

json.dump(out, open(ROOT / "analysis" / "results" / "rev_length_stratified.json", "w"), indent=2)
print("wrote rev_length_stratified.json")
