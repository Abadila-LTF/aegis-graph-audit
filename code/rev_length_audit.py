"""IJMLC revision WS-B: length-only predictability audit.

For every rewrite-lf generator: AUROC of a word-count-only classifier
(threshold-free, rank-based = AUROC of word count as a score) on
(a) the full corpus (2,000 pairs) and (b) the length-compliant subset
([0.8,1.2] ratio) that the DeepSeek evaluation used. Also reports
retention counts (generated/valid/kept/dropped) per generator.

Writes analysis/results/rev_length_audit.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "rewrite-lf"
OUT = ROOT / "analysis" / "results" / "rev_length_audit.json"

MODELS = ["claude-sonnet","deepseek-r1","gemini-flash","gpt-4o","gpt-4o-mini",
          "llama-3.1-8b","llama-3.3-70b","llama-3.3-70b-instruct","mistral-large","qwen-72b"]

def auroc_wc(h_wc, a_wc):
    y = np.r_[np.zeros(len(h_wc)), np.ones(len(a_wc))]
    s = np.r_[h_wc, a_wc]
    return float(roc_auc_score(y, s)), float(roc_auc_score(y, -s))

res = []
for m in MODELS:
    p = RAW / f"{m}.csv"
    df = pd.read_csv(p)
    n_rows = len(df)
    valid = df[df["generated_text"].notna() & (df["generated_text"].astype(str).str.strip() != "")].copy()
    valid["h_wc"] = valid["original_text"].astype(str).apply(lambda x: len(x.split()))
    valid["a_wc"] = valid["generated_text"].astype(str).apply(lambda x: len(x.split()))
    valid["ratio"] = valid["a_wc"] / valid["h_wc"].clip(lower=1)
    kept = valid[(valid["ratio"] >= 0.8) & (valid["ratio"] <= 1.2)]
    a_full = auroc_wc(valid["h_wc"].values, valid["a_wc"].values)
    a_kept = auroc_wc(kept["h_wc"].values, kept["a_wc"].values) if len(kept) >= 30 else None
    res.append({
        "model": m,
        "n_rows": int(n_rows), "n_valid_pairs": int(len(valid)),
        "n_compliant": int(len(kept)), "compliance_pct": round(100*len(kept)/len(valid),1),
        "mean_ratio": round(float(valid["ratio"].mean()),3),
        "median_ratio": round(float(valid["ratio"].median()),3),
        "length_only_auroc_full": round(max(a_full),4),
        "length_only_auroc_full_direction": "ai_longer" if a_full[0]>=a_full[1] else "ai_shorter",
        "length_only_auroc_compliant": round(max(a_kept),4) if a_kept else None,
    })
    print(f"{m:26s} valid={len(valid):4d} compliant={len(kept):4d} ({100*len(kept)/len(valid):5.1f}%)  "
          f"len-AUROC full={max(a_full):.4f}  compliant={max(a_kept):.4f}" if a_kept else m)

json.dump({"filter": "ratio in [0.8,1.2]", "models": res}, open(OUT,"w"), indent=2)
print("saved", OUT)
