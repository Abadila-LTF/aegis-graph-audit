"""
Revision WS (R5 2.2): probe regularization sensitivity curve.

For each generator (prompt rewrite-lf by default), sweeps logistic-regression
C over a fine log grid on the SAME frozen mean-pooled RoBERTa embeddings,
exclusions and scaler as meanpool_baseline.py, and records val/test AUROC
per C. Uses ONLY the on-disk embedding caches (no encoder is loaded);
a generator whose cache is missing or stale is skipped and reported.

Writes analysis/results/rev_probe_c_curve_<prompt>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meanpool_baseline as mb

C_GRID = sorted(set(np.logspace(-4, 3, 15).tolist() + [0.01, 0.1, 1.0, 10.0, 100.0]))
PROMPT = sys.argv[1] if len(sys.argv) > 1 else "rewrite-lf"


def load_cached(df, cache_path):
    if not cache_path.exists():
        return None
    X = np.load(cache_path)
    if X.shape[0] != len(df):
        return None
    return X


def main():
    split_dir = mb.SPLITS_DIR / PROMPT
    models = sorted(set(
        f.stem.replace("train_", "")
        for f in split_dir.glob("train_*.csv")
        if "multiclass" not in f.stem
    ))
    cache_dir = mb.EMBED_CACHE_DIR / PROMPT
    out = {"prompt": PROMPT, "c_grid": [float(c) for c in C_GRID], "models": {}, "skipped": []}

    for m in models:
        excl = None
        excl_path = mb.EXCLUSION_DIR / f"{m}_near_copies.csv"
        if excl_path.exists():
            excl = pd.read_csv(excl_path)["original_index"].tolist()

        dfs = {}
        for split in ("train", "val", "test"):
            p = split_dir / f"{split}_{m}.csv"
            if not p.exists():
                dfs[split] = None
                continue
            df = pd.read_csv(p)
            dfs[split] = mb.apply_exclusion(df, m, PROMPT, excl)
        if dfs["train"] is None or dfs["test"] is None or dfs["val"] is None:
            out["skipped"].append({"model": m, "reason": "missing split"})
            continue

        X = {s: load_cached(dfs[s], cache_dir / f"{s}_{m}.npy") for s in ("train", "val", "test")}
        if any(v is None for v in X.values()):
            out["skipped"].append({"model": m, "reason": "missing/stale embedding cache"})
            continue

        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X["train"])
        Xva = scaler.transform(X["val"])
        Xte = scaler.transform(X["test"])
        ytr, yva, yte = (dfs[s]["label"].values for s in ("train", "val", "test"))

        rows = []
        for c in C_GRID:
            clf = LogisticRegression(max_iter=1000, random_state=42, C=c)
            clf.fit(Xtr, ytr)
            rows.append({
                "C": float(c),
                "val_auroc": round(float(roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])), 4),
                "test_auroc": round(float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])), 4),
            })
        best = max(rows, key=lambda r: r["val_auroc"])
        out["models"][m] = {"curve": rows,
                            "best_C_by_val": best["C"],
                            "test_auroc_at_best": best["test_auroc"],
                            "test_auroc_range": [min(r["test_auroc"] for r in rows),
                                                 max(r["test_auroc"] for r in rows)]}
        print(f"{m}: best C={best['C']:.4g} val={best['val_auroc']:.4f} "
              f"test={best['test_auroc']:.4f} test-range={out['models'][m]['test_auroc_range']}")

    outp = mb.RESULTS_DIR / f"rev_probe_c_curve_{PROMPT}.json"
    json.dump(out, open(outp, "w"), indent=2)
    print(f"\nWrote {outp}; skipped: {out['skipped']}")


if __name__ == "__main__":
    main()
