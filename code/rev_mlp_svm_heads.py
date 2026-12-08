"""
Revision (R3.6): tuned MLP and SVM heads on the same frozen mean-pooled
RoBERTa embeddings as the probe. Val-tuned hyperparameters, test AUROC.
Cache-only (no encoder loaded).
Writes analysis/results/rev_mlp_svm_heads.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meanpool_baseline as mb

PROMPT = "rewrite-lf"

MLP_GRID = [{"hidden_layer_sizes": h, "alpha": a}
            for h in [(64,), (256,), (256, 64)] for a in [1e-4, 1e-2, 1.0]]
SVM_GRID = [{"C": c, "gamma": g} for c in [0.1, 1, 10] for g in ["scale", 0.01]]


def load_cached(df, cache_path):
    if not cache_path.exists():
        return None
    X = np.load(cache_path)
    return X if X.shape[0] == len(df) else None


def main():
    split_dir = mb.SPLITS_DIR / PROMPT
    cache_dir = mb.EMBED_CACHE_DIR / PROMPT
    models = sorted(set(f.stem.replace("train_", "")
                        for f in split_dir.glob("train_*.csv")
                        if "multiclass" not in f.stem))
    out = {"prompt": PROMPT, "mlp_grid": str(MLP_GRID), "svm_grid": str(SVM_GRID),
           "seed": 42, "models": {}}
    for m in models:
        excl = None
        ep = mb.EXCLUSION_DIR / f"{m}_near_copies.csv"
        if ep.exists():
            excl = pd.read_csv(ep)["original_index"].tolist()
        dfs, X = {}, {}
        ok = True
        for split in ("train", "val", "test"):
            df = pd.read_csv(split_dir / f"{split}_{m}.csv")
            df = mb.apply_exclusion(df, m, PROMPT, excl)
            dfs[split] = df
            X[split] = load_cached(df, cache_dir / f"{split}_{m}.npy")
            if X[split] is None:
                ok = False
        if not ok:
            out["models"][m] = {"error": "missing cache"}
            continue
        sc = StandardScaler().fit(X["train"])
        Xtr, Xva, Xte = (sc.transform(X[s]) for s in ("train", "val", "test"))
        ytr, yva, yte = (dfs[s]["label"].values for s in ("train", "val", "test"))

        rec = {}
        best = (-1, None)
        for g in MLP_GRID:
            clf = MLPClassifier(random_state=42, max_iter=300,
                                early_stopping=True, **g)
            clf.fit(Xtr, ytr)
            v = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
            if v > best[0]:
                best = (v, g, clf)
        rec["mlp"] = {"params": best[1], "val_auroc": round(best[0], 4),
                      "test_auroc": round(float(roc_auc_score(yte, best[2].predict_proba(Xte)[:, 1])), 4)}

        best = (-1, None)
        for g in SVM_GRID:
            clf = SVC(probability=False, random_state=42, **g)
            clf.fit(Xtr, ytr)
            v = roc_auc_score(yva, clf.decision_function(Xva))
            if v > best[0]:
                best = (v, g, clf)
        rec["svm_rbf"] = {"params": best[1], "val_auroc": round(best[0], 4),
                          "test_auroc": round(float(roc_auc_score(yte, best[2].decision_function(Xte))), 4)}
        out["models"][m] = rec
        print(f"{m:25s} MLP {rec['mlp']['test_auroc']:.4f} {rec['mlp']['params']}  "
              f"SVM {rec['svm_rbf']['test_auroc']:.4f} {rec['svm_rbf']['params']}")
    outp = mb.RESULTS_DIR / "rev_mlp_svm_heads.json"
    json.dump(out, open(outp, "w"), indent=2, default=str)
    print("wrote", outp)


if __name__ == "__main__":
    main()
