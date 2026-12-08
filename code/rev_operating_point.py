"""
Revision (R4.5): operating-point metrics under validation-selected thresholds.

For every generator (rewrite-lf): score val+test with the archived AEGIS
checkpoints (seed-mean prob) and the tuned probe; select the threshold
maximizing F1 on VALIDATION only; report test accuracy/precision/recall/F1.
Writes analysis/results/rev_operating_point.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_specialist as ts
import meanpool_baseline as mb
from rev_edge_ablations import load_split_dfs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "graph_cache" / "rewrite-lf"
CKPT = ROOT / "checkpoints" / "rewrite-lf" if (ROOT / "checkpoints").exists() else None
SEEDS = [42, 123, 2024]
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

import rev_per_item_scores as rps
CKPT_DIR = rps.CHECKPOINT_DIR / rps.PROMPT

device = ts.get_device()


def aegis_probs(model_name, df, split):
    cp = CACHE / f"{split}_{model_name}.pt"
    ds = ts.TextGraphDataset(df, None, None, None, device, cache_path=str(cp))
    assert ds.cached_graphs is not None, f"cache mismatch {cp}"
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    nf = ds.cached_graphs[0].x.size(1)
    probs = []
    for seed in SEEDS:
        model = ts.AEGIS_M2(nf).to(device)
        model.load_state_dict(torch.load(CKPT_DIR / f"{model_name}_seed{seed}.pt",
                                         map_location="cpu", weights_only=False))
        res = ts.evaluate(model, loader, device)
        assert np.array_equal(res["y_true"], df["label"].values)
        probs.append(np.array(res["y_prob"]))
    return np.mean(probs, axis=0)


def best_f1_threshold(y, p):
    ths = np.unique(np.round(p, 4))
    best = (0, 0.5)
    for t in ths:
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best[0]:
            best = (f, t)
    return best[1]


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"threshold": round(float(thr), 4),
            "auroc": round(float(roc_auc_score(y, p)), 4),
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4)}


def main():
    split_dir = ROOT / "data" / "splits" / "rewrite-lf"
    gens = sorted(set(f.stem.replace("test_", "") for f in split_dir.glob("test_*.csv")
                      if "multiclass" not in f.stem))
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ts.CONTEXTUAL_MODEL)
    lm = AutoModel.from_pretrained(ts.CONTEXTUAL_MODEL).to(device).eval()

    out = {"threshold_rule": "max F1 on validation", "aggregation": "seed-mean prob", "models": {}}
    for g in gens:
        dfs = load_split_dfs(g, "rewrite-lf")
        # AEGIS
        pv = aegis_probs(g, dfs["val"], "val")
        pt = aegis_probs(g, dfs["test"], "test")
        thr = best_f1_threshold(dfs["val"].label.values, pv)
        rec = {"aegis": metrics(dfs["test"].label.values, pt, thr)}
        # probe
        cache_dir = mb.EMBED_CACHE_DIR / "rewrite-lf"
        X = {s: mb.load_or_encode(dfs[s].text.astype(str).tolist(),
                                  cache_dir / f"{s}_{g}.npy", tok, lm, device)
             for s in ("train", "val", "test")}
        sc = StandardScaler().fit(X["train"])
        best = (-1, None)
        for c in C_GRID:
            clf = LogisticRegression(max_iter=1000, random_state=42, C=c).fit(
                sc.transform(X["train"]), dfs["train"].label.values)
            va = roc_auc_score(dfs["val"].label.values,
                               clf.predict_proba(sc.transform(X["val"]))[:, 1])
            if va > best[0]:
                best = (va, clf)
        pvp = best[1].predict_proba(sc.transform(X["val"]))[:, 1]
        ptp = best[1].predict_proba(sc.transform(X["test"]))[:, 1]
        thr_p = best_f1_threshold(dfs["val"].label.values, pvp)
        rec["probe"] = metrics(dfs["test"].label.values, ptp, thr_p)
        out["models"][g] = rec
        print(g, "AEGIS", rec["aegis"], "\n ", "probe", rec["probe"])
    json.dump(out, open(ROOT / "analysis" / "results" / "rev_operating_point.json", "w"), indent=2)
    print("wrote rev_operating_point.json")


if __name__ == "__main__":
    main()
