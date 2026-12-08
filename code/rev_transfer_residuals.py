"""IJMLC revision (R5 3.5): transfer-surface comparison beyond raw rho.

Raw rho between the two detectors' 10x10 transfer AUROC surfaces is
dominated by shared between-generator variance. This computes:
  - raw Pearson/Spearman on the 100 cells (3-seed mean surfaces)
  - the same after removing row and column means (double-centering),
    i.e. correlation of the interaction residuals
  - off-diagonal-only versions
Writes analysis/results/rev_transfer_residuals.json
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
d = json.load(open(ROOT/'analysis/results/transfer_matrix_3seed_avg.json'))
models = d['models']
A = np.array([[d['aegis_mean'][tr][te] for te in models] for tr in models], float) \
    if isinstance(d['aegis_mean'], dict) else np.array(d['aegis_mean'], float)
P = np.array([[d['meanpool_mean'][tr][te] for te in models] for tr in models], float) \
    if isinstance(d['meanpool_mean'], dict) else np.array(d['meanpool_mean'], float)

def dc(M):
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()

def corrs(X, Y, mask=None):
    x, y = X.flatten(), Y.flatten()
    if mask is not None:
        m = mask.flatten(); x, y = x[m], y[m]
    pr, pp = pearsonr(x, y); sr, sp = spearmanr(x, y)
    return {"pearson": round(float(pr),4), "pearson_p": float(pp),
            "spearman": round(float(sr),4), "spearman_p": float(sp), "n_cells": int(len(x))}

off = ~np.eye(len(models), dtype=bool)
out = {
 "raw_all": corrs(A, P),
 "raw_offdiag": corrs(A, P, off),
 "double_centered_all": corrs(dc(A), dc(P)),
 "double_centered_offdiag": corrs(dc(A), dc(P), off),
 "note": "double-centering removes row (training generator) and column (target generator) main effects; the residual correlation tests whether the two detectors share the same interaction structure, not just the same marginal difficulty profile",
}
print(json.dumps(out, indent=1))
json.dump({"models": models, **out}, open(ROOT/'analysis/results/rev_transfer_residuals.json','w'), indent=2)
