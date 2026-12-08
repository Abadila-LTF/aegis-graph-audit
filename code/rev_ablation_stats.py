"""
Revision WS-A: source-clustered paired bootstrap for edge-ablation deltas.

For each ablation variant, aggregates per-item probabilities across seeds
(mean prob, as in the main analysis), computes paired delta-AUROC
(variant - intact) with a source-clustered paired bootstrap
(clusters = original_index; human text and its rewrites resample together),
10k resamples, 95% CI. no_aux is additionally reported excluding its
divergent seed.

Writes analysis/results/rev_ablation_stats_<model>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_edge_ablations import load_split_dfs, ROOT  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "llama-3.1-8b"
PROMPT = "rewrite-lf"
SEEDS = [42, 123, 2024]
VARIANTS = ["intact", "no_edge", "random_rewire", "dep_only", "no_aux"]
N_BOOT = 10000
RNG = np.random.default_rng(20261208)

ITEMS = ROOT / "analysis" / "results" / "rev_per_item_ablations"

test_df = load_split_dfs(MODEL, PROMPT)["test"]
# splits carry no original_index; take clusters from the per-item file built by
# rev_per_item_scores.py with the same deterministic loader (label order verified)
_per_item = pd.read_csv(ROOT / "analysis" / "results" / "rev_per_item" / f"{MODEL}.csv")
assert len(_per_item) == len(test_df)
assert (_per_item["label"].values == test_df["label"].values).all()
clusters = _per_item["original_index"].values
labels_ref = test_df["label"].values
probe_probs = _per_item["probe_prob"].values


def seed_mean_probs(variant, seeds):
    probs = []
    for s in seeds:
        df = pd.read_csv(ITEMS / f"{MODEL}_{variant}_seed{s}.csv")
        assert len(df) == len(test_df), (variant, s, len(df), len(test_df))
        assert (df["label"].values == labels_ref).all(), f"label order mismatch {variant} {s}"
        probs.append(df["prob"].values)
    return np.mean(probs, axis=0)


def clustered_delta_ci(p_a, p_b, y, cl):
    """Paired bootstrap of AUROC(p_a) - AUROC(p_b), clustered by cl."""
    uniq = np.unique(cl)
    idx_by_cluster = {c: np.where(cl == c)[0] for c in uniq}
    deltas = np.empty(N_BOOT)
    for b in range(N_BOOT):
        cs = RNG.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in cs])
        yb = y[idx]
        if yb.min() == yb.max():
            deltas[b] = np.nan
            continue
        deltas[b] = roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx])
    deltas = deltas[~np.isnan(deltas)]
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


p_intact = seed_mean_probs("intact", SEEDS)
auroc_intact = roc_auc_score(labels_ref, p_intact)
out = {"model": MODEL, "prompt": PROMPT, "n_test": int(len(test_df)),
       "n_clusters": int(len(np.unique(clusters))), "n_boot": N_BOOT,
       "aggregation": "mean prob over seeds", "intact_auroc": round(float(auroc_intact), 4),
       "variants": {}}

def have(variant, seeds):
    return all((ITEMS / f"{MODEL}_{variant}_seed{s}.csv").exists() for s in seeds)

jobs = [(v, SEEDS, v) for v in VARIANTS if v != "intact" and have(v, SEEDS)]
if have("no_aux", [42, 123, 2024]):
    jobs.append(("no_aux", [42, 123], "no_aux_excl_seed2024"))

for variant, seeds, key in jobs:
    pv = seed_mean_probs(variant, seeds)
    auroc_v = roc_auc_score(labels_ref, pv)
    lo, hi = clustered_delta_ci(pv, p_intact, labels_ref, clusters)
    out["variants"][key] = {
        "seeds": seeds,
        "auroc": round(float(auroc_v), 4),
        "delta_vs_intact": round(float(auroc_v - auroc_intact), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "ci_covers_zero": bool(lo <= 0 <= hi),
    }
    plo, phi = clustered_delta_ci(pv, probe_probs, labels_ref, clusters)
    out["variants"][key]["delta_vs_tuned_probe"] = round(float(auroc_v - roc_auc_score(labels_ref, probe_probs)), 4)
    out["variants"][key]["ci95_vs_tuned_probe"] = [round(plo, 4), round(phi, 4)]
    print(f"{key:25s} AUROC={auroc_v:.4f}  d_intact={auroc_v - auroc_intact:+.4f} CI=[{lo:+.4f},{hi:+.4f}]  d_probe={out['variants'][key]['delta_vs_tuned_probe']:+.4f} CI={out['variants'][key]['ci95_vs_tuned_probe']}")

outp = ROOT / "analysis" / "results" / f"rev_ablation_stats_{MODEL}.json"
json.dump(out, open(outp, "w"), indent=2)
print("wrote", outp)
