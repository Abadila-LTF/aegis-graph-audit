"""
IJMLC revision: paired statistics AEGIS vs tuned meanpool probe on rewrite-lf,
computed from the per-item dumps produced by scripts/rev_per_item_scores.py
(analysis/results/rev_per_item/<model>.csv).

Per generator:
  - delta AUROC (AEGIS - probe), AEGIS = mean prob over the 3 seeds (and
    per-seed deltas), with a SOURCE-CLUSTERED paired bootstrap
    (cluster = original_index, 10,000 resamples, 95% CI),
  - DeLong test p-value for the paired AUROC difference (fast DeLong,
    Sun & Xu 2014; note: DeLong treats items as independent, i.e. it ignores
    the human/AI source clustering — the clustered bootstrap is primary),
  - TOST equivalence vs margin +/-0.005 AUROC: verdict = the clustered
    bootstrap 90% CI lies inside (-0.005, +0.005),
  - TPR at 1% and 0.1% FPR for both detectors (with ~300 negatives the
    empirical FPR grid step is 1/300 ~ 0.0033, so TPR@0.1%FPR is the TPR at
    zero false positives),
  - accuracy/precision/recall/F1 at threshold 0.5 for both detectors; for the
    probe ALSO at the Youden-J threshold chosen on its TRAIN scores (recorded
    in <model>_meta.json). No AEGIS train-score dump exists, so no train-tuned
    threshold is reported for AEGIS (noted in the output),
  - per-item disagreement rate and error-set overlap (Jaccard) between AEGIS
    (seed-mean, thresholded at 0.5) and probe (0.5).

Outputs:
  analysis/results/rev_paired_stats.json
  analysis/results/rev_paired_stats.md

Usage:
    python scripts/rev_paired_stats.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "analysis" / "results"
IN_DIR = RESULTS_DIR / "rev_per_item"

GENERATORS = [
    "claude-sonnet", "deepseek-r1", "gemini-flash", "gpt-4o", "gpt-4o-mini",
    "llama-3.1-8b", "llama-3.3-70b", "llama-3.3-70b-instruct",
    "mistral-large", "qwen-72b",
]
SEEDS = [42, 123, 2024]
N_BOOT = 10_000
BOOT_SEED = 42
TOST_MARGIN = 0.005


# ---------------- DeLong (Sun & Xu 2014 fast implementation) ----------------

def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(predictions_sorted_transposed, label_1_count):
    """predictions_sorted_transposed: (n_classifiers, n_items), positives first."""
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(y_true, scores_a, scores_b):
    """Two-sided p-value for H0: AUROC(a) == AUROC(b), paired DeLong."""
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true)  # positives first
    label_1_count = int(y_true.sum())
    preds = np.vstack([scores_a, scores_b])[:, order]
    aucs, cov = _fast_delong(preds, label_1_count)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(diff), 1.0 if abs(diff) < 1e-12 else 0.0
    z = diff / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return float(diff), float(p)


# ---------------- helpers ----------------

def auroc(y, s):
    return float(roc_auc_score(y, s))


def tpr_at_fpr(y, s, target):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= target + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def threshold_metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return {
        "threshold": float(thr),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
    }


def clustered_bootstrap_delta(y, s_a, s_b, clusters, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired delta AUROC (a - b) bootstrap, resampling source clusters."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in uniq}
    deltas = np.empty(n_boot)
    n_skipped = 0
    for b in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[c] for c in chosen])
        yy = y[idx]
        if yy.min() == yy.max():
            n_skipped += 1
            deltas[b] = np.nan
            continue
        deltas[b] = auroc(yy, s_a[idx]) - auroc(yy, s_b[idx])
    d = deltas[~np.isnan(deltas)]
    return {
        "n_resamples": int(len(d)),
        "n_skipped_single_class": int(n_skipped),
        "mean": round(float(d.mean()), 6),
        "ci95": [round(float(np.percentile(d, 2.5)), 6),
                 round(float(np.percentile(d, 97.5)), 6)],
        "ci90": [round(float(np.percentile(d, 5.0)), 6),
                 round(float(np.percentile(d, 95.0)), 6)],
    }


# ---------------- main ----------------

def run_generator(model_name):
    df = pd.read_csv(IN_DIR / f"{model_name}.csv")
    meta = json.load(open(IN_DIR / f"{model_name}_meta.json"))

    y = df["label"].values.astype(int)
    clusters = df["original_index"].values
    seed_cols = [f"aegis_prob_seed{s}" for s in SEEDS]
    aegis_mean = df[seed_cols].mean(axis=1).values
    probe = df["probe_prob"].values

    point_delta = auroc(y, aegis_mean) - auroc(y, probe)
    boot = clustered_bootstrap_delta(y, aegis_mean, probe, clusters)
    _, delong_p = delong_test(y, aegis_mean, probe)

    per_seed = {}
    for s in SEEDS:
        sp = df[f"aegis_prob_seed{s}"].values
        d, p = delong_test(y, sp, probe)
        per_seed[str(s)] = {
            "aegis_auroc": round(auroc(y, sp), 6),
            "delta_auroc": round(auroc(y, sp) - auroc(y, probe), 6),
            "delong_p": round(p, 8),
        }

    lo90, hi90 = boot["ci90"]
    tost_equivalent = bool(lo90 > -TOST_MARGIN and hi90 < TOST_MARGIN)

    tpr_rows = {
        "aegis": {"tpr_at_1pct_fpr": round(tpr_at_fpr(y, aegis_mean, 0.01), 4),
                  "tpr_at_0.1pct_fpr": round(tpr_at_fpr(y, aegis_mean, 0.001), 4)},
        "probe": {"tpr_at_1pct_fpr": round(tpr_at_fpr(y, probe, 0.01), 4),
                  "tpr_at_0.1pct_fpr": round(tpr_at_fpr(y, probe, 0.001), 4)},
    }

    youden_thr = meta.get("probe_youden_threshold_train")
    thr_metrics = {
        "aegis_at_0.5": threshold_metrics(y, aegis_mean, 0.5),
        "probe_at_0.5": threshold_metrics(y, probe, 0.5),
        "probe_at_youden_train": threshold_metrics(y, probe, youden_thr),
        "note": ("Youden-J threshold chosen on the probe's TRAIN scores. "
                 "No AEGIS train-score dump exists, so AEGIS is reported at "
                 "0.5 only."),
    }

    pred_a = (aegis_mean >= 0.5).astype(int)
    pred_p = (probe >= 0.5).astype(int)
    err_a = set(np.flatnonzero(pred_a != y).tolist())
    err_p = set(np.flatnonzero(pred_p != y).tolist())
    union = err_a | err_p
    jaccard = (len(err_a & err_p) / len(union)) if union else 1.0
    disagreement = float((pred_a != pred_p).mean())

    return {
        "model": model_name,
        "n_test": int(len(df)),
        "n_human": int((y == 0).sum()),
        "n_ai": int((y == 1).sum()),
        "n_clusters": int(len(np.unique(clusters))),
        "aegis_auroc_seedmean_probs": round(auroc(y, aegis_mean), 6),
        "probe_auroc": round(auroc(y, probe), 6),
        "delta_auroc": round(float(point_delta), 6),
        "delta_auroc_clustered_bootstrap": boot,
        "ci95_covers_zero": bool(boot["ci95"][0] <= 0 <= boot["ci95"][1]),
        "delong_p": round(delong_p, 8),
        "delong_note": ("DeLong assumes independent items; the source-clustered "
                        "bootstrap is the primary interval."),
        "per_seed": per_seed,
        "tost": {
            "margin": TOST_MARGIN,
            "ci90": boot["ci90"],
            "equivalent": tost_equivalent,
        },
        "low_fpr_operating_points": {
            **tpr_rows,
            "note": ("With ~300 negatives the empirical FPR grid step is "
                     "1/n_neg (~0.0033), so TPR@0.1%FPR is the TPR at zero "
                     "false positives."),
        },
        "threshold_metrics": thr_metrics,
        "disagreement_rate_at_0.5": round(disagreement, 4),
        "error_set_jaccard_at_0.5": round(float(jaccard), 4),
        "n_errors_aegis": int(len(err_a)),
        "n_errors_probe": int(len(err_p)),
        "gate_passed_in_per_item_dump": meta["gate"]["passed"],
    }


def main():
    results = {"analysis": "rev_paired_stats",
               "prompt": "rewrite-lf",
               "aegis_definition": "mean probability over seeds {42,123,2024}",
               "bootstrap": f"source-clustered paired bootstrap, cluster=original_index, "
                            f"{N_BOOT} resamples, seed {BOOT_SEED}",
               "tost_margin_auroc": TOST_MARGIN,
               "models": {}}
    for m in GENERATORS:
        print(f"  {m} ...", flush=True)
        results["models"][m] = run_generator(m)

    out_json = RESULTS_DIR / "rev_paired_stats.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_json}")

    # ---- markdown summary ----
    lines = [
        "# Paired statistics: AEGIS (seed-mean) vs tuned meanpool probe — rewrite-lf",
        "",
        f"Clustered paired bootstrap (cluster = source `original_index`, {N_BOOT:,} resamples). "
        f"TOST margin ±{TOST_MARGIN} AUROC (verdict: 90% CI inside margin). "
        "DeLong is item-level (ignores clustering).",
        "",
        "| Generator | n | AEGIS AUROC | Probe AUROC | ΔAUROC [95% CI] | CI covers 0 | DeLong p | TOST equiv. | TPR@1%FPR A/P | TPR@0.1%FPR A/P | Disagree | Err Jaccard |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in GENERATORS:
        r = results["models"][m]
        b = r["delta_auroc_clustered_bootstrap"]
        lf = r["low_fpr_operating_points"]
        lines.append(
            f"| {m} | {r['n_test']} | {r['aegis_auroc_seedmean_probs']:.4f} | "
            f"{r['probe_auroc']:.4f} | {r['delta_auroc']:+.4f} "
            f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | "
            f"{'yes' if r['ci95_covers_zero'] else 'no'} | "
            f"{r['delong_p']:.2g} | {'yes' if r['tost']['equivalent'] else 'no'} | "
            f"{lf['aegis']['tpr_at_1pct_fpr']:.3f}/{lf['probe']['tpr_at_1pct_fpr']:.3f} | "
            f"{lf['aegis']['tpr_at_0.1pct_fpr']:.3f}/{lf['probe']['tpr_at_0.1pct_fpr']:.3f} | "
            f"{r['disagreement_rate_at_0.5']:.3f} | {r['error_set_jaccard_at_0.5']:.3f} |"
        )
    lines += [
        "",
        "Notes:",
        "- AEGIS score = mean P(AI) over seeds 42/123/2024; per-seed deltas and "
        "DeLong p-values are in `rev_paired_stats.json`.",
        "- With ~300 negatives, TPR@0.1%FPR is the TPR at zero false positives "
        "(empirical FPR resolution 1/n_neg ≈ 0.0033).",
        "- Threshold metrics at 0.5 (both) and at the probe's train-Youden "
        "threshold (probe only; no AEGIS train-score dump exists) are in the JSON.",
        "- llama-3.1-8b test set is 589 items (300 human / 289 AI) after "
        "near-copy exclusion; deepseek-r1 carries the repo's 'n=263 compliant "
        "pairs; directional only' caveat from the original run.",
    ]
    out_md = RESULTS_DIR / "rev_paired_stats.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
