"""
IJMLC revision: per-item test scores for AEGIS (SpecialistGAT, 3 seeds) and the
val-tuned meanpool probe, on the rewrite-lf task.

Reuses the repo's own code paths so splits and preprocessing match the original
runs exactly:
  - split CSVs from data/splits/rewrite-lf/ (as train_specialist.py reads them),
  - near-copy exclusion by text match against data/processed/rewrite-lf/all.csv
    (identical logic to train_specialist.py / meanpool_baseline.py),
  - cached test graphs from data/graph_cache/rewrite-lf/test_<model>.pt
    (the exact graphs the original evaluation consumed),
  - cached roberta-base meanpool embeddings from data/embed_cache/rewrite-lf/,
  - probe recipe from scripts/meanpool_baseline.py (StandardScaler on train,
    LogisticRegression(max_iter=1000, random_state=42), C tuned on val over
    the A6.4 grid).

CORRECTNESS GATE (per generator):
  - AUROC recomputed from the dumped AEGIS per-seed probabilities must match
    analysis/results/specialist_<model>_rewrite-lf.json per_seed values +/-0.002
  - probe AUROC must match baseline_ladder_decomposition.json meanpool_auroc
    +/-0.002 (and the re-tuned C must equal the recorded meanpool_C).

Output: analysis/results/rev_per_item/<model>.csv with columns
  original_index,label,aegis_prob_seed42,aegis_prob_seed123,aegis_prob_seed2024,probe_prob
plus <model>_meta.json holding the gate outcome and the probe's Youden-J
threshold derived from its TRAIN scores (for rev_paired_stats.py).

Usage:
    python scripts/rev_per_item_scores.py            # all 10 generators
    python scripts/rev_per_item_scores.py --model llama-3.1-8b
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

# Reuse the repo's own model / dataset / evaluate code paths.
from train_specialist import (  # noqa: E402
    AEGIS_M2, TextGraphDataset, evaluate, get_device,
    PROJECT_ROOT, SPLITS_DIR, CACHE_DIR, CHECKPOINT_DIR, RESULTS_DIR, EXCLUSION_DIR,
)
from meanpool_baseline import C_GRID, EMBED_CACHE_DIR  # noqa: E402

from torch_geometric.loader import DataLoader  # noqa: E402

PROMPT = "rewrite-lf"
SEEDS = [42, 123, 2024]
GENERATORS = [
    "claude-sonnet", "deepseek-r1", "gemini-flash", "gpt-4o", "gpt-4o-mini",
    "llama-3.1-8b", "llama-3.3-70b", "llama-3.3-70b-instruct",
    "mistral-large", "qwen-72b",
]
OUT_DIR = RESULTS_DIR / "rev_per_item"
GATE_TOL = 0.002


def load_exclusion_indices(model_name):
    excl_path = EXCLUSION_DIR / f"{model_name}_near_copies.csv"
    if excl_path.exists():
        return pd.read_csv(excl_path)["original_index"].tolist()
    return None


def apply_exclusion(df, model_name, exclusion_indices, all_df):
    """Identical to train_specialist.py / meanpool_baseline.py exclusion logic."""
    if not exclusion_indices:
        return df
    excluded = set(exclusion_indices)
    excluded_model = all_df[
        (all_df["model"] == model_name) & (all_df["original_index"].isin(excluded))
    ]
    excluded_texts = set(excluded_model["text"].astype(str).values)
    return df[~df["text"].astype(str).isin(excluded_texts)]


def map_original_index(df, model_name, all_df):
    """Map each split row back to its source original_index via exact text match."""
    hum_df = all_df[all_df["model"] == "human"]
    ai_df = all_df[all_df["model"] == model_name]
    hum = pd.Series(hum_df["original_index"].values, index=hum_df["text"].astype(str))
    ai = pd.Series(ai_df["original_index"].values, index=ai_df["text"].astype(str))
    if hum.index.duplicated().any() or ai.index.duplicated().any():
        raise RuntimeError(f"{model_name}: duplicate texts in all.csv — mapping ambiguous")
    out = []
    for t, l in zip(df["text"].astype(str), df["label"]):
        src = hum if l == 0 else ai
        if t not in src.index:
            raise RuntimeError(f"{model_name}: test text not found in all.csv (label={l})")
        out.append(int(src.loc[t]))
    return out


def aegis_per_seed_probs(model_name, test_df, device):
    """Load cached test graphs and run each seed checkpoint; returns dict seed->probs."""
    cache_path = CACHE_DIR / PROMPT / f"test_{model_name}.pt"
    if not cache_path.exists():
        raise RuntimeError(f"Missing graph cache: {cache_path}")

    # tokenizer/language_model/nlp are not touched when the cache is valid.
    dataset = TextGraphDataset(test_df, None, None, None, device, cache_path=str(cache_path))
    if dataset.cached_graphs is None:
        raise RuntimeError(
            f"{model_name}: graph cache length mismatch vs post-exclusion test split "
            f"({cache_path}) — refusing to rebuild (would not match original run)."
        )
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    num_features = dataset.cached_graphs[0].x.size(1)
    probs = {}
    for seed in SEEDS:
        ckpt = CHECKPOINT_DIR / PROMPT / f"{model_name}_seed{seed}.pt"
        if not ckpt.exists():
            raise RuntimeError(f"Missing checkpoint: {ckpt}")
        model = AEGIS_M2(num_features).to(device)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        res = evaluate(model, loader, device)
        if not np.array_equal(res["y_true"], test_df["label"].values):
            raise RuntimeError(f"{model_name} seed {seed}: label order mismatch")
        probs[seed] = res["y_prob"]
    return probs


def probe_probs(model_name, train_df, val_df, test_df, recorded_C):
    """Replicate meanpool_baseline.run_meanpool() with cached embeddings; also
    return train probabilities (for the Youden-J threshold) and the tuned C."""
    cache_dir = EMBED_CACHE_DIR / PROMPT

    def load_cached(split, df):
        p = cache_dir / f"{split}_{model_name}.npy"
        if not p.exists():
            raise RuntimeError(f"Missing embed cache: {p}")
        X = np.load(p)
        if X.shape[0] != len(df):
            raise RuntimeError(
                f"{model_name}: embed cache {p.name} has {X.shape[0]} rows, "
                f"split has {len(df)} — refusing to re-encode."
            )
        return X

    X_train = load_cached("train", train_df)
    X_val = load_cached("val", val_df)
    X_test = load_cached("test", test_df)
    y_train = train_df["label"].values
    y_val = val_df["label"].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    best_C, best_val_auroc = 1.0, -1.0
    for c in C_GRID:
        clf = LogisticRegression(max_iter=1000, random_state=42, C=c)
        clf.fit(X_train_s, y_train)
        va = roc_auc_score(y_val, clf.predict_proba(X_val_s)[:, 1])
        if va > best_val_auroc:
            best_val_auroc, best_C = va, c

    clf = LogisticRegression(max_iter=1000, random_state=42, C=best_C)
    clf.fit(X_train_s, y_train)
    test_prob = clf.predict_proba(X_test_s)[:, 1]
    train_prob = clf.predict_proba(X_train_s)[:, 1]

    # Youden-J threshold on the probe's TRAIN scores.
    fpr, tpr, thr = roc_curve(y_train, train_prob)
    youden_thr = float(thr[np.argmax(tpr - fpr)])

    c_match = (recorded_C is None) or (best_C == recorded_C)
    return test_prob, best_C, float(best_val_auroc), youden_thr, c_match


def run_one(model_name, all_df, device, reference):
    print(f"\n{'='*60}\n  {model_name}\n{'='*60}")

    train_df = pd.read_csv(SPLITS_DIR / PROMPT / f"train_{model_name}.csv")
    val_df = pd.read_csv(SPLITS_DIR / PROMPT / f"val_{model_name}.csv")
    test_df = pd.read_csv(SPLITS_DIR / PROMPT / f"test_{model_name}.csv")

    excl = load_exclusion_indices(model_name)
    if excl:
        train_df = apply_exclusion(train_df, model_name, excl, all_df)
        val_df = apply_exclusion(val_df, model_name, excl, all_df)
        test_df = apply_exclusion(test_df, model_name, excl, all_df)
        print(f"  Near-copy exclusion applied ({len(excl)} indices)")
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"  Data: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    original_index = map_original_index(test_df, model_name, all_df)

    # --- AEGIS ---
    aegis = aegis_per_seed_probs(model_name, test_df, device)
    y_test = test_df["label"].values

    # --- Probe ---
    recorded = reference["decomp"]["models"].get(model_name, {})
    recorded_C = recorded.get("meanpool_C")
    probe_prob, tuned_C, val_auroc, youden_thr, c_match = probe_probs(
        model_name, train_df, val_df, test_df, recorded_C)

    # --- Correctness gate ---
    spec = reference["specialist"][model_name]
    per_seed_ref = {r["seed"]: r["aegis"]["auroc"] for r in spec["per_seed"]}
    gate = {"model": model_name, "tol": GATE_TOL, "aegis": {}, "probe": {}, "passed": True}
    for seed in SEEDS:
        got = float(roc_auc_score(y_test, aegis[seed]))
        ref = per_seed_ref[seed]
        ok = bool(abs(got - ref) <= GATE_TOL)
        gate["aegis"][str(seed)] = {"recomputed": round(got, 6), "reference": ref, "ok": ok}
        gate["passed"] = bool(gate["passed"] and ok)
        print(f"  AEGIS seed {seed}: AUROC={got:.4f} (ref {ref:.4f}) {'OK' if ok else 'FAIL'}")

    probe_auroc = float(roc_auc_score(y_test, probe_prob))
    ref_probe = recorded.get("meanpool_auroc")
    ok = bool(ref_probe is not None and abs(probe_auroc - ref_probe) <= GATE_TOL)
    gate["probe"] = {
        "recomputed": round(probe_auroc, 6), "reference": ref_probe, "ok": ok,
        "tuned_C": tuned_C, "recorded_C": recorded_C, "C_match": bool(c_match),
        "val_auroc": round(val_auroc, 6),
    }
    gate["passed"] = bool(gate["passed"] and ok and c_match)
    print(f"  Probe: AUROC={probe_auroc:.4f} (ref {ref_probe}) C={tuned_C} "
          f"(ref {recorded_C}) {'OK' if ok and c_match else 'FAIL'}")

    # --- Dump ---
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({
        "original_index": original_index,
        "label": y_test,
        "aegis_prob_seed42": aegis[42],
        "aegis_prob_seed123": aegis[123],
        "aegis_prob_seed2024": aegis[2024],
        "probe_prob": probe_prob,
    })
    csv_path = OUT_DIR / f"{model_name}.csv"
    out.to_csv(csv_path, index=False)

    meta = {
        "model": model_name,
        "prompt": PROMPT,
        "n_test": int(len(test_df)),
        "n_test_human": int((y_test == 0).sum()),
        "n_test_ai": int((y_test == 1).sum()),
        "near_copies_excluded": len(excl) if excl else 0,
        "probe_tuned_C": tuned_C,
        "probe_youden_threshold_train": youden_thr,
        "gate": gate,
    }
    with open(OUT_DIR / f"{model_name}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Wrote {csv_path}")
    return gate["passed"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    all_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / PROMPT / "all.csv")

    reference = {
        "decomp": json.load(open(RESULTS_DIR / "baseline_ladder_decomposition.json")),
        "specialist": {},
    }
    models = [args.model] if args.model else GENERATORS
    for m in models:
        reference["specialist"][m] = json.load(
            open(RESULTS_DIR / f"specialist_{m}_{PROMPT}.json"))

    results = {}
    for m in models:
        results[m] = run_one(m, all_df, device, reference)

    print(f"\n{'='*60}\n  GATE SUMMARY\n{'='*60}")
    all_ok = True
    for m, ok in results.items():
        print(f"  {m:<30s} {'PASS' if ok else 'FAIL'}")
        all_ok &= ok
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
