"""
Mean-pooled RoBERTa baseline (protocol A2).

Encodes each text with roberta-base (same 256-token truncation AEGIS uses),
mean-pools over tokens → 768d vector, then trains logistic regression.
This is the surgical control: same features AEGIS consumes, topology removed.

The graph's own contribution = AEGIS − MeanPool.

Usage:
    python scripts/meanpool_baseline.py --model llama-3.1-8b --prompt rewrite-lf
    python scripts/meanpool_baseline.py --all --prompt rewrite-lf
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
RESULTS_DIR = PROJECT_ROOT / "analysis" / "results"
EXCLUSION_DIR = PROJECT_ROOT / "data" / "exclusions"
EMBED_CACHE_DIR = PROJECT_ROOT / "data" / "embed_cache"

MAX_TOKENS = 256
CONTEXTUAL_MODEL = "roberta-base"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fpr_at_tpr(y_true, y_score, tpr_threshold=0.95):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(tpr, tpr_threshold)
    if idx >= len(fpr):
        return fpr[-1]
    return fpr[idx]


def encode_texts(texts, tokenizer, model, device, batch_size=32):
    """Mean-pool RoBERTa embeddings over tokens for each text."""
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="  Encoding"):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=MAX_TOKENS,
        )
        with torch.no_grad():
            outputs = model(**{k: v.to(device) for k, v in inputs.items()})
            hidden = outputs.last_hidden_state  # (batch, seq, 768)
            mask = inputs["attention_mask"].to(device).unsqueeze(-1)  # (batch, seq, 1)
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)
            pooled = (summed / counts).cpu().numpy()
        all_embeddings.append(pooled)
    return np.vstack(all_embeddings)


C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def load_or_encode(texts, cache_path, tokenizer, lm, device):
    if cache_path.exists():
        X = np.load(cache_path)
        if X.shape[0] == len(texts):
            return X
        print(f"  Cache size mismatch ({X.shape[0]} vs {len(texts)}), re-encoding")
    X = encode_texts(texts, tokenizer, lm, device)
    np.save(cache_path, X)
    return X


def apply_exclusion(df, model_name, prompt, exclusion_indices):
    if not exclusion_indices:
        return df
    excluded = set(exclusion_indices)
    all_csv = PROJECT_ROOT / "data" / "processed" / prompt / "all.csv"
    if not all_csv.exists():
        return df
    all_df = pd.read_csv(all_csv)
    excluded_model = all_df[
        (all_df["model"] == model_name) & (all_df["original_index"].isin(excluded))
    ]
    excluded_texts = set(excluded_model["text"].astype(str).values)
    before = len(df)
    df = df[~df["text"].astype(str).isin(excluded_texts)]
    dropped = before - len(df)
    if dropped > 0:
        print(f"  Near-copy exclusion: dropped {dropped} rows")
    return df


def run_meanpool(model_name, prompt, tokenizer, lm, device, exclusion_indices=None):
    """Run meanpool baseline for one model with val-tuned C (A6.4). Returns results dict."""
    train_path = SPLITS_DIR / prompt / f"train_{model_name}.csv"
    val_path = SPLITS_DIR / prompt / f"val_{model_name}.csv"
    test_path = SPLITS_DIR / prompt / f"test_{model_name}.csv"

    for p in [train_path, test_path]:
        if not p.exists():
            print(f"  Missing: {p}")
            return None

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path) if val_path.exists() else None
    test_df = pd.read_csv(test_path)

    train_df = apply_exclusion(train_df, model_name, prompt, exclusion_indices)
    if val_df is not None:
        val_df = apply_exclusion(val_df, model_name, prompt, exclusion_indices)
    test_df = apply_exclusion(test_df, model_name, prompt, exclusion_indices)

    val_size = len(val_df) if val_df is not None else 0
    print(f"  Data: train={len(train_df)}, val={val_size}, test={len(test_df)}")

    cache_dir = EMBED_CACHE_DIR / prompt
    cache_dir.mkdir(parents=True, exist_ok=True)

    X_train = load_or_encode(train_df["text"].astype(str).tolist(),
                             cache_dir / f"train_{model_name}.npy", tokenizer, lm, device)
    X_test = load_or_encode(test_df["text"].astype(str).tolist(),
                            cache_dir / f"test_{model_name}.npy", tokenizer, lm, device)

    y_train = train_df["label"].values
    y_test = test_df["label"].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    best_C = 1.0
    if val_df is not None and len(val_df) > 0:
        X_val = load_or_encode(val_df["text"].astype(str).tolist(),
                               cache_dir / f"val_{model_name}.npy", tokenizer, lm, device)
        X_val_scaled = scaler.transform(X_val)
        y_val = val_df["label"].values

        best_val_auroc = -1
        for c in C_GRID:
            clf = LogisticRegression(max_iter=1000, random_state=42, C=c)
            clf.fit(X_train_scaled, y_train)
            vp = clf.predict_proba(X_val_scaled)[:, 1]
            va = roc_auc_score(y_val, vp)
            if va > best_val_auroc:
                best_val_auroc = va
                best_C = c
        print(f"  Val-tuned C={best_C} (val AUROC={best_val_auroc:.4f})")

    clf = LogisticRegression(max_iter=1000, random_state=42, C=best_C)
    clf.fit(X_train_scaled, y_train)

    y_prob = clf.predict_proba(X_test_scaled)[:, 1]
    y_pred = clf.predict(X_test_scaled)

    auroc = round(float(roc_auc_score(y_test, y_prob)), 4)
    fpr95 = round(float(fpr_at_tpr(y_test, y_prob)), 4)
    acc = round(float(accuracy_score(y_test, y_pred)), 4)

    return {
        "accuracy": acc,
        "auroc": auroc,
        "fpr_at_95tpr": fpr95,
        "tuned_C": best_C,
    }


def main():
    parser = argparse.ArgumentParser(description="Mean-pooled RoBERTa baseline (protocol A2)")
    parser.add_argument("--model", default=None, help="Model name (e.g. llama-3.1-8b)")
    parser.add_argument("--all", action="store_true", help="Run on all available models")
    parser.add_argument("--prompt", default="rewrite-lf")
    args = parser.parse_args()

    if not args.model and not args.all:
        print("Specify --model or --all")
        sys.exit(1)

    device = get_device()
    print(f"Device: {device}")

    print(f"Loading {CONTEXTUAL_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(CONTEXTUAL_MODEL)
    lm = AutoModel.from_pretrained(CONTEXTUAL_MODEL).to(device)
    lm.eval()

    if args.all:
        split_dir = SPLITS_DIR / args.prompt
        models = sorted(set(
            f.stem.replace("train_", "")
            for f in split_dir.glob("train_*.csv")
            if "multiclass" not in f.stem
        ))
    else:
        models = [args.model]

    print(f"Models: {models}")

    all_results = {}
    for model_name in models:
        print(f"\n{'='*60}")
        print(f"  {model_name}")
        print(f"{'='*60}")

        exclusion_indices = None
        excl_path = EXCLUSION_DIR / f"{model_name}_near_copies.csv"
        if excl_path.exists():
            excl_df = pd.read_csv(excl_path)
            exclusion_indices = excl_df["original_index"].tolist()
            print(f"  Near-copy exclusion: {len(exclusion_indices)} indices")

        result = run_meanpool(model_name, args.prompt, tokenizer, lm, device, exclusion_indices)
        if result:
            all_results[model_name] = result
            print(f"  MeanPool AUROC: {result['auroc']:.4f}")
            print(f"  MeanPool FPR@95%: {result['fpr_at_95tpr']:.4f}")

            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = RESULTS_DIR / f"meanpool_baseline_{model_name}.json"
            out = {
                "model": model_name,
                "prompt": args.prompt,
                "baseline": "meanpool_roberta",
                "embedding_model": CONTEXTUAL_MODEL,
                "max_tokens": MAX_TOKENS,
                **result,
            }
            is_deepseek = "deepseek" in model_name.lower()
            if is_deepseek:
                out["caveat"] = "n=263; directional only"
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)
            print(f"  Saved: {out_path}")

    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print(f"  SUMMARY — MeanPool RoBERTa Baseline")
        print(f"{'='*60}")
        print(f"  {'Model':<30s} {'AUROC':>8s} {'FPR@95%':>10s}")
        print(f"  {'-'*50}")
        for model_name, r in sorted(all_results.items()):
            print(f"  {model_name:<30s} {r['auroc']:>8.4f} {r['fpr_at_95tpr']:>10.4f}")


if __name__ == "__main__":
    main()
