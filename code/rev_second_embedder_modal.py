"""
Revision (R5 6.2): second embedding family on Modal.

Repeats the central comparison on the primary generator
(llama-3.1-8b, length-forced) with DeBERTa-v3-base replacing
RoBERTa-base in BOTH detectors: AEGIS node features (768+19+1+2,
same positional subword mapping, same kNN graphs, same training
protocol, 3 seeds) and the mean-pooled tuned logistic probe.

Usage: modal run scripts/rev_second_embedder_modal.py
Writes analysis/results/rev_second_embedder.json
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "data" / "external" / "ft_tasks"   # exclusion-consistent splits
RES = ROOT / "analysis" / "results"
GEN = "llama-3.1-8b"
EMBEDDER = "microsoft/deberta-v3-base"
SEEDS = [42, 123, 2024]

app = modal.App("rev-second-embedder")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", "transformers==4.44.2", "pandas", "numpy",
                 "scikit-learn", "torch_geometric==2.6.1", "spacy==3.7.5", "click",
                 "sentencepiece", "protobuf", "tqdm",
                 "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(str(ROOT / "scripts" / "train_specialist.py"), "/root/train_specialist.py")
    .add_local_file(str(ROOT / "scripts" / "rev_edge_ablations.py"), "/root/rev_edge_ablations.py")
    .add_local_dir(str(TASKS / GEN), remote_path="/task")
)
hf_cache = modal.Volume.from_name("rev-zeroshot-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="A10G", volumes={"/hf": hf_cache}, timeout=6 * 3600)
def run() -> dict:
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    import pandas as pd
    import spacy
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModel, AutoTokenizer

    import train_specialist as ts
    from rev_edge_ablations import run_variant

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(EMBEDDER)
    lm = AutoModel.from_pretrained(EMBEDDER).to(dev).eval()
    nlp = spacy.load("en_core_web_sm")

    dfs = {s: pd.read_csv(f"/task/{s}.csv") for s in ("train", "val", "test")}

    # --- graphs with DeBERTa node features (same dataset class, as built) ---
    caches = {}
    for s, df in dfs.items():
        ds = ts.TextGraphDataset(df, tok, lm, nlp, dev)
        caches[s] = [ds[i] for i in range(len(ds))]
        print(f"graphs {s}: {len(caches[s])}")

    out = {"generator": GEN, "embedder": EMBEDDER, "aegis": []}
    probs = []
    for seed in SEEDS:
        r, tr = run_variant(f"deberta-{GEN}", "rewrite-lf", "intact", seed,
                            dfs, caches, torch.device(dev), 30)
        out["aegis"].append(r)
        probs.append(np.array(tr["y_prob"]))
        print(seed, r["test_auroc"])
    y = np.array(tr["y_true"])
    pm = np.mean(probs, axis=0)
    out["aegis_ensemble_auroc"] = round(float(roc_auc_score(y, pm)), 4)

    # --- tuned probe on DeBERTa mean-pooled embeddings ---
    def encode(texts):
        vs = []
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i+32], return_tensors="pt", padding=True,
                      truncation=True, max_length=ts.MAX_TOKENS).to(dev)
            with torch.no_grad():
                h = lm(**enc).last_hidden_state
            m = enc.attention_mask.unsqueeze(-1)
            vs.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
        return np.vstack(vs)

    X = {s: encode(df.text.astype(str).tolist()) for s, df in dfs.items()}
    sc = StandardScaler().fit(X["train"])
    best = (-1, None, None)
    for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
        clf = LogisticRegression(max_iter=1000, random_state=42, C=c).fit(
            sc.transform(X["train"]), dfs["train"].label.values)
        va = roc_auc_score(dfs["val"].label.values,
                           clf.predict_proba(sc.transform(X["val"]))[:, 1])
        if va > best[0]:
            best = (va, c, clf)
    pp = best[2].predict_proba(sc.transform(X["test"]))[:, 1]
    out["probe"] = {"tuned_C": best[1], "val_auroc": round(float(best[0]), 4),
                    "test_auroc": round(float(roc_auc_score(dfs["test"].label.values, pp)), 4)}
    out["delta_ensemble_vs_probe"] = round(out["aegis_ensemble_auroc"] - out["probe"]["test_auroc"], 4)
    out["per_item"] = {"label": y.tolist(), "probe_prob": pp.tolist(),
                       **{f"aegis_prob_seed{s}": p.tolist() for s, p in zip(SEEDS, probs)}}
    return out


@app.local_entrypoint()
def main():
    r = run.remote()
    per = r.pop("per_item")
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(per, open(RES / "rev_second_embedder_per_item.json", "w"))
    json.dump(r, open(RES / "rev_second_embedder.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in r.items() if k != "aegis"}, indent=2))
