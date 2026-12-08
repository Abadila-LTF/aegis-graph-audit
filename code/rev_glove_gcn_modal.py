"""
Revision (R5 1.4): Model 1 (GloVe+GCN) vs a tuned logistic probe on
mean-pooled GloVe embeddings, under the controlled protocol
(llama-3.1-8b, length-forced, exclusion-consistent splits).
Static embeddings carry no contextual information, so this is the
cleanest version of the graph hypothesis.

Model 1 is kept as built (cosine-similarity graph, threshold 0.5,
2xGCNConv(64), mean pool, random vectors for OOV tokens), with the
controlled protocol's training discipline added symmetrically:
validation-AUROC model selection (<=30 epochs, patience 5), 3 seeds.
Probe: mean-pooled GloVe-100d (zeros for OOV), C tuned on validation.

Usage: modal run scripts/rev_glove_gcn_modal.py
Writes analysis/results/rev_glove_gcn.json
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "data" / "external" / "ft_tasks"
RES = ROOT / "analysis" / "results"
GEN = "llama-3.1-8b"
SEEDS = [42, 123, 2024]

app = modal.App("rev-glove-gcn")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", "torch_geometric==2.6.1", "pandas", "numpy",
                 "scikit-learn", "gensim==4.3.3", "nltk", "scipy==1.12.0", "tqdm")
    .run_commands("python -c \"import nltk; nltk.download('punkt')\"")
    .env({"GENSIM_DATA_DIR": "/hf/gensim"})
    .add_local_file(str(Path("/Users/abadila/Desktop/ethics/AEGIS/models/model1_gcn.py")),
                    "/root/model1_gcn.py")
    .add_local_dir(str(TASKS / GEN), remote_path="/task")
)
hf_cache = modal.Volume.from_name("rev-zeroshot-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="T4", volumes={"/hf": hf_cache}, timeout=4 * 3600)
def run() -> dict:
    import sys
    sys.path.insert(0, "/root")
    import gensim.downloader as api
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from torch_geometric.loader import DataLoader

    import model1_gcn as m1

    dev = "cuda"
    wv = api.load("glove-wiki-gigaword-100")
    dfs = {s: pd.read_csv(f"/task/{s}.csv").assign(
        generated=lambda d: d.label) for s in ("train", "val", "test")}

    out = {"generator": GEN, "embedder": "glove-wiki-gigaword-100", "gcn": []}

    def materialize(df, seed):
        np.random.seed(seed)
        ds = m1.TextGraphDataset(df, wv)
        return [ds[i] for i in range(len(ds))]

    probs = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        graphs = {s: materialize(df, seed) for s, df in dfs.items()}
        loaders = {s: DataLoader(g, batch_size=32, shuffle=(s == "train"))
                   for s, g in graphs.items()}
        model = m1.GCN(num_node_features=wv.vector_size).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
        crit = torch.nn.CrossEntropyLoss()

        def probs_of(split):
            model.eval()
            ps = []
            with torch.no_grad():
                for d in loaders[split]:
                    d = d.to(dev)
                    ps.extend(torch.softmax(model(d.x, d.edge_index, d.batch), -1)[:, 1].cpu().tolist())
            return np.array(ps)

        yv = dfs["val"].label.values
        best = (0, None, 0)
        patience = 0
        for ep in range(1, 31):
            m1.train_epoch(model, loaders["train"], opt, crit, dev)
            va = roc_auc_score(yv, probs_of("val"))
            if va > best[0]:
                best = (va, {k: v.cpu().clone() for k, v in model.state_dict().items()}, ep)
                patience = 0
            else:
                patience += 1
            if patience >= 5:
                break
        model.load_state_dict(best[1]); model.to(dev)
        p = probs_of("test")
        probs.append(p)
        yt = dfs["test"].label.values
        r = {"seed": seed, "val_auroc": round(float(best[0]), 4), "best_epoch": best[2],
             "test_auroc": round(float(roc_auc_score(yt, p)), 4)}
        out["gcn"].append(r)
        print(r)

    yt = dfs["test"].label.values
    pm = np.mean(probs, axis=0)
    out["gcn_ensemble_auroc"] = round(float(roc_auc_score(yt, pm)), 4)

    # tuned probe on mean-pooled GloVe (zeros for OOV)
    def pool(texts):
        from nltk.tokenize import word_tokenize
        vs = []
        for t in texts:
            toks = word_tokenize(str(t).lower())
            arr = [wv[w] for w in toks if w in wv]
            vs.append(np.mean(arr, axis=0) if arr else np.zeros(wv.vector_size))
        return np.vstack(vs)

    X = {s: pool(df.text.tolist()) for s, df in dfs.items()}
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
                    "test_auroc": round(float(roc_auc_score(yt, pp)), 4)}
    out["delta_ensemble_vs_probe"] = round(out["gcn_ensemble_auroc"] - out["probe"]["test_auroc"], 4)
    out["per_item"] = {"label": yt.tolist(), "probe_prob": pp.tolist(),
                       **{f"gcn_prob_seed{s}": p.tolist() for s, p in zip(SEEDS, probs)}}
    return out


@app.local_entrypoint()
def main():
    r = run.remote()
    per = r.pop("per_item")
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(per, open(RES / "rev_glove_gcn_per_item.json", "w"))
    json.dump(r, open(RES / "rev_glove_gcn.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in r.items() if k != "per_item"}, indent=2))
