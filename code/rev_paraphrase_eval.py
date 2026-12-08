"""
Revision (R5 3.3 / R3.4): evaluate AEGIS and the tuned probe on the
DIPPER-attacked test set (llama-3.1-8b, rewrite-lf).

Train-time artifacts are untouched: archived AEGIS checkpoints (3 seeds)
and the probe refit on the clean train embeddings with the recorded C.
Graphs/embeddings for the attacked texts are built fresh with the same
pipeline. Reports clean vs attacked AUROC for both detectors and the
paired delta on the attacked corpus.

Writes analysis/results/rev_paraphrase_attack.json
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
import rev_per_item_scores as rps
from rev_edge_ablations import load_split_dfs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parent.parent
GEN = "llama-3.1-8b"
SEEDS = [42, 123, 2024]
ATT = ROOT / "data" / "external" / "dipper_attack" / f"test_{GEN}_dipper.csv"

device = ts.get_device()
att_df = pd.read_csv(ATT)
clean = load_split_dfs(GEN, "rewrite-lf")
assert len(att_df) == len(clean["test"]) and (att_df.label.values == clean["test"].label.values).all()

from transformers import AutoModel, AutoTokenizer
import spacy
tok = AutoTokenizer.from_pretrained(ts.CONTEXTUAL_MODEL)
lm = AutoModel.from_pretrained(ts.CONTEXTUAL_MODEL).to(device).eval()
nlp = spacy.load("en_core_web_sm")

# AEGIS on attacked graphs
ds = ts.TextGraphDataset(att_df, tok, lm, nlp, device)
graphs = [ds[i] for i in range(len(ds))]
loader = DataLoader(graphs, batch_size=16, shuffle=False, num_workers=0)
nf = graphs[0].x.size(1)
y = att_df.label.values
probs_att = []
for seed in SEEDS:
    model = ts.AEGIS_M2(nf).to(device)
    model.load_state_dict(torch.load(rps.CHECKPOINT_DIR / rps.PROMPT / f"{GEN}_seed{seed}.pt",
                                     map_location="cpu", weights_only=False))
    res = ts.evaluate(model, loader, device)
    probs_att.append(np.array(res["y_prob"]))
a_att = np.mean(probs_att, axis=0)

# probe: fit on clean train (tuned C from the main analysis), score attacked
cache_dir = mb.EMBED_CACHE_DIR / "rewrite-lf"
Xtr = mb.load_or_encode(clean["train"].text.astype(str).tolist(),
                        cache_dir / f"train_{GEN}.npy", tok, lm, device)
Xva = mb.load_or_encode(clean["val"].text.astype(str).tolist(),
                        cache_dir / f"val_{GEN}.npy", tok, lm, device)
sc = StandardScaler().fit(Xtr)
best = (-1, None)
for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
    clf = LogisticRegression(max_iter=1000, random_state=42, C=c).fit(
        sc.transform(Xtr), clean["train"].label.values)
    va = roc_auc_score(clean["val"].label.values,
                       clf.predict_proba(sc.transform(Xva))[:, 1])
    if va > best[0]:
        best = (va, clf)
Xatt = mb.encode_texts(att_df.text.astype(str).tolist(), tok, lm, device)
p_att = best[1].predict_proba(sc.transform(Xatt))[:, 1]

# clean references from archived per-item file
per = pd.read_csv(ROOT / "analysis" / "results" / "rev_per_item" / f"{GEN}.csv")
a_clean = per[[f"aegis_prob_seed{s}" for s in SEEDS]].mean(axis=1).values
p_clean = per.probe_prob.values
cl = per.original_index.values

def ci_delta(pa, pb):
    rng = np.random.default_rng(13)
    uniq = np.unique(cl); members = {c: np.where(cl == c)[0] for c in uniq}
    ds_ = []
    for _ in range(10000):
        cs = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[c] for c in cs])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        ds_.append(roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx]))
    lo, hi = np.percentile(ds_, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]

out = {
    "generator": GEN, "attack": "DIPPER lex60/order60, 3-sent windows",
    "aegis_clean": round(float(roc_auc_score(y, a_clean)), 4),
    "aegis_attacked": round(float(roc_auc_score(y, a_att)), 4),
    "probe_clean": round(float(roc_auc_score(y, p_clean)), 4),
    "probe_attacked": round(float(roc_auc_score(y, p_att)), 4),
    "delta_attacked_aegis_minus_probe": round(float(roc_auc_score(y, a_att) - roc_auc_score(y, p_att)), 4),
    "ci95_delta_attacked": ci_delta(a_att, p_att),
    "error_overlap_attacked_jaccard": None,
}
# error overlap at matched 1% FPR... keep simple: disagreement at 0.5
pa_bin, pp_bin = (a_att >= 0.5).astype(int), (p_att >= 0.5).astype(int)
ea, ep = set(np.where(pa_bin != y)[0]), set(np.where(pp_bin != y)[0])
out["error_overlap_attacked_jaccard"] = round(len(ea & ep) / max(1, len(ea | ep)), 3)
print(json.dumps(out, indent=2))
json.dump(out, open(ROOT / "analysis" / "results" / "rev_paraphrase_attack.json", "w"), indent=2)
