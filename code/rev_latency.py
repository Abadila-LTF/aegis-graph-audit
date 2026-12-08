"""
Revision (R3.14): end-to-end inference cost comparison on the primary task.

Measures, over 100 test documents (llama-3.1-8b, rewrite-lf), per-document:
  - AEGIS: spaCy parse + RoBERTa token features + kNN graph build + GAT forward
  - probe: RoBERTa mean-pool encode + logistic forward
plus peak resident memory. Device as in training (MPS here).
Writes analysis/results/rev_latency.json
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_specialist as ts
import rev_per_item_scores as rps
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parent.parent
N = 100
device = ts.get_device()

from transformers import AutoModel, AutoTokenizer
import spacy
from rev_edge_ablations import load_split_dfs

tok = AutoTokenizer.from_pretrained(ts.CONTEXTUAL_MODEL)
lm = AutoModel.from_pretrained(ts.CONTEXTUAL_MODEL).to(device).eval()
nlp = spacy.load("en_core_web_sm")

_t = load_split_dfs("llama-3.1-8b", "rewrite-lf")["test"]
df = pd.concat([_t[_t.label == 0].head(N // 2),
                _t[_t.label == 1].head(N // 2)]).reset_index(drop=True)

# AEGIS path
ds = ts.TextGraphDataset(df, tok, lm, nlp, device)
t0 = time.perf_counter()
graphs = [ds[i] for i in range(len(ds))]
t_graph = time.perf_counter() - t0

nf = graphs[0].x.size(1)
model = ts.AEGIS_M2(nf).to(device)
model.load_state_dict(torch.load(rps.CHECKPOINT_DIR / rps.PROMPT / "llama-3.1-8b_seed42.pt",
                                 map_location="cpu", weights_only=False))
model.eval()
loader = DataLoader(graphs, batch_size=16, shuffle=False)
t0 = time.perf_counter()
_ = ts.evaluate(model, loader, device)
t_gat = time.perf_counter() - t0

# probe path
t0 = time.perf_counter()
texts = df.text.astype(str).tolist()
embs = []
for i in range(0, len(texts), 32):
    enc = tok(texts[i:i+32], return_tensors="pt", padding=True, truncation=True,
              max_length=ts.MAX_TOKENS).to(device)
    with torch.no_grad():
        h = lm(**enc).last_hidden_state
    m = enc.attention_mask.unsqueeze(-1)
    embs.append(((h*m).sum(1)/m.sum(1).clamp(min=1)).cpu().numpy())
t_embed = time.perf_counter() - t0
X = np.vstack(embs)
from sklearn.linear_model import LogisticRegression
clf = LogisticRegression(max_iter=1000).fit(X, df.label.values)
t0 = time.perf_counter()
clf.predict_proba(X)
t_lr = time.perf_counter() - t0

peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024*1024)
out = {
    "n_docs": N, "device": str(device),
    "aegis_ms_per_doc": {"graph_construction": round(1000*t_graph/N, 1),
                          "gat_forward": round(1000*t_gat/N, 1),
                          "total": round(1000*(t_graph+t_gat)/N, 1)},
    "probe_ms_per_doc": {"embed": round(1000*t_embed/N, 1),
                          "logistic": round(1000*t_lr/N, 3),
                          "total": round(1000*(t_embed+t_lr)/N, 1)},
    "peak_rss_gb_process": round(peak_mb/1024, 2),
}
print(json.dumps(out, indent=2))
json.dump(out, open(ROOT / "analysis" / "results" / "rev_latency.json", "w"), indent=2)
