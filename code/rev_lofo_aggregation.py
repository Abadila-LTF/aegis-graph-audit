"""
Revision (R3.5): leave-one-generator-family-out aggregation of the
10x10 transfer matrix. For each held-out family F, averages AUROC of
detectors trained on generators outside F, evaluated on generators
inside F -- i.e., generalization to an unseen generator family, for
both AEGIS and the tuned probe, from the archived 3-seed transfer runs.
Writes analysis/results/rev_lofo_aggregation.json
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
d = json.load(open(ROOT / "analysis" / "results" / "transfer_matrix_3seed_avg.json"))
models = d["models"]
A = np.array(d["aegis_mean"])
P = np.array(d["meanpool_mean"])

FAMILY = {
    "llama-3.1-8b": "llama", "llama-3.3-70b": "llama", "llama-3.3-70b-instruct": "llama",
    "gpt-4o": "openai", "gpt-4o-mini": "openai",
    "claude-sonnet": "anthropic", "gemini-flash": "google",
    "deepseek-r1": "deepseek", "mistral-large": "mistral", "qwen-72b": "qwen",
}
fam = [FAMILY[m] for m in models]
out = {"models": models, "families": sorted(set(fam)), "rows_train_cols_test": True,
       "per_family": {}}
for f in sorted(set(fam)):
    te = [j for j, x in enumerate(fam) if x == f]
    tr = [i for i, x in enumerate(fam) if x != f]
    a = float(np.mean([A[i, j] for i in tr for j in te]))
    p = float(np.mean([P[i, j] for i in tr for j in te]))
    out["per_family"][f] = {
        "n_train_gens": len(tr), "n_test_gens": len(te),
        "aegis_lofo_auroc": round(a, 4), "probe_lofo_auroc": round(p, 4),
        "delta": round(a - p, 4),
    }
    print(f"{f:10s} AEGIS {a:.4f}  probe {p:.4f}  d={a-p:+.4f}")
allv = out["per_family"]
print("mean |delta|:", round(float(np.mean([abs(v['delta']) for v in allv.values()])), 4))
json.dump(out, open(ROOT / "analysis" / "results" / "rev_lofo_aggregation.json", "w"), indent=2)
print("wrote rev_lofo_aggregation.json")
