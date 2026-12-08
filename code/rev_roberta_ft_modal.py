"""
Revision (R5 5.5): properly tuned fine-tuned RoBERTa on Modal.

Per generator (10 parallel containers): grid over lr {1e-5, 2e-5, 5e-5},
up to 4 epochs, model selection on validation AUROC after every epoch;
best lr retrained with seeds 123 and 2024 (3 seeds total for the chosen
config). Reports test AUROC / accuracy / F1 and per-item test probs.

Usage: modal run scripts/rev_roberta_ft_modal.py
Writes analysis/results/rev_roberta_ft.json and rev_roberta_ft_per_item/
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "data" / "external" / "ft_tasks"
RES = ROOT / "analysis" / "results"

app = modal.App("rev-roberta-ft")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", "transformers==4.44.2", "pandas",
                 "scikit-learn", "accelerate")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(TASKS), remote_path="/tasks")
)
hf_cache = modal.Volume.from_name("rev-zeroshot-hf-cache", create_if_missing=True)

LRS = [1e-5, 2e-5, 5e-5]
MAX_EPOCHS = 4
SEEDS_EXTRA = [123, 2024]


@app.function(image=image, gpu="A10G", volumes={"/hf": hf_cache}, timeout=3 * 3600)
def finetune_one(gen: str) -> dict:
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer)

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained("roberta-base")

    dfs = {s: pd.read_csv(f"/tasks/{gen}/{s}.csv") for s in ("train", "val", "test")}

    class DS(Dataset):
        def __init__(self, df):
            self.enc = tok(df.text.astype(str).tolist(), truncation=True,
                           max_length=256, padding="max_length", return_tensors="pt")
            self.y = torch.tensor(df.label.values)
        def __len__(self): return len(self.y)
        def __getitem__(self, i):
            return {k: v[i] for k, v in self.enc.items()} | {"labels": self.y[i]}

    loaders = {s: DataLoader(DS(df), batch_size=16, shuffle=(s == "train"))
               for s, df in dfs.items()}

    def probs_of(model, split):
        model.eval()
        ps = []
        with torch.no_grad():
            for b in loaders[split]:
                out = model(**{k: v.to(dev) for k, v in b.items() if k != "labels"})
                ps.extend(torch.softmax(out.logits, -1)[:, 1].cpu().tolist())
        return np.array(ps)

    def train_once(lr, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            "roberta-base", num_labels=2).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        yv = dfs["val"].label.values
        best = (0, None, 0)
        for ep in range(1, MAX_EPOCHS + 1):
            model.train()
            for b in loaders["train"]:
                opt.zero_grad()
                out = model(**{k: v.to(dev) for k, v in b.items()})
                out.loss.backward()
                opt.step()
            va = roc_auc_score(yv, probs_of(model, "val"))
            if va > best[0]:
                best = (va, {k: v.cpu().clone() for k, v in model.state_dict().items()}, ep)
        model.load_state_dict(best[1])
        return model.to(dev), best[0], best[2]

    yt = dfs["test"].label.values
    results = {"generator": gen, "grid": {}}
    best_lr, best_val = None, -1
    for lr in LRS:
        model, va, ep = train_once(lr, 42)
        p = probs_of(model, "test")
        results["grid"][str(lr)] = {"val_auroc": round(float(va), 4), "best_epoch": ep,
                                    "test_auroc": round(float(roc_auc_score(yt, p)), 4)}
        if va > best_val:
            best_val, best_lr = va, lr
            best_probs = {"42": p.tolist()}
    results["chosen_lr"] = best_lr
    aurocs = [results["grid"][str(best_lr)]["test_auroc"]]
    for seed in SEEDS_EXTRA:
        model, va, ep = train_once(best_lr, seed)
        p = probs_of(model, "test")
        best_probs[str(seed)] = p.tolist()
        aurocs.append(round(float(roc_auc_score(yt, p)), 4))
    pm = np.mean([np.array(best_probs[s]) for s in best_probs], axis=0)
    pred = (pm > 0.5).astype(int)
    results.update({
        "seed_aurocs": aurocs,
        "test_auroc_mean": round(float(np.mean(aurocs)), 4),
        "test_auroc_std": round(float(np.std(aurocs)), 4),
        "ensemble_auroc": round(float(roc_auc_score(yt, pm)), 4),
        "ensemble_accuracy": round(float(accuracy_score(yt, pred)), 4),
        "ensemble_f1": round(float(f1_score(yt, pred)), 4),
        "per_item": {"label": yt.tolist(), **{f"prob_seed{s}": v for s, v in best_probs.items()}},
    })
    print(gen, "chosen lr", best_lr, "aurocs", aurocs)
    return results


@app.local_entrypoint()
def main():
    gens = sorted(p.name for p in TASKS.iterdir() if p.is_dir())
    print("generators:", gens)
    out = {}
    per_dir = RES / "rev_roberta_ft_per_item"
    per_dir.mkdir(parents=True, exist_ok=True)
    for r in finetune_one.map(gens):
        g = r["generator"]
        per = r.pop("per_item")
        with open(per_dir / f"{g}.json", "w") as fh:
            json.dump(per, fh)
        out[g] = r
        print(g, "done:", r["test_auroc_mean"])
    json.dump(out, open(RES / "rev_roberta_ft.json", "w"), indent=2)
    print("wrote", RES / "rev_roberta_ft.json")
