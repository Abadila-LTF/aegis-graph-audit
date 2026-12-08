"""IJMLC revision WS-A: single-variable edge ablations for AEGIS.

Keeps EVERYTHING in the audited specialist training identical
(architecture, node features, aux heads + their original batching,
optimizer, schedule, early stopping, splits, exclusions, cached node
features) and varies ONLY the edge structure:

  intact         cached kNN graphs as evaluated in the paper (reproduction control)
  no_edge        self-loops only (= DeepSets/MLP over the same node features,
                 same pooling and heads)
  random_rewire  directed configuration-model rewiring: permute edge targets,
                 preserving per-node out-degree and the target multiset; edge
                 weights kept with their (now random) edges
  dep_only       spaCy dependency edges only (bidirectional, unit weights),
                 built over the same token sequence as the cached graphs
  no_aux         intact edges, auxiliary complexity/readability losses removed

Usage: rev_edge_ablations.py --model llama-3.1-8b [--variants ...]
       [--seeds 42 123 2024] [--epochs 30]
Writes analysis/results/rev_edge_ablations_<model>.json
and per-item probs under analysis/results/rev_per_item_ablations/.
"""
import argparse, copy, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_specialist as ts
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data

def load_split_dfs(model_name, prompt):
    dfs = {}
    for split in ["train", "val", "test"]:
        dfs[split] = pd.read_csv(ts.SPLITS_DIR / prompt / f"{split}_{model_name}.csv")
    excl_path = ts.EXCLUSION_DIR / f"{model_name}_near_copies.csv"
    if excl_path.exists():
        excl_idx = set(pd.read_csv(excl_path)["original_index"].tolist())
        all_df = pd.read_csv(ts.PROJECT_ROOT / "data" / "processed" / prompt / "all.csv")
        excluded_texts = set(all_df[(all_df["model"] == model_name) &
                                    (all_df["original_index"].isin(excl_idx))]["text"].astype(str).values)
        for split in dfs:
            dfs[split] = dfs[split][~dfs[split]["text"].astype(str).isin(excluded_texts)].reset_index(drop=True)
    return dfs

def load_cached_graphs(model_name, prompt, split):
    p = ts.CACHE_DIR / prompt / f"{split}_{model_name}.pt"
    graphs = torch.load(p, weights_only=False)
    return graphs

# ---------- edge transforms ----------

def t_intact(g, rng, doc=None):
    return g

def t_no_edge(g, rng, doc=None):
    n = g.x.size(0)
    ei = torch.arange(n, dtype=torch.long).repeat(2, 1)
    ea = torch.ones(n, 1, dtype=torch.float)
    return Data(x=g.x, edge_index=ei, edge_attr=ea, y=g.y)

def t_random_rewire(g, rng, doc=None):
    if g.edge_index.size(1) == 0:
        return g
    perm = torch.tensor(rng.permutation(g.edge_index.size(1)), dtype=torch.long)
    ei = torch.stack([g.edge_index[0], g.edge_index[1][perm]])
    return Data(x=g.x, edge_index=ei, edge_attr=g.edge_attr, y=g.y)

def t_dep_only(g, rng, doc):
    n = g.x.size(0)
    edges = []
    for tok in doc:
        if tok.i >= n:
            break
        h = tok.head.i
        if h < n and h != tok.i:
            edges.append((tok.i, h)); edges.append((h, tok.i))
    if not edges:
        return t_no_edge(g, rng)
    ei = torch.tensor(edges, dtype=torch.long).t()
    ea = torch.ones(ei.size(1), 1, dtype=torch.float)
    return Data(x=g.x, edge_index=ei, edge_attr=ea, y=g.y)

TRANSFORMS = {"intact": t_intact, "no_edge": t_no_edge,
              "random_rewire": t_random_rewire, "dep_only": t_dep_only,
              "no_aux": t_intact}

def transform_graphs(graphs, variant, df, seed):
    rng = np.random.RandomState(seed * 7919 + 13)
    docs = [None] * len(graphs)
    if variant == "dep_only":
        import spacy
        nlp = spacy.load("en_core_web_sm")
        texts = [str(t).lower()[:10000] for t in df["text"].values]
        docs = list(nlp.pipe(texts, batch_size=64))
    f = TRANSFORMS[variant]
    return [f(g, rng, d) for g, d in zip(graphs, docs)]

def train_epoch_noaux(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        main_out, _, _ = model(data.x, data.edge_index, data.edge_attr, data.batch)
        loss = criterion(main_out, data.y.view(-1))
        loss.backward(); optimizer.step()
        total_loss += loss.item() * data.num_graphs
        correct += (main_out.argmax(1) == data.y.view(-1)).sum().item()
        total += data.y.size(0)
    return total_loss / total, correct / total

def run_variant(model_name, prompt, variant, seed, dfs, caches, device, epochs):
    ts.set_seed(seed)
    tg = transform_graphs(caches["train"], variant, dfs["train"], seed)
    vg = transform_graphs(caches["val"], variant, dfs["val"], seed)
    eg = transform_graphs(caches["test"], variant, dfs["test"], seed)
    train_loader = DataLoader(tg, batch_size=ts.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(vg, batch_size=ts.BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(eg, batch_size=ts.BATCH_SIZE, shuffle=False, num_workers=0)

    num_features = tg[0].x.size(1)
    model = ts.AEGIS_M2(num_features).to(device)
    y_train = dfs["train"]["label"].values
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw = torch.tensor(cw, dtype=torch.float).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=cw, label_smoothing=ts.LABEL_SMOOTHING)
    crit_c, crit_r = torch.nn.MSELoss(), torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=ts.LEARNING_RATE, weight_decay=ts.WEIGHT_DECAY)
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)

    best_auroc, best_epoch, patience, best_state = 0.0, 0, 0, None
    for epoch in range(1, epochs + 1):
        if variant == "no_aux":
            train_epoch_noaux(model, train_loader, optimizer, criterion, device)
        else:
            ts.train_epoch(model, train_loader, optimizer,
                           (criterion, crit_c, crit_r), device, dfs["train"])
        scheduler.step()
        vr = ts.evaluate(model, val_loader, device)
        if vr["auroc"] > best_auroc:
            best_auroc, best_epoch, patience = vr["auroc"], epoch, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if patience >= ts.PATIENCE:
            break
    if best_state:
        model.load_state_dict(best_state); model = model.to(device)
    tr = ts.evaluate(model, test_loader, device)
    return {"variant": variant, "seed": seed, "best_epoch": best_epoch,
            "val_auroc": best_auroc,
            "test_auroc": tr["auroc"], "test_fpr95": tr["fpr_at_95tpr"],
            "test_f1": tr["f1"], "test_accuracy": tr["accuracy"]}, tr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-3.1-8b")
    ap.add_argument("--prompt", default="rewrite-lf")
    ap.add_argument("--variants", nargs="+",
                    default=["intact", "no_edge", "random_rewire", "dep_only", "no_aux"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    ap.add_argument("--epochs", type=int, default=ts.NUM_EPOCHS)
    args = ap.parse_args()

    device = ts.get_device()
    print(f"Device: {device}  model={args.model}  variants={args.variants}  seeds={args.seeds}")
    dfs = load_split_dfs(args.model, args.prompt)
    caches = {s: load_cached_graphs(args.model, args.prompt, s) for s in ["train", "val", "test"]}
    for s in caches:
        assert len(caches[s]) == len(dfs[s]), (s, len(caches[s]), len(dfs[s]))
    print({s: len(dfs[s]) for s in dfs})

    out_items = ROOT / "analysis" / "results" / "rev_per_item_ablations"
    out_items.mkdir(parents=True, exist_ok=True)
    results = []
    for variant in args.variants:
        for seed in args.seeds:
            print(f"\n=== {variant} seed={seed} ===")
            r, tr = run_variant(args.model, args.prompt, variant, seed, dfs, caches, device, args.epochs)
            results.append(r)
            print(f"  test AUROC={r['test_auroc']:.4f} (best val {r['val_auroc']:.4f}@{r['best_epoch']})")
            pd.DataFrame({"label": tr["y_true"], "prob": tr["y_prob"]}).to_csv(
                out_items / f"{args.model}_{variant}_seed{seed}.csv", index=False)
            outp = ROOT / "analysis" / "results" / f"rev_edge_ablations_{args.model}.json"
            json.dump({"model": args.model, "prompt": args.prompt,
                       "note": "single-variable edge ablations; identical training protocol, splits, exclusions, cached node features",
                       "results": results}, open(outp, "w"), indent=2)
    print("\nsaved", outp)

if __name__ == "__main__":
    main()
