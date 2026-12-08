"""
Revision WS-L (R5 4.5, R3.3): external replication on MAGE.

Builds per-generator binary tasks from the MAGE benchmark (Li et al., ACL 2024),
domain-stratified so human/machine domain composition matches, sized to the
primary protocol's scale (2400/600/600 balanced). Then trains the intact AEGIS
configuration (3 seeds) and the tuned frozen-embedding probe, and compares with
an item-level paired bootstrap (MAGE has no source pairing; stated in paper).

Label convention: ours 1 = machine (MAGE label 1 = human, flipped here).

Stages:  build | train | probe | stats   (run in order; each resumable)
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
from rev_edge_ablations import run_variant

ROOT = Path(__file__).resolve().parent.parent
MAGE = ROOT / "data" / "external" / "mage"
TASKS = ROOT / "data" / "external" / "mage_tasks"
RES = ROOT / "analysis" / "results"
PER_ITEM = RES / "rev_mage_per_item"

GENERATORS = ["gpt-3.5-trubo", "text-davinci-003", "65B"]
CAPS = {"train": 2400, "val": 600, "test": 600}
MAGE_SPLIT = {"train": "train", "val": "valid", "test": "test"}
SEEDS = [42, 123, 2024]
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
RNG_BASE = 20261210


def model_of(src):
    if "_machine_" not in src:
        return None
    rest = src.split("_machine_", 1)[1]
    return rest.split("_", 1)[1] if "_" in rest else rest


def domain_of(src):
    return src.split("_")[0]


def build():
    TASKS.mkdir(parents=True, exist_ok=True)
    for split, mage_split in MAGE_SPLIT.items():
        df = pd.read_csv(MAGE / f"{mage_split}.csv")
        df["text"] = df["text"].astype(str)
        df = df[df.text.str.split().str.len() >= 30]  # drop fragments
        df["domain"] = df.src.map(domain_of)
        humans = df[df.label == 1]
        machines = df[df.label == 0].copy()
        machines["model"] = machines.src.map(model_of)
        for gi, g in enumerate(GENERATORS):
            rng = np.random.default_rng(RNG_BASE + gi)
            mg = machines[machines.model == g]
            n_half = min(CAPS[split] // 2, len(mg))
            mg = mg.sample(n=n_half, random_state=RNG_BASE + gi)
            rows = [mg[["text"]].assign(label=1)]
            # match human domain composition to the machine sample
            for d, nd in mg.domain.value_counts().items():
                pool = humans[humans.domain == d]
                take = min(nd, len(pool))
                rows.append(pool.sample(n=take, random_state=RNG_BASE + gi + sum(ord(c) for c in d) % 1000)[["text"]].assign(label=0))
            out = pd.concat(rows).sample(frac=1, random_state=RNG_BASE).reset_index(drop=True)
            tdir = TASKS / g
            tdir.mkdir(parents=True, exist_ok=True)
            out.to_csv(tdir / f"{split}.csv", index=False)
            print(f"{g} {split}: {len(out)} rows ({out.label.sum()} machine)")


def build_caches():
    from transformers import AutoModel, AutoTokenizer
    import spacy
    device = ts.get_device()
    tok = AutoTokenizer.from_pretrained(ts.CONTEXTUAL_MODEL)
    lm = AutoModel.from_pretrained(ts.CONTEXTUAL_MODEL).to(device).eval()
    nlp = spacy.load("en_core_web_sm")
    for g in GENERATORS:
        for split in CAPS:
            cp = TASKS / g / f"graphs_{split}.pt"
            if cp.exists():
                print("skip", cp)
                continue
            df = pd.read_csv(TASKS / g / f"{split}.csv")
            ds = ts.TextGraphDataset(df, tok, lm, nlp, device)
            graphs = [ds[i] for i in range(len(ds))]
            torch.save(graphs, cp)
            print(f"cached {g} {split}: {len(graphs)} graphs")


def train():
    device = ts.get_device()
    PER_ITEM.mkdir(parents=True, exist_ok=True)
    results = {}
    outp = RES / "rev_mage_aegis.json"
    if outp.exists():
        results = json.load(open(outp))
    for g in GENERATORS:
        dfs = {s: pd.read_csv(TASKS / g / f"{s}.csv") for s in CAPS}
        caches = {s: torch.load(TASKS / g / f"graphs_{s}.pt", weights_only=False) for s in CAPS}
        for s in CAPS:
            assert len(caches[s]) == len(dfs[s])
        for seed in SEEDS:
            key = f"{g}_seed{seed}"
            if key in results:
                print("skip", key)
                continue
            r, tr = run_variant(f"mage-{g}", "mage", "intact", seed, dfs, caches, device, 30)
            pd.DataFrame({"label": tr["y_true"], "prob": tr["y_prob"]}).to_csv(
                PER_ITEM / f"{g}_aegis_seed{seed}.csv", index=False)
            results[key] = r
            json.dump(results, open(outp, "w"), indent=2)
            print(key, "test AUROC", r["test_auroc"])


def probe():
    from transformers import AutoModel, AutoTokenizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    device = ts.get_device()
    tok = AutoTokenizer.from_pretrained(ts.CONTEXTUAL_MODEL)
    lm = AutoModel.from_pretrained(ts.CONTEXTUAL_MODEL).to(device).eval()
    out = {}
    PER_ITEM.mkdir(parents=True, exist_ok=True)
    for g in GENERATORS:
        dfs = {s: pd.read_csv(TASKS / g / f"{s}.csv") for s in CAPS}
        X = {}
        for s in CAPS:
            cp = TASKS / g / f"emb_{s}.npy"
            X[s] = mb.load_or_encode(dfs[s].text.tolist(), cp, tok, lm, device)
        sc = StandardScaler().fit(X["train"])
        Xtr, Xva, Xte = (sc.transform(X[s]) for s in CAPS)
        ytr, yva, yte = (dfs[s].label.values for s in CAPS)
        best = (-1, None)
        for c in C_GRID:
            clf = LogisticRegression(max_iter=1000, random_state=42, C=c).fit(Xtr, ytr)
            v = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
            if v > best[0]:
                best = (v, c, clf)
        p = best[2].predict_proba(Xte)[:, 1]
        pd.DataFrame({"label": yte, "prob": p}).to_csv(PER_ITEM / f"{g}_probe.csv", index=False)
        out[g] = {"tuned_C": best[1], "val_auroc": round(best[0], 4),
                  "test_auroc": round(float(roc_auc_score(yte, p)), 4)}
        print(g, out[g])
    json.dump(out, open(RES / "rev_mage_probe.json", "w"), indent=2)


def stats():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(RNG_BASE)
    out = {"note": "item-level paired bootstrap (MAGE has no source pairing)",
           "n_boot": 10000, "models": {}}
    for g in GENERATORS:
        probe_df = pd.read_csv(PER_ITEM / f"{g}_probe.csv")
        y = probe_df.label.values
        pp = probe_df.prob.values
        ap = np.mean([pd.read_csv(PER_ITEM / f"{g}_aegis_seed{s}.csv").prob.values
                      for s in SEEDS], axis=0)
        d0 = roc_auc_score(y, ap) - roc_auc_score(y, pp)
        n = len(y)
        ds = []
        for _ in range(10000):
            idx = rng.integers(0, n, n)
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            ds.append(roc_auc_score(yb, ap[idx]) - roc_auc_score(yb, pp[idx]))
        lo, hi = np.percentile(ds, [2.5, 97.5])
        out["models"][g] = {
            "aegis_auroc": round(float(roc_auc_score(y, ap)), 4),
            "probe_auroc": round(float(roc_auc_score(y, pp)), 4),
            "delta": round(float(d0), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
        print(g, out["models"][g])
    json.dump(out, open(RES / "rev_mage_stats.json", "w"), indent=2)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("build", "all"):
        build()
        build_caches()
    if stage in ("train", "all"):
        train()
    if stage in ("probe", "all"):
        probe()
    if stage in ("stats", "all"):
        stats()
