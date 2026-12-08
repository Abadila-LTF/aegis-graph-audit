"""
Revision WS-G: analysis of reference-scorer zero-shot runs from Modal.

For each method/config, generator, prompt:
  - calibrate score direction on the VAL split (flip if val AUROC < 0.5)
  - report test AUROC (threshold-free), TPR@5%/1% FPR
  - natural (rewrite) vs length-forced (rewrite-lf) comparison

Usage: rev_zeroshot_analyze.py [--smoke]
Writes analysis/results/rev_zeroshot_analysis.json (+ _smoke)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
SC = ROOT / "analysis" / "results" / "rev_zeroshot_scores"
SMOKE = "--smoke" in sys.argv
SUF = "_smoke" if SMOKE else ""


def tpr_at_fpr(y, s, target):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(target, fpr, tpr))


def analyze(scores_by_key, labels_by_key):
    """scores_by_key: {prompt|gen|split: [floats]}"""
    out = {}
    keys = scores_by_key.keys()
    pairs = sorted(set((k.split("|")[0], k.split("|")[1]) for k in keys))
    for prompt, gen in pairs:
        kv, kt = f"{prompt}|{gen}|val", f"{prompt}|{gen}|test"
        if kv not in keys or kt not in keys:
            continue
        yv = np.array(labels_by_key[kv]); sv = np.array(scores_by_key[kv])
        yt = np.array(labels_by_key[kt]); st = np.array(scores_by_key[kt])
        val_auroc = roc_auc_score(yv, sv)
        flip = val_auroc < 0.5
        if flip:
            sv, st = -sv, -st
            val_auroc = 1 - val_auroc
        out.setdefault(prompt, {})[gen] = {
            "val_auroc_calibrated": round(float(val_auroc), 4),
            "flipped": bool(flip),
            "test_auroc": round(float(roc_auc_score(yt, st)), 4),
            "tpr_at_5fpr": round(tpr_at_fpr(yt, st, 0.05), 4),
            "tpr_at_1fpr": round(tpr_at_fpr(yt, st, 0.01), 4),
            "n_test": int(len(yt)),
        }
    return out


def main():
    res = {}
    bn = json.load(open(SC / f"binoculars{SUF}.json"))
    res["binoculars_falcon7b_pair"] = analyze(bn["scores"], bn["labels"])
    fd = json.load(open(SC / f"fastdetect{SUF}.json"))
    for cfg, name in [("neo_neo", "fastdetectgpt_neo2.7"),
                      ("j_neo", "fastdetectgpt_gptj_neo2.7")]:
        sc = {k: v[cfg] for k, v in fd["scores"].items()}
        res[name] = analyze(sc, fd["labels"])

    # natural vs forced deltas per method/generator
    for method, d in res.items():
        nat, lf = d.get("rewrite", {}), d.get("rewrite-lf", {})
        common = sorted(set(nat) & set(lf))
        d["natural_vs_forced_delta_test_auroc"] = {
            g: round(lf[g]["test_auroc"] - nat[g]["test_auroc"], 4) for g in common}

    outp = ROOT / "analysis" / "results" / f"rev_zeroshot_analysis{SUF}.json"
    json.dump(res, open(outp, "w"), indent=2)
    for method, d in res.items():
        print(f"\n== {method}")
        for prompt in ("rewrite", "rewrite-lf"):
            if prompt not in d: continue
            for g, r in sorted(d[prompt].items()):
                print(f"  {prompt:10s} {g:24s} AUROC={r['test_auroc']:.4f} "
                      f"TPR@1%={r['tpr_at_1fpr']:.3f} flip={r['flipped']}")
    print("\nwrote", outp)


if __name__ == "__main__":
    main()
