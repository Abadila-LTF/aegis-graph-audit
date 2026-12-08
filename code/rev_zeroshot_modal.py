"""
Revision WS-G: reference-scorer zero-shot evaluation on Modal.

Methods (reference configurations per R5 5.1):
  - Binoculars: observer tiiuae/falcon-7b, performer tiiuae/falcon-7b-instruct
    score = mean NLL(performer) / cross-entropy(observer || performer)   (low => AI)
  - Fast-DetectGPT (analytic sampling discrepancy):
      config A (published default): sampling = scoring = EleutherAI/gpt-neo-2.7B
      config B (black-box reference): sampling EleutherAI/gpt-j-6B,
                                      scoring EleutherAI/gpt-neo-2.7B

Scores val+test splits of every generator under prompts rewrite (natural)
and rewrite-lf (length-forced). Score direction is calibrated later, on val,
locally (rev_zeroshot_analyze.py).

Usage:
  modal run scripts/rev_zeroshot_modal.py            # full run
  modal run scripts/rev_zeroshot_modal.py --smoke 1  # 24-text smoke test

Writes analysis/results/rev_zeroshot_scores/{binoculars,fastdetect}.json
"""
import csv
import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "analysis" / "results" / "rev_zeroshot_scores"
PROMPTS = ["rewrite", "rewrite-lf"]
SPLITS = ["val", "test"]
MAX_LEN = 512

app = modal.App("rev-zeroshot")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", "transformers==4.44.2", "accelerate", "einops")
    .env({"HF_HOME": "/hf"})
)
hf_cache = modal.Volume.from_name("rev-zeroshot-hf-cache", create_if_missing=True)
VOL = {"/hf": hf_cache}


def _batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=4 * 3600)
def binoculars_score(datasets: dict) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained("tiiuae/falcon-7b")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    observer = AutoModelForCausalLM.from_pretrained(
        "tiiuae/falcon-7b", torch_dtype=torch.bfloat16).to(dev).eval()
    performer = AutoModelForCausalLM.from_pretrained(
        "tiiuae/falcon-7b-instruct", torch_dtype=torch.bfloat16).to(dev).eval()

    out = {}
    for key, texts in datasets.items():
        scores = []
        for batch in _batched(texts, 8):
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN).to(dev)
            with torch.no_grad():
                lo = observer(**enc).logits.float()
                lp = performer(**enc).logits.float()
            ids = enc.input_ids
            mask = enc.attention_mask
            # shift
            lo, lp = lo[:, :-1], lp[:, :-1]
            tgt = ids[:, 1:]
            m = mask[:, 1:].float() * mask[:, :-1].float()
            logp_perf = torch.log_softmax(lp, dim=-1)
            # NLL of actual tokens under performer
            nll = -logp_perf.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            ppl = (nll * m).sum(1) / m.sum(1).clamp(min=1)
            # cross-entropy: observer softmax vs performer log-softmax
            p_obs = torch.softmax(lo, dim=-1)
            xent = -(p_obs * logp_perf).sum(-1)
            xppl = (xent * m).sum(1) / m.sum(1).clamp(min=1)
            scores.extend((ppl / xppl.clamp(min=1e-6)).cpu().tolist())
        out[key] = scores
        print(f"binoculars {key}: n={len(scores)}")
    return out


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=4 * 3600)
def fastdetect_score(datasets: dict) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-2.7B")
    tok.pad_token = tok.eos_token
    neo = AutoModelForCausalLM.from_pretrained(
        "EleutherAI/gpt-neo-2.7B", torch_dtype=torch.float16).to(dev).eval()
    gptj = AutoModelForCausalLM.from_pretrained(
        "EleutherAI/gpt-j-6B", torch_dtype=torch.float16).to(dev).eval()
    tok_j = AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6B")
    tok_j.pad_token = tok_j.eos_token

    def crit(logits_score, logits_sample, tgt, m, vocab):
        ls = torch.log_softmax(logits_score[..., :vocab], dim=-1)
        ps = torch.softmax(logits_sample[..., :vocab], dim=-1)
        logp_x = ls.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        mu = (ps * ls).sum(-1)
        var = (ps * ls.square()).sum(-1) - mu.square()
        num = ((logp_x - mu) * m).sum(1)
        den = (var * m).sum(1).clamp(min=1e-6).sqrt()
        return num / den

    out = {}
    for key, texts in datasets.items():
        sA, sB = [], []
        for batch in _batched(texts, 8):
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN).to(dev)
            ids, mask = enc.input_ids, enc.attention_mask
            with torch.no_grad():
                l_neo = neo(**enc).logits.float()
                l_j = gptj(**enc).logits.float()
            vocab = min(l_neo.size(-1), l_j.size(-1))
            tgt = ids[:, 1:]
            m = (mask[:, 1:] * mask[:, :-1]).float()
            # config A: sampling = scoring = neo
            sA.extend(crit(l_neo[:, :-1], l_neo[:, :-1], tgt, m, vocab).cpu().tolist())
            # config B: sampling gpt-j, scoring neo
            sB.extend(crit(l_neo[:, :-1], l_j[:, :-1], tgt, m, vocab).cpu().tolist())
        out[key] = {"neo_neo": sA, "j_neo": sB}
        print(f"fastdetect {key}: n={len(sA)}")
    return out


def load_datasets(smoke: int):
    datasets, labels = {}, {}
    for prompt in PROMPTS:
        sd = ROOT / "data" / "splits" / prompt
        gens = sorted(set(f.stem.replace("test_", "")
                          for f in sd.glob("test_*.csv")
                          if "multiclass" not in f.stem))
        for g in gens:
            for split in SPLITS:
                fp = sd / f"{split}_{g}.csv"
                if not fp.exists():
                    continue
                texts, labs = [], []
                with open(fp) as fh:
                    for row in csv.DictReader(fh):
                        texts.append(row["text"])
                        labs.append(int(row["label"]))
                if smoke:
                    texts, labs = texts[:12] + texts[-12:], labs[:12] + labs[-12:]
                key = f"{prompt}|{g}|{split}"
                datasets[key] = texts
                labels[key] = labs
    return datasets, labels


@app.local_entrypoint()
def main(smoke: int = 0):
    datasets, labels = load_datasets(smoke)
    if smoke:
        datasets = {k: v for k, v in list(datasets.items())[:2]}
        labels = {k: labels[k] for k in datasets}
    print(f"{len(datasets)} datasets, {sum(len(v) for v in datasets.values())} texts")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fd_call = fastdetect_score.spawn(datasets)
    bn = binoculars_score.remote(datasets)
    json.dump({"labels": labels, "scores": bn, "config":
               "observer=falcon-7b performer=falcon-7b-instruct nll/xent"},
              open(OUT_DIR / ("binoculars_smoke.json" if smoke else "binoculars.json"), "w"))
    print("binoculars saved")
    fd = fd_call.get()
    json.dump({"labels": labels, "scores": fd, "config":
               "A neo2.7/neo2.7; B sampling=gpt-j-6B scoring=neo2.7 (analytic)"},
              open(OUT_DIR / ("fastdetect_smoke.json" if smoke else "fastdetect.json"), "w"))
    print("fastdetect saved")
