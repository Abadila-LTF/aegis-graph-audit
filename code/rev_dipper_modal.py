"""
Revision (R5 3.3 / R3.4): DIPPER paraphrase attack on the primary test set.

Paraphrases the 300 AI rewrites of the llama-3.1-8b (rewrite-lf) test split
with DIPPER (kalpeshk2011/dipper-paraphraser-xxl, T5-11B), lexical diversity
60 / order diversity 60, 3-sentence windows with left context, per the
reference implementation. Human texts pass through unchanged.

Usage: modal run scripts/rev_dipper_modal.py
Writes data/external/dipper_attack/test_llama-3.1-8b_dipper.csv
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "external" / "dipper_attack"
GEN = "llama-3.1-8b"

app = modal.App("rev-dipper")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", "transformers==4.44.2", "pandas", "nltk",
                 "sentencepiece", "accelerate")
    .run_commands("python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\"")
    .env({"HF_HOME": "/hf"})
    .add_local_dir(str(ROOT / "data" / "external" / "ft_tasks" / GEN), remote_path="/task")
)
hf_cache = modal.Volume.from_name("rev-zeroshot-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="L40S", volumes={"/hf": hf_cache}, timeout=4 * 3600)
def paraphrase() -> dict:
    import nltk
    import pandas as pd
    import torch
    from transformers import T5Tokenizer, T5ForConditionalGeneration

    dev = "cuda"
    tok = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
    model = T5ForConditionalGeneration.from_pretrained(
        "kalpeshk2011/dipper-paraphraser-xxl", torch_dtype=torch.bfloat16).to(dev).eval()

    lex_code, order_code = 40, 40   # = diversity 60/60 per DIPPER convention

    def dipper(text):
        sents = nltk.sent_tokenize(" ".join(str(text).split()))
        out_text = ""
        for i in range(0, len(sents), 3):
            window = " ".join(sents[i:i+3])
            prefix = " ".join(out_text.split()[-100:])
            prompt = f"lexical = {lex_code}, order = {order_code} {prefix} <sent> {window} </sent>"
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(dev)
            with torch.no_grad():
                g = model.generate(**enc, do_sample=True, top_p=0.75, top_k=None,
                                   max_length=512)
            out_text += " " + tok.decode(g[0], skip_special_tokens=True)
        return out_text.strip()

    df = pd.read_csv("/task/test.csv")
    out_rows = []
    n_done = 0
    for _, row in df.iterrows():
        if row.label == 1:
            t = dipper(row.text)
            n_done += 1
            if n_done % 50 == 0:
                print(f"paraphrased {n_done}")
        else:
            t = row.text
        out_rows.append({"text": t, "label": row.label})
    print("total paraphrased:", n_done)
    return {"rows": out_rows}


@app.local_entrypoint()
def main():
    r = paraphrase.remote()
    OUT.mkdir(parents=True, exist_ok=True)
    import csv
    with open(OUT / f"test_{GEN}_dipper.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["text", "label"])
        w.writeheader()
        w.writerows(r["rows"])
    print("wrote", OUT / f"test_{GEN}_dipper.csv", len(r["rows"]), "rows")
