"""
AEGIS-Multi specialist trainer — M2 (GAT + RoBERTa) ported for Ch5.

Trains a binary specialist (human vs. one model) on pre-split data,
evaluates with AUROC + FPR@95%TPR, and reports margin over surface baseline.

Follows protocol.md: 30 epochs, 3 seeds, source-ID splits, LaTeX-normalized
text, near-copy exclusion, surface-null pairing.

Usage:
    python scripts/train_specialist.py --model llama-3.1-8b --prompt rewrite-lf
    python scripts/train_specialist.py --model llama-3.1-8b --prompt rewrite-lf --seeds 42 123 2024
    python scripts/train_specialist.py --model llama-3.1-8b --prompt rewrite-lf --cache_graphs
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn import Linear, Dropout, LayerNorm, ModuleList
from torch_geometric.nn import GATConv, global_mean_pool, global_add_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve, f1_score, classification_report,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from transformers import AutoModel, AutoTokenizer
import spacy
from tqdm import tqdm
import hashlib

os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
CACHE_DIR = PROJECT_ROOT / "data" / "graph_cache"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "analysis" / "results"
EXCLUSION_DIR = PROJECT_ROOT / "data" / "exclusions"

HIDDEN_CHANNELS = 64
NUM_LAYERS = 3
NUM_EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
MAX_TOKENS = 256
K_NEIGHBORS = 8
PATIENCE = 5
CONTEXTUAL_MODEL = "roberta-base"

UNIVERSAL_POS_TAGS = [
    "ADJ", "ADP", "ADV", "AUX", "CONJ", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X", "SPACE",
]

SURFACE_FEATURES = ["word_count", "ttr", "mean_word_length", "stopword_ratio", "punctuation_density"]

STOPWORDS = set(
    "i me my myself we our ours ourselves you your yours yourself yourselves "
    "he him his himself she her hers herself it its itself they them their "
    "theirs themselves what which who whom this that these those am is are was "
    "were be been being have has had having do does did doing a an the and but "
    "if or because as until while of at by for with about against between "
    "through during before after above below to from up down in out on off "
    "over under again further then once here there when where why how all both "
    "each few more most other some such no nor not only own same so than too "
    "very s t can will just don should now d ll m o re ve y ain aren couldn "
    "didn doesn hadn hasn haven isn ma mightn mustn needn shan shouldn wasn "
    "weren won wouldn".split()
)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================== SURFACE BASELINE ====================

def extract_surface_features(text):
    import re
    text = str(text)
    words = text.lower().split()
    n_words = len(words) or 1
    chars = list(text)
    n_chars = len(chars) or 1
    unique_words = len(set(words))
    return {
        "word_count": n_words,
        "ttr": unique_words / n_words,
        "mean_word_length": sum(len(w) for w in words) / n_words,
        "stopword_ratio": sum(1 for w in words if w in STOPWORDS) / n_words,
        "punctuation_density": sum(1 for c in chars if c in '.,;:!?-()[]{}"\'/\\') / n_chars,
    }


def fpr_at_tpr(y_true, y_score, tpr_threshold=0.95):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(tpr, tpr_threshold)
    if idx >= len(fpr):
        return fpr[-1]
    return fpr[idx]


def surface_baseline(train_texts, train_labels, test_texts, test_labels):
    train_feats = [extract_surface_features(t) for t in train_texts]
    test_feats = [extract_surface_features(t) for t in test_texts]
    X_train = np.array([[f[k] for k in SURFACE_FEATURES] for f in train_feats])
    X_test = np.array([[f[k] for k in SURFACE_FEATURES] for f in test_feats])
    y_train = np.array(train_labels)
    y_test = np.array(test_labels)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "auroc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "fpr_at_95tpr": round(float(fpr_at_tpr(y_test, y_prob)), 4),
    }


EMBED_CACHE_DIR = PROJECT_ROOT / "data" / "embed_cache"
DISPLAY_NAMES = {"llama-3.3-70b-instruct": "llama-3.3-70b-rerun"}


def meanpool_baseline(train_texts, train_labels, test_texts, test_labels,
                      tokenizer, language_model, device, model_name, prompt,
                      batch_size=32):
    """Mean-pooled RoBERTa + LR baseline (protocol A2)."""
    cache_dir = EMBED_CACHE_DIR / prompt
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_cache = cache_dir / f"train_{model_name}.npy"
    test_cache = cache_dir / f"test_{model_name}.npy"

    def _encode(texts, cache_path):
        if cache_path.exists():
            emb = np.load(cache_path)
            if emb.shape[0] == len(texts):
                return emb
        all_emb = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=MAX_TOKENS,
            )
            with torch.no_grad():
                out = language_model(**{k: v.to(device) for k, v in inputs.items()})
                mask = inputs["attention_mask"].to(device).unsqueeze(-1)
                pooled = ((out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
            all_emb.append(pooled)
        emb = np.vstack(all_emb)
        np.save(cache_path, emb)
        return emb

    X_train = _encode(train_texts, train_cache)
    X_test = _encode(test_texts, test_cache)
    y_train = np.array(train_labels)
    y_test = np.array(test_labels)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    clf.fit(X_train, y_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "auroc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "fpr_at_95tpr": round(float(fpr_at_tpr(y_test, y_prob)), 4),
    }


# ==================== GRAPH DATASET ====================

class TextGraphDataset(Dataset):
    def __init__(self, dataframe, tokenizer, language_model, nlp, device,
                 max_tokens=MAX_TOKENS, cache_path=None, structure_only=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.language_model = language_model
        self.nlp = nlp
        self.device = device
        self.max_tokens = max_tokens
        self.pos_tag_map = {tag: i for i, tag in enumerate(UNIVERSAL_POS_TAGS)}
        self.cache_path = cache_path
        self.cached_graphs = None
        self.structure_only = structure_only

        if cache_path and Path(cache_path).exists():
            print(f"  Loading cached graphs from {cache_path}")
            self.cached_graphs = torch.load(cache_path, weights_only=False)
            if len(self.cached_graphs) != len(self.dataframe):
                print(f"  Cache size mismatch ({len(self.cached_graphs)} vs {len(self.dataframe)}), rebuilding")
                self.cached_graphs = None

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        if self.cached_graphs is not None:
            graph = self.cached_graphs[idx]
            if self.structure_only and graph.x.size(1) > 22:
                graph = Data(x=graph.x[:, 768:], edge_index=graph.edge_index,
                             edge_attr=graph.edge_attr, y=graph.y)
            return graph

        row = self.dataframe.iloc[idx]
        text = str(row["text"]).lower()
        doc = self.nlp(text[:10000])

        tokens, pos_tags, is_stop, is_punct = [], [], [], []
        for token in doc:
            tokens.append(token.text)
            pos_tags.append(token.pos_)
            is_stop.append(int(token.is_stop))
            is_punct.append(int(token.is_punct))
            if len(tokens) >= self.max_tokens:
                break

        if not tokens:
            tokens, pos_tags, is_stop, is_punct = ["<pad>"], ["X"], [0], [0]

        text_input = " ".join(tokens)
        inputs = self.tokenizer(
            text_input, return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_tokens,
        )

        with torch.no_grad():
            outputs = self.language_model(**{k: v.to(self.device) for k, v in inputs.items()})
            embeddings = outputs.last_hidden_state[0, :min(len(tokens) + 1, self.max_tokens)].cpu().numpy()
            if len(embeddings) > len(tokens):
                embeddings = embeddings[1:len(tokens) + 1]

        if len(embeddings) < len(tokens):
            padding = np.zeros((len(tokens) - len(embeddings), embeddings.shape[1]))
            embeddings = np.vstack([embeddings, padding])
        elif len(embeddings) > len(tokens):
            embeddings = embeddings[:len(tokens)]

        num_tokens = len(tokens)
        pos_encoding = np.zeros((num_tokens, len(UNIVERSAL_POS_TAGS)))
        for i, pos in enumerate(pos_tags):
            pos_encoding[i, self.pos_tag_map.get(pos, self.pos_tag_map["X"])] = 1

        position = np.arange(num_tokens).reshape(-1, 1) / num_tokens
        stop_punct = np.column_stack((np.array(is_stop), np.array(is_punct)))
        node_features = np.hstack([embeddings, pos_encoding, position, stop_punct])

        x, edge_index, edge_attr = self._build_knn_graph(node_features)

        if self.structure_only:
            x = x[:, 768:]

        if edge_index.size(1) == 0:
            dep_edges = []
            for tok in doc:
                if tok.i < len(tokens) and tok.head.i < len(tokens) and tok.i != tok.head.i:
                    dep_edges.extend([(tok.i, tok.head.i), (tok.head.i, tok.i)])
            if dep_edges:
                edge_index = torch.tensor(dep_edges, dtype=torch.long).t()
            edge_attr = torch.ones(edge_index.size(1), 1, dtype=torch.float)

        y = torch.tensor([row["label"]], dtype=torch.long)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)

    def _build_knn_graph(self, node_features, k=K_NEIGHBORS):
        num_nodes = len(node_features)
        if num_nodes <= 1:
            x = torch.tensor(node_features, dtype=torch.float)
            return x, torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1), dtype=torch.float)

        knn = NearestNeighbors(n_neighbors=min(k + 1, num_nodes))
        knn.fit(node_features)
        distances, indices = knn.kneighbors(node_features)

        rows, cols, weights = [], [], []
        for i, (neighbors, dist) in enumerate(zip(indices, distances)):
            for j, d in zip(neighbors[1:], dist[1:]):
                sim = 1.0 / (1.0 + d)
                rows.extend([i, j])
                cols.extend([j, i])
                weights.extend([sim, sim])

        if not rows:
            x = torch.tensor(node_features, dtype=torch.float)
            return x, torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1), dtype=torch.float)

        edge_index = torch.tensor([rows, cols], dtype=torch.long)
        edge_attr = torch.tensor(weights, dtype=torch.float).view(-1, 1)
        return torch.tensor(node_features, dtype=torch.float), edge_index, edge_attr

    def build_and_cache(self):
        if self.cached_graphs is not None:
            return
        print(f"  Building {len(self)} graphs...")
        graphs = []
        for i in tqdm(range(len(self)), desc="  Graphs"):
            graphs.append(self[i])
        self.cached_graphs = graphs
        if self.cache_path:
            Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(graphs, self.cache_path)
            print(f"  Cached to {self.cache_path}")


# ==================== MODEL ====================

class AEGIS_M2(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels=HIDDEN_CHANNELS,
                 num_layers=NUM_LAYERS, dropout_rate=0.3):
        super().__init__()
        self.input_proj = Linear(num_node_features, hidden_channels)
        self.gat_layers = ModuleList()
        self.layer_norms = ModuleList()

        for _ in range(num_layers):
            self.gat_layers.append(
                GATConv(hidden_channels, hidden_channels // 8, heads=8,
                        concat=True, dropout=dropout_rate,
                        add_self_loops=True, edge_dim=1)
            )
            self.layer_norms.append(LayerNorm(hidden_channels))

        self.lin1 = Linear(hidden_channels * 2, hidden_channels)
        self.dropout = Dropout(dropout_rate)
        self.lin2 = Linear(hidden_channels, 2)
        self.complexity_head = Linear(hidden_channels, 1)
        self.readability_head = Linear(hidden_channels, 3)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.input_proj(x)
        for i, (gat, ln) in enumerate(zip(self.gat_layers, self.layer_norms)):
            out = gat(x, edge_index, edge_attr=edge_attr)
            x = out + x if i > 0 else out
            x = F.elu(ln(x))
            if i < len(self.gat_layers) - 1:
                x = self.dropout(x)

        pooled = torch.cat([global_mean_pool(x, batch), global_add_pool(x, batch)], dim=1)
        h = F.relu(self.lin1(pooled))
        h = self.dropout(h)
        return self.lin2(h), self.complexity_head(h), self.readability_head(h)


# ==================== AUXILIARY LABELS ====================

def compute_complexity(text):
    words = str(text).lower().split()
    if not words:
        return 0.0
    unique = len(set(words)) / len(words)
    avg_len = sum(len(w) for w in words) / len(words)
    long_ratio = sum(1 for w in words if len(w) > 6) / len(words)
    return min(max(0.4 * unique + 0.3 * min(avg_len / 10, 1.0) + 0.3 * long_ratio, 0.0), 1.0)


def compute_readability(text):
    text = str(text).strip()
    if len(text) < 50:
        return 0
    sentences = text.split(". ")
    n_sent = len(sentences) or 1
    total_words = sum(len(s.split()) for s in sentences)
    total_chars = sum(sum(len(w) for w in s.split()) for s in sentences)
    if total_words == 0:
        return 0
    fk = 0.39 * (total_words / n_sent) + 11.8 * (total_chars / total_words) - 15.59
    return 0 if fk < 8 else (1 if fk < 12 else 2)


# ==================== TRAINING ====================

def train_epoch(model, loader, optimizer, criterions, device, texts_df):
    criterion, crit_complex, crit_read = criterions
    model.train()
    total_loss, correct, total = 0, 0, 0

    for batch_idx, data in enumerate(loader):
        data = data.to(device)
        optimizer.zero_grad()

        start_idx = batch_idx * loader.batch_size
        end_idx = min(start_idx + data.num_graphs, len(texts_df))
        batch_texts = texts_df.iloc[start_idx:end_idx]["text"].values

        read_labels = torch.tensor(
            [compute_readability(t) for t in batch_texts], dtype=torch.long
        ).to(device)
        comp_scores = torch.tensor(
            [[compute_complexity(t)] for t in batch_texts], dtype=torch.float
        ).to(device)

        n = data.y.size(0)
        if len(read_labels) > n:
            read_labels = read_labels[:n]
            comp_scores = comp_scores[:n]
        elif len(read_labels) < n:
            pad_r = torch.zeros(n - len(read_labels), dtype=torch.long, device=device)
            read_labels = torch.cat([read_labels, pad_r])
            pad_c = torch.zeros(n - len(comp_scores), 1, dtype=torch.float, device=device)
            comp_scores = torch.cat([comp_scores, pad_c])

        main_out, comp_out, read_out = model(data.x, data.edge_index, data.edge_attr, data.batch)

        loss = (criterion(main_out, data.y.view(-1))
                + 0.2 * crit_complex(comp_out, comp_scores)
                + 0.3 * crit_read(read_out, read_labels))
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.num_graphs
        correct += (main_out.argmax(1) == data.y.view(-1)).sum().item()
        total += data.y.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []

    for data in loader:
        data = data.to(device)
        main_out, _, _ = model(data.x, data.edge_index, data.edge_attr, data.batch)
        probs = F.softmax(main_out, dim=1)[:, 1]
        all_probs.extend(probs.cpu().tolist())
        all_labels.extend(data.y.view(-1).cpu().tolist())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "fpr_at_95tpr": round(float(fpr_at_tpr(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "y_true": y_true,
        "y_prob": y_prob,
    }


def train_one_seed(model_name, prompt, seed, device, tokenizer, language_model, nlp,
                   cache_graphs=False, exclusion_indices=None, structure_only=False):
    set_seed(seed)

    train_path = SPLITS_DIR / prompt / f"train_{model_name}.csv"
    val_path = SPLITS_DIR / prompt / f"val_{model_name}.csv"
    test_path = SPLITS_DIR / prompt / f"test_{model_name}.csv"

    for p in [train_path, val_path, test_path]:
        if not p.exists():
            print(f"  Missing: {p}")
            return None

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    if exclusion_indices:
        excluded = set(exclusion_indices)
        all_csv = PROJECT_ROOT / "data" / "processed" / prompt / "all.csv"
        if all_csv.exists():
            all_df = pd.read_csv(all_csv)
            excluded_model = all_df[
                (all_df["model"] == model_name) & (all_df["original_index"].isin(excluded))
            ]
            excluded_texts = set(excluded_model["text"].astype(str).values)

            before_train = len(train_df)
            before_val = len(val_df)
            before_test = len(test_df)
            train_df = train_df[~train_df["text"].astype(str).isin(excluded_texts)]
            val_df = val_df[~val_df["text"].astype(str).isin(excluded_texts)]
            test_df = test_df[~test_df["text"].astype(str).isin(excluded_texts)]
            dropped = (before_train - len(train_df)) + (before_val - len(val_df)) + (before_test - len(test_df))
            if dropped > 0:
                print(f"  Near-copy exclusion: dropped {dropped} rows")

    print(f"  Data: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    cache_base = CACHE_DIR / prompt
    train_cache = str(cache_base / f"train_{model_name}.pt") if cache_graphs else None
    val_cache = str(cache_base / f"val_{model_name}.pt") if cache_graphs else None
    test_cache = str(cache_base / f"test_{model_name}.pt") if cache_graphs else None

    train_dataset = TextGraphDataset(train_df, tokenizer, language_model, nlp, device,
                                     cache_path=train_cache, structure_only=structure_only)
    val_dataset = TextGraphDataset(val_df, tokenizer, language_model, nlp, device,
                                   cache_path=val_cache, structure_only=structure_only)
    test_dataset = TextGraphDataset(test_df, tokenizer, language_model, nlp, device,
                                    cache_path=test_cache, structure_only=structure_only)

    train_dataset.build_and_cache()
    val_dataset.build_and_cache()
    test_dataset.build_and_cache()

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    sample = next(iter(train_loader))
    num_features = sample.x.size(1)

    model = AEGIS_M2(num_features).to(device)

    y_train = train_df["label"].values
    class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    crit_complex = torch.nn.MSELoss()
    crit_read = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)

    best_val_auroc = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state = None

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer,
            (criterion, crit_complex, crit_read), device, train_df,
        )
        scheduler.step()

        val_result = evaluate(model, val_loader, device)
        val_auroc = val_result["auroc"]

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == NUM_EPOCHS or patience_counter == PATIENCE:
            print(f"    Epoch {epoch:02d}  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
                  f"val_auroc={val_auroc:.4f}  best={best_val_auroc:.4f}@{best_epoch}")

        if patience_counter >= PATIENCE:
            print(f"    Early stopping at epoch {epoch} (best={best_epoch})")
            break

    if best_state:
        model.load_state_dict(best_state)
        model = model.to(device)

    ckpt_dir = CHECKPOINT_DIR / prompt
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{model_name}_seed{seed}.pt"
    torch.save(best_state or model.state_dict(), ckpt_path)

    test_result = evaluate(model, test_loader, device)

    train_texts = train_df["text"].astype(str).tolist()
    train_labels = train_df["label"].tolist()
    test_texts = test_df["text"].astype(str).tolist()
    test_labels = test_df["label"].tolist()

    surface = surface_baseline(train_texts, train_labels, test_texts, test_labels)

    mp = meanpool_baseline(
        train_texts, train_labels, test_texts, test_labels,
        tokenizer, language_model, device, model_name, prompt,
    )

    delta_auroc = round(test_result["auroc"] - surface["auroc"], 4)
    delta_fpr = round(test_result["fpr_at_95tpr"] - surface["fpr_at_95tpr"], 4)
    delta_graph_auroc = round(test_result["auroc"] - mp["auroc"], 4)
    delta_graph_fpr = round(test_result["fpr_at_95tpr"] - mp["fpr_at_95tpr"], 4)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "aegis": {
            "accuracy": test_result["accuracy"],
            "auroc": test_result["auroc"],
            "fpr_at_95tpr": test_result["fpr_at_95tpr"],
            "f1": test_result["f1"],
        },
        "surface": surface,
        "meanpool": mp,
        "margin": {
            "delta_auroc": delta_auroc,
            "delta_fpr_at_95tpr": delta_fpr,
        },
        "margin_graph": {
            "delta_auroc": delta_graph_auroc,
            "delta_fpr_at_95tpr": delta_graph_fpr,
        },
        "checkpoint": str(ckpt_path),
    }


def main():
    parser = argparse.ArgumentParser(description="AEGIS-Multi specialist trainer")
    parser.add_argument("--model", required=True, help="Model name (e.g. llama-3.1-8b)")
    parser.add_argument("--prompt", default="rewrite-lf")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    parser.add_argument("--cache_graphs", action="store_true", help="Cache graph construction to disk")
    parser.add_argument("--no_exclusion", action="store_true", help="Skip near-copy exclusion")
    parser.add_argument("--structure_only", action="store_true",
                        help="E4 ablation: strip RoBERTa from node features, keep POS/position/flags only")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")
    print(f"Model: {args.model}, Prompt: {args.prompt}, Seeds: {args.seeds}")

    exclusion_indices = None
    if not args.no_exclusion:
        excl_path = EXCLUSION_DIR / f"{args.model}_near_copies.csv"
        if excl_path.exists():
            excl_df = pd.read_csv(excl_path)
            exclusion_indices = excl_df["original_index"].tolist()
            print(f"Near-copy exclusion: {len(exclusion_indices)} indices from {excl_path}")

    print(f"\nLoading {CONTEXTUAL_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(CONTEXTUAL_MODEL)
    language_model = AutoModel.from_pretrained(CONTEXTUAL_MODEL).to(device)

    print("Loading spaCy...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
        nlp = spacy.load("en_core_web_sm")

    all_seed_results = []

    for seed in args.seeds:
        print(f"\n{'='*60}")
        print(f"  Seed {seed}")
        print(f"{'='*60}")

        result = train_one_seed(
            args.model, args.prompt, seed, device,
            tokenizer, language_model, nlp,
            cache_graphs=args.cache_graphs,
            exclusion_indices=exclusion_indices,
            structure_only=args.structure_only,
        )
        if result:
            all_seed_results.append(result)
            print(f"\n  AEGIS:    AUROC={result['aegis']['auroc']:.4f}  "
                  f"FPR@95%={result['aegis']['fpr_at_95tpr']:.4f}  "
                  f"Acc={result['aegis']['accuracy']:.4f}")
            print(f"  Surface:  AUROC={result['surface']['auroc']:.4f}  "
                  f"FPR@95%={result['surface']['fpr_at_95tpr']:.4f}")
            print(f"  MeanPool: AUROC={result['meanpool']['auroc']:.4f}  "
                  f"FPR@95%={result['meanpool']['fpr_at_95tpr']:.4f}")
            print(f"  δ_surface: {result['margin']['delta_auroc']:+.4f}  "
                  f"δ_graph: {result['margin_graph']['delta_auroc']:+.4f}")

    if not all_seed_results:
        print("No results — check data paths.")
        return

    aegis_aurocs = [r["aegis"]["auroc"] for r in all_seed_results]
    aegis_fprs = [r["aegis"]["fpr_at_95tpr"] for r in all_seed_results]
    surface_aurocs = [r["surface"]["auroc"] for r in all_seed_results]
    meanpool_aurocs = [r["meanpool"]["auroc"] for r in all_seed_results]
    deltas = [r["margin"]["delta_auroc"] for r in all_seed_results]
    deltas_graph = [r["margin_graph"]["delta_auroc"] for r in all_seed_results]

    summary = {
        "model": args.model,
        "display_name": DISPLAY_NAMES.get(args.model, args.model),
        "prompt": args.prompt,
        "n_seeds": len(all_seed_results),
        "seeds": args.seeds,
        "aegis_auroc_mean": round(float(np.mean(aegis_aurocs)), 4),
        "aegis_auroc_std": round(float(np.std(aegis_aurocs)), 4),
        "aegis_fpr95_mean": round(float(np.mean(aegis_fprs)), 4),
        "aegis_fpr95_std": round(float(np.std(aegis_fprs)), 4),
        "surface_auroc_mean": round(float(np.mean(surface_aurocs)), 4),
        "meanpool_auroc_mean": round(float(np.mean(meanpool_aurocs)), 4),
        "delta_auroc_mean": round(float(np.mean(deltas)), 4),
        "delta_auroc_std": round(float(np.std(deltas)), 4),
        "delta_graph_auroc_mean": round(float(np.mean(deltas_graph)), 4),
        "delta_graph_auroc_std": round(float(np.std(deltas_graph)), 4),
        "per_seed": all_seed_results,
        "near_copies_excluded": len(exclusion_indices) if exclusion_indices else 0,
    }

    if args.structure_only:
        summary["ablation"] = "structure_only"

    is_deepseek = "deepseek" in args.model.lower()
    if is_deepseek:
        summary["caveat"] = "n=263 compliant pairs; directional only"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_structure_only" if args.structure_only else ""
    out_path = RESULTS_DIR / f"specialist_{args.model}_{args.prompt}{suffix}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  SUMMARY: {args.model}")
    print(f"{'='*60}")
    print(f"  AEGIS AUROC:    {summary['aegis_auroc_mean']:.4f} ± {summary['aegis_auroc_std']:.4f}")
    print(f"  AEGIS FPR@95%:  {summary['aegis_fpr95_mean']:.4f} ± {summary['aegis_fpr95_std']:.4f}")
    print(f"  Surface AUROC:  {summary['surface_auroc_mean']:.4f}")
    print(f"  MeanPool AUROC: {summary['meanpool_auroc_mean']:.4f}")
    print(f"  δ_surface:      {summary['delta_auroc_mean']:+.4f} ± {summary['delta_auroc_std']:.4f}")
    print(f"  δ_graph:        {summary['delta_graph_auroc_mean']:+.4f} ± {summary['delta_graph_auroc_std']:.4f}")
    if is_deepseek:
        print(f"  † deepseek caveat: {summary['caveat']}")
    print(f"\n  Results: {out_path}")
    print(f"  Checkpoints: {CHECKPOINT_DIR / args.prompt}/")


if __name__ == "__main__":
    main()
