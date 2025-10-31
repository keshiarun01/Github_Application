# include/transforms/issues_transform.py
from __future__ import annotations

import os
import re
import numpy as np
import pandas as pd
from typing import List

# ---------------------------------------------------
# Light setup for container safety (avoid OOM/thread bombs)
# ---------------------------------------------------
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from transformers import AutoTokenizer, AutoModel

# ===================================================
#  Model / Tokenizer  (lazy global load, thread-safe)
# ===================================================
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 80 MB vs 440 MB for BERT
_TOKENIZER = None
_MODEL = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(_MODEL_NAME, use_fast=True)
    return _TOKENIZER

def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = AutoModel.from_pretrained(_MODEL_NAME)
        _MODEL.eval()
        _MODEL.to(_DEVICE)
    return _MODEL


# ===================================================
#  Text cleaning utilities
# ===================================================
_URL_RE = re.compile(r"http[s]?://\S+")
_WS_RE = re.compile(r"\s+")

def _clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = _URL_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


# ===================================================
#  Embedding helpers
# ===================================================
def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

@torch.inference_mode()
def _embed_batch(texts: list[str], max_len: int = 128) -> np.ndarray:
    """Embed a small batch of texts into a [N, hidden] NumPy array."""
    tok = _get_tokenizer()
    model = _get_model()
    enc = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    enc = {k: v.to(_DEVICE) for k, v in enc.items()}
    out = model(**enc)
    pooled = _mean_pool(out.last_hidden_state, enc["attention_mask"])
    return pooled.cpu().numpy().astype(np.float32)


# ===================================================
#  Public API for DAG
# ===================================================
def transform(df: pd.DataFrame, text_batch_size: int = 16) -> pd.DataFrame:
    """
    Airflow-compatible transform:
      - Input:  DataFrame from Snowflake with columns like ['title','body','labels',...]
      - Output: DataFrame with added columns:
          * text (cleaned title+body)
          * labels_csv
          * n_tokens
          * has_body
          * embedding_bert (list[float], len≈384)
    """
    if df is None or df.empty:
        return pd.DataFrame(
            columns=list(df.columns if df is not None else [])
            + ["text", "labels_csv", "n_tokens", "has_body", "embedding_bert"]
        )

    # --- Normalize + clean ---
    def _labels_to_csv(x) -> str:
        if isinstance(x, (list, tuple)):
            return ",".join(map(str, x))
        if pd.isna(x):
            return ""
        return str(x)

    titles = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str).map(_clean_text)
    bodies = df.get("body", pd.Series([""] * len(df))).fillna("").astype(str).map(_clean_text)
    text = (titles + "\n\n" + bodies).str.strip()
    labels_csv = df.get("labels", pd.Series([""] * len(df))).map(_labels_to_csv)

    # --- Token count estimate ---
    tok = _get_tokenizer()
    def _count_tokens(t: str) -> int:
        return len(tok.encode(t, add_special_tokens=True)) if t else 0

    n_tokens = text.map(_count_tokens).astype(int)
    has_body = bodies.map(bool).astype(bool)

    # --- Batched embeddings ---
    texts = text.tolist()
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), text_batch_size):
        batch = texts[i : i + text_batch_size]
        try:
            vecs = _embed_batch(batch)  # [B, H]
        except RuntimeError as e:
            # Fallback in case of OOM or weird sequence
            print(f"[WARN] embedding batch failed at {i}: {e}")
            vecs = np.zeros((len(batch), 384), dtype=np.float32)
        embeddings.extend(vecs.tolist())

    # --- Assemble output ---
    out = df.copy()
    out["text"] = text
    out["labels_csv"] = labels_csv
    out["n_tokens"] = n_tokens
    out["has_body"] = has_body
    out["embedding_bert"] = embeddings
    return out
