# embeddings_to_milvus_uppercase.py
from __future__ import annotations
import os, math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from airflow import DAG
from airflow.decorators import task
from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection, utility
)

# ---------- Helpers ----------
def cfg(name: str, default: str | None = None) -> str:
    v = os.getenv(name, default)
    if v is None:
        raise ValueError(f"Missing required env var: {name}")
    return v

S3_URI       = cfg("S3_URI", "s3://aissueflow/issues_clean/processed_issues.parquet")
MILVUS_URI   = cfg("MILVUS_URI", "http://milvus:19530")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")
COLLECTION   = os.getenv("COLLECTION_NAME", "ISSUES_EMBEDDINGS_V1")  # UPPERCASE
EMBED_MODEL  = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
BATCH_SIZE   = int(os.getenv("BATCH_SIZE", "512"))
DIM          = 384

def _connect_milvus():
    MILVUS_URI   = os.getenv("MILVUS_URI", "")
    MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")

    # If it's a Zilliz/HTTPS endpoint, use uri+token; else use address (gRPC).
    if MILVUS_URI.startswith("http://") or MILVUS_URI.startswith("https://"):
        connections.connect(alias="default", uri=MILVUS_URI, token=MILVUS_TOKEN)
    else:
        # e.g., "milvus:19530"
        connections.connect(alias="default", address=MILVUS_URI)


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / n

def _ensure_collection() -> Collection:
    # All field names UPPERCASE
    if utility.has_collection(COLLECTION):
        col = Collection(COLLECTION)
    else:
        fields = [
            FieldSchema(name="ISSUE_ID",   dtype=DataType.VARCHAR, is_primary=True, auto_id=False, max_length=128),
            FieldSchema(name="REPO",       dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="CREATED_AT", dtype=DataType.INT64),
            FieldSchema(name="LABELS",     dtype=DataType.VARCHAR, max_length=1024),
            FieldSchema(name="EMBEDDING",  dtype=DataType.FLOAT_VECTOR, dim=DIM),
        ]
        schema = CollectionSchema(fields=fields, description="GitHub issues embeddings (UPPERCASE)")
        col = Collection(name=COLLECTION, schema=schema)
        index_params = {"metric_type": "IP", "index_type": "HNSW", "params": {"M": 16, "efConstruction": 200}}
        col.create_index(field_name="EMBEDDING", index_params=index_params)
    return col

# ---------- DAG ----------
default_args = {"owner": "aissueflow", "retries": 0, "retry_delay": timedelta(minutes=5)}

with DAG(
    dag_id="embeddings_to_milvus_uppercase",
    default_args=default_args,
    start_date=datetime(2025, 10, 1),
    schedule_interval=None,
    catchup=False,
    tags=["aissueflow", "milvus", "embeddings", "uppercase"],
) as dag:

    @task
    def load_dataframe_from_s3() -> dict:
        df = pd.read_parquet(S3_URI)

        # Normalize all incoming column names to UPPERCASE
        df.columns = [c.upper() for c in df.columns]
        print(f"[embeddings_to_milvus] Loaded {len(df):,} rows from {S3_URI}")
        print("[embeddings_to_milvus] Incoming columns (UPPER):", sorted(df.columns.tolist())[:80])

        # Map required columns (UPPERCASE)
        # TITLE/BODY
        title_col = "TITLE" if "TITLE" in df.columns else None
        body_col  = None
        for cand in ["BODY", "TEXT", "CONTENT"]:
            if cand in df.columns:
                body_col = cand; break
        if title_col is None or body_col is None:
            raise ValueError("Need TITLE and one of BODY/TEXT/CONTENT (in any case).")

        # ISSUE_ID
        if "ISSUE_ID" in df.columns:
            issue_id = df["ISSUE_ID"].astype(str)
        elif "NODE_ID" in df.columns:
            issue_id = df["NODE_ID"].astype(str)
        elif "ID" in df.columns:
            issue_id = df["ID"].astype(str)
        elif "ISSUE_NUMBER" in df.columns:
            # REPO
            if "REPO" in df.columns:
                repo_series = df["REPO"].fillna("").astype(str)
            else:
                # try common repo fields
                repo_series = None
                for alt in ["REPO_FULL_NAME", "REPOSITORY", "FULL_NAME", "REPO_NAME"]:
                    if alt in df.columns:
                        repo_series = df[alt].astype(str); break
                if repo_series is None:
                    repo_series = pd.Series([""] * len(df))
            issue_id = (repo_series + "#" + df["ISSUE_NUMBER"].astype(str)).astype(str)
        else:
            # last resort from URL
            if "URL" in df.columns:
                url = df["URL"].astype(str)
                extracted = url.str.extract(r"github\.com/([^/]+/[^/]+)/issues/(\d+)", expand=True).agg("#".join, axis=1)
                issue_id = extracted.fillna(url)
            else:
                raise ValueError("Could not derive ISSUE_ID from any of ISSUE_ID/NODE_ID/ID/(REPO,ISSUE_NUMBER)/URL.")

        # REPO
        if "REPO" not in df.columns:
            for alt in ["REPO_FULL_NAME", "REPOSITORY", "FULL_NAME", "REPO_NAME"]:
                if alt in df.columns:
                    df["REPO"] = df[alt].astype(str); break
            else:
                df["REPO"] = ""

        # CREATED_AT to epoch seconds (INT64)
        created_col = None
        for c in ["CREATED_AT", "CREATEDAT", "CREATED", "ISSUE_CREATED_AT"]:
            if c in df.columns:
                created_col = c; break
        if created_col is None:
            df["CREATED_AT"] = 0
        else:
            df["CREATED_AT"] = (
                pd.to_datetime(df[created_col], errors="coerce", utc=True)
                  .astype("int64") // 10**9
            ).fillna(0).astype(np.int64)

        # LABELS (keep as is; stringify later)
        if "LABELS" not in df.columns:
            for alt in ["LABEL_NAMES", "LABEL", "TAGS"]:
                if alt in df.columns:
                    df["LABELS"] = df[alt]; break
            else:
                df["LABELS"] = ""

        # Coalesce text columns
        df["TITLE"] = df[title_col].fillna("").astype(str)
        df["BODY"]  = df[body_col].fillna("").astype(str)

        # Final normalized working set -> keep UPPERCASE names
        df_norm = df.assign(ISSUE_ID=issue_id.astype(str))[["ISSUE_ID","TITLE","BODY","REPO","CREATED_AT","LABELS"]]

        tmp_path = "/tmp/issues_clean_upper.parquet"
        df_norm.to_parquet(tmp_path, index=False)

        sample = {
            "ISSUE_ID": str(df_norm.iloc[0]["ISSUE_ID"]),
            "SAMPLE_QUERY": (df_norm.iloc[0]["TITLE"] + "\n\n" + df_norm.iloc[0]["BODY"])[:512]
        }
        return {"tmp_path": tmp_path, "rows": len(df_norm), "sample": sample}

    @task
    def create_collection(meta: dict) -> dict:
        _connect_milvus()
        col = _ensure_collection()
        col.load()
        return {"collection": col.name, **meta}

    @task
    def embed_and_insert(meta: dict) -> dict:
        from sentence_transformers import SentenceTransformer

        _connect_milvus()
        col = Collection(COLLECTION)

        df = pd.read_parquet(meta["tmp_path"])
        # Stringify LABELS if list-like
        labels = df["LABELS"].apply(lambda x: ",".join(x) if isinstance(x, (list, tuple)) else (x if isinstance(x, str) else ""))
        df = df.assign(LABELS=labels)

        def build_text(t: str, b: str, max_chars=6000) -> str:
            return ((t or "").strip() + "\n\n" + (b or "").strip())[:max_chars]

        texts = [build_text(t, b) for t, b in zip(df["TITLE"], df["BODY"])]

        model = SentenceTransformer(EMBED_MODEL)
        total = len(texts); steps = math.ceil(total / BATCH_SIZE)

        ids   = df["ISSUE_ID"].astype(str).tolist()
        repos = df["REPO"].astype(str).tolist()
        ts    = df["CREATED_AT"].fillna(0).astype(np.int64).tolist()
        labs  = df["LABELS"].astype(str).tolist()

        inserted = 0
        for i in range(steps):
            s, e = i * BATCH_SIZE, min((i + 1) * BATCH_SIZE, total)
            vecs = model.encode(texts[s:e], batch_size=min(64, BATCH_SIZE), show_progress_bar=False).astype(np.float32)
            vecs = _normalize_rows(vecs)

            batch = [ids[s:e], repos[s:e], ts[s:e], labs[s:e], vecs.tolist()]  # order matches schema
            col.insert(batch)
            inserted += (e - s)

        col.flush(); col.load()
        return {"inserted": inserted, "collection": col.name, "sample": meta["sample"]}

    @task
    def verify_search(info: dict) -> dict:
        from sentence_transformers import SentenceTransformer
        _connect_milvus()
        col = Collection(COLLECTION); col.load()

        model = SentenceTransformer(EMBED_MODEL)
        qvec = model.encode([info["sample"]["SAMPLE_QUERY"]]).astype(np.float32)
        qvec = _normalize_rows(qvec)

        res = col.search(
            data=qvec,
            anns_field="EMBEDDING",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=5,
            output_fields=["ISSUE_ID","REPO","LABELS"],
        )
        top = []
        for hits in res:
            for h in hits:
                top.append({
                    "score": float(h.distance),
                    "ISSUE_ID": h.entity.get("ISSUE_ID"),
                    "REPO": h.entity.get("REPO"),
                    "LABELS": h.entity.get("LABELS"),
                })
        print(f"[Milvus verify] Top-5: {top[:5]}")
        return {"ok": True, "top5": top[:5], "collection": COLLECTION, "inserted": info["inserted"]}

    verify_search(embed_and_insert(create_collection(load_dataframe_from_s3())))
