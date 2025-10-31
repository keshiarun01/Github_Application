from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import requests
from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator, get_current_context
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from airflow.providers.snowflake.hooks.snowflake import SnowflakeHook
from snowflake.connector.pandas_tools import write_pandas

from include.issues_transform import transform

log = logging.getLogger(__name__)

# -----------------------
# Config (Variables)
# -----------------------
ISSUES_TABLE = Variable.get("SNOWFLAKE_TABLE", default_var="ISSUES")
S3_BUCKET    = Variable.get("S3_BUCKET")  # required
S3_PREFIX    = Variable.get("S3_PREFIX", default_var="github/issues")

SNOWFLAKE_DB     = Variable.get("SNOWFLAKE_DB", default_var=None)
SNOWFLAKE_SCHEMA = Variable.get("SNOWFLAKE_SCHEMA", default_var=None)

GITHUB_TOKEN = Variable.get("GITHUB_API_TOKEN", default_var=None)
# Default 5 popular repos; override with Airflow Variable GITHUB_REPOS (JSON string)
GITHUB_REPOS = json.loads(
    Variable.get(
        "GITHUB_REPOS",
        default_var='["mlflow/mlflow","numpy/numpy"]',
    )
)

# Local export dir (persist via docker volume if possible)
EXPORT_DIR = Path(os.getenv("AIRFLOW_EXPORT_DIR", "/opt/airflow/data/exports"))
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

API = "https://api.github.com"


# -----------------------
# Helpers: GitHub → DataFrame
# -----------------------
def _fetch_issues_for_repo(repo_full_name: str, state="all", per_page=100, max_pages=10) -> List[Dict[str, Any]]:
    """
    Pull GitHub issues (not PRs) with pagination.
    Increase max_pages to fetch more.
    """
    assert GITHUB_TOKEN, "GITHUB_API_TOKEN Airflow Variable not set."
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    items: List[Dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        r = requests.get(
            f"{API}/repos/{repo_full_name}/issues",
            params={"state": state, "per_page": per_page, "page": page},
            headers=headers,
            timeout=30,
        )
        # Handle simple secondary rate limit/backoff
        if r.status_code == 403 and "rate limit" in r.text.lower():
            log.warning("Hit secondary rate limit; sleeping 60s (repo=%s, page=%s)", repo_full_name, page)
            time.sleep(60)
            continue
        r.raise_for_status()
        batch = r.json()
        # Filter out PRs (GitHub returns PRs in the issues endpoint)
        only_issues = [x for x in batch if "pull_request" not in x]
        if not only_issues:
            break
        items.extend(only_issues)
    log.info("Fetched %s issues from %s", len(items), repo_full_name)
    return items


def _normalize_issues(issues: List[Dict[str, Any]], repo_full_name: str) -> pd.DataFrame:
    rows = []
    for x in issues:
        rows.append({
            "repo_full_name": repo_full_name,
            "issue_number":   x.get("number"),
            "issue_id":       x.get("id"),
            "title":          x.get("title") or "",
            "body":           x.get("body") or "",
            "state":          x.get("state") or "",
            "labels":         [l.get("name") for l in x.get("labels", [])],
            "author_login":   (x.get("user") or {}).get("login", ""),
            "created_at":     x.get("created_at"),
            "updated_at":     x.get("updated_at"),
            "url":            x.get("html_url"),
        })
    df = pd.DataFrame(rows, columns=[
        "repo_full_name","issue_number","issue_id","title","body","state",
        "labels","author_login","created_at","updated_at","url"
    ])
    # Normalize timestamps to proper tz-aware dtype (Snowflake TIMESTAMP_TZ friendly)
    if not df.empty:
        for col in ("created_at", "updated_at"):
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


# -----------------------
# Task: GitHub → Snowflake (UPSERT)
# -----------------------
def _collect_and_upsert_github_issues(**_):
    """
    For each repo in GITHUB_REPOS, fetch issues, normalize to a single DataFrame,
    then bulk-upload into Snowflake via temp table and MERGE into target.
    """
    assert isinstance(GITHUB_REPOS, list) and len(GITHUB_REPOS) > 0, "GITHUB_REPOS must be a non-empty list."
    assert SNOWFLAKE_DB and SNOWFLAKE_SCHEMA, "Set SNOWFLAKE_DB and SNOWFLAKE_SCHEMA Airflow Variables."
    full_table = f"{SNOWFLAKE_DB}.{SNOWFLAKE_SCHEMA}.{ISSUES_TABLE}".upper()
    log.info("Target table for upsert: %s", full_table)

    # -----------------------------
    # Fetch + normalize across repos
    # -----------------------------
    frames = []
    for repo in GITHUB_REPOS:
        issues = _fetch_issues_for_repo(repo, state="all", max_pages=5)
        df = _normalize_issues(issues, repo)
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    log.info("Total normalized issues across repos: %s", len(all_df))

    if all_df.empty:
        log.warning("No issues fetched; skip Snowflake merge.")
        return 0

    # -----------------------------
    # Upsert into Snowflake
    # -----------------------------
    hook = SnowflakeHook(snowflake_conn_id="snowflake_default")
    conn = hook.get_conn()
    cs = conn.cursor()
    stage_table = f"{ISSUES_TABLE}_STAGE_{int(time.time())}"

    try:
        # --- Safe session context logging (no CURRENT_TIMEZONE) ---
        try:
            ctx_rows = hook.get_records("""
                SELECT CURRENT_DATABASE(), CURRENT_SCHEMA(), CURRENT_ROLE(), CURRENT_WAREHOUSE(), CURRENT_TIMESTAMP()
            """)
            if ctx_rows:
                cd, cschema, cr, cw, cts = ctx_rows[0]
                log.info(
                    "Snowflake session → DB=%s SCHEMA=%s ROLE=%s WH=%s NOW=%s",
                    cd, cschema, cr, cw, cts
                )

            # Optionally log the TIMEZONE parameter
            tz_df = hook.get_pandas_df("SHOW PARAMETERS LIKE 'TIMEZONE'")
            if not tz_df.empty and 'value' in tz_df.columns:
                log.info("Snowflake session TIMEZONE=%s", tz_df.loc[0, 'value'])
        except Exception as e:
            log.warning("Skipped session-context logging: %s", e)

        # --- Create temporary stage table ---
        cs.execute(f"CREATE TEMPORARY TABLE {stage_table} LIKE {full_table}")

        # --- Bulk load with write_pandas ---
        success, nchunks, nrows, _ = write_pandas(conn, all_df, stage_table, quote_identifiers=False)
        log.info("write_pandas → success=%s chunks=%s rows=%s", success, nchunks, nrows)

        # --- Merge into target ---
        merge_sql = f"""
            MERGE INTO {full_table} t
            USING {stage_table} s
            ON t.repo_full_name = s.repo_full_name
               AND t.issue_number = s.issue_number
            WHEN MATCHED THEN UPDATE SET
              issue_id     = s.issue_id,
              title        = s.title,
              body         = s.body,
              state        = s.state,
              labels       = s.labels,
              author_login = s.author_login,
              created_at   = s.created_at,
              updated_at   = s.updated_at,
              url          = s.url
            WHEN NOT MATCHED THEN INSERT (
              repo_full_name, issue_number, issue_id, title, body, state, labels,
              author_login, created_at, updated_at, url
            ) VALUES (
              s.repo_full_name, s.issue_number, s.issue_id, s.title, s.body, s.state, s.labels,
              s.author_login, s.created_at, s.updated_at, s.url
            )
        """
        cs.execute(merge_sql)
        conn.commit()
        log.info("Merge committed into %s", full_table)
        return int(nrows)

    finally:
        try:
            cs.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


# -----------------------
# Task: Extract from Snowflake → Parquet
# -----------------------
def _extract_from_snowflake(**_):
    """
    Pull the raw issues table from Snowflake as a DataFrame.
    - Safe session context logging (no CURRENT_TIMEZONE()).
    - Single connection; set session to JSON + UTC (for consistency).
    - CAST timestamps to VARCHAR in SQL to avoid connector conversion bug.
    - Parse timestamps in pandas.
    - Write Parquet and return the path.
    """
    assert SNOWFLAKE_DB and SNOWFLAKE_SCHEMA, "Set SNOWFLAKE_DB and SNOWFLAKE_SCHEMA Airflow Variables."
    full_table = f"{SNOWFLAKE_DB}.{SNOWFLAKE_SCHEMA}.{ISSUES_TABLE}".upper()

    hook = SnowflakeHook(snowflake_conn_id="snowflake_default")
    conn = hook.get_conn()
    cs = conn.cursor()

    try:
        # --- Session context logging ---
        try:
            cs.execute("""
                SELECT CURRENT_DATABASE(), CURRENT_SCHEMA(), CURRENT_ROLE(), CURRENT_WAREHOUSE(), CURRENT_TIMESTAMP()
            """)
            cd, cschema, cr, cw, cts = cs.fetchone()
            log.info("Snowflake session → DB=%s SCHEMA=%s ROLE=%s WH=%s NOW=%s",
                     cd, cschema, cr, cw, cts)

            tz_df = pd.read_sql("SHOW PARAMETERS LIKE 'TIMEZONE'", conn)
            if not tz_df.empty and 'value' in tz_df.columns:
                log.info("Snowflake session TIMEZONE=%s", tz_df.loc[0, 'value'])
        except Exception as e:
            log.warning("Skipped session-context logging: %s", e)

        # --- Make this connection consistent (optional but nice) ---
        try:
            cs.execute("ALTER SESSION SET PYTHON_CONNECTOR_QUERY_RESULT_FORMAT='JSON'")
            cs.execute("ALTER SESSION SET TIMEZONE='UTC'")
            # Pin a timestamp output format in case anything slips through as string
            cs.execute("ALTER SESSION SET TIMESTAMP_OUTPUT_FORMAT='YYYY-MM-DD\"T\"HH24:MI:SS.FF6'")  # ISO-ish
            log.info("Adjusted session on active connection: result_format=JSON, timezone=UTC")
        except Exception as e:
            log.warning("Could not set session parameters (continuing): %s", e)

        log.info("Extracting from table: %s", full_table)

        # --- CAST tricky types to simple types ---
        #   - labels (ARRAY/VARIANT) -> JSON string
        #   - created_at/updated_at (TIMESTAMP_TZ/NTZ) -> VARCHAR (ISO), then parse in pandas
        sql = f"""
            SELECT
              repo_full_name,
              issue_number,
              issue_id,
              title,
              body,
              state,
              TO_JSON(labels)                                    AS labels,
              author_login,
              TO_VARCHAR(CAST(created_at AS TIMESTAMP_NTZ),
                         'YYYY-MM-DD\"T\"HH24:MI:SS.FF6')         AS created_at,
              TO_VARCHAR(CAST(updated_at AS TIMESTAMP_NTZ),
                         'YYYY-MM-DD\"T\"HH24:MI:SS.FF6')         AS updated_at,
              url
            FROM {full_table}
        """
        cs.execute(sql)
        rows = cs.fetchall()
        cols = [d[0] for d in cs.description]
        df = pd.DataFrame.from_records(rows, columns=cols)

        # --- Parse timestamps in pandas (treat NTZ as UTC for pipeline consistency) ---
        for col in ("created_at", "updated_at"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")

        # Optionally rehydrate labels JSON to Python list:
        # import json
        # if "labels" in df.columns:
        #     df["labels"] = df["labels"].apply(lambda s: json.loads(s) if isinstance(s, str) else [])

        # --- Log row count + preview ---
        row_count = len(df.index)
        log.info("Extracted %s rows from %s", row_count, full_table)
        if row_count > 0:
            log.info("Columns: %s", list(df.columns))
            log.info("Head(3):\n%s", df.head(3).to_string(index=False))
        else:
            log.warning("No rows returned from %s", full_table)

        # --- Persist to Parquet ---
        ctx = get_current_context()
        run_dt = ctx['data_interval_end'].strftime("%Y-%m-%d")
        raw_path = EXPORT_DIR / f"issues_raw_{run_dt}.parquet"
        df.to_parquet(raw_path, index=False)
        log.info("Wrote Parquet → %s", raw_path)

        return str(raw_path)

    finally:
        try:
            cs.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass

# -----------------------
# Task: Transform
# -----------------------
def _apply_transform(raw_path: str, **_):
    df = pd.read_parquet(raw_path)
    df_t = transform(df)

    if df_t is None or df_t.empty:
        raise ValueError("Transform returned empty DataFrame. Check your transform logic.")

    ctx = get_current_context()
    run_dt = ctx['data_interval_end'].strftime("%Y-%m-%d")
    out_path = EXPORT_DIR / f"issues_processed_{run_dt}.parquet"
    df_t.to_parquet(out_path, index=False)
    log.info("Wrote processed Parquet → %s", out_path)
    return str(out_path)


# -----------------------
# Task: Upload to S3
# -----------------------
def _upload_to_s3(processed_path: str, **_):
    """
    Upload processed Parquet to S3 with date partition:
    s3://{bucket}/{prefix}/dt=YYYY-MM-DD/issues.parquet
    """
    ctx = get_current_context()
    run_dt = ctx['data_interval_end'].strftime("%Y-%m-%d")
    key = f"{S3_PREFIX}/dt={run_dt}/issues.parquet"

    s3 = S3Hook(aws_conn_id="aws_default")
    s3.load_file(
        filename=processed_path,
        key=key,
        bucket_name=S3_BUCKET,
        replace=True
    )
    s3_uri = f"s3://{S3_BUCKET}/{key}"
    log.info("Uploaded to %s", s3_uri)
    return s3_uri


# -----------------------
# DAG
# -----------------------
default_args = {
    "owner": "aissueflow",
    "depends_on_past": False,
    "retries": 1,
}

with DAG(
    dag_id="etl_github_issues_to_s3",
    default_args=default_args,
    start_date=datetime(2025, 1, 1),
    schedule_interval="@daily",
    catchup=False,
    tags=["aissueflow", "github", "snowflake", "s3"],
) as dag:

    collect_task = PythonOperator(
        task_id="collect_github_issues",
        python_callable=_collect_and_upsert_github_issues,
    )

    extract_task = PythonOperator(
        task_id="extract_from_snowflake",
        python_callable=_extract_from_snowflake,
    )

    transform_task = PythonOperator(
        task_id="transform_issues",
        python_callable=_apply_transform,
        op_kwargs={"raw_path": "{{ ti.xcom_pull(task_ids='extract_from_snowflake') }}"},
    )

    upload_task = PythonOperator(
        task_id="upload_to_s3",
        python_callable=_upload_to_s3,
        op_kwargs={"processed_path": "{{ ti.xcom_pull(task_ids='transform_issues') }}"},
    )

    collect_task >> extract_task >> transform_task >> upload_task
