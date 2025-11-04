import os, time, requests, pandas as pd
from dotenv import load_dotenv
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas

load_dotenv()

GITHUB_TOKEN = os.environ["GITHUB_API_TOKEN"]

SF_USER     = os.environ["SNOWFLAKE_USER"]
SF_PASSWORD = os.environ["SNOWFLAKE_PASSWORD"]
SF_ACCOUNT  = os.environ["SNOWFLAKE_ACCOUNT"]
SF_DB       = os.environ["SNOWFLAKE_DATABASE"]
SF_SCHEMA   = os.environ["SNOWFLAKE_SCHEMA"]

API = "https://api.github.com"

def fetch_issues(repo_full_name: str, state="open", per_page=100, max_pages=10):
    """
    Pull GitHub issues (not PRs) with pagination.
    Increase max_pages to fetch more.
    """
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    items = []
    for page in range(1, max_pages + 1):
        r = requests.get(
            f"{API}/repos/{repo_full_name}/issues",
            params={"state": state, "per_page": per_page, "page": page},
            headers=headers,
            timeout=30,
        )
        if r.status_code == 403 and "rate limit" in r.text.lower():
            # simple backoff if you hit the secondary rate limit
            time.sleep(60)
            continue
        r.raise_for_status()
        batch = r.json()
        # Filter out PRs (GitHub returns PRs in the issues endpoint)
        only_issues = [x for x in batch if "pull_request" not in x]
        if not only_issues:
            break
        items.extend(only_issues)
    return items

def normalize(issues, repo_full_name: str) -> pd.DataFrame:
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
    return pd.DataFrame(rows, columns=[
        "repo_full_name","issue_number","issue_id","title","body","state",
        "labels","author_login","created_at","updated_at","url"
    ])

def connect_snowflake():
    return snowflake.connector.connect(
        user=SF_USER,
        password=SF_PASSWORD,
        account=SF_ACCOUNT,
        database=SF_DB,
        schema=SF_SCHEMA,
    )

def upsert_into_snowflake(df: pd.DataFrame, table="issues"):
    """
    Simple approach: load new rows with write_pandas to a temp table,
    then MERGE into the target to prevent duplicates by (repo_full_name, issue_number).
    For first runs, you can insert directly if you prefer.
    """
    if df.empty:
        return 0

    conn = connect_snowflake()
    cs = conn.cursor()
    try:
        # create temp stage table
        stage_table = f"{table}_STAGE_{int(time.time())}"
        cs.execute(f"""
            CREATE TEMPORARY TABLE {stage_table} LIKE {table}
        """)
        # bulk load with write_pandas
        success, nchunks, nrows, _ = write_pandas(conn, df, stage_table, quote_identifiers=False)

        # merge into target
        cs.execute(f"""
            MERGE INTO {table} t
            USING {stage_table} s
            ON t.repo_full_name = s.repo_full_name
               AND t.issue_number = s.issue_number
            WHEN MATCHED THEN UPDATE SET
              issue_id    = s.issue_id,
              title       = s.title,
              body        = s.body,
              state       = s.state,
              labels      = s.labels,
              author_login= s.author_login,
              created_at  = s.created_at,
              updated_at  = s.updated_at,
              url         = s.url
            WHEN NOT MATCHED THEN INSERT (
              repo_full_name, issue_number, issue_id, title, body, state, labels,
              author_login, created_at, updated_at, url
            ) VALUES (
              s.repo_full_name, s.issue_number, s.issue_id, s.title, s.body, s.state, s.labels,
              s.author_login, s.created_at, s.updated_at, s.url
            )
        """)
        conn.commit()
        return nrows
    finally:
        cs.close()
        conn.close()

if __name__ == "__main__":
    # Try a well-known repo first; you can change this to any "owner/name"
    repo = "mlflow/mlflow"    # e.g., "numpy/numpy", "pytorch/pytorch"
    issues = fetch_issues(repo, state="all", max_pages=5)
    df = normalize(issues, repo)
    count = upsert_into_snowflake(df)
    print(f"Upserted {count} rows into Snowflake for {repo}")
