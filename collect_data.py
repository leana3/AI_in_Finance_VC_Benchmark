"""
YCBatch Benchmark — Data Collection Script (Fixed)
===================================================
Uses the yc-oss public API (https://github.com/yc-oss/api)
which is updated daily and requires no authentication.

Run:
    pip install requests pandas tqdm
    python collect_data.py

Output: ycbatch_dataset.csv
"""

import requests
import pandas as pd
from tqdm import tqdm
import time

# ── CONFIG ────────────────────────────────────────────────────────────────────

TARGET_BATCHES = ["w19", "s19", "w20", "s20", "w21", "s21", "w22", "s22"]
BASE_URL = "https://yc-oss.github.io/api/batches/{batch}.json"

# ── FETCH ─────────────────────────────────────────────────────────────────────

def fetch_batch(batch: str) -> list:
    url = BASE_URL.format(batch=batch)
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  Could not fetch batch {batch}: {e}")
        return []

# ── PARSE ─────────────────────────────────────────────────────────────────────

def parse_company(c: dict, batch: str) -> dict:
    status = c.get("status", "")
    is_top = c.get("top_company", False) or status in {"Public", "Acquired"}
    return {
        "id":            c.get("id", ""),
        "name":          c.get("name", ""),
        "batch":         batch.upper(),
        "description":   c.get("one_liner", ""),
        "long_desc":     (c.get("long_description") or "")[:400],
        "industry":      ", ".join(c.get("industries", [])),
        "tags":          ", ".join(c.get("tags", [])),
        "team_size":     c.get("team_size", ""),
        "country":       c.get("country", ""),
        "stage":         c.get("stage", ""),
        "status":        status,
        "website":       c.get("website", ""),
        "top_performer": int(is_top),
    }

# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    all_rows = []
    for batch in tqdm(TARGET_BATCHES, desc="Fetching batches"):
        companies = fetch_batch(batch)
        for c in companies:
            all_rows.append(parse_company(c, batch))
        time.sleep(0.2)

    if not all_rows:
        print("No data fetched. Check your internet connection.")
        return

    df = pd.DataFrame(all_rows)
    print(f"\nFetched {len(df)} companies across {len(TARGET_BATCHES)} batches.\n")
    print("Per-batch summary:")
    summary = df.groupby("batch")["top_performer"].agg(total="count", top_performers="sum")
    summary["positive_rate"] = (summary["top_performers"] / summary["total"]).round(3)
    print(summary.to_string())
    df.to_csv("ycbatch_dataset.csv", index=False)
    print(f"\nSaved to ycbatch_dataset.csv")
    print(f"Overall positive rate: {df['top_performer'].mean():.1%}")

if __name__ == "__main__":
    main()