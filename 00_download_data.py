"""Download the AIDev tables required by all ICONIP-revision scripts.

Saves parquet/jsonl files into ../../data/ relative to this script. Re-running
is safe: huggingface_hub skips already-downloaded files.

Required files for full reproduction:
    pull_request.parquet
    pr_reviews.parquet
    pr_review_comments_v2.parquet
    human_pull_request.parquet
    human_pr_reviews_crawled.jsonl

The first three are needed by every script; the last two are only needed by
05_figures.fig_calendar (the agent-vs-human approval comparison).
"""
from __future__ import annotations
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "hao-li/AIDev"
DEST = Path(__file__).resolve().parents[1].parent / "data"
DEST.mkdir(parents=True, exist_ok=True)

FILES = [
    "pull_request.parquet",
    "pr_reviews.parquet",
    "pr_review_comments_v2.parquet",
    "human_pull_request.parquet",
    "human_pr_reviews_crawled.jsonl",
]


def main() -> None:
    for f in FILES:
        target = DEST / f
        if target.exists():
            print(f"  ✓ {f} already present")
            continue
        print(f"  ↓ {f} ...")
        hf_hub_download(repo_id=REPO, filename=f, repo_type="dataset", local_dir=str(DEST))
    print(f"\nAll AIDev files in {DEST}")


if __name__ == "__main__":
    main()
