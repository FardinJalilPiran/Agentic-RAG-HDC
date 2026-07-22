"""
ArXiv paper collector.

Output: data/papers/arxiv_raw.json  (VLM-agnostic, shared)

Incremental — safe to re-run. Papers already in the raw JSON are
skipped via version-stripped arxiv_id.
"""
import os
import json
import time

import requests
import feedparser
from tenacity import retry, stop_after_attempt, wait_exponential
from loguru import logger

from config import PAPERS_DIR

# ── Config ────────────────────────────────────────────────────────────
OUT           = os.path.join(PAPERS_DIR, "arxiv_raw.json")
BASE          = "https://export.arxiv.org/api/query"
BATCH         = 100
SLEEP         = 5
MAX_PER_QUERY = 2000

# Stop a query early if this many consecutive pages contain only duplicates
# (prevents re-scanning thousands of records when the corpus hasn't grown)
MAX_CONSECUTIVE_EMPTY_PAGES = 3

QUERIES = [
    'all:"hyperdimensional computing"',
    'all:"vector symbolic architectures"',
    'all:"holographic reduced representations"',
    'all:"multiply-add-permute"',
    'all:"binary spatter codes"',
    'all:"fourier holographic reduced representations"',
    'all:"hypervector encoding"',
    'all:"HDC encoding"',
    'all:"HD/VSA"',
    'all:"sparse distributed memory"',
]


# ── Atomic I/O ───────────────────────────────────────────────────────
def load() -> list:
    if not os.path.exists(OUT):
        return []
    try:
        with open(OUT, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning(f"Could not load existing file: {e}")
        return []


def save(data: list) -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, OUT)


# ── Helpers ──────────────────────────────────────────────────────────
def strip_version(arxiv_id: str) -> str:
    """2103.12345v1 -> 2103.12345"""
    parts = arxiv_id.split("v")
    if len(parts) >= 2 and parts[-1].isdigit():
        return "v".join(parts[:-1])
    return arxiv_id


def extract_authors(entry) -> list:
    return [a.get("name", "") for a in getattr(entry, "authors", [])]


def extract_categories(entry) -> list:
    tags = getattr(entry, "tags", [])
    return [
        t.get("term", "")
        for t in tags
        if t.get("scheme", "").startswith("http://arxiv.org")
    ]


# ── Fetch ────────────────────────────────────────────────────────────
@retry(stop=stop_after_attempt(5), wait=wait_exponential(min=10, max=60))
def fetch(q: str, start: int):
    params = {
        "search_query": q,
        "start":        start,
        "max_results":  BATCH,
        "sortBy":       "submittedDate",
        "sortOrder":    "descending",
    }
    r = requests.get(BASE, params=params, timeout=60)
    r.raise_for_status()
    feed = feedparser.parse(r.text)
    if feed.get("bozo") and not feed.entries:
        raise ValueError(f"Malformed feed for query '{q}' at start={start}")
    return feed


# ── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(PAPERS_DIR, exist_ok=True)

    papers = load()
    seen   = {strip_version(p["arxiv_id"]) for p in papers if p.get("arxiv_id")}
    logger.info(f"Resuming ArXiv. Current unique papers: {len(seen)}")

    for q in QUERIES:
        logger.info(f"Query: {q}")
        start = 0
        q_new = 0
        consecutive_empty = 0

        while q_new < MAX_PER_QUERY:
            try:
                feed     = fetch(q, start)
                returned = len(feed.entries)

                if not feed.entries:
                    logger.info(f"  No more entries at offset {start}.")
                    break

                new_in_batch = 0
                for e in feed.entries:
                    if q_new >= MAX_PER_QUERY:
                        break

                    raw_id   = e.id.split("/")[-1]
                    arxiv_id = strip_version(raw_id)

                    if arxiv_id in seen:
                        continue

                    papers.append({
                        "arxiv_id":   arxiv_id,
                        "title":      e.title.replace("\n", " ").strip(),
                        "year":       e.published[:4],
                        "abstract":   e.summary.replace("\n", " ").strip(),
                        "authors":    extract_authors(e),
                        "categories": extract_categories(e),
                        "pdf_url":    f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                        "source":     "arxiv",
                    })
                    seen.add(arxiv_id)
                    q_new += 1
                    new_in_batch += 1

                save(papers)

                # Track pages that added nothing — exit early on re-runs
                if new_in_batch == 0:
                    consecutive_empty += 1
                else:
                    consecutive_empty = 0

                logger.info(
                    f"  Offset {start:4d} | batch={returned} | "
                    f"new={q_new} | total={len(seen)}"
                )

                if consecutive_empty >= MAX_CONSECUTIVE_EMPTY_PAGES:
                    logger.info(
                        f"  {consecutive_empty} consecutive all-duplicate pages "
                        f"— query already exhausted."
                    )
                    break

                if returned < BATCH:
                    logger.info("  Partial batch — end of results.")
                    break

                start += BATCH
                time.sleep(SLEEP)

            except Exception as exc:
                logger.warning(f"  Error at offset {start}: {exc}. Skipping.")
                start += BATCH
                time.sleep(SLEEP)
                continue

        logger.info(f"  Query done. Collected {q_new} new papers.")

    logger.success(f"Done. Total unique ArXiv papers: {len(papers)}")


if __name__ == "__main__":
    main()