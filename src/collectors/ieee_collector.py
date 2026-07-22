"""
IEEE Xplore paper collector.

Output: data/papers/ieee_raw.json  (VLM-agnostic, shared)

TRIMMED CONFIGURATION:
  The full 9-query × 2000-record sweep exhausts IEEE's daily quota and
  returns <20 unique papers after deduplication against arXiv/OpenAlex/
  Semantic Scholar (those sources already index most IEEE venues).

  This trimmed version uses 4 focused abstract queries capped at 500
  records each (~2000 total requests), which comfortably fits the
  daily quota and captures the IEEE-exclusive hardware papers
  (DAC/ISSCC/CICC) that are the real reason to query IEEE at all.

Requires IEEE_API_KEY in .env. If you hit 403 (quota exhausted),
wait 24h and re-run.
"""
import os
import json
import time

import requests
from loguru import logger

from config import PAPERS_DIR, IEEE_API_KEY

# ── Config ────────────────────────────────────────────────────────────
OUT           = os.path.join(PAPERS_DIR, "ieee_raw.json")
BASE          = "https://ieeexploreapi.ieee.org/api/v1/search/articles"
SLEEP         = 3
MAX_RECORDS   = 200
MAX_PER_QUERY = 500   # trimmed from 2000 — see module docstring

# Pre-filter keywords checked on raw API output BEFORE relevance cleaning.
# (Real relevance cleaning is in clean_ieee.py with a broader keyword set.)
PREFILTER_KEYWORDS = [
    "hyperdimensional", "hypervector", "vector symbolic",
    "holographic reduced", "hdc", "vsa", "binary spatter",
]

# 4 abstract-focused queries. Title and index_terms searches mostly
# duplicate the abstract results while burning quota, so we dropped them.
FIELD_QUERIES = [
    ("abstract",      "hyperdimensional computing"),
    ("abstract",      "vector symbolic architectures"),
    ("abstract",      "hypervector"),
    ("article_title", "hyperdimensional"),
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
    if not data:
        logger.warning("Skipping save — data is empty.")
        return

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        if os.path.getsize(tmp) > 10:
            os.replace(tmp, OUT)
            logger.debug(f"Saved {len(data)} papers")
        else:
            logger.warning("Temp file suspiciously small — skipping replace.")
            os.remove(tmp)
    except Exception as e:
        logger.error(f"Save failed: {e}")


# ── Fetch ────────────────────────────────────────────────────────────
def fetch(field: str, query: str, start: int, max_retries: int = 3) -> dict:
    """Bounded retry on 429. Non-retryable errors return {}."""
    params = {
        "apikey":       IEEE_API_KEY,
        "max_records":  MAX_RECORDS,
        "start_record": start,
        "sort_field":   "article_number",
        "sort_order":   "desc",
    }
    params[field] = query

    # Tell IEEE to include abstracts in the response — but only when the
    # search field is NOT "abstract" (avoids clobbering the query).
    if field != "abstract":
        params["abstract"] = "Y"

    for attempt in range(max_retries):
        r = requests.get(BASE, params=params, timeout=30)

        if r.status_code == 429:
            wait = 60 * (attempt + 1)
            logger.warning(
                f"  Rate limited. Sleeping {wait}s "
                f"(attempt {attempt + 1}/{max_retries})."
            )
            time.sleep(wait)
            continue

        if r.status_code == 403:
            logger.error(
                "  403 Forbidden — daily quota exhausted or key/field unsupported. "
                "Wait 24h and retry."
            )
            return {}

        if r.status_code != 200:
            logger.warning(f"  HTTP {r.status_code} — skipping batch.")
            return {}

        try:
            return r.json()
        except Exception as e:
            logger.warning(f"  JSON decode error: {e}")
            return {}

    logger.warning(f"  {max_retries} rate-limit retries exceeded.")
    return {}


# ── Parse articles ───────────────────────────────────────────────────
def parse_articles(
    articles:      list,
    seen:          set,
    papers:        list,
    q_new:         int,
    max_per_query: int,
) -> int:
    for a in articles:
        if q_new >= max_per_query:
            break

        ieee_id = str(a.get("article_number", ""))
        if not ieee_id or ieee_id in seen:
            continue

        title    = a.get("title", "").strip()
        abstract = a.get("abstract", "").strip()

        # Lightweight pre-filter (the real cleaning is in clean_ieee.py)
        text = (title + " " + abstract).lower()
        if not any(kw in text for kw in PREFILTER_KEYWORDS):
            continue

        authors_data = a.get("authors", {}).get("authors", [])
        authors = [auth.get("full_name", "") for auth in authors_data]

        papers.append({
            "ieee_id":   ieee_id,
            "title":     title,
            "year":      str(a.get("publication_year", "")),
            "abstract":  abstract,
            "authors":   authors,
            "doi":       a.get("doi", ""),
            "pdf_url":   a.get("pdf_url", "") or "",
            "venue":     a.get("publication_title", ""),
            "citations": a.get("citing_paper_count", 0),
            "source":    "ieee",
        })
        seen.add(ieee_id)
        q_new += 1

    return q_new


# ── Main ─────────────────────────────────────────────────────────────
def main():
    if not IEEE_API_KEY:
        logger.error("IEEE_API_KEY not found in .env — aborting.")
        return

    os.makedirs(PAPERS_DIR, exist_ok=True)

    papers = load()
    seen   = {p["ieee_id"] for p in papers if p.get("ieee_id")}
    logger.info(f"Resuming IEEE. Current unique papers: {len(seen)}")
    logger.info(
        f"Running {len(FIELD_QUERIES)} queries × {MAX_PER_QUERY} records max "
        f"(~{len(FIELD_QUERIES) * MAX_PER_QUERY} total requests)"
    )

    for field, query in FIELD_QUERIES:
        logger.info(f"Field={field} | Query={query}")
        start = 1
        q_new = 0

        # First fetch — also tells us the total count
        data  = fetch(field, query, 1)
        total = data.get("total_records", 0)
        logger.info(f"  Total available: {total}")

        if total == 0:
            logger.info("  No results — skipping.")
            continue

        # If the API already returned a 403, don't keep hammering
        if not data:
            logger.error("  Quota exhausted — stopping IEEE collection.")
            break

        # Process first batch
        articles = data.get("articles", [])
        q_new    = parse_articles(articles, seen, papers, q_new, MAX_PER_QUERY)
        save(papers)
        logger.info(f"  First batch done. new={q_new} | total={len(seen)}")

        if start + MAX_RECORDS > total or q_new >= MAX_PER_QUERY:
            logger.info("  Query complete.")
            continue

        start += MAX_RECORDS

        while q_new < MAX_PER_QUERY:
            try:
                data     = fetch(field, query, start)
                if not data:
                    logger.warning("  Empty response — stopping this query.")
                    break

                articles = data.get("articles", [])
                total    = data.get("total_records", total)

                if not articles:
                    logger.info(f"  No articles at offset {start}.")
                    break

                q_new = parse_articles(articles, seen, papers, q_new, MAX_PER_QUERY)
                save(papers)

                logger.info(
                    f"  Offset {start} / {total} | "
                    f"new={q_new} | total={len(seen)}"
                )

                if start + MAX_RECORDS > total:
                    logger.info("  All records fetched for this query.")
                    break

                start += MAX_RECORDS
                time.sleep(SLEEP)

            except Exception as exc:
                logger.warning(f"  Error at offset {start}: {exc}. Skipping.")
                start += MAX_RECORDS
                time.sleep(SLEEP)
                continue

        logger.info(f"  Query done. Collected {q_new} new papers.")

    logger.success(f"Done. Total unique IEEE papers: {len(papers)}")

    if os.path.exists(OUT):
        verify = json.load(open(OUT, encoding="utf-8"))
        logger.success(f"Verified: {len(verify)} papers in file")


if __name__ == "__main__":
    main()