"""
OpenAlex paper collector.

Output: data/papers/openalex_raw.json  (VLM-agnostic, shared)

Incremental — safe to re-run. Deduplicates via openalex_id.
"""
import os
import json
import time

import requests
from loguru import logger

from config import PAPERS_DIR, OPENALEX_EMAIL

# ── Config ────────────────────────────────────────────────────────────
OUT           = os.path.join(PAPERS_DIR, "openalex_raw.json")
BASE          = "https://api.openalex.org/works"
SLEEP         = 1
PER_PAGE      = 200
MAX_PER_QUERY = 2000
MAX_CONSECUTIVE_EMPTY_PAGES = 3

QUERIES = [
    "hyperdimensional computing",
    "vector symbolic architectures",
    "holographic reduced representations",
    "multiply-add-permute",
    "binary spatter codes",
    "fourier holographic reduced representations",
    "hypervector encoding",
    "HDC encoding",
    "HD/VSA",
    "sparse distributed memory",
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


# ── Parsers ──────────────────────────────────────────────────────────
def extract_abstract(inverted_index: dict) -> str:
    if not inverted_index:
        return ""
    words = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


def extract_pdf_url(work: dict) -> str:
    oa = work.get("open_access", {})
    if oa.get("oa_url"):
        return oa["oa_url"]
    loc = work.get("primary_location") or {}
    return loc.get("pdf_url") or ""


def extract_authors(work: dict) -> list:
    authors = []
    for a in work.get("authorships", []):
        name = a.get("author", {}).get("display_name", "")
        if name:
            authors.append(name)
    return authors


def extract_arxiv_id(work: dict) -> str:
    for loc in work.get("locations", []):
        url = loc.get("landing_page_url", "") or ""
        if "arxiv.org" in url:
            parts = url.rstrip("/").split("/")
            return parts[-1] if parts else ""
    ids   = work.get("ids", {})
    arxiv = ids.get("arxiv", "")
    if arxiv:
        return arxiv.split("/")[-1]
    return ""


# ── Fetch ────────────────────────────────────────────────────────────
def fetch_page(query: str, cursor: str, max_retries: int = 5) -> dict:
    """Fetch one page. Retries on 429 with cap on total attempts."""
    params = {
        "search":   query,
        "per_page": PER_PAGE,
        "cursor":   cursor,
        "select":   (
            "id,title,publication_year,authorships,"
            "abstract_inverted_index,open_access,"
            "primary_location,locations,ids,cited_by_count"
        ),
        "mailto":   OPENALEX_EMAIL,
    }

    for attempt in range(max_retries):
        r = requests.get(BASE, params=params, timeout=30)
        if r.status_code == 429:
            wait = 30 * (attempt + 1)
            logger.warning(f"  Rate limited. Sleeping {wait}s "
                           f"(attempt {attempt + 1}/{max_retries}).")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()

    raise RuntimeError(f"OpenAlex: {max_retries} rate-limit retries exceeded")


# ── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(PAPERS_DIR, exist_ok=True)

    if not OPENALEX_EMAIL:
        logger.warning("OPENALEX_EMAIL not set in .env — using anonymous rate limits.")

    papers = load()
    seen   = {p["openalex_id"] for p in papers if p.get("openalex_id")}
    logger.info(f"Resuming OpenAlex. Current unique papers: {len(seen)}")

    for q in QUERIES:
        logger.info(f"Query: {q}")
        cursor = "*"
        q_new  = 0
        consecutive_empty = 0

        while q_new < MAX_PER_QUERY:
            try:
                data    = fetch_page(q, cursor)
                results = data.get("results", [])

                if not results:
                    logger.info("  No more results.")
                    break

                new_in_batch = 0
                for work in results:
                    if q_new >= MAX_PER_QUERY:
                        break

                    oa_id = work.get("id", "")
                    if not oa_id or oa_id in seen:
                        continue

                    papers.append({
                        "openalex_id": oa_id,
                        "arxiv_id":    extract_arxiv_id(work),
                        "title":       work.get("title") or "",
                        "year":        work.get("publication_year"),
                        "abstract":    extract_abstract(
                                           work.get("abstract_inverted_index")
                                       ),
                        "authors":     extract_authors(work),
                        "citations":   work.get("cited_by_count", 0),
                        "pdf_url":     extract_pdf_url(work),
                        "source":      "openalex",
                    })
                    seen.add(oa_id)
                    q_new += 1
                    new_in_batch += 1

                save(papers)

                if new_in_batch == 0:
                    consecutive_empty += 1
                else:
                    consecutive_empty = 0

                next_cursor = data.get("meta", {}).get("next_cursor")
                logger.info(
                    f"  Fetched {len(results)} | "
                    f"new={q_new} | total={len(seen)}"
                )

                if consecutive_empty >= MAX_CONSECUTIVE_EMPTY_PAGES:
                    logger.info(
                        f"  {consecutive_empty} consecutive all-duplicate pages "
                        f"— query already exhausted."
                    )
                    break

                if not next_cursor:
                    logger.info("  No next cursor — query complete.")
                    break

                cursor = next_cursor
                time.sleep(SLEEP)

            except Exception as exc:
                logger.warning(f"  Error: {exc}. Retrying in 10s.")
                time.sleep(10)
                continue

        logger.info(f"  Query done. Collected {q_new} new papers.")

    logger.success(f"Done. Total unique OpenAlex papers: {len(papers)}")


if __name__ == "__main__":
    main()