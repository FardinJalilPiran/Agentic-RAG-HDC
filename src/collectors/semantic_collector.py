"""
Semantic Scholar paper collector.

Output: data/papers/semantic_raw.json  (VLM-agnostic, shared)

Semantic Scholar has a hard offset cap of 1000 per query (enforced
server-side). Results above offset 1000 are unreachable regardless
of query. This is a known API limitation.
"""
import os
import json
import time

import requests
from loguru import logger

from config import PAPERS_DIR, SEMANTIC_SCHOLAR_API_KEY

# ── Config ────────────────────────────────────────────────────────────
OUT           = os.path.join(PAPERS_DIR, "semantic_raw.json")
BASE          = "https://api.semanticscholar.org/graph/v1"
FIELDS        = "title,year,venue,externalIds,url,openAccessPdf,abstract,authors,citationCount"
LIMIT         = 100
SLEEP         = 1
MAX_PER_QUERY = 1000    # Semantic Scholar server-side hard limit
MAX_OFFSET    = 1000
MAX_CONSECUTIVE_EMPTY_PAGES = 3

QUERIES = [
    '"hyperdimensional computing"',
    '"vector symbolic architectures"',
    '"holographic reduced representations"',
    '"multiply-add-permute"',
    '"binary spatter codes"',
    '"fourier holographic reduced representations"',
    '"hypervector encoding"',
    '"HDC encoding"',
    '"HD/VSA"',
    '"sparse distributed memory"',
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


# ── Fetch ────────────────────────────────────────────────────────────
def fetch(query: str, offset: int, max_retries: int = 5) -> dict:
    """Bounded retry on 429. Returns {} on known non-retryable errors."""
    headers = {}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY

    params = {
        "query":  query,
        "limit":  LIMIT,
        "offset": offset,
        "fields": FIELDS,
    }

    for attempt in range(max_retries):
        r = requests.get(
            f"{BASE}/paper/search",
            params=params,
            headers=headers,
            timeout=30,
        )

        if r.status_code == 429:
            wait = 30 * (attempt + 1)
            logger.warning(f"  Rate limited. Sleeping {wait}s "
                           f"(attempt {attempt + 1}/{max_retries}).")
            time.sleep(wait)
            continue

        if r.status_code == 400:
            logger.warning(
                f"  400 Bad Request at offset {offset} — Semantic Scholar "
                f"1000-result cap reached."
            )
            return {}

        if r.status_code == 403:
            logger.error("  403 Forbidden — check SEMANTIC_SCHOLAR_API_KEY.")
            return {}

        r.raise_for_status()
        return r.json()

    logger.warning(f"  {max_retries} rate-limit retries exceeded at offset {offset}.")
    return {}


# ── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(PAPERS_DIR, exist_ok=True)

    papers = load()
    seen   = {p["semantic_id"] for p in papers if p.get("semantic_id")}
    logger.info(f"Resuming Semantic Scholar. Current unique papers: {len(seen)}")

    if SEMANTIC_SCHOLAR_API_KEY:
        logger.info("API key found — using higher rate limits.")
    else:
        logger.warning("No API key — using public rate limits (slower).")

    for q in QUERIES:
        logger.info(f"Query: {q}")
        offset = 0
        q_new  = 0
        consecutive_empty = 0

        while q_new < MAX_PER_QUERY and offset < MAX_OFFSET:
            try:
                data = fetch(q, offset)

                if not data:
                    logger.info("  No data returned — moving to next query.")
                    break

                results = data.get("data", [])
                total   = data.get("total", 0)

                if not results:
                    logger.info(f"  No more results at offset {offset}.")
                    break

                new_in_batch = 0
                for p in results:
                    if q_new >= MAX_PER_QUERY:
                        break

                    pid = p.get("paperId")
                    if not pid or pid in seen:
                        continue

                    ext = p.get("externalIds") or {}
                    oa  = p.get("openAccessPdf") or {}
                    authors = [a.get("name", "") for a in p.get("authors", [])]

                    papers.append({
                        "semantic_id": pid,
                        "arxiv_id":    ext.get("ArXiv", ""),
                        "doi":         ext.get("DOI", ""),
                        "title":       p.get("title") or "",
                        "year":        p.get("year"),
                        "venue":       p.get("venue") or "",
                        "abstract":    p.get("abstract") or "",
                        "authors":     authors,
                        "citations":   p.get("citationCount", 0),
                        "pdf_url":     oa.get("url", ""),
                        "source":      "semantic",
                    })
                    seen.add(pid)
                    q_new += 1
                    new_in_batch += 1

                save(papers)

                if new_in_batch == 0:
                    consecutive_empty += 1
                else:
                    consecutive_empty = 0

                logger.info(
                    f"  Offset {offset} / {min(total, MAX_OFFSET)} | "
                    f"new={q_new} | total={len(seen)}"
                )

                if consecutive_empty >= MAX_CONSECUTIVE_EMPTY_PAGES:
                    logger.info(
                        f"  {consecutive_empty} consecutive all-duplicate pages "
                        f"— query already exhausted."
                    )
                    break

                if offset + LIMIT >= min(total, MAX_OFFSET):
                    logger.info("  Query complete.")
                    break

                offset += LIMIT
                time.sleep(SLEEP)

            except Exception as exc:
                logger.warning(f"  Error at offset {offset}: {exc}. Skipping.")
                offset += LIMIT
                time.sleep(SLEEP)
                continue

        logger.info(f"  Query done. Collected {q_new} new papers.")

    logger.success(f"Done. Total unique Semantic Scholar papers: {len(papers)}")


if __name__ == "__main__":
    main()