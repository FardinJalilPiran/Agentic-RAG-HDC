"""
Merge all per-source *_cleaned.json files into master_index.json.

Deduplicates across sources using (in priority order):
  1. arxiv_id
  2. doi
  3. semantic_id / openalex_id / ieee_id
  4. normalized title (last resort — catches preprint/published pairs)

The resulting master_index.json is the canonical paper list used by
every downstream step (downloader, extractors, chunker, embedder).

Incremental — safe to re-run. New papers merge in; existing ones stay.
"""
import os
import re
import json
from collections import Counter

from loguru import logger

from config import PAPERS_DIR, MASTER_INDEX

# ── Config ────────────────────────────────────────────────────────────
# All the *_cleaned.json files to merge, in order. Order matters only
# for which source gets credit when a paper appears in multiple sources
# (first-come wins via dedup).
SOURCE_NAMES = ["arxiv", "openalex", "ieee", "semantic"]
SOURCES = [
    os.path.join(PAPERS_DIR, f"{name}_cleaned.json")
    for name in SOURCE_NAMES
]


# ── Atomic I/O ───────────────────────────────────────────────────────
def load(path: str) -> list:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning(f"Could not load {path}: {e}")
        return []


def save(path: str, data: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ── Normalizers ──────────────────────────────────────────────────────
def normalize_title(title: str) -> str:
    if not title:
        return ""
    title = title.lower()
    title = re.sub(r"[^\w\s]", "", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip()


def get_arxiv_id(paper: dict) -> str:
    return (paper.get("arxiv_id") or paper.get("arxiv") or "").strip()


def get_doi(paper: dict) -> str:
    return (paper.get("doi") or "").strip().lower()


def normalize_paper(paper: dict) -> dict:
    """Standardize fields across all sources into a unified schema."""
    return {
        # ── Identifiers ───────────────────────────────────────────────
        "arxiv_id":    get_arxiv_id(paper),
        "doi":         get_doi(paper),
        "semantic_id": paper.get("semantic_id", ""),
        "openalex_id": paper.get("openalex_id", ""),
        "ieee_id":     paper.get("ieee_id", ""),

        # ── Metadata ──────────────────────────────────────────────────
        "title":       (paper.get("title") or "").strip(),
        "year":        paper.get("year"),
        "abstract":    (paper.get("abstract") or "").strip(),
        "authors":     paper.get("authors") or [],
        "venue":       (paper.get("venue") or "").strip(),
        "citations":   paper.get("citations") or 0,
        "categories":  paper.get("categories") or [],

        # ── Access ────────────────────────────────────────────────────
        "pdf_url":     (paper.get("pdf_url") or "").strip(),
        "source":      paper.get("source", "unknown"),
    }


# ── Main ─────────────────────────────────────────────────────────────
def main():
    master = load(MASTER_INDEX)

    # Build dedup lookup sets from existing master
    seen_arxiv  = {p["arxiv_id"]    for p in master if p.get("arxiv_id")}
    seen_doi    = {p["doi"]         for p in master if p.get("doi")}
    seen_sem    = {p["semantic_id"] for p in master if p.get("semantic_id")}
    seen_oa     = {p["openalex_id"] for p in master if p.get("openalex_id")}
    seen_ieee   = {p["ieee_id"]     for p in master if p.get("ieee_id")}
    seen_titles = {
        normalize_title(p["title"]) for p in master if p.get("title")
    }

    logger.info(f"Starting merge. Existing master: {len(master)} papers")

    source_counts   = {}
    skipped_no_body = 0

    for source_file in SOURCES:
        papers      = load(source_file)
        source_name = os.path.basename(source_file)
        added       = 0

        if not papers:
            logger.warning(
                f"  {source_name} is empty or missing — skipping."
            )
            source_counts[source_name] = 0
            continue

        logger.info(f"Processing {source_name}: {len(papers)} papers")

        for paper in papers:
            p = normalize_paper(paper)

            # ── Deduplication ─────────────────────────────────────────
            if p["arxiv_id"]    and p["arxiv_id"]    in seen_arxiv:  continue
            if p["doi"]         and p["doi"]         in seen_doi:    continue
            if p["semantic_id"] and p["semantic_id"] in seen_sem:    continue
            if p["openalex_id"] and p["openalex_id"] in seen_oa:     continue
            if p["ieee_id"]     and p["ieee_id"]     in seen_ieee:   continue

            title_norm = normalize_title(p["title"])
            if title_norm and title_norm in seen_titles:             continue

            # ── Skip papers with no title AND no abstract ─────────────
            if not p["title"] and not p["abstract"]:
                skipped_no_body += 1
                continue

            master.append(p)
            added += 1

            # Update lookup sets
            if p["arxiv_id"]:    seen_arxiv.add(p["arxiv_id"])
            if p["doi"]:         seen_doi.add(p["doi"])
            if p["semantic_id"]: seen_sem.add(p["semantic_id"])
            if p["openalex_id"]: seen_oa.add(p["openalex_id"])
            if p["ieee_id"]:     seen_ieee.add(p["ieee_id"])
            if title_norm:       seen_titles.add(title_norm)

        source_counts[source_name] = added
        logger.info(f"  Added {added} unique papers from {source_name}")

    save(MASTER_INDEX, master)

    # ── Summary ──────────────────────────────────────────────────────
    logger.success(f"\n{'=' * 50}")
    logger.success(f"Merge complete. Final master: {len(master)} unique papers")
    logger.success(f"{'=' * 50}")
    for source, count in source_counts.items():
        logger.success(f"  {source}: {count} new papers added")

    if skipped_no_body:
        logger.info(f"  Skipped (no title+abstract): {skipped_no_body}")

    # ── Year distribution ────────────────────────────────────────────
    years = Counter(str(p["year"]) for p in master if p.get("year"))
    logger.info("\nPapers by year (top 10):")
    for year, count in sorted(years.items(), reverse=True)[:10]:
        logger.info(f"  {year}: {count} papers")

    # ── Source distribution ──────────────────────────────────────────
    sources = Counter(p["source"] for p in master)
    logger.info("\nPapers by source:")
    for source, count in sources.most_common():
        logger.info(f"  {source}: {count} papers")

    # ── Coverage stats (useful for paper) ────────────────────────────
    n_with_pdf      = sum(1 for p in master if p.get("pdf_url"))
    n_with_abstract = sum(1 for p in master if p.get("abstract"))
    n_with_year     = sum(1 for p in master if p.get("year"))
    logger.info("\nCoverage:")
    logger.info(f"  Papers with pdf_url  : {n_with_pdf} / {len(master)}")
    logger.info(f"  Papers with abstract : {n_with_abstract} / {len(master)}")
    logger.info(f"  Papers with year     : {n_with_year} / {len(master)}")


if __name__ == "__main__":
    main()