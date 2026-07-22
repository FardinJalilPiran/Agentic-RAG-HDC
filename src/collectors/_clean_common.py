"""
Shared cleaning logic for all paper sources.

Edit keywords HERE — they apply to arxiv, openalex, semantic, and ieee.
"""
import os
import json
from loguru import logger

from config import PAPERS_DIR


# ── Keywords (edit once, applies to all 4 sources) ───────────────────
STRONG_KEYWORDS = [
    "hyperdimensional computing",
    "hypervector",
    "vector symbolic architecture",
    "holographic reduced representation",
    "binary spatter code",
    "multiply-add-permute",
    "hdc encoding",
    "hd/vsa",
    "torchhd",
    "onlinehd",
]

WEAK_KEYWORDS = [
    "hyperdimensional",
    "associative memory",
    "binding operation",
    "bundling operation",
    "class hypervector",
    "random hypervector",
    "kanerva",
    "sparse distributed memory",
    "high-dimensional computing",
]


# ── Relevance check ──────────────────────────────────────────────────
def is_relevant(paper: dict) -> bool:
    """
    A paper is relevant if:
      - its title+abstract contains ANY strong keyword, OR
      - it contains at least 1 weak keyword.
    """
    abstract = (paper.get("abstract") or "").lower()
    title    = (paper.get("title") or "").lower()
    text     = title + " " + abstract

    if not text.strip():
        return False

    if any(kw in text for kw in STRONG_KEYWORDS):
        return True

    matches = sum(1 for kw in WEAK_KEYWORDS if kw in text)
    return matches >= 1


# ── Atomic I/O ───────────────────────────────────────────────────────
def _atomic_write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ── Main cleaner ─────────────────────────────────────────────────────
def clean_source(source_name: str) -> None:
    """
    Clean one source's raw JSON.

    Reads  data/papers/{source_name}_raw.json
    Writes data/papers/{source_name}_cleaned.json
    """
    raw_path     = os.path.join(PAPERS_DIR, f"{source_name}_raw.json")
    cleaned_path = os.path.join(PAPERS_DIR, f"{source_name}_cleaned.json")

    if not os.path.exists(raw_path):
        logger.error(f"{raw_path} not found. Run the collector first.")
        return

    try:
        with open(raw_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        logger.error(f"Could not load {raw_path}: {e}")
        return

    logger.info(f"[{source_name}] raw papers: {len(raw)}")

    if len(raw) == 0:
        logger.warning(
            f"[{source_name}] raw file is empty — "
            f"re-run the collector if this is unexpected."
        )
        # Still write an empty cleaned file so merge_collector.py works.
        _atomic_write_json(cleaned_path, [])
        return

    cleaned = [p for p in raw if is_relevant(p)]
    removed = len(raw) - len(cleaned)

    logger.info(f"[{source_name}] relevant kept : {len(cleaned)}")
    logger.info(f"[{source_name}] noise removed : {removed}")
    logger.info(
        f"[{source_name}] noise ratio  : {removed / len(raw) * 100:.1f}%"
    )

    _atomic_write_json(cleaned_path, cleaned)
    logger.success(
        f"[{source_name}] saved → {cleaned_path} ({len(cleaned)} papers)"
    )