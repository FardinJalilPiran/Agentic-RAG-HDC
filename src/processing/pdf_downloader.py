"""
Download PDFs listed in master_index.json.

VLM-agnostic (shared). Outputs one PDF per paper into data/pdfs/.

Incremental: skips if PDF already exists and is a valid PDF.
Tracks `pdf_downloaded` flag in master_index for visibility.
"""
import os
import json
import time

import requests
from tqdm import tqdm
from loguru import logger

from config import PDF_DIR, MASTER_INDEX

# ── Config ────────────────────────────────────────────────────────────
SLEEP       = 2
TIMEOUT     = 60
MIN_PDF_SIZE_BYTES = 1024
MAX_RETRIES = 3

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


# ── Atomic master write ──────────────────────────────────────────────
def _atomic_write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_master() -> list:
    with open(MASTER_INDEX, "r", encoding="utf-8") as f:
        return json.load(f)


def save_master(papers: list) -> None:
    _atomic_write_json(MASTER_INDEX, papers)


# ── Filename ─────────────────────────────────────────────────────────
def make_filename(paper: dict) -> str:
    identifier = (
        paper.get("arxiv_id")    or
        paper.get("doi")         or
        paper.get("semantic_id") or
        paper.get("openalex_id") or
        paper.get("ieee_id")     or
        ""
    )
    if not identifier:
        return ""
    for ch in '/\\:?*"<>|':
        identifier = identifier.replace(ch, "_")
    return f"{identifier}.pdf"


# ── Download with retry ──────────────────────────────────────────────
def download(url: str, out_path: str) -> tuple[bool, str]:
    """Returns (ok, reason). Streams to disk, verifies PDF magic bytes."""
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(
                url,
                headers = HEADERS,
                timeout = TIMEOUT,
                stream  = True,
            )

            if r.status_code == 404:
                return False, f"404 not found"
            if r.status_code == 403:
                return False, f"403 forbidden"
            if r.status_code != 200:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                return False, f"HTTP {r.status_code}"

            # Stream to a temp file, verify PDF magic, then atomic rename
            tmp_path = out_path + ".part"
            with open(tmp_path, "wb") as f:
                first_chunk = next(r.iter_content(chunk_size=8192), b"")
                if not first_chunk.startswith(b"%PDF"):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                    return False, "not a PDF (missing %PDF header)"
                f.write(first_chunk)
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            os.replace(tmp_path, out_path)
            return True, "ok"

        except requests.exceptions.Timeout:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            return False, "timeout"
        except Exception as exc:
            return False, f"error: {exc}"

    return False, "max retries exceeded"


# ── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(PDF_DIR, exist_ok=True)

    if not os.path.exists(MASTER_INDEX):
        logger.error("Master index not found. Run merge_collector.py first.")
        return

    papers = load_master()
    total   = len(papers)
    success = 0
    skipped = 0
    failed  = 0

    logger.info(f"PDF download: {total} papers → {PDF_DIR}")

    for i, paper in enumerate(tqdm(papers, desc="Downloading PDFs")):
        url      = (paper.get("pdf_url") or "").strip()
        filename = make_filename(paper)

        if not url or not filename:
            skipped += 1
            continue

        out_path = os.path.join(PDF_DIR, filename)

        # Skip if already present and valid size
        if (
            os.path.exists(out_path)
            and os.path.getsize(out_path) > MIN_PDF_SIZE_BYTES
        ):
            papers[i]["pdf_downloaded"] = True
            skipped += 1
            continue

        ok, reason = download(url, out_path)

        if ok:
            papers[i]["pdf_downloaded"] = True
            success += 1
        else:
            papers[i]["pdf_downloaded"] = False
            papers[i]["pdf_download_error"] = reason
            failed += 1

        time.sleep(SLEEP)

        # Checkpoint every 50 papers
        if (i + 1) % 50 == 0:
            save_master(papers)

    save_master(papers)

    downloaded = len([
        f for f in os.listdir(PDF_DIR)
        if f.endswith(".pdf")
    ])
    logger.success(f"\n{'=' * 50}")
    logger.success("PDF download complete.")
    logger.success(f"  Downloaded  : {success}")
    logger.success(f"  Skipped     : {skipped}")
    logger.success(f"  Failed      : {failed}")
    logger.success(f"  Total PDFs  : {downloaded}")
    logger.success(f"{'=' * 50}")


if __name__ == "__main__":
    main()