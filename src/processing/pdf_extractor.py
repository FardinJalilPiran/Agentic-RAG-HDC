"""
Extract plain text from downloaded PDFs.

VLM-agnostic (shared across all VLMs). Outputs:
  data/processed/text/{filename}.txt

Each paper's text is extracted with PyMuPDF first; PDFPlumber is used
as fallback if the primary extraction produces too little text.

Incremental: tracks `text_extracted` flag on each paper in master_index.
All writes (text files + master) are atomic via tmp + os.replace.
"""
import os
import re
import json

import fitz           # PyMuPDF
import pdfplumber
from tqdm import tqdm
from loguru import logger

from config import PDF_DIR, TEXT_DIR, MASTER_INDEX

# ── Config ────────────────────────────────────────────────────────────
MIN_CHARS = 200
MAX_PAGES = 50


# ── Atomic I/O ───────────────────────────────────────────────────────
def _atomic_write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _atomic_write_text(path: str, text: str) -> None:
    """Write a text file atomically. No truncated .txt on Ctrl+C."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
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
    return identifier


# ── Text cleaning ────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [
        line.strip()
        for line in text.split("\n")
        if len(line.strip()) > 3
    ]
    return "\n".join(lines).strip()


# ── Extractors ───────────────────────────────────────────────────────
def extract_with_pymupdf(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)
        if len(doc) > MAX_PAGES:
            logger.warning(f"  Too many pages ({len(doc)}) — skipping.")
            doc.close()
            return ""
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return clean_text(text)
    except Exception as e:
        logger.warning(f"  PyMuPDF failed: {e}")
        return ""


def extract_with_pdfplumber(pdf_path: str) -> str:
    try:
        with pdfplumber.open(pdf_path) as pdf:
            if len(pdf.pages) > MAX_PAGES:
                return ""
            text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return clean_text(text)
    except Exception as e:
        logger.warning(f"  PDFPlumber failed: {e}")
        return ""


def extract_text(pdf_path: str) -> str:
    """PyMuPDF first; PDFPlumber fallback if too little text extracted."""
    text = extract_with_pymupdf(pdf_path)
    if len(text) >= MIN_CHARS:
        return text
    logger.info("  PyMuPDF insufficient — trying PDFPlumber.")
    text = extract_with_pdfplumber(pdf_path)
    if len(text) >= MIN_CHARS:
        return text
    return ""


# ── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(TEXT_DIR, exist_ok=True)

    if not os.path.exists(MASTER_INDEX):
        logger.error("Master index not found.")
        return

    papers  = load_master()
    success = 0
    skipped = 0
    failed  = 0

    logger.info(f"Extracting text from PDFs in {PDF_DIR}")
    logger.info(f"Output dir: {TEXT_DIR}")

    for i, paper in enumerate(tqdm(papers, desc="Extracting text")):
        filename = make_filename(paper)
        if not filename:
            skipped += 1
            continue

        pdf_path = os.path.join(PDF_DIR,  f"{filename}.pdf")
        out_path = os.path.join(TEXT_DIR, f"{filename}.txt")

        # Skip if already extracted
        if os.path.exists(out_path):
            skipped += 1
            continue

        # Skip if PDF doesn't exist
        if not os.path.exists(pdf_path):
            skipped += 1
            continue

        text = extract_text(pdf_path)

        if text and len(text) >= MIN_CHARS:
            _atomic_write_text(out_path, text)
            papers[i]["text_extracted"] = True
            papers[i]["text_path"]      = out_path
            papers[i]["char_count"]     = len(text)
            success += 1
        else:
            papers[i]["text_extracted"] = False
            failed += 1

        # Checkpoint every 50 papers
        if (i + 1) % 50 == 0:
            save_master(papers)

    save_master(papers)

    logger.success(f"\n{'=' * 50}")
    logger.success("Text extraction complete.")
    logger.success(f"  Extracted : {success}")
    logger.success(f"  Skipped   : {skipped}")
    logger.success(f"  Failed    : {failed}")
    logger.success(f"{'=' * 50}")


if __name__ == "__main__":
    main()