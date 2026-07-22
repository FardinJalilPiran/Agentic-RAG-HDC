"""
Extract relevance-filtered tables from PDFs.

VLM-agnostic (shared across all VLMs). Outputs per-paper JSON files:
  data/processed/tables/{filename}_tables.json

Each table dict contains content, page, context, and detected HDC metrics.

Incremental: per-paper skip if table file already exists.
"""
import os
import json
from collections import Counter

import fitz           # PyMuPDF
import pdfplumber
from tqdm import tqdm
from loguru import logger

from config import PDF_DIR, TABLES_DIR, MASTER_INDEX

# ── Config ────────────────────────────────────────────────────────────
RELEVANT_KEYWORDS = [
    "accuracy", "dimension", "dimensionality", "encoding",
    "latency", "energy", "power", "memory", "hardware",
    "hypervector", "classification", "training", "inference",
    "precision", "recall", "f1", "benchmark", "performance",
    "tradeoff", "trade-off", "efficiency", "throughput",
    "dataset", "comparison", "baseline", "fpga", "asic",
    "quantization", "binary", "bipolar", "ternary",
]


# ── Atomic I/O ───────────────────────────────────────────────────────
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
    return identifier


# ── Table classification ──────────────────────────────────────────────
def is_relevant_table(table_text: str) -> bool:
    text_lower = table_text.lower()
    matches = sum(1 for kw in RELEVANT_KEYWORDS if kw in text_lower)
    return matches >= 2


def detect_metrics(table_text: str) -> list:
    text_lower = table_text.lower()
    found = []
    metric_map = {
        "accuracy":     ["accuracy", "acc"],
        "energy":       ["energy", "power", "mw", "uw", "nj"],
        "latency":      ["latency", "throughput", "ms", "us", "ns", "cycles"],
        "memory":       ["memory", "storage", "kb", "mb", "bits"],
        "dimension":    ["dimension", "dimensionality", "hv size", "d ="],
        "hardware":     ["fpga", "asic", "chip", "vlsi", "cmos"],
        "dataset":      ["mnist", "isolet", "ucihar", "hdnet", "dataset"],
        "encoding":     ["encoding", "level", "id hvs", "random projection"],
        "quantization": ["binary", "bipolar", "ternary", "quantized", "bits"],
    }
    for metric, keywords in metric_map.items():
        if any(kw in text_lower for kw in keywords):
            found.append(metric)
    return found


# ── Table formatting + context ────────────────────────────────────────
def format_table_as_text(table: list) -> str:
    if not table:
        return ""
    lines = []
    for row in table:
        clean_row = [str(cell).strip() if cell else "" for cell in row]
        lines.append(" | ".join(clean_row))
    return "\n".join(lines)


def get_page_context(doc, page_num: int, table_bbox) -> str:
    try:
        page   = doc[page_num]
        blocks = page.get_text("blocks")
        nearby = []
        tx0, ty0, tx1, ty1 = table_bbox
        for block in blocks:
            bx0, by0, bx1, by1, text, *_ = block
            if abs(by1 - ty0) < 100 or abs(by0 - ty1) < 100:
                nearby.append(text.strip())
        return " ".join(nearby)
    except Exception:
        return ""


# ── Extraction ────────────────────────────────────────────────────────
def extract_tables_from_pdf(pdf_path: str, filename: str) -> list:
    tables_found = []
    try:
        doc = fitz.open(pdf_path)
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                try:
                    raw_tables = page.extract_tables()
                    if not raw_tables:
                        continue

                    for table_idx, table in enumerate(raw_tables):
                        if not table or len(table) < 2:
                            continue

                        table_text = format_table_as_text(table)
                        if not table_text.strip():
                            continue
                        if not is_relevant_table(table_text):
                            continue

                        context = ""
                        try:
                            plumber_tables = page.find_tables()
                            if table_idx < len(plumber_tables):
                                bbox    = plumber_tables[table_idx].bbox
                                context = get_page_context(doc, page_num, bbox)
                        except Exception:
                            pass

                        metrics = detect_metrics(table_text)

                        tables_found.append({
                            "page":        page_num + 1,
                            "table_index": table_idx,
                            "content":     table_text,
                            "context":     context,
                            "metrics":     metrics,
                            "row_count":   len(table),
                            "col_count":   len(table[0]) if table else 0,
                            "source_file": filename,
                        })

                except Exception as e:
                    logger.warning(f"  Page {page_num} error: {e}")
                    continue

        doc.close()

    except Exception as e:
        logger.warning(f"  PDF open error: {e}")

    return tables_found


# ── Main ──────────────────────────────────────────────────────────────
def main():
    os.makedirs(TABLES_DIR, exist_ok=True)

    if not os.path.exists(MASTER_INDEX):
        logger.error("Master index not found.")
        return

    papers       = load_master()
    success      = 0
    skipped      = 0
    failed       = 0
    total_tables = 0

    logger.info(f"Extracting tables from PDFs in {PDF_DIR}")
    logger.info(f"Output dir: {TABLES_DIR}")

    for i, paper in enumerate(tqdm(papers, desc="Extracting tables")):
        filename = make_filename(paper)
        if not filename:
            skipped += 1
            continue

        pdf_path   = os.path.join(PDF_DIR,    f"{filename}.pdf")
        table_path = os.path.join(TABLES_DIR, f"{filename}_tables.json")

        if os.path.exists(table_path):
            skipped += 1
            continue

        if not os.path.exists(pdf_path):
            skipped += 1
            continue

        tables = extract_tables_from_pdf(pdf_path, filename)

        if tables:
            _atomic_write_json(table_path, tables)

            papers[i]["tables_extracted"] = True
            papers[i]["table_count"]      = len(tables)
            papers[i]["table_path"]       = table_path
            papers[i]["table_metrics"]    = list(
                set(m for t in tables for m in t["metrics"])
            )
            total_tables += len(tables)
            success += 1
        else:
            papers[i]["tables_extracted"] = False
            papers[i]["table_count"]      = 0
            failed += 1

        # Checkpoint every 50 papers
        if (i + 1) % 50 == 0:
            save_master(papers)

    save_master(papers)

    logger.success(f"\n{'=' * 50}")
    logger.success("Table extraction complete.")
    logger.success(f"  PDFs with tables : {success}")
    logger.success(f"  Skipped          : {skipped}")
    logger.success(f"  No tables found  : {failed}")
    logger.success(f"  Total tables     : {total_tables}")
    logger.success(f"{'=' * 50}")

    # Metric distribution
    all_metrics = []
    for p in papers:
        all_metrics.extend(p.get("table_metrics", []))
    if all_metrics:
        metric_counts = Counter(all_metrics)
        logger.info("\nMetrics found across all tables:")
        for metric, count in metric_counts.most_common():
            logger.info(f"  {metric}: {count} tables")


if __name__ == "__main__":
    main()