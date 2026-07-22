"""
Render figure regions from PDFs as PNGs.

This is the VLM-AGNOSTIC half of figure extraction. It:
  1. Scans every PDF page for figure captions ("Fig. N" / "Figure N").
  2. Locates the figure region above each caption (image + vector bboxes).
  3. Renders the region at FIG_RENDER_DPI and saves as PNG.
  4. Writes figure_index.json — metadata about every PNG produced.

OUTPUT (shared across all VLMs):
  data/processed/figure_pngs/
    ├── figure_index.json
    ├── 2103_12345_fig_000.png
    ├── 2103_12345_fig_001.png
    └── ...

Run once. Re-run only to process new PDFs (incremental via paper flag).
All writes (PNGs, figure_index.json, master_index.json) are atomic.
"""
import os
import io
import re
import json

import fitz  # PyMuPDF
from PIL import Image
from tqdm import tqdm
from loguru import logger

from config import (
    PDF_DIR, FIGURE_PNGS_DIR, FIGURE_INDEX, MASTER_INDEX,
    FIG_RENDER_DPI, FIG_MAX_PER_PDF, FIG_MIN_WIDTH, FIG_MIN_HEIGHT,
)


CAPTION_RE = re.compile(
    r"^\s*(?:Fig(?:ure|\.)?)\s*(\d+)\s*[.:\-]?\s",
    re.IGNORECASE,
)


# ── Atomic I/O ───────────────────────────────────────────────────────
def _atomic_write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _atomic_write_bytes(path: str, data: bytes) -> None:
    """Write binary data (e.g. PNG bytes) atomically."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def load_master() -> list:
    with open(MASTER_INDEX, "r", encoding="utf-8") as f:
        return json.load(f)


def save_master(papers: list) -> None:
    _atomic_write_json(MASTER_INDEX, papers)


def load_figure_index() -> list:
    if os.path.exists(FIGURE_INDEX):
        with open(FIGURE_INDEX, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_figure_index(entries: list) -> None:
    _atomic_write_json(FIGURE_INDEX, entries)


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


# ── Figure region detection ──────────────────────────────────────────
def _is_caption(text: str):
    first_line = text.strip().split("\n", 1)[0]
    return CAPTION_RE.match(first_line)


def _detect_figure_region(page, caption_bbox):
    """Find bounding box of the figure above a caption."""
    cx0, cy0, cx1, cy1 = caption_bbox
    page_rect = page.rect

    img_bboxes = []
    try:
        for img_info in page.get_image_info():
            bbox = img_info.get("bbox")
            if bbox:
                img_bboxes.append(tuple(bbox))
    except Exception:
        pass

    drawing_bboxes = []
    try:
        for drawing in page.get_drawings():
            rect = drawing.get("rect")
            if rect:
                drawing_bboxes.append((rect.x0, rect.y0, rect.x1, rect.y1))
    except Exception:
        pass

    all_bboxes = img_bboxes + drawing_bboxes
    above = [
        b for b in all_bboxes
        if b[3] <= cy0 + 2 and (cy0 - b[3]) < 250
    ]

    if above:
        x0 = max(page_rect.x0, min(b[0] for b in above) - 4)
        y0 = max(page_rect.y0, min(b[1] for b in above) - 4)
        x1 = min(page_rect.x1, max(b[2] for b in above) + 4)
        y1 = min(cy0 - 2, max(b[3] for b in above) + 4)
        return (x0, y0, x1, y1)

    # Fallback: crop from bottom of nearest text block above caption
    blocks = page.get_text("blocks")
    prev_bottom = page_rect.y0
    for b in blocks:
        if len(b) < 5:
            continue
        by0, by1, btxt = b[1], b[3], b[4]
        if by1 >= cy0 - 1:
            continue
        if len(btxt.strip()) > 300:
            prev_bottom = max(prev_bottom, by1)
            continue
        if by1 > prev_bottom:
            prev_bottom = by1

    return (
        page_rect.x0 + 4,
        min(cy0 - 4, prev_bottom + 4),
        page_rect.x1 - 4,
        cy0 - 2,
    )


def _render_region(page, bbox, dpi: int) -> bytes:
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    clip = fitz.Rect(*bbox)
    pix = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
    return pix.tobytes("png")


def extract_pngs_from_pdf(pdf_path: str, paper_filename: str) -> list:
    """Render all figure PNGs for one PDF. Returns list of figure metadata dicts."""
    figures = []
    fig_counter = 0

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.warning(f"  Cannot open {pdf_path}: {e}")
        return figures

    try:
        for page_num in range(len(doc)):
            if fig_counter >= FIG_MAX_PER_PDF:
                break

            try:
                page = doc[page_num]
            except Exception as e:
                logger.warning(f"  Cannot access page {page_num} of {pdf_path}: {e}")
                continue

            try:
                if len(page.get_text("text").strip()) < 100:
                    continue

                for block in page.get_text("blocks"):
                    if fig_counter >= FIG_MAX_PER_PDF:
                        break
                    if len(block) < 5:
                        continue

                    bx0, by0, bx1, by1, text = (
                        block[0], block[1], block[2], block[3], block[4]
                    )
                    if not _is_caption(text):
                        continue

                    fig_bbox = _detect_figure_region(page, (bx0, by0, bx1, by1))
                    fx0, fy0, fx1, fy1 = fig_bbox
                    if (fx1 - fx0) < 50 or (fy1 - fy0) < 50:
                        continue

                    try:
                        png_bytes = _render_region(page, fig_bbox, FIG_RENDER_DPI)
                    except Exception as e:
                        logger.warning(f"  Render failed p{page_num + 1}: {e}")
                        continue

                    img = Image.open(io.BytesIO(png_bytes))
                    if img.width < FIG_MIN_WIDTH or img.height < FIG_MIN_HEIGHT:
                        continue

                    png_filename = f"{paper_filename}_fig_{fig_counter:03d}.png"
                    png_path = os.path.join(FIGURE_PNGS_DIR, png_filename)
                    _atomic_write_bytes(png_path, png_bytes)

                    figures.append({
                        "paper_filename": paper_filename,
                        "fig_index":      fig_counter,
                        "fig_id":         f"{paper_filename}_fig_{fig_counter:03d}",
                        "page":           page_num + 1,
                        "caption":        text.strip().replace("\n", " ")[:500],
                        "png_path":       png_path,
                        "width_px":       img.width,
                        "height_px":      img.height,
                    })
                    fig_counter += 1

            except Exception as e:
                logger.warning(f"  Error processing page {page_num + 1} of {pdf_path}: {e}")
                continue

    except Exception as e:
        logger.warning(f"  Fatal error iterating {pdf_path}: {e}. Skipping remaining pages.")

    finally:
        doc.close()

    return figures


# ── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(FIGURE_PNGS_DIR, exist_ok=True)

    if not os.path.exists(MASTER_INDEX):
        logger.error("Master index not found. Run merge_collector.py first.")
        return

    papers         = load_master()
    figure_index   = load_figure_index()
    existing_figs  = {f["fig_id"] for f in figure_index}

    new_figures     = 0
    papers_done     = 0
    papers_skipped  = 0

    logger.info(f"Rendering figure PNGs to {FIGURE_PNGS_DIR}")
    logger.info(f"Max figs/PDF: {FIG_MAX_PER_PDF} | DPI: {FIG_RENDER_DPI}")

    for i, paper in enumerate(tqdm(papers, desc="Rendering PNGs")):
        filename = make_filename(paper)
        if not filename:
            papers_skipped += 1
            continue

        pdf_path = os.path.join(PDF_DIR, f"{filename}.pdf")
        if not os.path.exists(pdf_path):
            papers_skipped += 1
            continue

        if paper.get("figure_pngs_rendered"):
            papers_skipped += 1
            continue

        figures = extract_pngs_from_pdf(pdf_path, filename)

        # Add only new figures to the index (crash-safe on reruns)
        for fig in figures:
            if fig["fig_id"] not in existing_figs:
                figure_index.append(fig)
                existing_figs.add(fig["fig_id"])
                new_figures += 1

        papers[i]["figure_pngs_rendered"] = True
        papers[i]["figure_png_count"]    = len(figures)
        papers_done += 1

        # Checkpoint every 25 papers
        if (i + 1) % 25 == 0:
            save_figure_index(figure_index)
            save_master(papers)

    save_figure_index(figure_index)
    save_master(papers)

    logger.success(f"\n{'=' * 50}")
    logger.success("Figure PNG rendering complete.")
    logger.success(f"  Papers processed : {papers_done}")
    logger.success(f"  Papers skipped   : {papers_skipped}")
    logger.success(f"  New PNGs rendered: {new_figures}")
    logger.success(f"  Total PNGs       : {len(figure_index)}")
    logger.success(f"{'=' * 50}")


if __name__ == "__main__":
    main()