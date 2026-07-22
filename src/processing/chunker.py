"""
Chunk abstracts, extracted text, tables, and VLM-described figures
into retrieval-sized chunks for embedding.

All VLM-specific output lands in the per-VLM folder:
  data/processed/vlm_runs/{VLM_SLUG}/chunks_index.json
  data/processed/vlm_runs/{VLM_SLUG}/chunks/{filename}_chunks.json

Switching VLMs in .env automatically redirects the output.
"""
import os
import json
from tqdm import tqdm
from loguru import logger
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    MASTER_INDEX, CHUNKS_INDEX, CHUNKS_DIR, VLM_RUN_DIR,
    TEXT_DIR, TABLES_DIR, FIGURE_DESCRIPTIONS, VLM_MODEL, VLM_SLUG,
)


CHUNK_SIZE       = 512
CHUNK_OVERLAP    = 64
CHECKPOINT_EVERY = 100

HDC_SECTIONS = [
    "encoding", "hypervector", "encode", "binding", "bundling",
    "permutation", "similarity", "hamming", "cosine",
    "dimensionality", "dimension", "level hypervector",
    "random projection", "quantization", "binary", "bipolar",
    "training", "inference", "classification", "accuracy",
    "energy", "latency", "hardware", "fpga", "asic",
    "memory", "throughput", "efficiency", "tradeoff",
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


def load_chunks_index() -> list:
    if os.path.exists(CHUNKS_INDEX):
        with open(CHUNKS_INDEX, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_chunks_index(chunks: list) -> None:
    _atomic_write_json(CHUNKS_INDEX, chunks)


def load_figure_descriptions_by_paper() -> dict:
    """Group VLM figure descriptions by paper_filename for O(1) lookup."""
    if not os.path.exists(FIGURE_DESCRIPTIONS):
        logger.warning(
            f"{FIGURE_DESCRIPTIONS} not found. Running chunker without "
            f"figure chunks. Run describe_figures.py to add them."
        )
        return {}
    with open(FIGURE_DESCRIPTIONS, "r", encoding="utf-8") as f:
        descs = json.load(f)
    by_paper: dict = {}
    for d in descs:
        by_paper.setdefault(d["paper_filename"], []).append(d)
    return by_paper


# ── Filename ──────────────────────────────────────────────────────────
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


# ── Classification helpers ────────────────────────────────────────────
def is_hdc_relevant(text: str) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in HDC_SECTIONS)


def detect_section(text: str) -> str:
    text_lower = text.lower()[:200]
    section_map = {
        "abstract":     ["abstract"],
        "introduction": ["introduction", "1. intro"],
        "encoding":     ["encoding", "encode", "hypervector generation"],
        "method":       ["method", "proposed", "approach", "model"],
        "experiment":   ["experiment", "evaluation", "result", "benchmark"],
        "hardware":     ["hardware", "implementation", "fpga", "asic", "chip"],
        "conclusion":   ["conclusion", "future work", "summary"],
        "related_work": ["related work", "prior work", "background"],
    }
    for section, keywords in section_map.items():
        if any(kw in text_lower for kw in keywords):
            return section
    return "body"


def build_metadata(paper: dict) -> dict:
    return {
        "arxiv_id":      paper.get("arxiv_id", ""),
        "doi":           paper.get("doi", ""),
        "semantic_id":   paper.get("semantic_id", ""),
        "openalex_id":   paper.get("openalex_id", ""),
        "ieee_id":       paper.get("ieee_id", ""),
        "title":         paper.get("title", ""),
        "year":          paper.get("year"),
        "authors":       paper.get("authors", []),
        "venue":         paper.get("venue", ""),
        "citations":     paper.get("citations", 0),
        "source":        paper.get("source", ""),
        "table_metrics": paper.get("table_metrics", []),
    }


# ── Chunkers ──────────────────────────────────────────────────────────
def chunk_text(text: str, metadata: dict, filename: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators    = ["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    chunks     = []
    for idx, chunk in enumerate(raw_chunks):
        stripped = chunk.strip()
        if len(stripped) < 50:
            continue
        chunks.append({
            "chunk_id":     f"{filename}_text_{idx:04d}",
            "text":         stripped,
            "chunk_type":   "text",
            "section":      detect_section(stripped),
            "hdc_relevant": is_hdc_relevant(stripped),
            "char_count":   len(stripped),
            **metadata,
        })
    return chunks


def chunk_tables(table_path: str, metadata: dict, filename: str) -> list:
    if not os.path.exists(table_path):
        return []
    with open(table_path, "r", encoding="utf-8") as f:
        tables = json.load(f)

    chunks = []
    for idx, table in enumerate(tables):
        table_text = (
            f"TABLE (Page {table['page']}):\n"
            f"Context: {table.get('context', '')}\n"
            f"Metrics: {', '.join(table.get('metrics', []))}\n"
            f"Data:\n{table['content']}"
        )
        chunks.append({
            "chunk_id":      f"{filename}_table_{idx:04d}",
            "text":          table_text.strip(),
            "chunk_type":    "table",
            "section":       "results",
            "hdc_relevant":  True,
            "char_count":    len(table_text),
            "table_metrics": table.get("metrics", []),
            "table_page":    table.get("page"),
            "row_count":     table.get("row_count", 0),
            **metadata,
        })
    return chunks


def chunk_abstract(paper: dict, metadata: dict, filename: str) -> list:
    abstract = paper.get("abstract", "").strip()
    if not abstract or len(abstract) < 50:
        return []
    return [{
        "chunk_id":     f"{filename}_abstract",
        "text":         f"ABSTRACT:\n{abstract}",
        "chunk_type":   "abstract",
        "section":      "abstract",
        "hdc_relevant": True,
        "char_count":   len(abstract),
        **metadata,
    }]


def chunk_figures(figure_descs: list, metadata: dict, filename: str) -> list:
    """Build figure chunks from this VLM's descriptions. Skips NOT_RELEVANT."""
    chunks = []
    for desc in figure_descs:
        if not desc.get("is_relevant", True):
            continue

        chunk_text_str = (
            f"FIGURE (Page {desc['page']}):\n"
            f"Caption: {desc['caption']}\n"
            f"Description: {desc['description']}"
        )
        chunks.append({
            "chunk_id":    desc["fig_id"],
            "text":        chunk_text_str,
            "chunk_type":  "figure",
            "section":     "figure",
            "hdc_relevant": True,
            "char_count":  len(chunk_text_str),
            "figure_page": desc["page"],
            "figure_png":  desc["png_path"],
            "caption":     desc["caption"],
            "vlm_model":   desc["vlm_model"],
            **metadata,
        })
    return chunks


# ── Main ──────────────────────────────────────────────────────────────
def main():
    os.makedirs(CHUNKS_DIR, exist_ok=True)
    os.makedirs(VLM_RUN_DIR, exist_ok=True)

    if not os.path.exists(MASTER_INDEX):
        logger.error("Master index not found.")
        return

    papers              = load_master()
    all_chunks          = load_chunks_index()
    figure_descs_by_pap = load_figure_descriptions_by_paper()
    existing_chunk_ids  = {c["chunk_id"] for c in all_chunks}

    # Per-VLM flag: a paper is "chunked for this VLM" when its chunks
    # (including figure chunks with this VLM's descriptions) are in place.
    chunked_flag = f"chunked_{VLM_SLUG}"

    success = 0
    skipped = 0

    logger.info(f"Chunking for VLM: {VLM_MODEL} (slug: {VLM_SLUG})")
    logger.info(f"Output folder   : {VLM_RUN_DIR}")
    logger.info(f"Existing chunks : {len(all_chunks)}")
    logger.info(f"Figure desc sets: {len(figure_descs_by_pap)} papers")

    for i, paper in enumerate(tqdm(papers, desc=f"Chunking ({VLM_SLUG})")):
        filename = make_filename(paper)
        if not filename:
            skipped += 1
            continue

        if paper.get(chunked_flag):
            skipped += 1
            continue

        metadata     = build_metadata(paper)
        paper_chunks = []

        # 1. Abstract (always)
        paper_chunks += chunk_abstract(paper, metadata, filename)

        # 2. Text (shared across VLMs)
        text_path = os.path.join(TEXT_DIR, f"{filename}.txt")
        if os.path.exists(text_path):
            with open(text_path, "r", encoding="utf-8") as f:
                text = f.read()
            paper_chunks += chunk_text(text, metadata, filename)

        # 3. Tables (shared across VLMs)
        table_path = os.path.join(TABLES_DIR, f"{filename}_tables.json")
        if os.path.exists(table_path):
            paper_chunks += chunk_tables(table_path, metadata, filename)

        # 4. Figures (THIS VLM's descriptions)
        figure_descs = figure_descs_by_pap.get(filename, [])
        if figure_descs:
            paper_chunks += chunk_figures(figure_descs, metadata, filename)

        new_chunks = [
            c for c in paper_chunks
            if c["chunk_id"] not in existing_chunk_ids
        ]

        if new_chunks:
            chunk_file = os.path.join(CHUNKS_DIR, f"{filename}_chunks.json")
            _atomic_write_json(chunk_file, paper_chunks)

            all_chunks.extend(new_chunks)
            existing_chunk_ids.update(c["chunk_id"] for c in new_chunks)

            papers[i][chunked_flag]       = True
            papers[i][f"chunk_count_{VLM_SLUG}"] = len(paper_chunks)
            success += 1
        else:
            papers[i][chunked_flag]       = True
            papers[i][f"chunk_count_{VLM_SLUG}"] = 0
            skipped += 1

        if (i + 1) % CHECKPOINT_EVERY == 0:
            save_chunks_index(all_chunks)
            save_master(papers)

    save_chunks_index(all_chunks)
    save_master(papers)

    # Summary
    hdc_relevant = sum(1 for c in all_chunks if c.get("hdc_relevant"))
    by_type = {}
    for c in all_chunks:
        by_type[c["chunk_type"]] = by_type.get(c["chunk_type"], 0) + 1

    logger.success(f"\n{'=' * 50}")
    logger.success(f"Chunking complete for VLM: {VLM_MODEL}")
    logger.success(f"  Papers chunked      : {success}")
    logger.success(f"  Skipped             : {skipped}")
    logger.success(f"  Total chunks        : {len(all_chunks)}")
    for chunk_type, count in sorted(by_type.items()):
        logger.success(f"    - {chunk_type:9s} : {count}")
    logger.success(f"  HDC-relevant        : {hdc_relevant}")
    logger.success(f"{'=' * 50}")


if __name__ == "__main__":
    main()