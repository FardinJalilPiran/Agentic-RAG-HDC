"""
Central config loader.

Discipline:
  - .env holds VALUES (model names, tokens, tuneable numbers).
  - config.py holds PATHS and DERIVED CONSTANTS.

To change a value → edit .env.
To change a directory → edit config.py.
"""
import os
import re
import warnings

from dotenv import load_dotenv

load_dotenv()


# ── Helpers ──────────────────────────────────────────────────────────
def _get(key: str, default=None, cast=str):
    """Read an env var, cast it, fall back to default on error."""
    val = os.getenv(key, default)
    if val is None:
        return None
    if cast is bool:
        return str(val).lower() in ("1", "true", "yes", "on")
    try:
        return cast(val)
    except (ValueError, TypeError):
        return default


def _slugify(model_name: str) -> str:
    """
    Filesystem/collection-safe version of a VLM model name.

    Examples:
      qwen3-vl:32b        -> qwen3-vl-32b
      qwen3.6:35b         -> qwen3-6-35b
      meta/llama-3.2:11b  -> meta-llama-3-2-11b
    """
    slug = model_name.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)    # non-alnum → dash
    slug = re.sub(r"-+", "-", slug).strip("-") # collapse + trim
    return slug


# ═════════════════════════════════════════════════════════════════════
# VALUES FROM .env
# ═════════════════════════════════════════════════════════════════════

# ── VLM (Ollama) ──────────────────────────────────────────────────────
VLM_MODEL       = _get("VLM_MODEL",       "qwen2.5vl:32b")
VLM_BASE_URL    = _get("VLM_BASE_URL",    "http://localhost:11434")
VLM_MAX_TOKENS  = _get("VLM_MAX_TOKENS",  2048, int)

# Temperature 0 by default. With temperature > 0 the agent's recommendation
# is one sample from a distribution, not a measurement — it cannot be
# reproduced by a reviewer, or by you next week. If you deliberately want
# sampling variance (e.g. to report mean ± std over k runs), raise it in
# .env and say so in the paper.
VLM_TEMPERATURE = _get("VLM_TEMPERATURE", 0.0,  float)

# Sampling seed passed to Ollama. Pins a run even at temperature > 0,
# assuming the backend honors it (llm_loader's self-test verifies this).
VLM_SEED        = _get("VLM_SEED",        42,   int)

VLM_TOP_P       = _get("VLM_TOP_P",       0.9,  float)

# Must be large enough for prompt + output. Ollama silently truncates the
# prompt FROM THE FRONT when they don't fit — and the front is where the
# task profile lives. llm_loader guards this and clamps num_predict.
VLM_NUM_CTX     = _get("VLM_NUM_CTX",     32768, int)

VLM_TIMEOUT     = _get("VLM_TIMEOUT",     900,  int)
VLM_KEEP_ALIVE  = _get("VLM_KEEP_ALIVE",  "30m")
VLM_SLUG        = _slugify(VLM_MODEL)

# ── Embeddings ────────────────────────────────────────────────────────
EMBEDDING_MODEL      = _get("EMBEDDING_MODEL",      "BAAI/bge-large-en-v1.5")
EMBEDDING_DIM        = _get("EMBEDDING_DIM",        1024, int)
EMBEDDING_BATCH_SIZE = _get("EMBEDDING_BATCH_SIZE", 128,  int)

# ── Qdrant ────────────────────────────────────────────────────────────
QDRANT_URL          = _get("QDRANT_URL",          "http://localhost:6333")
QDRANT_API_KEY      = _get("QDRANT_API_KEY",      "")
QDRANT_UPSERT_BATCH = _get("QDRANT_UPSERT_BATCH", 256, int)

# Per-VLM isolation: each VLM gets its own collection.
_COLLECTION_OVERRIDE = os.getenv("QDRANT_COLLECTION")
QDRANT_COLLECTION    = _COLLECTION_OVERRIDE or f"hdc_papers_{VLM_SLUG}"

if _COLLECTION_OVERRIDE:
    warnings.warn(
        f"QDRANT_COLLECTION is set explicitly in .env "
        f"('{_COLLECTION_OVERRIDE}'). Per-VLM isolation is now OFF — every "
        f"VLM will read and write the same collection, and a multi-VLM "
        f"comparison will be silently invalid. Remove the line from .env "
        f"unless you know exactly why it is there.",
        stacklevel=2,
    )

# ── API Keys / Tokens ─────────────────────────────────────────────────
HF_TOKEN                 = _get("HF_TOKEN",                 "")
IEEE_API_KEY             = _get("IEEE_API_KEY",             "")
SEMANTIC_SCHOLAR_API_KEY = _get("SEMANTIC_SCHOLAR_API_KEY", "")
CORE_API_KEY             = _get("CORE_API_KEY",             "")
OPENALEX_EMAIL           = _get("OPENALEX_EMAIL",           "")

# ── GPU ───────────────────────────────────────────────────────────────
DEVICE = _get("DEVICE", "cuda")

# ── Figure extraction ─────────────────────────────────────────────────
FIG_RENDER_DPI  = _get("FIG_RENDER_DPI",  150, int)
FIG_MAX_PER_PDF = _get("FIG_MAX_PER_PDF", 8,   int)
FIG_MIN_WIDTH   = _get("FIG_MIN_WIDTH",   200, int)
FIG_MIN_HEIGHT  = _get("FIG_MIN_HEIGHT",  150, int)



# ═════════════════════════════════════════════════════════════════════
# PATHS — edit HERE, not in .env.
# ═════════════════════════════════════════════════════════════════════

# ── Top-level directories ─────────────────────────────────────────────
DATA_DIR      = "data"
LOGS_DIR      = "logs"

# ── Paper metadata (SHARED, committed to git) ─────────────────────────
PAPERS_DIR    = os.path.join(DATA_DIR, "papers")
MASTER_INDEX  = os.path.join(PAPERS_DIR, "master_index.json")

# ── PDFs (SHARED, not in git) ─────────────────────────────────────────
PDF_DIR       = os.path.join(DATA_DIR, "pdfs")

# ── Qdrant storage (SHARED, not in git) ───────────────────────────────
QDRANT_STORAGE_DIR = os.path.join(DATA_DIR, "qdrant_storage")

# ── Processed artifacts ───────────────────────────────────────────────
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# ── SHARED processed artifacts (VLM-agnostic) ─────────────────────────
# Computed once, reused across every VLM.
TEXT_DIR        = os.path.join(PROCESSED_DIR, "text")
TABLES_DIR      = os.path.join(PROCESSED_DIR, "tables")
FIGURE_PNGS_DIR = os.path.join(PROCESSED_DIR, "figure_pngs")
FIGURE_INDEX    = os.path.join(FIGURE_PNGS_DIR, "figure_index.json")

# ── PER-VLM processed artifacts ───────────────────────────────────────
# Each VLM writes to its own folder. Switching VLMs in .env automatically
# redirects reads/writes here.
VLM_RUNS_DIR        = os.path.join(PROCESSED_DIR,  "vlm_runs")
VLM_RUN_DIR         = os.path.join(VLM_RUNS_DIR,   VLM_SLUG)
FIGURE_DESCRIPTIONS = os.path.join(VLM_RUN_DIR,    "figure_descriptions.json")
CHUNKS_INDEX        = os.path.join(VLM_RUN_DIR,    "chunks_index.json")
CHUNKS_DIR          = os.path.join(VLM_RUN_DIR,    "chunks")


# ═════════════════════════════════════════════════════════════════════
# Sanity print when this module is run directly (python config.py)
# ═════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("AgenticOptimization config")
    print("=" * 60)
    print(f"VLM_MODEL            : {VLM_MODEL}")
    print(f"VLM_SLUG             : {VLM_SLUG}")
    print(f"QDRANT_COLLECTION    : {QDRANT_COLLECTION}")
    print(f"EMBEDDING_MODEL      : {EMBEDDING_MODEL}")
    print(f"DEVICE               : {DEVICE}")
    print()
    print("Sampling (affects reproducibility):")
    print(f"  VLM_TEMPERATURE    : {VLM_TEMPERATURE}"
          + ("" if VLM_TEMPERATURE == 0 else "   <-- non-deterministic"))
    print(f"  VLM_SEED           : {VLM_SEED}")
    print(f"  VLM_NUM_CTX        : {VLM_NUM_CTX}")
    print(f"  VLM_MAX_TOKENS     : {VLM_MAX_TOKENS}")
    print()
    print("Cost model:")
    print()
    print("Paths:")
    print(f"  DATA_DIR           : {DATA_DIR}")
    print(f"  MASTER_INDEX       : {MASTER_INDEX}")
    print(f"  PDF_DIR            : {PDF_DIR}")
    print(f"  TEXT_DIR           : {TEXT_DIR}")
    print(f"  TABLES_DIR         : {TABLES_DIR}")
    print(f"  FIGURE_PNGS_DIR    : {FIGURE_PNGS_DIR}")
    print(f"  VLM_RUN_DIR        : {VLM_RUN_DIR}")
    print(f"  FIGURE_DESCRIPTIONS: {FIGURE_DESCRIPTIONS}")
    print(f"  CHUNKS_INDEX       : {CHUNKS_INDEX}")
    print()
    print("API tokens:")
    for name in ("HF_TOKEN", "IEEE_API_KEY",
                 "SEMANTIC_SCHOLAR_API_KEY", "CORE_API_KEY",
                 "OPENALEX_EMAIL"):
        val = globals().get(name, "")
        status = "set" if val else "missing"
        print(f"  {name:25s}: {status}")