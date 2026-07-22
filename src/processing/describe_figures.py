"""
Describe rendered figure PNGs using the configured VLM.

This is the PER-VLM half of figure extraction. It:
  1. Reads figure_pngs/figure_index.json (rendered by render_figure_pngs.py).
  2. For each figure, calls the VLM with its PNG + caption.
  3. Writes VLM-specific descriptions to:
       data/processed/vlm_runs/{VLM_SLUG}/figure_descriptions.json

Switching VLMs in .env automatically redirects output to a new folder.
The PNGs themselves are shared — only descriptions are regenerated.
"""
import os
import json
import base64
import requests
from tqdm import tqdm
from loguru import logger

from config import (
    FIGURE_PNGS_DIR, FIGURE_INDEX, FIGURE_DESCRIPTIONS, VLM_RUN_DIR,
    VLM_MODEL, VLM_BASE_URL, VLM_MAX_TOKENS, VLM_TEMPERATURE,
    VLM_TOP_P, VLM_NUM_CTX, VLM_TIMEOUT, VLM_KEEP_ALIVE, VLM_SLUG,
)


VLM_PROMPT_TEMPLATE = """This is a figure from a research paper on Hyperdimensional Computing (HDC) or Vector Symbolic Architectures (VSA).

Caption: "{caption}"

Describe the figure in detail. Be specific about:
- Chart/diagram type (bar chart, line plot, architecture diagram, block diagram, etc.)
- Axis labels, units, and ranges (if applicable)
- Encoding methods compared (e.g., Level, Random Projection, Thermometer, N-gram, ID-HV, Sinusoid, Fractional Power Encoding)
- Datasets referenced (e.g., MNIST, ISOLET, UCIHAR, EMG, CIFAR)
- Hyperparameters shown (hypervector dimension D, quantization bits, sparsity)
- Key numerical results visible (accuracy %, energy mJ/op, latency ms, memory KB, throughput)
- Main trend or conclusion the figure conveys

If this is NOT a technical figure from the paper body (e.g., author photo, publisher logo, page banner, decorative element, blank region, equation-only fragment), respond with exactly: NOT_RELEVANT

Write 3 to 6 dense, factual sentences. Do not speculate beyond what is visible."""


# ── Atomic I/O ───────────────────────────────────────────────────────
def _atomic_write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_figure_index() -> list:
    if not os.path.exists(FIGURE_INDEX):
        raise FileNotFoundError(
            f"{FIGURE_INDEX} not found. Run render_figure_pngs.py first."
        )
    with open(FIGURE_INDEX, "r", encoding="utf-8") as f:
        return json.load(f)


def load_descriptions() -> dict:
    """Load existing descriptions by fig_id. Enables incremental runs."""
    if os.path.exists(FIGURE_DESCRIPTIONS):
        with open(FIGURE_DESCRIPTIONS, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {d["fig_id"]: d for d in data}
    return {}


def save_descriptions(desc_by_id: dict) -> None:
    _atomic_write_json(FIGURE_DESCRIPTIONS, list(desc_by_id.values()))


# ── VLM call ─────────────────────────────────────────────────────────
def describe_figure(png_path: str, caption: str) -> str:
    with open(png_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    payload = {
        "model":      VLM_MODEL,
        "prompt":     VLM_PROMPT_TEMPLATE.format(caption=caption),
        "images":     [b64],
        "stream":     False,
        "keep_alive": VLM_KEEP_ALIVE,
        "options": {
            "temperature": VLM_TEMPERATURE,
            "top_p":       VLM_TOP_P,
            "num_ctx":     VLM_NUM_CTX,
            "num_predict": VLM_MAX_TOKENS,
        },
    }

    try:
        r = requests.post(
            f"{VLM_BASE_URL}/api/generate",
            json=payload,
            timeout=VLM_TIMEOUT,
        )
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception as e:
        logger.warning(f"  VLM error: {e}")
        return ""


# ── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(VLM_RUN_DIR, exist_ok=True)

    figure_index = load_figure_index()
    descriptions = load_descriptions()

    logger.info(f"VLM              : {VLM_MODEL}")
    logger.info(f"VLM slug         : {VLM_SLUG}")
    logger.info(f"Output folder    : {VLM_RUN_DIR}")
    logger.info(f"Total figures    : {len(figure_index)}")
    logger.info(f"Already described: {len(descriptions)}")

    not_relevant = 0
    described    = 0

    for fig in tqdm(figure_index, desc=f"Describing w/ {VLM_SLUG}"):
        fig_id = fig["fig_id"]
        if fig_id in descriptions:
            continue

        if not os.path.exists(fig["png_path"]):
            logger.warning(f"  Missing PNG: {fig['png_path']}")
            continue

        desc = describe_figure(fig["png_path"], fig["caption"])

        if not desc:
            # Retry next run — don't mark as processed
            continue

        is_relevant = "NOT_RELEVANT" not in desc.upper()
        if not is_relevant:
            not_relevant += 1

        descriptions[fig_id] = {
            "fig_id":       fig_id,
            "vlm_model":    VLM_MODEL,
            "vlm_slug":     VLM_SLUG,
            "description":  desc,
            "is_relevant":  is_relevant,
            # Carry forward PNG metadata for the chunker
            "paper_filename": fig["paper_filename"],
            "page":           fig["page"],
            "caption":        fig["caption"],
            "png_path":       fig["png_path"],
        }
        described += 1

        # Checkpoint every 25 descriptions — VLM calls are slow
        if described % 25 == 0:
            save_descriptions(descriptions)

    save_descriptions(descriptions)

    logger.success(f"\n{'=' * 50}")
    logger.success(f"Figure description complete for VLM: {VLM_MODEL}")
    logger.success(f"  New descriptions   : {described}")
    logger.success(f"  NOT_RELEVANT       : {not_relevant}")
    logger.success(f"  Total descriptions : {len(descriptions)}")
    logger.success(f"{'=' * 50}")


if __name__ == "__main__":
    main()