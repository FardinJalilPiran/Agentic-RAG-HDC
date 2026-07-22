"""
HDC encoding recommendation agent.

Pipeline (3-stage prompt chaining):
  1. Multi-query retrieval from Qdrant (text + table + figure chunks),
     with a RESERVED budget for figure chunks.
  2. Per-paper de-duplication.
  3. Stage 1 — VLM recommends encoding + hyperparameters.
  4. Stage 2 — VLM explains hyperparameter tradeoffs.
  5. Stage 3 — VLM predicts inference metrics with citations.
  6. Combine into one structured recommendation.

The agent recommends ONLY encoding + hyperparameters. Preprocessing is fixed
by the validator (StandardScaler, no PCA, no dimensionality reduction) and is
NOT the agent's decision — asking for it produced text nobody ever applied.

Output matches the contract expected by experimental_validator.validate().
"""
from loguru import logger

from src.agent.llm_loader import generate, check_ollama
from src.agent.retriever import (
    load_retriever, search, search_figures, search_by_metric,
    dedupe_by_paper, format_context,
)

# ── Defaults ─────────────────────────────────────────────────────────
TOP_K_PER_QUERY = 5
TOP_K_FINAL     = 12
MIN_YEAR        = None
MAX_PER_PAPER   = 2

# Reserved slots in the final context for figure chunks. Without a reserve,
# figures lose to abstracts on raw similarity and never reach the model —
# which would make "VLM-based / figure-grounded" an empty claim.
FIGURE_RESERVE  = 3

# Per-stage token budgets. llm_loader clamps these against VLM_NUM_CTX and
# warns; it will not let a large num_predict eat the prompt.
STAGE1_MAX_TOKENS = 2048   # structured output only — short by design
STAGE2_MAX_TOKENS = 4096   # tradeoff narrative
STAGE3_MAX_TOKENS = 1024   # a few numbers + compliance — very compact


# ── Task profile ─────────────────────────────────────────────────────
def build_task_profile(
    task:        str,
    modality:    str,
    hardware:    str,
    objectives:  list,
    constraints: dict,
) -> str:
    return (
        "TASK PROFILE:\n"
        f"- Task description : {task}\n"
        f"- Data modality    : {modality}\n"
        f"- Target hardware  : {hardware}\n"
        f"- Objectives       : {', '.join(objectives)}\n"
        f"- Constraints      : {constraints}"
    )


# ═════════════════════════════════════════════════════════════════════
# Shared spec — the ONLY description of the search space. Keep in sync
# with optimizer.VALID_DIMS / hdc_runner.VALID_ENCODINGS.
# ═════════════════════════════════════════════════════════════════════
_ENCODER_SPEC = """\
ENCODING METHODS (pick exactly one):
  Direct encoders — project the whole feature vector in one step:
    sinusoid    : continuous features. Random Fourier projection.
    density     : continuous features. Density encoding.
    projection  : continuous features. Random projection with rows on the
                  unit sphere; preserves input-space similarity.
  ID-bind encoders — quantize each feature into a level, bind that level
  hypervector with a per-feature position hypervector, then bundle:
    level       : ordinal scalars. ADJACENT levels are SIMILAR.
    thermometer : ordinal scalars. Monotone code.
    circular    : PERIODIC values only (angles, time-of-day, phase). The
                  highest level wraps back to the lowest. Do NOT pick this
                  for non-periodic magnitudes.
    random      : categorical features. Adjacent levels are DISSIMILAR.

IMPORTANT — what the encoder can and cannot see:
  Every encoder consumes a FLAT feature vector. The position hypervectors
  are unstructured and random: feature 0 and feature 1 are no more related
  than feature 0 and feature 127. The encoder is therefore a BAG OF
  FEATURES. It does NOT model temporal order, sequence, or spatial
  adjacency, whatever the data originally was. Do not justify a choice by
  claiming it captures temporal or spatial structure — none of these
  options do.

QUANTIZATION (pick exactly one) — applied to class hypervectors and query
hypervectors at INFERENCE ONLY. Training is always full precision, and the
ENCODER always runs in full precision regardless of this choice:
    none    : float32           (32 bits per element)
    binary  : {0, 1}            ( 1 bit per element)
    bipolar : {-1, +1}          ( 1 bit per element)
  Because only the class hypervectors and queries are quantized — not the
  encoder — quantization reduces inference MEMORY by ~32x but reduces total
  inference WORK by only a few percent. Choose it for the memory budget,
  not for speed.

  IMPORTANT — the retrieved literature will be biased toward binary. Most HDC
  papers target custom hardware (FPGA, in-memory, ASIC), where binarization
  buys large energy and silicon-area savings via XNOR/popcount. NONE of that
  applies to this evaluation. Here the encoder runs float32 no matter what,
  the target is a GPU, and energy is not measured. So the ONLY thing
  quantization buys you here is memory. If quantize="none" already fits the
  memory budget, PICK IT — choosing binary anyway costs accuracy and buys
  nothing. Compute the memory for quantize="none" at your chosen dimension
  FIRST, and only quantize if that number exceeds the budget.

DIMENSION (pick exactly one):
    1000, 2000, 5000, 8000, 10000, 20000, 50000, 80000, 100000

RETRAIN ITERATIONS: integer in [0, 20]. Passes of perceptron-style
refinement over the class hypervectors after initial bundling. 0 means
bundling only.
"""


# ═════════════════════════════════════════════════════════════════════
# STAGE 1 — Encoding + hyperparameters
# ═════════════════════════════════════════════════════════════════════
_STAGE1_PROMPT = """\
You are an expert HDC (Hyperdimensional Computing) encoding recommendation
system. Recommend the encoding method and hyperparameters for the task
below, grounded in the provided research excerpts.

{task_profile}

RESEARCH EXCERPTS:

{context}

{encoder_spec}

REQUIREMENTS:
- Cite specific excerpts by their bracketed number (e.g., [1], [3]).
- 'Encoding' and 'Quantize' are SEPARATE choices. Encoding is HOW features
  become hypervectors; quantize is the bit-width of the result.
- Pick encoding from the DATA, not from the hardware.
- Pick dimension and quantize to satisfy the stated constraints. Inference
  memory is exactly:
      (dimension x n_classes x bits + dimension x bits) / 8 / 1024  KB
  where bits is 32 for none and 1 for binary/bipolar. Compute it and check
  it against the memory constraint before you answer.
- Do NOT recommend preprocessing. Preprocessing is fixed by the evaluation
  pipeline and is not yours to choose.
- Do NOT include performance predictions here — a later stage does that.

Structure your response EXACTLY as follows, and output nothing else:

## Recommended Encoding Method
One of: sinusoid, density, projection, level, thermometer, circular, random.
Explain why in 2-3 sentences, citing excerpts.

## Hyperparameters
- Dimension          : one of the dimensions listed above
- Quantize           : one of "none", "binary", "bipolar"
- Encoding           : matches the recommended method above
- Retrain iterations : integer in [0, 20]
- n_features         : integer (the number of input features in the task)
"""


# ═════════════════════════════════════════════════════════════════════
# STAGE 2 — Hyperparameter tradeoffs
# ═════════════════════════════════════════════════════════════════════
_STAGE2_PROMPT = """\
You are an HDC expert explaining hyperparameter tradeoffs.

The user's task is:

{task_profile}

The current recommendation (Stage 1) is:

{stage1_output}

RESEARCH EXCERPTS for grounding:

{context}

{encoder_spec}

Explain how each hyperparameter affects the inference-side metrics:
accuracy, inference memory (KB), and inference latency (ms).

For EACH of the following, explain the tradeoff in 2-3 sentences with
citations where possible:

## Effect of Dimension
What happens to accuracy / memory / latency if dimension is INCREASED from
the recommended value? What happens if DECREASED? Cite excerpts that
quantify this if available.

## Effect of Quantization
What does switching from "none" to "binary" or "bipolar" trade off? What
does staying at "none" cost? Remember: only class hypervectors and queries
are quantized, never the encoder.

## Effect of Encoding Method
If a different encoding were picked for this task, how would the metrics
change? Why is the chosen one best for THIS data?

## Effect of Retrain Iterations
What does increasing retrain iterations buy? Where do diminishing returns
kick in for this kind of task?

## Sensitivity Summary
Of the 4 hyperparameters, which has the LARGEST impact on accuracy for this
specific task? Which has the largest impact on inference memory? Be concrete.
"""


# ═════════════════════════════════════════════════════════════════════
# STAGE 3 — Predicted performance metrics
# ═════════════════════════════════════════════════════════════════════
_STAGE3_PROMPT = """\
You are an HDC expert predicting performance for a specific configuration.

The user's task is:

{task_profile}

The recommended configuration is:

{stage1_output}

RESEARCH EXCERPTS (use sparingly, only when you have a directly applicable
number):

{context}

Predict the inference-side metrics. Be CONCISE: ONE number and ONE sentence
of justification each. At most one citation per metric, and only if it
directly applies. If no excerpt applies, use an engineering estimate and say
"no direct citation."

Inference memory is not an estimate — it is exact:
    (dimension x n_classes x bits + dimension x bits) / 8 / 1024  KB
with bits = 32 for none, 1 for binary/bipolar. Compute it.

Output EXACTLY this format. Do not add headers or commentary outside it:

## Predicted Performance (inference only)
- Accuracy        : <value>% — <one sentence>
- Macro F1        : <value>% — <one sentence>
- Inference memory: <value> KB — <one sentence>
- Inference time  : <value> ms — <one sentence>

## Constraint Compliance
{compliance_lines}
"""


def _compliance_lines(constraints: dict) -> str:
    """Only ask about constraints that were actually given."""
    lines = []
    for key, unit in (("latency_ms", "ms"), ("memory_kb", "KB")):
        if constraints.get(key) is not None:
            lines.append(
                f"- {key} ({constraints[key]} {unit}): PASS or FAIL — "
                f"<one sentence>"
            )
    return "\n".join(lines) if lines else "- (no constraints given)"


# ── Retrieval pipeline ───────────────────────────────────────────────
def _gather_chunks(
    task:       str,
    modality:   str,
    hardware:   str,
    objectives: list,
    model, client,
    top_k_per_query: int,
    min_year:        int,
) -> tuple[list[dict], list[dict]]:
    """
    Run all retrieval queries, merge, dedupe.

    Returns (general_chunks, figure_chunks) separately so the caller can
    reserve context slots for figures rather than letting them compete on
    raw similarity, which they lose.
    """
    objectives_str = " ".join(objectives)

    general_queries = [
        f"HDC encoding {modality} {hardware} {objectives_str}",
        f"hypervector encoding {task} hardware implementation",
        f"hyperdimensional computing {modality} encoding method",
        f"HDC dimension accuracy tradeoff {modality}",
    ]

    general: list[dict] = []
    figures: list[dict] = []
    seen_ids: set       = set()

    def _add(chunks, bucket):
        for c in chunks:
            if c["chunk_id"] and c["chunk_id"] not in seen_ids:
                bucket.append(c)
                seen_ids.add(c["chunk_id"])

    for q in general_queries:
        _add(search(
            query               = q,
            model               = model,
            client              = client,
            top_k               = top_k_per_query,
            filter_hdc_relevant = True,
            min_year            = min_year,
        ), general)

    # Table chunks carrying a specific metric.
    for metric in ("accuracy", "energy", "latency", "dimension"):
        _add(search_by_metric(
            query  = f"HDC {metric} {hardware} {modality}",
            metric = metric,
            model  = model,
            client = client,
            top_k  = 3,
        ), general)

    # Figure chunks — reserved budget. This is the retrieval path that makes
    # the VLM load-bearing: encoding diagrams and accuracy-vs-dimension
    # curves live in figures, not prose.
    figure_queries = [
        f"HDC encoding architecture diagram {modality}",
        "accuracy versus hypervector dimension curve",
        f"hyperdimensional computing {hardware} block diagram",
    ]
    for q in figure_queries:
        _add(search_figures(
            query    = q,
            model    = model,
            client   = client,
            top_k    = 3,
            min_year = min_year,
        ), figures)

    return general, figures


# ── Stage runners ────────────────────────────────────────────────────
def _run_stage1(task_profile: str, context: str) -> str:
    logger.info("Stage 1/3: VLM call — encoding + hyperparameters...")
    prompt = _STAGE1_PROMPT.format(
        task_profile  = task_profile,
        context       = context,
        encoder_spec  = _ENCODER_SPEC,
    )
    output = generate(prompt, max_tokens=STAGE1_MAX_TOKENS)
    if not output or not output.strip():
        raise RuntimeError("Stage 1 (encoding/hyperparameters) returned empty.")
    logger.success(f"Stage 1 done ({len(output)} chars).")
    return output


def _run_stage2(task_profile: str, context: str, stage1_output: str) -> str:
    logger.info("Stage 2/3: VLM call — tradeoff analysis...")
    prompt = _STAGE2_PROMPT.format(
        task_profile  = task_profile,
        context       = context,
        stage1_output = stage1_output,
        encoder_spec  = _ENCODER_SPEC,
    )
    try:
        output = generate(prompt, max_tokens=STAGE2_MAX_TOKENS)
    except Exception as e:
        logger.warning(f"Stage 2 failed: {e}. Continuing without it.")
        return "(Tradeoff analysis unavailable.)"
    if not output or not output.strip():
        logger.warning("Stage 2 returned empty. Continuing without it.")
        return "(Tradeoff analysis unavailable — VLM returned empty response.)"
    logger.success(f"Stage 2 done ({len(output)} chars).")
    return output


def _run_stage3(
    task_profile:  str,
    context:       str,
    stage1_output: str,
    constraints:   dict,
) -> str:
    logger.info("Stage 3/3: VLM call — performance prediction...")
    prompt = _STAGE3_PROMPT.format(
        task_profile     = task_profile,
        context          = context,
        stage1_output    = stage1_output,
        compliance_lines = _compliance_lines(constraints),
    )
    try:
        output = generate(prompt, max_tokens=STAGE3_MAX_TOKENS)
    except Exception as e:
        logger.warning(f"Stage 3 failed: {e}. Continuing without it.")
        return "(Performance prediction unavailable.)"
    if not output or not output.strip():
        logger.warning("Stage 3 returned empty. Continuing without it.")
        return "(Performance prediction unavailable — VLM returned empty response.)"
    logger.success(f"Stage 3 done ({len(output)} chars).")
    return output


def _combine_stages(stage1: str, stage2: str, stage3: str) -> str:
    """Stitch the three stage outputs into one readable recommendation.

    The parser reads ONLY the '## Hyperparameters' block from stage 1. The
    '---' separators and '# ' headers below are what bound that block, so
    do not change them without updating _extract_hyperparameter_block().
    """
    return (
        f"{stage1}\n\n"
        f"---\n\n"
        f"# Hyperparameter Tradeoffs\n\n"
        f"{stage2}\n\n"
        f"---\n\n"
        f"# Predicted Performance\n\n"
        f"{stage3}"
    )


# ── Main entry point ─────────────────────────────────────────────────
def recommend(
    task:            str,
    modality:        str  = "tabular",
    hardware:        str  = "GPU",
    objectives:      list = None,
    constraints:     dict = None,
    top_k_final:     int  = TOP_K_FINAL,
    top_k_per_query: int  = TOP_K_PER_QUERY,
    min_year:        int  = MIN_YEAR,
    max_per_paper:   int  = MAX_PER_PAPER,
    figure_reserve:  int  = FIGURE_RESERVE,
) -> dict:
    """
    Produce an HDC encoding recommendation via 3-stage prompt chaining.

    hardware defaults to "GPU" because that is what the validator actually
    measures on. Passing "edge FPGA" tells the model to reason about XNOR
    gates and popcount that this pipeline does not have, and it will pick
    quantization accordingly — which the GPU evaluation then punishes. If
    you set a hardware target the validator cannot measure, say so in the
    paper.
    """
    objectives  = objectives  or ["accuracy", "memory efficiency"]
    constraints = constraints or {"memory_kb": 128}

    logger.info("Starting HDC encoding recommendation (3-stage)...")
    logger.info(f"Task      : {task[:80]}...")
    logger.info(f"Modality  : {modality} | Hardware: {hardware}")
    logger.info(f"Objectives: {objectives}")
    logger.info(f"Constraints: {constraints}")

    # ── Preflight ────────────────────────────────────────────────────
    try:
        model, client = load_retriever()
    except Exception as e:
        logger.error(f"Retriever setup failed: {e}")
        return {"error": f"Retriever setup failed: {e}"}

    if not check_ollama():
        return {"error": "Ollama not running or configured model unavailable"}

    # ── Retrieval ────────────────────────────────────────────────────
    general, figures = _gather_chunks(
        task            = task,
        modality        = modality,
        hardware        = hardware,
        objectives      = objectives,
        model           = model,
        client          = client,
        top_k_per_query = top_k_per_query,
        min_year        = min_year,
    )
    logger.info(
        f"Retrieved {len(general)} general + {len(figures)} figure chunks"
    )

    if not general and not figures:
        return {"error": "No relevant chunks found in Qdrant"}

    # Figures get reserved slots; everything else competes for the rest.
    fig_keep = dedupe_by_paper(figures, max_per_paper=1)[:figure_reserve]
    gen_keep = dedupe_by_paper(general, max_per_paper=max_per_paper)
    gen_keep.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    gen_keep = gen_keep[:max(0, top_k_final - len(fig_keep))]

    top_chunks = gen_keep + fig_keep
    top_chunks.sort(key=lambda x: x.get("score", 0.0), reverse=True)

    n_fig = sum(1 for c in top_chunks if c.get("chunk_type") == "figure")
    logger.info(
        f"Context: {len(top_chunks)} chunks ({n_fig} figure, "
        f"{len(top_chunks) - n_fig} text/table)"
    )
    if n_fig == 0:
        logger.warning(
            "No figure chunks in context. The figure-grounding rationale for "
            "using a VLM does not apply to this run."
        )

    # ── Build task profile + context (shared across all stages) ─────
    context      = format_context(top_chunks)
    task_profile = build_task_profile(
        task=task, modality=modality, hardware=hardware,
        objectives=objectives, constraints=constraints,
    )

    # ── Run the 3 stages sequentially ────────────────────────────────
    try:
        stage1_output = _run_stage1(task_profile, context)
    except Exception as e:
        logger.error(f"Stage 1 failed: {e}")
        return {"error": f"Recommendation generation failed (Stage 1): {e}"}

    stage2_output = _run_stage2(task_profile, context, stage1_output)
    stage3_output = _run_stage3(task_profile, context, stage1_output, constraints)

    final_recommendation = _combine_stages(
        stage1_output, stage2_output, stage3_output,
    )

    # ── Build response ──────────────────────────────────────────────
    response = {
        "task":        task,
        "modality":    modality,
        "hardware":    hardware,
        "objectives":  objectives,
        "constraints": constraints,

        "recommendation": final_recommendation,

        "stage1_recommendation": stage1_output,
        "stage2_tradeoffs":      stage2_output,
        "stage3_metrics":        stage3_output,

        "evidence": [
            {
                "citation_index": i + 1,
                "title":          c["title"],
                "year":           c["year"],
                "score":          round(c.get("score", 0.0), 3),
                "chunk_type":     c["chunk_type"],
                "section":        c.get("section", ""),
                "venue":          c.get("venue", ""),
                "citations":      c.get("citations", 0),
                "arxiv_id":       c.get("arxiv_id", ""),
                "doi":            c.get("doi", ""),
                "figure_png":     c.get("figure_png", ""),
                "caption":        c.get("caption", ""),
            }
            for i, c in enumerate(top_chunks)
        ],

        "n_figure_chunks_used":   n_fig,
        "total_chunks_retrieved": len(general) + len(figures),
        "total_chunks_used":      len(top_chunks),
    }

    logger.success("Recommendation complete (3 stages).")
    return response


# ── Self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = recommend(
        task        = "EEG signal classification for brain-computer interface. "
                      "64 continuous channels sampled at 256 Hz, windowed into "
                      "1-second segments and flattened to 128 standardized "
                      "features. 4 classes, roughly balanced.",
        modality    = "time-series",
        hardware    = "GPU",
        objectives  = ["accuracy", "memory efficiency"],
        constraints = {"memory_kb": 128},
    )

    if "error" in result:
        logger.error(result["error"])
        exit(1)

    print("\n" + "=" * 62)
    print("HDC ENCODING RECOMMENDATION (3-stage)")
    print("=" * 62)
    print(result["recommendation"])
    print("\n" + "=" * 62)
    print("SUPPORTING EVIDENCE")
    print("=" * 62)
    for e in result["evidence"]:
        print(
            f"  [{e['citation_index']:2d}] score={e['score']} | "
            f"{e['chunk_type']:8s} | {e['year']} | "
            f"{e['title'][:55]}"
        )
    print(
        f"\nChunks retrieved: {result['total_chunks_retrieved']} | "
        f"used: {result['total_chunks_used']} | "
        f"figures: {result['n_figure_chunks_used']}"
    )