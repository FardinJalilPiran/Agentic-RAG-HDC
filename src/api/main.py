"""FastAPI app for the HDC encoding recommendation system."""
import time
from pathlib import Path
from contextlib import asynccontextmanager

import numpy as np
from loguru import logger
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from config import (
    QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION,
    VLM_MODEL, FIGURE_PNGS_DIR,
)
from src.api.models import (
    RecommendRequest, RecommendResponse, HealthResponse,
    ValidationResult, ArmResult, EvidenceItem,
)
from src.agent.agent import recommend
from src.agent.llm_loader import check_ollama
from src.agent.retriever import load_retriever, search, chunk_type_counts
from src.validator.experimental_validator import validate


# ── Lifespan ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm caches on startup so the first request isn't cold."""
    logger.info("Starting HDC Recommendation API...")
    try:
        _, client = load_retriever()
        logger.success("Retriever warm-loaded.")
        counts = chunk_type_counts(client)
        if not counts.get("figure"):
            logger.warning(
                f"Collection '{QDRANT_COLLECTION}' has NO figure chunks. "
                f"Figure grounding — the reason this system uses a VLM rather "
                f"than an LLM — does not apply to this collection."
            )
        if not counts.get("table"):
            logger.warning(
                f"Collection '{QDRANT_COLLECTION}' has NO table chunks. "
                f"search_by_metric() will return nothing."
            )
    except Exception as e:
        logger.warning(f"Retriever warm-load failed (will retry per-request): {e}")
    yield
    logger.info("Shutting down API.")


# ── App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "HDC Encoding Recommendation System",
    description = (
        "An agentic RAG recommendation system for HDC encoding "
        "configuration. Retrieval-grounded recommendations from the HDC "
        "literature are used to warm-start a multi-objective search "
        "(maximize accuracy, minimize inference memory), and are compared "
        "against a cold-start baseline by hypervolume."
    ),
    version  = "2.0.0",
    lifespan = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_methods = ["*"],
    allow_headers = ["*"],
)


# ── Health ───────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health():
    """Check Qdrant + Ollama status and collection composition."""
    from qdrant_client import QdrantClient

    qdrant_status = "error"
    vectors       = 0
    counts        = {}
    try:
        kwargs = {"url": QDRANT_URL}
        if QDRANT_API_KEY:
            kwargs["api_key"] = QDRANT_API_KEY
        client  = QdrantClient(**kwargs)
        info    = client.get_collection(QDRANT_COLLECTION)
        vectors = info.points_count
        qdrant_status = "ok"
        try:
            counts = chunk_type_counts(client)
        except Exception as e:
            logger.warning(f"chunk_type_counts failed: {e}")
    except Exception as e:
        qdrant_status = f"error: {e}"

    ollama_status = "ok" if check_ollama() else f"model {VLM_MODEL} unavailable"

    status = "ok" if qdrant_status == "ok" and ollama_status == "ok" else "degraded"
    return HealthResponse(
        status      = status,
        qdrant      = qdrant_status,
        ollama      = ollama_status,
        collection  = QDRANT_COLLECTION,
        vectors     = vectors,
        vlm_model   = VLM_MODEL,
        chunk_types = counts,
    )


# ── Recommend ────────────────────────────────────────────────────────
@app.post("/recommend", response_model=RecommendResponse)
async def recommend_endpoint(request: RecommendRequest):
    """
    Get an HDC encoding recommendation; optionally validate experimentally.

    With `run_validation=True` and a dataset: runs the three-way comparison
    (agent point / cold-start front / warm-start front) and reports each arm's
    hypervolume plus hv_lift_pct.

    With `run_validation=True` and NO dataset: returns agent-only mode with
    every metric None and validation_skipped=True.
    """
    start = time.time()
    logger.info(f"Recommend request: {request.task[:80]}")

    # ── Agent ────────────────────────────────────────────────────────
    result = recommend(
        task        = request.task,
        modality    = request.modality,
        hardware    = request.hardware,
        objectives  = request.objectives,
        constraints = request.constraints,
    )
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])

    # ── Optional validation ──────────────────────────────────────────
    validation = None
    if request.run_validation:
        custom_data, custom_labels = None, None
        if request.dataset_features and request.dataset_labels:
            try:
                custom_data   = np.array(request.dataset_features, dtype=np.float32)
                custom_labels = np.array(request.dataset_labels,   dtype=np.int64)
            except Exception as e:
                raise HTTPException(
                    status_code = 400,
                    detail      = f"Invalid custom dataset: {e}",
                )
            if custom_data.shape[0] != custom_labels.shape[0]:
                raise HTTPException(
                    status_code = 400,
                    detail = (
                        f"Feature/label length mismatch: "
                        f"{custom_data.shape[0]} rows vs "
                        f"{custom_labels.shape[0]} labels"
                    ),
                )
            logger.info(
                f"Custom dataset: {custom_data.shape[0]} samples, "
                f"{custom_data.shape[1]} features, "
                f"{len(np.unique(custom_labels))} classes"
                f"{' (' + request.dataset_name + ')' if request.dataset_name else ''}"
            )
        else:
            logger.info(
                "No dataset supplied with run_validation=True — "
                "returning agent-only recommendation (no search)."
            )

        try:
            val_result = validate(
                agent_result   = result,
                n_trials       = request.n_trials,
                custom_data    = custom_data,
                custom_labels  = custom_labels,
                run_cold_start = request.run_cold_start,
            )

            arms = {
                name: ArmResult(**arm)
                for name, arm in (val_result.get("arms") or {}).items()
                if arm is not None
            }

            validation = ValidationResult(
                validated_params = val_result["validated_params"],
                source           = val_result["source"],

                # Winner's metrics
                accuracy          = val_result.get("accuracy"),
                macro_f1          = val_result.get("macro_f1"),
                balanced_accuracy = val_result.get("balanced_accuracy"),
                hv_memory_kb      = val_result.get("hv_memory_kb"),
                infer_time_ms     = val_result.get("infer_time_ms"),

                # Three-way comparison
                arms          = arms,
                hypervolumes  = val_result.get("hypervolumes") or {},
                hv_lift_pct   = val_result.get("hv_lift_pct"),
                ref_memory_kb = val_result.get("ref_memory_kb"),

                pareto_front = val_result.get("pareto_front") or [],
                dataset_used = val_result.get("dataset_used"),

                validation_skipped = val_result.get("validation_skipped", False),
                skip_reason        = val_result.get("skip_reason"),
            )
        except ValueError as e:
            # parse_recommendation raises ValueError on unparseable VLM output.
            # That is a model-behavior result, not a server fault — surface it
            # as 422 so it is distinguishable in logs from a real crash.
            logger.error(f"Could not parse the agent's recommendation: {e}")
            raise HTTPException(
                status_code = 422,
                detail      = f"Unparseable agent recommendation: {e}",
            )
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            raise HTTPException(
                status_code = 500,
                detail      = f"Validation failed: {e}",
            )

    elapsed = time.time() - start
    logger.success(f"Request completed in {elapsed:.1f}s")

    return RecommendResponse(
        task                   = result["task"],
        modality               = result["modality"],
        hardware               = result["hardware"],
        objectives             = result["objectives"],
        constraints            = result["constraints"],
        recommendation         = result["recommendation"],
        evidence               = [EvidenceItem(**e) for e in result["evidence"]],
        total_chunks_retrieved = result["total_chunks_retrieved"],
        total_chunks_used      = result["total_chunks_used"],
        n_figure_chunks_used   = result.get("n_figure_chunks_used", 0),
        validation             = validation,
        status                 = "success",
    )


# ── Search (debug endpoint) ──────────────────────────────────────────
@app.get("/search")
async def search_endpoint(
    query:      str = Query(..., min_length=1),
    top_k:      int = Query(5, ge=1, le=50),
    chunk_type: str = Query(None, description="Filter: abstract | text | table | figure"),
):
    """Semantic search over the HDC paper corpus for the active VLM."""
    start = time.time()
    try:
        chunks = search(
            query       = query,
            top_k       = top_k,
            chunk_types = [chunk_type] if chunk_type else None,
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Retriever error: {e}")

    elapsed = time.time() - start
    return {
        "query":      query,
        "collection": QDRANT_COLLECTION,
        "chunk_type": chunk_type,
        "n_results":  len(chunks),
        "elapsed_s":  round(elapsed, 3),
        "results": [
            {
                "title":      c["title"],
                "year":       c["year"],
                "score":      round(c["score"], 3),
                "chunk_type": c["chunk_type"],
                "section":    c.get("section", ""),
                "caption":    c.get("caption", ""),
                "text":       (c["text"][:300] + "...") if len(c["text"]) > 300 else c["text"],
            }
            for c in chunks
        ],
    }


# ── Figure serving (for the UI) ──────────────────────────────────────
@app.get("/figures/{filename}")
async def get_figure(filename: str):
    """
    Serve a rendered figure PNG by filename. Prevents path traversal —
    only serves files that actually live inside FIGURE_PNGS_DIR.
    """
    figures_root = Path(FIGURE_PNGS_DIR).resolve()
    requested    = (figures_root / filename).resolve()

    if figures_root not in requested.parents and requested != figures_root:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not requested.is_file():
        raise HTTPException(status_code=404, detail="Figure not found")
    if requested.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    return FileResponse(requested, media_type="image/png")