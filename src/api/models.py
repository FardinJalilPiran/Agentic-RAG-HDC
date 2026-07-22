"""Pydantic request/response models for the HDC recommendation API."""
from typing import Optional, List, Any, Dict

from pydantic import BaseModel, Field


# ── Request ──────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    task: str = Field(
        ...,
        description=(
            "Description of the HDC task. Include what the data is, how many "
            "features and classes, and the class balance — the agent chooses "
            "dimension partly from the class count."
        ),
        examples=["EEG signal classification for brain-computer interface"],
    )
    modality: str = Field(
        default="tabular",
        description="Data modality: tabular, time-series, image, text, biosignal, sensor, imu, multimodal",
        examples=["time-series"],
    )
    hardware: str = Field(
        default="GPU",
        description=(
            "Target hardware. NOTE: the validator measures on GPU/CPU only. "
            "Naming a target it cannot measure (edge FPGA, MCU, ASIC) makes "
            "the agent reason about XNOR/popcount hardware that this pipeline "
            "does not have — it will pick quantization accordingly, and the "
            "GPU evaluation will punish it. If you set one anyway, say so in "
            "the paper."
        ),
        examples=["GPU"],
    )
    objectives: List[str] = Field(
        default=["accuracy", "memory efficiency"],
        description="Optimization objectives. The search maximizes accuracy and minimizes inference memory.",
    )
    constraints: dict = Field(
        default={"memory_kb": 128},
        description=(
            "Inference-side constraints. Keys: "
            "memory_kb (max inference memory — exact, hardware-independent), "
            "latency_ms (max inference latency — MEASURED ON THIS MACHINE, "
            "not portable), "
            "power_mw (max peak power — a PROXY derived from a bit-operation "
            "count, not a measurement; do not report as milliwatts without "
            "calibrating ENERGY_PROXY_COEFF)."
        ),
        examples=[{"memory_kb": 128}],
    )

    # Renamed from `validate` to avoid shadowing BaseModel.validate()
    run_validation: bool = Field(
        default=False,
        description=(
            "Run experimental validation after recommendation. "
            "Validation REQUIRES dataset_features + dataset_labels; "
            "without a dataset, validation is skipped and only the "
            "agent's reasoned recommendation is returned."
        ),
    )
    run_cold_start: bool = Field(
        default=True,
        description=(
            "Include the cold-start baseline. Without it there is no "
            "comparison and hv_lift_pct is None — the warm-start number "
            "alone says nothing about whether the agent's prior helped."
        ),
    )
    n_trials: int = Field(
        default=20,
        description=(
            "Search trials per pathway (warm / cold). The space is 11 "
            "dimensions x 7 encodings x 3 quantize x 21 retrain values; "
            "20 trials samples a tiny corner of it. 100+ for anything you "
            "intend to publish."
        ),
        ge=5, le=500,
    )

    # ── Custom dataset (REQUIRED for validation, optional overall) ───
    dataset_features: Optional[List[List[float]]] = Field(
        default=None,
        description=(
            "Custom dataset features as 2D list (samples x features). "
            "Required if run_validation=True; otherwise the search is skipped. "
            "WARNING: this is JSON. A 90k x 128 dataset is ~11.6M floats and "
            "will produce a request body over 100 MB. For datasets that size, "
            "call validator.validate() directly from a script instead of "
            "going through this endpoint."
        ),
    )
    dataset_labels: Optional[List[int]] = Field(
        default=None,
        description="Custom dataset labels as list of integers, dense 0..K-1",
    )
    dataset_name: Optional[str] = Field(
        default=None,
        description="Friendly name of the custom dataset (for logging)",
    )


# ── Response ─────────────────────────────────────────────────────────
class EvidenceItem(BaseModel):
    """Matches the evidence dict shape returned by agent.recommend()."""
    citation_index: int
    title:          str
    year:           Optional[int] = None
    score:          float
    chunk_type:     str
    section:        Optional[str] = None
    venue:          Optional[str] = None
    citations:      Optional[int] = 0
    arxiv_id:       Optional[str] = ""
    doi:            Optional[str] = ""
    figure_png:     Optional[str] = ""
    caption:        Optional[str] = ""


class ArmResult(BaseModel):
    """
    One pathway of the three-way comparison.

    kind='point' — the agent's single recommended config.
    kind='front' — a Pareto front from cold- or warm-start search.

    Both report a hypervolume, which is what makes them comparable. A single
    point has a hypervolume; a front has a larger one if it dominates more of
    objective space. Comparing a point's accuracy to a front's best accuracy
    would not be a comparison.
    """
    name:              str
    kind:              str
    params:            Optional[dict]  = None
    hypervolume:       float
    n_front:           int
    best_accuracy:     Optional[float] = None
    macro_f1:          Optional[float] = None
    balanced_accuracy: Optional[float] = None
    hv_memory_kb:      Optional[float] = None
    infer_time_ms:     Optional[float] = None
    compliant:         bool            = False
    compliance:        dict            = {}
    success:           bool            = False
    pareto_front:      List[Any]       = []


class ValidationResult(BaseModel):
    """
    Multi-objective validation output: maximize accuracy, minimize memory.

    Every metric field is Optional because the validator returns None for all
    of them when no dataset is provided (validation_skipped=True).
    """
    validated_params: dict
    source:           str   # 'agent_recommended' | 'optuna_cold_start' | 'optuna_warm_start'

    # ── Winner's metrics ─────────────────────────────────────────────
    # accuracy, macro_f1, balanced_accuracy, hv_memory_kb are
    # hardware-independent. infer_time_ms is NOT — it is specific to the
    # machine this ran on and is reported, not optimized.
    accuracy:          Optional[float] = None
    macro_f1:          Optional[float] = None
    balanced_accuracy: Optional[float] = None
    hv_memory_kb:      Optional[float] = None
    infer_time_ms:     Optional[float] = None

    # ── Three-way comparison ─────────────────────────────────────────
    arms:          Dict[str, ArmResult] = {}
    hypervolumes:  Dict[str, float]     = {}

    # The headline number: how much larger the warm-start front's
    # hypervolume is than cold-start's, at the same trial budget. This is
    # the measure of whether the agent's prior carried information.
    hv_lift_pct:   Optional[float]      = None
    ref_memory_kb: Optional[float]      = None

    pareto_front:  List[Any]            = []
    dataset_used:  Optional[str]        = None

    # ── Skip-mode signaling ──────────────────────────────────────────
    validation_skipped: bool          = False
    skip_reason:        Optional[str] = None


class RecommendResponse(BaseModel):
    task:                   str
    modality:               str
    hardware:               str
    objectives:             List[str]
    constraints:            dict
    recommendation:         str
    evidence:               List[EvidenceItem]
    total_chunks_retrieved: int
    total_chunks_used:      int

    # Zero here means no figure chunk reached the model, so the
    # figure-grounding rationale for using a VLM does not apply to this run.
    n_figure_chunks_used:   int = 0

    validation:             Optional[ValidationResult] = None
    status:                 str = "success"


class HealthResponse(BaseModel):
    status:      str
    qdrant:      str
    ollama:      str
    collection:  str
    vectors:     int
    vlm_model:   str
    chunk_types: Dict[str, int] = {}


class ErrorResponse(BaseModel):
    status:  str = "error"
    message: str