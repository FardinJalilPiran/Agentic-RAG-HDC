"""
Three-way experimental validator for HDC recommendations.

Pathways (only when a dataset is provided):
  1. agent_only        — runs exactly what the parser extracted (ONE point)
  2. optuna_cold_start — multi-objective search, no prior (baseline FRONT)
  3. optuna_warm_start — multi-objective search seeded with the agent (FRONT)

All three arms are compared by HYPERVOLUME against a shared reference point,
so a single point and a Pareto front land on the same scalar. Comparing a
point's accuracy against a front's best accuracy is not a comparison.

The research claim: the agent's prior increases hypervolume at a fixed trial
budget relative to cold start. That is a statement about whether the
recommendation carries information — not about whether the agent is "right".

If no dataset is provided, validation is SKIPPED — the recommendation is
returned as-is with no numbers (no inner/benchmark datasets, by design).
"""
import re

import numpy as np
from loguru import logger

from src.validator.optimizer import (
    optimize,
    check_compliance,
    is_compliant,
    hypervolume_2d,
    reference_memory_kb,
    VALID_DIMS,
    VALID_QUANTIZE as OPT_VALID_QUANTIZE,
    ENCODING_CHOICES,
    MAX_RETRAIN,
)
from src.validator.hdc_runner import run_hdc


VALID_ENCODINGS = set(ENCODING_CHOICES)
VALID_QUANTIZE  = set(OPT_VALID_QUANTIZE)
MIN_DIM         = 64
MAX_DIM         = max(VALID_DIMS)


# ── Parsing ──────────────────────────────────────────────────────────
def _extract_hyperparameter_block(text: str) -> str:
    """Return ONLY the '## Hyperparameters' section.

    The tradeoff essay names every option ("random encoding would...",
    "staying at none would...") and must never be keyword-scanned.
    """
    m = re.search(
        r'^[ \t]*#{1,4}[ \t]*\**[ \t]*Hyperparameters?[ \t]*\**[ \t]*$'
        r'(.*?)'
        r'(?=^[ \t]*#{1,4}[ \t]|^[ \t]*---|\Z)',
        text, flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    return m.group(1) if m else ""


def _field(block: str, name: str):
    """Pull '- Quantize : bipolar' or '- **Quantize**: bipolar'."""
    m = re.search(
        rf'^[ \t]*[-*]?[ \t]*\**[ \t]*{name}[ \t]*\**[ \t]*[:=][ \t]*(.+?)[ \t]*$',
        block, flags=re.MULTILINE | re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def _first_word(s: str) -> str:
    tokens = re.split(r'[^A-Za-z]+', s.strip())
    return next((t.lower() for t in tokens if t), "")


def _first_int(s: str):
    m = re.search(r'\d[\d,]*', s)
    return int(m.group(0).replace(",", "")) if m else None


def _normalize_encoding(word: str) -> str:
    """Map common VLM spellings onto the canonical encoder names."""
    if word.startswith("sinusoid"):        # sinusoidal
        return "sinusoid"
    if word.startswith("thermo"):          # thermometer
        return "thermometer"
    if word.startswith("circ"):            # circular
        return "circular"
    if word.startswith("dens"):            # density
        return "density"
    if word.startswith("proj"):            # projection
        return "projection"
    return word


def parse_recommendation(recommendation: str) -> dict:
    """Extract HDC hyperparameters from the agent's Hyperparameters block.

    Raises on anything unparseable. Never silently defaults — a silent
    default means scoring a config the agent never recommended.
    """
    block = _extract_hyperparameter_block(recommendation or "")
    if not block.strip():
        raise ValueError("No '## Hyperparameters' block in agent output.")

    raw = {
        "dimension":     _field(block, "Dimension"),
        "quantize":      _field(block, "Quantize"),
        "encoding":      _field(block, "Encoding"),
        "retrain_iters": _field(block, r"Retrain[ \t]+iterations?"),
    }
    missing = [k for k, v in raw.items() if v is None]
    if missing:
        raise ValueError(f"Missing fields {missing} in block:\n{block}")

    enc = _normalize_encoding(_first_word(raw["encoding"]))
    if enc not in VALID_ENCODINGS:
        raise ValueError(
            f"Bad encoding: {raw['encoding']!r} (parsed {enc!r}). "
            f"Expected one of {sorted(VALID_ENCODINGS)}"
        )

    qtz = _first_word(raw["quantize"])
    if qtz in ("float", "float32", "fp32"):
        qtz = "none"
    if qtz not in VALID_QUANTIZE:
        raise ValueError(f"Bad quantize: {raw['quantize']!r}")

    dim = _first_int(raw["dimension"])
    if dim is None or not (MIN_DIM <= dim <= MAX_DIM):
        raise ValueError(
            f"Bad dimension: {raw['dimension']!r} "
            f"(must be {MIN_DIM}..{MAX_DIM})"
        )

    itr = _first_int(raw["retrain_iters"])
    if itr is None or not (0 <= itr <= MAX_RETRAIN):
        raise ValueError(
            f"Bad retrain_iters: {raw['retrain_iters']!r} "
            f"(must be 0..{MAX_RETRAIN})"
        )

    params = {"encoding": enc, "dimension": dim,
              "quantize": qtz, "retrain_iters": itr}
    logger.info(f"Parsed params: {params}")
    return params


def _parse_n_features(text: str) -> int:
    """Extract n_features from the agent's output. Optional, unused by run."""
    patterns = [
        r'n_features\s*[=:]\s*(\d+)',
        r'expected\s*feature\s*count\s*[=:]\s*(\d+)',
    ]
    for pattern in patterns:
        for m in re.findall(pattern, text, re.IGNORECASE):
            try:
                n = int(m)
                if 1 <= n <= 100000:
                    return n
            except ValueError:
                continue
    return 0


# ── Arm summaries ────────────────────────────────────────────────────
def _point_arm(name: str, result: dict, params: dict,
               constraints: dict, ref_mem: float) -> dict:
    """Summarize a single-point arm (the agent). Its front is one point."""
    ok = result.get("success", False)
    compliant = is_compliant(result, constraints) if ok else False

    # An infeasible point contributes nothing — same rule as the fronts.
    front = (
        [(result["accuracy"], result["hv_memory_kb"])]
        if (ok and compliant) else []
    )

    return {
        "name":              name,
        "kind":              "point",
        "params":            params,
        "hypervolume":       round(hypervolume_2d(front, ref_mem=ref_mem), 2),
        "n_front":           len(front),
        "best_accuracy":     result.get("accuracy") if ok else None,
        "macro_f1":          result.get("macro_f1") if ok else None,
        "balanced_accuracy": result.get("balanced_accuracy") if ok else None,
        "hv_memory_kb":      result.get("hv_memory_kb") if ok else None,
        "infer_time_ms":     result.get("infer_time_ms") if ok else None,
        "compliant":         compliant,
        "compliance":        check_compliance(result, constraints) if ok else {},
        "success":           ok,
        "pareto_front":      front,
    }


def _front_arm(name: str, opt: dict) -> dict:
    """Summarize a search arm (cold or warm). Its front is many points."""
    best = opt.get("best_result") or {}
    return {
        "name":              name,
        "kind":              "front",
        "params":            opt.get("best_params"),
        "hypervolume":       opt["hypervolume"],
        "n_front":           opt["n_front"],
        "best_accuracy":     opt.get("best_accuracy"),
        "macro_f1":          best.get("macro_f1"),
        "balanced_accuracy": best.get("balanced_accuracy"),
        "hv_memory_kb":      best.get("hv_memory_kb"),
        "infer_time_ms":     best.get("infer_time_ms"),
        "compliant":         opt["n_compliant"] > 0,
        "compliance":        {},
        "success":           opt["n_successful"] > 0,
        "pareto_front":      [
            (r["accuracy"], r["hv_memory_kb"]) for r in opt["pareto_front"]
        ],
    }


# ── Three-way validation ─────────────────────────────────────────────
def validate(
    agent_result:      dict,
    n_trials:          int        = 30,
    timeout:           int        = None,
    custom_data:       np.ndarray = None,
    custom_labels:     np.ndarray = None,
    run_cold_start:    bool       = True,
    warm_neighborhood: bool       = False,
) -> dict:
    """
    Validate an agent's HDC recommendation experimentally.

    WITHOUT a dataset: returns the recommendation as-is, no numbers.
    WITH a dataset: three-way hypervolume comparison.
    """
    logger.info("Starting experimental validation...")

    task           = agent_result.get("task", "")
    modality       = agent_result.get("modality", "tabular")
    hardware       = agent_result.get("hardware", "")
    objectives     = agent_result.get("objectives", ["accuracy"])
    constraints    = agent_result.get("constraints", {})
    recommendation = agent_result.get("recommendation", "")

    suggested_params = parse_recommendation(recommendation)

    # ── No dataset → agent-only mode ─────────────────────────────────
    if custom_data is None or custom_labels is None:
        logger.info(
            "No dataset provided — returning agent recommendation only."
        )
        return {
            "task":             task,
            "modality":         modality,
            "hardware":         hardware,
            "dataset_used":     None,
            "source":           "agent_recommended",
            "validated_params": suggested_params,
            "parsed_params":    suggested_params,

            "accuracy":         None,
            "macro_f1":         None,
            "hv_memory_kb":     None,
            "infer_time_ms":    None,

            "arms":             {},
            "hypervolumes":     {},
            "agent_run":        None,
            "warm_start":       None,
            "cold_start":       None,

            "agent_recommendation": recommendation,
            "pareto_front":         [],
            "validation_skipped":   True,
            "skip_reason":          "No dataset provided",
        }

    # ── Dataset provided → full three-way validation ─────────────────
    n_classes = len(np.unique(custom_labels))
    ref_mem = reference_memory_kb(n_classes, constraints)

    logger.info(
        f"Validating: {custom_data.shape[0]} samples, "
        f"{custom_data.shape[1]} features, {n_classes} classes, "
        f"modality={modality}"
    )
    logger.info(f"Hypervolume reference: acc=0.0, mem={ref_mem:.2f}KB")

    # ── Step 1: the agent's exact suggestion ─────────────────────────
    logger.info("Step 1/3: Running agent's parsed suggestion directly...")
    run_params = dict(suggested_params)
    agent_run  = run_hdc(
        custom_data   = custom_data,
        custom_labels = custom_labels,
        modality      = modality,
        **run_params,
    )
    if not agent_run.get("success"):
        logger.warning(f"Agent's suggestion crashed: {agent_run.get('error')}")
    else:
        logger.info(
            f"Agent: acc={agent_run['accuracy']}% f1={agent_run['macro_f1']}% "
            f"mem={agent_run['hv_memory_kb']}KB"
        )

    # ── Step 2: cold-start search ────────────────────────────────────
    cold_result = None
    if run_cold_start:
        logger.info("Step 2/3: Cold-start search (no agent prior)...")
        cold_result = optimize(
            custom_data       = custom_data,
            custom_labels     = custom_labels,
            constraints       = constraints,
            n_trials          = n_trials,
            timeout           = timeout,
            modality          = modality,
            agent_params      = None,
            warm_neighborhood = False,
        )

    # ── Step 3: warm-start search ────────────────────────────────────
    logger.info("Step 3/3: Warm-start search (agent prior)...")
    warm_result = optimize(
        custom_data       = custom_data,
        custom_labels     = custom_labels,
        constraints       = constraints,
        n_trials          = n_trials,
        timeout           = timeout,
        modality          = modality,
        agent_params      = run_params,
        warm_neighborhood = warm_neighborhood,
    )

    # ── Compare arms by hypervolume ──────────────────────────────────
    arms = {
        "agent_recommended": _point_arm(
            "agent_recommended", agent_run, run_params, constraints, ref_mem,
        ),
        "optuna_warm_start": _front_arm("optuna_warm_start", warm_result),
    }
    if cold_result is not None:
        arms["optuna_cold_start"] = _front_arm(
            "optuna_cold_start", cold_result,
        )

    hypervolumes = {k: a["hypervolume"] for k, a in arms.items()}

    source_priority = {"optuna_warm_start": 0, "optuna_cold_start": 1,
                       "agent_recommended": 2}
    ranked = sorted(
        arms.values(),
        key=lambda a: (-a["hypervolume"], source_priority[a["name"]]),
    )
    winner      = ranked[0]
    best_source = winner["name"]
    best_params = winner["params"]

    if best_source == "agent_recommended":
        best_result = agent_run
    elif best_source == "optuna_warm_start":
        best_result = warm_result.get("best_result") or agent_run
    else:
        best_result = cold_result.get("best_result") or agent_run

    # The headline research number.
    warm_hv = hypervolumes.get("optuna_warm_start", 0.0)
    cold_hv = hypervolumes.get("optuna_cold_start")
    if cold_hv:
        lift = (warm_hv - cold_hv) / cold_hv * 100
        logger.success(
            f"Hypervolume lift (warm vs cold): {lift:+.2f}% "
            f"({warm_hv:.2f} vs {cold_hv:.2f})"
        )
    else:
        lift = None

    logger.success(f"Winner (by hypervolume): {best_source}")
    for a in ranked:
        logger.info(
            f"  {a['name']:20s} HV={a['hypervolume']:12.2f} "
            f"front={a['n_front']:3d} "
            f"best_acc={a['best_accuracy']} f1={a['macro_f1']}"
        )

    output = {
        "task":             task,
        "modality":         modality,
        "hardware":         hardware,
        "dataset_used":     "custom",
        "source":           best_source,
        "validated_params": best_params,
        "parsed_params":    suggested_params,

        # Winner's metrics
        "accuracy":          best_result.get("accuracy"),
        "macro_f1":          best_result.get("macro_f1"),
        "balanced_accuracy": best_result.get("balanced_accuracy"),
        "hv_memory_kb":      best_result.get("hv_memory_kb"),
        "infer_time_ms":     best_result.get("infer_time_ms"),

        # The comparison
        "arms":              arms,
        "hypervolumes":      hypervolumes,
        "hv_lift_pct":       round(lift, 2) if lift is not None else None,
        "ref_memory_kb":     round(ref_mem, 2),

        # Full results per pathway
        "agent_run":  agent_run,
        "warm_start": warm_result,
        "cold_start": cold_result,

        "agent_recommendation": recommendation,
        "pareto_front":         warm_result["pareto_front"],
        "validation_skipped":   False,
    }

    logger.success("Validation complete.")
    return output


# ── Parser self-test ──────────────────────────────────────────────────
_GEMMA_STYLE = """## Recommended Encoding Method
**level**. The input features are continuous numeric scalars that have been
standardized via z-score normalization. Level encoding is the optimal choice,
whereas sinusoid is reserved for periodic data and random for categorical.

## Hyperparameters
- Dimension          : 8192
- Quantize           : bipolar
- Encoding           : level
- Retrain iterations : 10
- n_features         : 128

---

# Hyperparameter Tradeoffs
Random encoding would destroy meaning. Staying at none (floating-point)
would violate the power budget. Binary quantization is highly efficient.
"""

_MISTRAL_STYLE = """## Hyperparameters
- **Dimension**: 1024 (a balance between efficiency and performance)
- **Quantize**: binary (to respect the memory constraint of 128 KB)
- **Encoding**: sinusoid (as recommended above)
- **Retrain iterations**: 5 (a moderate number of iterations)
- **n_features**: 128
"""

_QWEN_STYLE = """## Hyperparameters
- Dimension          : 100000
- Quantize           : bipolar
- Encoding           : sinusoidal
- Retrain iterations : 0
- n_features         : 128
"""

_NEW_ENCODER_STYLE = """## Hyperparameters
- Dimension          : 10000
- Quantize           : none
- Encoding           : thermometer
- Retrain iterations : 20
- n_features         : 128
"""

_LLAVA_GARBAGE = """## Recommended Encoding Method
One of: sinusoid, level, or random. Explain why in 2-3 sentences.

# Hyperparameter Tradeoffs
The The The The The The The The The The The
"""

_OUT_OF_RANGE = """## Hyperparameters
- Dimension          : 4096
- Quantize           : none
- Encoding           : sinusoid
- Retrain iterations : 500
- n_features         : 128
"""


def test_parser():
    cases = [
        ("gemma4 style", _GEMMA_STYLE, {
            "encoding": "level", "dimension": 8192,
            "quantize": "bipolar", "retrain_iters": 10,
        }),
        ("mistral bold style", _MISTRAL_STYLE, {
            "encoding": "sinusoid", "dimension": 1024,
            "quantize": "binary", "retrain_iters": 5,
        }),
        ("qwen 'sinusoidal', D=100k, retrain 0", _QWEN_STYLE, {
            "encoding": "sinusoid", "dimension": 100000,
            "quantize": "bipolar", "retrain_iters": 0,
        }),
        ("new encoder (thermometer)", _NEW_ENCODER_STYLE, {
            "encoding": "thermometer", "dimension": 10000,
            "quantize": "none", "retrain_iters": 20,
        }),
    ]
    must_raise = [
        ("llava garbage", _LLAVA_GARBAGE),
        ("retrain out of range", _OUT_OF_RANGE),
    ]

    print("\n" + "=" * 62)
    print("PARSER TEST RESULTS")
    print("=" * 62)

    passed = 0
    total  = len(cases) + len(must_raise)

    for name, text, expected in cases:
        try:
            result = parse_recommendation(text)
        except ValueError as e:
            print(f"\n{name}: FAIL (raised {e})")
            continue
        ok = all(result.get(k) == v for k, v in expected.items())
        passed += ok
        print(f"\n{name}: {'PASS' if ok else 'FAIL'}")
        for k, v in expected.items():
            got = result.get(k)
            print(f"  [{'ok ' if got == v else 'BAD'}] {k}: expected={v}, got={got}")

    for name, text in must_raise:
        print(f"\n{name} (must raise): ", end="")
        try:
            parse_recommendation(text)
            print("FAIL — parser silently accepted it")
        except ValueError as e:
            passed += 1
            print(f"PASS — raised: {str(e)[:60]}")

    print(f"\nTotal: {passed}/{total} passed")
    return passed, total


# ── Main test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_parser()

    mock_agent_result = {
        "task":        "synthetic classification",
        "modality":    "tabular",
        "hardware":    "GPU",
        "objectives":  ["accuracy", "energy efficiency"],
        "constraints": {"memory_kb": 128},
        "recommendation": _GEMMA_STYLE,
    }

    print("\n" + "=" * 62)
    print("TEST 1: NO DATASET (agent-only)")
    print("=" * 62)
    result = validate(mock_agent_result)
    print(f"Validation skipped: {result['validation_skipped']}")
    print(f"Validated params  : {result['validated_params']}")

    print("\n" + "=" * 62)
    print("TEST 2: WITH SYNTHETIC DATASET (three-way hypervolume)")
    print("=" * 62)
    rng    = np.random.default_rng(42)
    data   = rng.standard_normal((300, 20)).astype(np.float32)
    labels = (data[:, 0] + data[:, 1] > 0).astype(np.int64)

    result = validate(
        mock_agent_result,
        n_trials      = 12,
        custom_data   = data,
        custom_labels = labels,
    )
    print(f"\nWinner        : {result['source']}")
    print(f"HV reference  : {result['ref_memory_kb']} KB")
    print(f"HV lift (w/c) : {result['hv_lift_pct']}%")
    print("\nPer-arm:")
    for name, arm in result["arms"].items():
        print(
            f"  {name:20s} HV={arm['hypervolume']:12.2f} "
            f"front={arm['n_front']:3d} acc={arm['best_accuracy']} "
            f"f1={arm['macro_f1']}"
        )