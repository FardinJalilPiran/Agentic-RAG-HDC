"""
Multi-objective hyperparameter optimization for HDC configs.

OBJECTIVES
    maximize accuracy (%)      — measured, hardware-independent
    minimize hv_memory_kb      — exact closed form, hardware-independent

Both objectives are portable: they hold on any machine. Latency is measured
and reported but NOT optimized, because it is a property of config x machine,
not of the config alone.

SAMPLER
    Multi-objective TPESampler (MOTPE), not NSGA-II. NSGA-II is evolutionary
    and needs several generations (population_size x 4+ trials) before it does
    anything but random search; at n_trials=20-100 it would be a random
    baseline wearing an algorithm's name. TPE is sample-efficient at small
    budgets and accepts enqueued warm-start trials naturally.

CONSTRAINTS
    Enforced via constraints_func (proper constrained optimization), not the
    old x0.5 score penalty, which was an arbitrary hack.

OUTPUT
    A Pareto front, not a single best config. Arms are compared by
    HYPERVOLUME: the objective-space area dominated by a front, measured
    against a fixed reference point. A single point (the agent's config) has
    a hypervolume too, so all three arms compare on one scalar.

Requires custom_data + custom_labels — no inner datasets.
"""
import optuna
import numpy as np
from loguru import logger

from src.validator.hdc_runner import (
    run_hdc, memory_kb, VALID_ENCODINGS, QUANT_BITS,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Fixed search space ────────────────────────────────────────────────
VALID_DIMS = [1000, 2000, 5000, 8000, 10000, 20000, 50000, 80000, 100000]
VALID_QUANTIZE  = ["none", "binary", "bipolar"]
MAX_RETRAIN     = 20
SEED            = 42

# Sorted list form for the sampler (VALID_ENCODINGS is a set)
ENCODING_CHOICES = sorted(VALID_ENCODINGS)

# Objective value returned for a crashed trial: worst on both axes.
FAILED_ACCURACY = 0.0


# ── Constraint compliance ─────────────────────────────────────────────
def check_compliance(result: dict, constraints: dict) -> dict:
    """Per-constraint pass/fail for one HDC result. True = within budget."""
    constraints = constraints or {}
    return {
        "latency_ok": not (
            constraints.get("latency_ms")
            and result.get("infer_time_ms", 0) > constraints["latency_ms"]
        ),
        "memory_ok": not (
            constraints.get("memory_kb")
            and result.get("hv_memory_kb", 0) > constraints["memory_kb"]
        ),
    }


def is_compliant(result: dict, constraints: dict) -> bool:
    """True only if every stated constraint is satisfied."""
    return all(check_compliance(result, constraints).values())


def constraint_violations(result: dict, constraints: dict) -> list:
    """Violation magnitudes for Optuna's constraints_func. <= 0 is feasible."""
    constraints = constraints or {}
    v = []
    if constraints.get("memory_kb"):
        v.append(result.get("hv_memory_kb", 0.0) - constraints["memory_kb"])
    if constraints.get("latency_ms"):
        v.append(result.get("infer_time_ms", 0.0) - constraints["latency_ms"])
    return v or [0.0]


# ── Reference point + hypervolume ────────────────────────────────────
def reference_memory_kb(n_classes: int, constraints: dict = None) -> float:
    """Hypervolume reference on the memory axis = the nadir of the FEASIBLE
    region. If a memory budget exists, that IS the nadir: no compliant config
    can exceed it. Using the whole space's worst case instead makes every
    feasible point look equally cheap and collapses HV onto accuracy alone."""
    budget = (constraints or {}).get("memory_kb")
    if budget:
        return float(budget)
    return memory_kb(max(VALID_DIMS), n_classes, "none")


def worst_case_memory_kb(n_classes: int) -> float:
    """True space maximum — the objective value returned for crashed trials."""
    return memory_kb(max(VALID_DIMS), n_classes, "none")


def hypervolume_2d(points: list, ref_acc: float = 0.0,
                   ref_mem: float = None) -> float:
    """
    Hypervolume of a 2-objective front: maximize accuracy, minimize memory.

    points  : list of (accuracy, memory_kb)
    ref_acc : accuracy floor   (dominated region starts here)
    ref_mem : memory ceiling   (dominated region ends here)

    Returns the area of objective space dominated by the front, in
    units of %-accuracy x KB. Larger is better. A single point has a
    hypervolume, so a point and a front are directly comparable.
    """
    if ref_mem is None:
        raise ValueError("ref_mem is required — pass reference_memory_kb(C).")

    # Transform to a maximize/maximize problem in the positive quadrant.
    pts = [
        (a - ref_acc, ref_mem - m)
        for a, m in points
        if a > ref_acc and m < ref_mem
    ]
    if not pts:
        return 0.0

    pts.sort(key=lambda p: -p[0])   # accuracy descending

    hv   = 0.0
    prev = 0.0
    for a, m in pts:
        if m > prev:
            hv += a * (m - prev)
            prev = m
    return hv


def pareto_filter(points: list) -> list:
    """
    Keep only non-dominated (accuracy, memory_kb, payload) entries.
    A dominates B if A is >= on accuracy and <= on memory, strictly better
    on at least one.
    """
    front = []
    for p in points:
        dominated = any(
            (q["accuracy"] >= p["accuracy"])
            and (q["hv_memory_kb"] <= p["hv_memory_kb"])
            and (q["accuracy"] > p["accuracy"]
                 or q["hv_memory_kb"] < p["hv_memory_kb"])
            for q in points
        )
        if not dominated:
            front.append(p)
    front.sort(key=lambda p: -p["accuracy"])
    return front


# ── Search space ──────────────────────────────────────────────────────
def get_search_space(trial: optuna.Trial) -> dict:
    """Categorical search space. Constraints handled by constraints_func."""
    return {
        "dimension":     trial.suggest_categorical("dimension", VALID_DIMS),
        "encoding":      trial.suggest_categorical("encoding", ENCODING_CHOICES),
        "quantize":      trial.suggest_categorical("quantize", VALID_QUANTIZE),
        "retrain_iters": trial.suggest_int("retrain_iters", 0, MAX_RETRAIN),
    }


# ── Objective ─────────────────────────────────────────────────────────
def build_objective(
    custom_data:   np.ndarray,
    custom_labels: np.ndarray,
    constraints:   dict,
    modality:      str,
    worst_mem:     float,      
):
    """Build the 2-objective function. Context captured via closure."""

    def objective(trial: optuna.Trial):
        params = get_search_space(trial)

        result = run_hdc(
            custom_data   = custom_data,
            custom_labels = custom_labels,
            modality      = modality,
            **params,
        )

        trial.set_user_attr("hdc_result", result)
        trial.set_user_attr("compliant", is_compliant(result, constraints))
        trial.set_user_attr(
            "constraint_violations", constraint_violations(result, constraints),
        )

        if not result.get("success"):
            return FAILED_ACCURACY, worst_mem   # worst on both axes

        return result["accuracy"], result["hv_memory_kb"]

    return objective


def _constraints_func(trial) -> list:
    """Read violations recorded by the objective. <= 0 means feasible."""
    return trial.user_attrs.get("constraint_violations", [0.0])


# ── Warm-start helpers ────────────────────────────────────────────────
def _snap_agent_params(agent_params: dict) -> dict:
    """Clamp the agent's suggestion into the actual search space.

    Encoding and quantize are validated upstream by parse_recommendation,
    so anything invalid here is a programming error, not a model error.
    """
    enc   = agent_params["encoding"]
    quant = agent_params["quantize"]
    dim   = agent_params["dimension"]
    iters = agent_params["retrain_iters"]

    if enc not in ENCODING_CHOICES:
        raise ValueError(f"encoding {enc!r} not in {ENCODING_CHOICES}")
    if quant not in VALID_QUANTIZE:
        raise ValueError(f"quantize {quant!r} not in {VALID_QUANTIZE}")

    snapped_dim = min(VALID_DIMS, key=lambda d: abs(d - dim))
    if snapped_dim != dim:
        logger.warning(f"Agent dimension {dim} snapped to {snapped_dim}")

    return {
        "dimension":     snapped_dim,
        "encoding":      enc,
        "quantize":      quant,
        "retrain_iters": int(max(0, min(MAX_RETRAIN, iters))),
    }


def _neighborhood_seeds(warm: dict) -> list:
    """
    Trials enqueued around the agent's suggestion.

    The agent's exact config is ALWAYS seeds[0] (Optuna trial 0), so the
    warm-start front provably contains the agent's own point.
    """
    seeds = [warm]

    idx = VALID_DIMS.index(warm["dimension"])
    for d_idx in (idx - 1, idx + 1):
        if 0 <= d_idx < len(VALID_DIMS):
            s = dict(warm)
            s["dimension"] = VALID_DIMS[d_idx]
            seeds.append(s)

    for q in VALID_QUANTIZE:
        if q != warm["quantize"]:
            s = dict(warm)
            s["quantize"] = q
            seeds.append(s)
            break

    return seeds


# ── Main optimization entry point ─────────────────────────────────────
def optimize(
    custom_data:       np.ndarray,
    custom_labels:     np.ndarray,
    constraints:       dict = None,
    objectives:        list = None,   # kept for API compat; unused
    n_trials:          int  = 30,
    timeout:           int  = None,
    modality:          str  = "tabular",
    agent_params:      dict = None,
    warm_neighborhood: bool = False,
) -> dict:
    """
    Multi-objective search over HDC configs: max accuracy, min memory.

    Returns a Pareto front plus its hypervolume — NOT a single best config.

    Args:
        constraints  : {"memory_kb": N, "latency_ms": N, "power_mw": N}
        objectives   : ignored (objectives are fixed: accuracy + memory)
        agent_params : agent's suggestion for warm start; None = cold start
    """
    if custom_data is None or custom_labels is None:
        raise ValueError(
            "optimize() requires custom_data and custom_labels. "
            "No inner/benchmark datasets — provide user data or skip Optuna."
        )

    constraints = constraints or {}
    n_classes = len(np.unique(custom_labels))
    ref_mem   = reference_memory_kb(n_classes, constraints)   # HV reference (the budget)
    worst_mem = worst_case_memory_kb(n_classes)               # failed-trial value

    logger.info(
        f"Multi-objective search: {custom_data.shape[0]} samples, "
        f"{custom_data.shape[1]} features, {n_classes} classes, "
        f"modality={modality}"
    )
    logger.info(f"Objectives : maximize accuracy, minimize hv_memory_kb")
    logger.info(f"Trials     : {n_trials}")
    logger.info(f"Constraints: {constraints}")
    logger.info(f"HV ref     : acc=0.0, mem={ref_mem:.2f}KB")
    logger.info(f"Warm start : {agent_params is not None}")

    study = optuna.create_study(
        directions = ["maximize", "minimize"],
        sampler    = optuna.samplers.TPESampler(
            seed             = SEED,
            constraints_func = _constraints_func,
        ),
    )

    # ── Warm start ────────────────────────────────────────────────────
    if agent_params:
        warm = _snap_agent_params(agent_params)
        logger.info(f"Warm-start params (snapped): {warm}")
        seeds = _neighborhood_seeds(warm) if warm_neighborhood else [warm]
        logger.info(f"Enqueueing {len(seeds)} seed trial(s)")
        for s in seeds:
            study.enqueue_trial(s)

    # ── Run ───────────────────────────────────────────────────────────
    objective_fn = build_objective(
        custom_data   = custom_data,
        custom_labels = custom_labels,
        constraints   = constraints,
        modality      = modality,
        worst_mem     = worst_mem,
    )

    study.optimize(
        objective_fn,
        n_trials          = n_trials,
        timeout           = timeout,
        show_progress_bar = True,
    )

    # ── Aggregate ─────────────────────────────────────────────────────
    completed = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]

    all_results = [
        {
            "trial":         t.number,
            "params":        t.params,
            "accuracy":      t.values[0],
            "hv_memory_kb":  t.values[1],
            "compliant":     t.user_attrs.get("compliant", False),
            "hdc":           t.user_attrs.get("hdc_result", {}),
        }
        for t in completed
        if t.values is not None
    ]

    ok_results        = [r for r in all_results if r["hdc"].get("success")]
    compliant_results = [r for r in ok_results if r["compliant"]]

    # Front over compliant trials only — an infeasible config is not a
    # solution, however good it looks on the objectives.
    front    = pareto_filter(compliant_results) if compliant_results else []
    hv       = hypervolume_2d(
        [(r["accuracy"], r["hv_memory_kb"]) for r in front], ref_mem=ref_mem,
    )

    # Highest-accuracy compliant point — for single-number reporting.
    best_compliant = (
        max(compliant_results, key=lambda r: r["accuracy"])
        if compliant_results else None
    )

    output = {
        "pareto_front":   front,
        "hypervolume":    round(hv, 2),
        "ref_memory_kb":  round(ref_mem, 2),

        "best_params":    best_compliant["params"] if best_compliant else None,
        "best_result":    best_compliant["hdc"]    if best_compliant else None,
        "best_accuracy":  best_compliant["accuracy"] if best_compliant else None,

        "all_trials":     sorted(all_results, key=lambda r: -r["accuracy"]),
        "n_trials":       len(study.trials),
        "n_completed":    len(completed),
        "n_successful":   len(ok_results),
        "n_compliant":    len(compliant_results),
        "n_front":        len(front),
        "modality":       modality,
        "constraints":    constraints,
        "warm_started":   agent_params is not None,
    }

    logger.success(
        f"Search done. Front size={len(front)} HV={hv:.2f} "
        f"compliant={len(compliant_results)}/{len(ok_results)}"
    )
    if best_compliant:
        logger.success(
            f"Best compliant: acc={best_compliant['accuracy']:.2f}% "
            f"mem={best_compliant['hv_memory_kb']:.2f}KB "
            f"{best_compliant['params']}"
        )
    else:
        logger.warning("No compliant trial found — check the memory budget.")

    return output


# ── Self-test (synthetic data) ────────────────────────────────────────
if __name__ == "__main__":
    rng    = np.random.default_rng(SEED)
    data   = rng.standard_normal((300, 30)).astype(np.float32)
    labels = (data[:, 0] + data[:, 1] > 0).astype(np.int64)

    agent_suggestion = {
        "dimension":     1024,
        "encoding":      "level",
        "quantize":      "bipolar",
        "retrain_iters": 10,
    }

    result = optimize(
        custom_data   = data,
        custom_labels = labels,
        constraints   = {"memory_kb": 128},
        n_trials      = 15,
        modality      = "tabular",
        agent_params  = agent_suggestion,
    )

    print("\n" + "=" * 62)
    print("MULTI-OBJECTIVE RESULTS — Warm Start")
    print("=" * 62)
    print(f"Warm started : {result['warm_started']}")
    print(f"Hypervolume  : {result['hypervolume']} (ref mem "
          f"{result['ref_memory_kb']} KB)")
    print(f"Front size   : {result['n_front']}")
    print(f"Compliant    : {result['n_compliant']}/{result['n_successful']}")
    print("\nPareto front (accuracy vs memory):")
    for r in result["pareto_front"]:
        print(
            f"  acc={r['accuracy']:6.2f}%  mem={r['hv_memory_kb']:8.2f}KB  "
            f"{r['params']}"
        )