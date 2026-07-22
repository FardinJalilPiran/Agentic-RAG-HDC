"""
Append-only writer for ReccoemendedEncodings.txt.

Each call to append_entry() adds one numbered block. Entry numbers
auto-increment across runs by scanning the file for the highest
existing 'ENTRY #N' header — so re-running hdc_rm always extends
the log instead of overwriting it.

This file IS the paper's data record. Anything it does not write down was
not measured. In particular it records, per entry:
  - the majority-class baseline (accuracy is meaningless without it)
  - macro-F1 alongside accuracy
  - hypervolume per arm, and the warm-vs-cold lift
  - which metrics are portable and which are machine-specific
"""
import os
import re
from datetime import datetime

_ENTRY_HEADER_RE = re.compile(r'^ENTRY #(\d+)\b', re.MULTILINE)
_SEP    = "=" * 80
_SUBSEP = "-" * 40

_ARM_ORDER = ["agent_recommended", "optuna_cold_start", "optuna_warm_start"]
_ARM_LABEL = {
    "agent_recommended": "Agent (point)",
    "optuna_cold_start": "Cold-start (front)",
    "optuna_warm_start": "Warm-start (front)",
}


def _next_entry_number(output_path: str) -> int:
    if not os.path.exists(output_path):
        return 1
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return 1
    nums = [int(m.group(1)) for m in _ENTRY_HEADER_RE.finditer(text)]
    return max(nums) + 1 if nums else 1


def _fmt(v, suffix: str = "", nd: int = 2) -> str:
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.{nd}f}{suffix}"
    except (TypeError, ValueError):
        return str(v)


# ── Dataset stats ────────────────────────────────────────────────────
def _format_dataset_stats(stats: dict) -> str:
    if not stats:
        return "(dataset stats unavailable)"

    lines = []
    lines.append(f"Samples          : {stats.get('n_samples'):,}")
    lines.append(f"Features         : {stats.get('n_features'):,}")
    lines.append(f"Classes          : {stats.get('n_classes')}")
    lines.append(
        f"Majority baseline: {_fmt(stats.get('majority_rate'), ' %')} "
        f"(class {stats.get('majority_class')})"
    )
    lines.append(
        "                   ^ accuracy at or below this is a constant "
        "classifier. Read macro-F1."
    )
    lines.append(f"Imbalance ratio  : {_fmt(stats.get('imbalance_ratio'), ':1', 1)}")

    counts = stats.get("class_counts") or {}
    if counts:
        pretty = ", ".join(f"{k}:{v:,}" for k, v in sorted(counts.items()))
        lines.append(f"Class counts     : {pretty}")

    tiny = stats.get("tiny_classes") or {}
    if tiny:
        lines.append(
            f"Classes <20 samp : {tiny}  <- per-class metrics on these are "
            f"noise, and they dominate macro-F1"
        )
    return "\n".join(lines)


# ── References ───────────────────────────────────────────────────────
def _format_references(evidence: list) -> str:
    if not evidence:
        return "(no references)"

    lines = []
    n_fig = sum(1 for e in evidence if e.get("chunk_type") == "figure")
    lines.append(
        f"({len(evidence)} chunks in context — {n_fig} figure, "
        f"{len(evidence) - n_fig} text/table/abstract)"
    )
    if n_fig == 0:
        lines.append(
            "WARNING: no figure chunks reached the model. Figure grounding — "
            "the rationale for using a VLM rather than an LLM — does not "
            "apply to this run."
        )
    lines.append("")

    for e in evidence:
        idx       = e.get("citation_index", "?")
        title     = e.get("title",      "(no title)")
        year      = e.get("year",       "")
        venue     = e.get("venue",      "")
        ctype     = e.get("chunk_type", "")
        score     = e.get("score",      0.0)
        citations = e.get("citations",  0)
        arxiv     = e.get("arxiv_id",   "")
        doi       = e.get("doi",        "")

        lines.append(f"[{idx}] {title} ({year})")
        meta = [f"Type: {ctype}", f"Score: {score}"]
        if venue:
            meta.append(f"Venue: {venue}")
        if citations:
            meta.append(f"Citations: {citations}")
        lines.append("    " + "  |  ".join(meta))

        ids = []
        if arxiv:
            ids.append(f"arxiv:{arxiv}")
        if doi:
            ids.append(f"doi:{doi}")
        if ids:
            lines.append("    " + "  ".join(ids))
    return "\n".join(lines)


# ── Validation ───────────────────────────────────────────────────────
def _format_arms(arms: dict) -> str:
    """One row per pathway. Hypervolume is what makes them comparable."""
    if not arms:
        return "(no arms recorded)"

    head = (
        f"  {'Arm':<20} {'HV':>14} {'Front':>6} {'Acc %':>8} "
        f"{'MacroF1':>8} {'Mem KB':>9} {'OK':>5}"
    )
    rule = "  " + "-" * (len(head) - 2)
    rows = [head, rule]

    for name in _ARM_ORDER:
        arm = arms.get(name)
        if arm is None:
            continue
        rows.append(
            f"  {_ARM_LABEL.get(name, name):<20} "
            f"{_fmt(arm.get('hypervolume'), '', 1):>14} "
            f"{str(arm.get('n_front', 0)):>6} "
            f"{_fmt(arm.get('best_accuracy')):>8} "
            f"{_fmt(arm.get('macro_f1')):>8} "
            f"{_fmt(arm.get('hv_memory_kb')):>9} "
            f"{str(arm.get('compliant')):>5}"
        )

    for name in _ARM_ORDER:
        arm = arms.get(name)
        if arm and arm.get("params"):
            rows.append(f"  {_ARM_LABEL.get(name, name)}: {arm['params']}")

    return "\n".join(rows)


def _format_validation(v: dict) -> str:
    if v is None:
        return "(validation not run — RUN_VALIDATION=False)"
    if v.get("validation_skipped"):
        return f"SKIPPED — {v.get('skip_reason', 'unknown reason')}"

    lines = []

    # ── The research number ──────────────────────────────────────────
    hvs  = v.get("hypervolumes") or {}
    lift = v.get("hv_lift_pct")
    lines.append("HEADLINE — does the agent's prior improve the search?")
    lines.append(
        f"  Hypervolume lift (warm vs cold): {_fmt(lift, ' %')}"
    )
    lines.append(f"  Warm-start HV : {_fmt(hvs.get('optuna_warm_start'), '', 1)}")
    lines.append(f"  Cold-start HV : {_fmt(hvs.get('optuna_cold_start'), '', 1)}")
    lines.append(f"  Agent HV      : {_fmt(hvs.get('agent_recommended'), '', 1)}")
    lines.append(
        f"  HV reference  : accuracy 0 %, memory "
        f"{_fmt(v.get('ref_memory_kb'), ' KB')} | units: %-accuracy x KB"
    )
    lines.append(
        "  Only constraint-compliant configs enter a front; an infeasible "
        "arm has HV 0."
    )
    lines.append("")

    # ── Per-arm comparison ───────────────────────────────────────────
    lines.append("Three-way comparison (objectives: max accuracy, min memory):")
    lines.append(_format_arms(v.get("arms") or {}))
    lines.append("")

    # ── Winner ───────────────────────────────────────────────────────
    lines.append(f"Winner source (by HV): {v.get('source')}")
    lines.append(f"Validated params     : {v.get('validated_params')}")
    lines.append("")
    lines.append("Winning config metrics:")
    lines.append("  -- portable (hold on any machine) --")
    lines.append(f"    Accuracy          : {_fmt(v.get('accuracy'), ' %')}")
    lines.append(f"    Macro F1          : {_fmt(v.get('macro_f1'), ' %')}")
    lines.append(f"    Balanced accuracy : {_fmt(v.get('balanced_accuracy'), ' %')}")
    lines.append(f"    Inference memory  : {_fmt(v.get('hv_memory_kb'), ' KB')}")
    lines.append("  -- machine-specific (this box only, not portable) --")
    lines.append(f"    Inference time    : {_fmt(v.get('infer_time_ms'), ' ms', 4)}")

    # ── Pareto front ─────────────────────────────────────────────────
    front = v.get("pareto_front") or []
    if front:
        lines.append("")
        lines.append(f"Warm-start Pareto front ({len(front)} configs):")
        for f in front:
            lines.append(
                f"  acc={_fmt(f.get('accuracy'), ' %'):>8}  "
                f"mem={_fmt(f.get('hv_memory_kb'), ' KB'):>11}  "
                f"{f.get('params')}"
            )

    return "\n".join(lines)


# ── Entry ────────────────────────────────────────────────────────────
def append_entry(
    output_path:              str,
    vlm_model:                str,
    dataset_name:             str,
    n_trials:                 int,
    run_validation:           bool,
    run_cold_start:           bool,
    dataset_description_text: str,
    agent_result:             dict,
    validation_result:        dict,
    dataset_stats:            dict = None,
    run_meta:                 dict = None,
) -> int:
    """Append one numbered entry. Returns the entry number used."""
    entry_num = _next_entry_number(output_path)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_meta  = run_meta or {}

    lines = []
    lines.append("")
    lines.append(_SEP)
    lines.append(f"ENTRY #{entry_num}")
    lines.append(f"Timestamp: {timestamp}")
    lines.append(_SEP)
    lines.append("")
    lines.append(f"VLM            : {vlm_model}")
    lines.append(f"Dataset        : {dataset_name}")
    lines.append(f"N_TRIALS       : {n_trials}")
    lines.append(f"Run Validation : {run_validation}")
    lines.append(f"Run Cold Start : {run_cold_start}")

    # Reproducibility fields. Without these an entry is an anecdote.
    for key, label in (
        ("temperature",  "VLM temperature"),
        ("seed",         "VLM seed"),
        ("device",       "Device"),
        ("collection",   "Qdrant collection"),
    ):
        if key in run_meta:
            lines.append(f"{label:<15}: {run_meta[key]}")

    if run_meta.get("temperature") not in (0, 0.0, "0", "0.0", None):
        lines.append(
            "NOTE           : temperature > 0 — this recommendation is one "
            "sample from a distribution, not a measurement."
        )
    if n_trials < 50:
        lines.append(
            f"NOTE           : {n_trials} trials over a ~4,851-config space "
            f"is {n_trials / 4851 * 100:.1f} % coverage. Both search arms are "
            f"mostly random draws; HV differences at this budget are noise."
        )

    lines.append("")
    lines.append(_SUBSEP)
    lines.append("DATASET STATS")
    lines.append(_SUBSEP)
    lines.append(_format_dataset_stats(dataset_stats))
    lines.append("")
    lines.append(_SUBSEP)
    lines.append("DATASET DESCRIPTION (as sent to the VLM)")
    lines.append(_SUBSEP)
    lines.append(dataset_description_text)
    lines.append("")
    lines.append(_SUBSEP)
    lines.append("RECOMMENDATION (agent output — Stage 1 + 2 + 3)")
    lines.append(_SUBSEP)
    lines.append(agent_result.get("recommendation", "(no recommendation produced)"))
    lines.append("")
    lines.append(_SUBSEP)
    lines.append("REFERENCES")
    lines.append(_SUBSEP)
    lines.append(_format_references(agent_result.get("evidence", [])))
    lines.append("")
    lines.append(_SUBSEP)
    lines.append("VALIDATION RESULTS")
    lines.append(_SUBSEP)
    lines.append(_format_validation(validation_result))
    lines.append("")
    lines.append(_SEP)
    lines.append("")

    content = "\n".join(lines)
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(content)

    return entry_num