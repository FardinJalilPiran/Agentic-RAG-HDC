"""
╔══════════════════════════════════════════════════════════════════════╗
║  THIS FILE GOES AT:   hdc_rm/runner.py                                ║
║  NOT at src/validator/hdc_runner.py — that is a different file.       ║
║  Verify: grep -c "def main" hdc_rm/runner.py   -> 1                   ║
╚══════════════════════════════════════════════════════════════════════╝

hdc_rm — bypass the UI/API and run the agent + validator directly.

THIS is the file you launch:  python -m hdc_rm.runner
It prints an "hdc_rm runner" banner on startup. If you instead see
"--- every encoding, D=512 ---", you are running hdc_runner.py by mistake.

Reads settings from hdc_rm/config.py, loops the requested dataset(s),
calls recommend() then validate(), and appends one entry per dataset to
ReccoemendedEncodings.txt.

Usage:
    python -m hdc_rm.runner
"""
import os
import sys
import time
import traceback

from loguru import logger

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import (
    VLM_MODEL, QDRANT_COLLECTION, VLM_TEMPERATURE, VLM_SEED, DEVICE,
)
from src.agent.agent import recommend
from src.validator.experimental_validator import validate

from hdc_rm.config import (
    DATASET_NAME, N_TRIALS, RUN_VALIDATION, RUN_COLD_START,
    WARM_NEIGHBORHOOD, TIMEOUT_S, DATASETS_DIR, OUTPUT_TXT,
)
from hdc_rm.dataset_loader import (
    parse_dataset_description, load_preprocessed_csv,
    dataset_stats, log_dataset_stats,
)
from hdc_rm.log_writer import append_entry


def _run_meta() -> dict:
    """Reproducibility fields recorded in every entry."""
    return {
        "temperature": VLM_TEMPERATURE,
        "seed":        VLM_SEED,
        "device":      DEVICE,
        "collection":  QDRANT_COLLECTION,
    }


def _discover_datasets() -> list[str]:
    """Return dataset folder names to process."""
    if DATASET_NAME.lower() != "all":
        return [DATASET_NAME]

    if not os.path.isdir(DATASETS_DIR):
        logger.error(f"Datasets dir not found: {DATASETS_DIR}")
        return []

    names = sorted(
        d for d in os.listdir(DATASETS_DIR)
        if os.path.isdir(os.path.join(DATASETS_DIR, d))
        and os.path.exists(
            os.path.join(DATASETS_DIR, d, "dataset_description.txt")
        )
    )
    logger.info(f"Discovered {len(names)} dataset(s): {names}")
    return names


def _print_summary(name: str, val: dict) -> None:
    """One-screen summary. Mirrors what log_writer records."""
    if val is None:
        print(f"\n  {name}: validation not run")
        return
    if val.get("validation_skipped"):
        print(f"\n  {name}: validation SKIPPED — {val.get('skip_reason')}")
        return

    hvs  = val.get("hypervolumes") or {}
    arms = val.get("arms") or {}

    print(f"\n  {'Arm':<22}{'HV':>14}{'Front':>7}{'Acc %':>9}{'MacroF1':>9}{'Mem KB':>10}")
    print("  " + "-" * 71)
    for key, label in (
        ("agent_recommended", "Agent (point)"),
        ("optuna_cold_start", "Cold-start (front)"),
        ("optuna_warm_start", "Warm-start (front)"),
    ):
        a = arms.get(key)
        if not a:
            continue
        f = lambda v, nd=2: ("n/a" if v is None else f"{float(v):.{nd}f}")
        print(
            f"  {label:<22}{f(a.get('hypervolume'), 1):>14}"
            f"{str(a.get('n_front', 0)):>7}"
            f"{f(a.get('best_accuracy')):>9}"
            f"{f(a.get('macro_f1')):>9}"
            f"{f(a.get('hv_memory_kb')):>10}"
        )

    lift = val.get("hv_lift_pct")
    print()
    if lift is None:
        print("  Hypervolume lift : n/a (no cold-start baseline — nothing to compare)")
    else:
        print(f"  Hypervolume lift : {lift:+.2f}%  (warm vs cold, same trial budget)")
        print("  ^ THE research number: did the agent's prior carry information?")
    print(f"  Winner (by HV)   : {val.get('source')}")
    print(f"  Winning params   : {val.get('validated_params')}")


def process_dataset(name: str) -> bool:
    """Run one dataset end-to-end. Returns True on success."""
    folder   = os.path.join(DATASETS_DIR, name)
    desc_fp  = os.path.join(folder, "dataset_description.txt")
    csv_fp   = os.path.join(folder, "preprocessed_dataset.csv")

    if not os.path.exists(desc_fp):
        logger.error(f"[{name}] missing dataset_description.txt — skipping")
        return False

    logger.info("=" * 70)
    logger.info(f"[{name}] starting")
    logger.info("=" * 70)

    # ── Description ──────────────────────────────────────────────────
    desc = parse_dataset_description(desc_fp)
    logger.info(f"[{name}] modality={desc['modality']} hardware={desc['hardware']}")
    logger.info(f"[{name}] objectives={desc['objectives']}")
    logger.info(f"[{name}] constraints={desc['constraints']}")

    # ── Dataset ──────────────────────────────────────────────────────
    features, labels, stats = None, None, None
    if RUN_VALIDATION:
        if not os.path.exists(csv_fp):
            logger.warning(
                f"[{name}] no preprocessed_dataset.csv — validation will be "
                f"SKIPPED (recommendation only, no numbers)"
            )
        else:
            features, labels = load_preprocessed_csv(csv_fp)
            stats = dataset_stats(features, labels)
            log_dataset_stats(stats)

    # ── Agent ────────────────────────────────────────────────────────
    logger.info(f"[{name}] calling agent...")
    t0 = time.time()
    agent_result = recommend(
        task        = desc["task"],
        modality    = desc["modality"],
        hardware    = desc["hardware"],
        objectives  = desc["objectives"],
        constraints = desc["constraints"],
    )
    logger.info(f"[{name}] agent done in {time.time() - t0:.1f}s")

    if "error" in agent_result:
        logger.error(f"[{name}] agent failed: {agent_result['error']}")
        return False

    n_fig = agent_result.get("n_figure_chunks_used", 0)
    logger.info(
        f"[{name}] context: {agent_result.get('total_chunks_used')} chunks "
        f"({n_fig} figure)"
    )

    # ── Validation ───────────────────────────────────────────────────
    validation_result = None
    if RUN_VALIDATION:
        logger.info(f"[{name}] validating ({N_TRIALS} trials/pathway)...")
        t0 = time.time()
        try:
            validation_result = validate(
                agent_result      = agent_result,
                n_trials          = N_TRIALS,
                timeout           = TIMEOUT_S,
                custom_data       = features,
                custom_labels     = labels,
                run_cold_start    = RUN_COLD_START,
                warm_neighborhood = WARM_NEIGHBORHOOD,
            )
            logger.info(f"[{name}] validation done in {time.time() - t0:.1f}s")

        except ValueError as e:
            # parse_recommendation raises on unparseable VLM output. That is a
            # RESULT — a format-compliance failure for this model — not a
            # crash. It must be recorded, or the entry silently vanishes and
            # the paper's table has an unexplained gap.
            logger.error(f"[{name}] unparseable agent output: {e}")
            validation_result = {
                "validation_skipped": True,
                "skip_reason": (
                    f"FORMAT-COMPLIANCE FAILURE — {VLM_MODEL} did not emit a "
                    f"parseable '## Hyperparameters' block. Parser error: {e}"
                ),
                "validated_params": None,
                "source":           "parse_failure",
            }

    # ── Log ──────────────────────────────────────────────────────────
    entry_num = append_entry(
        output_path              = OUTPUT_TXT,
        vlm_model                = VLM_MODEL,
        dataset_name             = name,
        n_trials                 = N_TRIALS,
        run_validation           = RUN_VALIDATION,
        run_cold_start           = RUN_COLD_START,
        dataset_description_text = desc["_raw_text"],
        agent_result             = agent_result,
        validation_result        = validation_result,
        dataset_stats            = stats,
        run_meta                 = _run_meta(),
    )
    logger.success(f"[{name}] wrote ENTRY #{entry_num} → {OUTPUT_TXT}")

    _print_summary(name, validation_result)
    return True


def main() -> None:
    logger.info("=" * 70)
    logger.info("hdc_rm runner")
    logger.info("=" * 70)
    logger.info(f"VLM         : {VLM_MODEL}")
    logger.info(f"Collection  : {QDRANT_COLLECTION}")
    logger.info(f"Temperature : {VLM_TEMPERATURE}  seed: {VLM_SEED}")
    logger.info(f"Device      : {DEVICE}")
    logger.info(f"Dataset     : {DATASET_NAME}")
    logger.info(f"Trials      : {N_TRIALS}")
    logger.info(f"Validation  : {RUN_VALIDATION} (cold start: {RUN_COLD_START})")
    logger.info(f"Output      : {OUTPUT_TXT}")

    if VLM_TEMPERATURE != 0:
        logger.warning(
            f"VLM_TEMPERATURE={VLM_TEMPERATURE} — recommendations are samples "
            f"from a distribution, not measurements. Set VLM_TEMPERATURE=0 in "
            f".env for anything going in the paper."
        )
    if RUN_VALIDATION and not RUN_COLD_START:
        logger.warning(
            "RUN_COLD_START=False — no baseline, so hv_lift_pct will be None. "
            "The warm-start number alone says nothing about whether the "
            "agent's prior helped."
        )
    if RUN_VALIDATION and N_TRIALS < 50:
        logger.warning(
            f"N_TRIALS={N_TRIALS} over a ~4,851-config space is "
            f"{N_TRIALS / 4851 * 100:.1f}% coverage. Both arms are mostly "
            f"random draws; HV differences at this budget are noise. Use 100+ "
            f"for anything publishable."
        )

    datasets = _discover_datasets()
    if not datasets:
        logger.error("No datasets to process.")
        return

    ok, failed = [], []
    for name in datasets:
        try:
            (ok if process_dataset(name) else failed).append(name)
        except Exception as e:
            logger.error(f"[{name}] crashed: {e}")
            traceback.print_exc()
            failed.append(name)

    logger.info("=" * 70)
    logger.success(f"Completed: {len(ok)}/{len(datasets)} → {ok}")
    if failed:
        logger.error(f"Failed: {failed}")
    logger.info(f"Log: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()