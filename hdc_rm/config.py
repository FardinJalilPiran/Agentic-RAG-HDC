"""
Runner-level configuration for hdc_rm.

This is the ONE file you edit to control a run:
  - which dataset(s) to evaluate
  - how many Optuna trials per dataset
  - whether to run validation at all, and whether to include the cold-start baseline

The VLM is read from the project root's .env (VLM_MODEL=...) via the
top-level config.py. Don't try to override the VLM here — it has to match
the Qdrant collection that was built for that VLM upstream.
"""
import os
import sys

# Make the project root importable so we can read the root config.py
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Inherit VLM identity from the project's .env (via the root config.py)
from config import VLM_MODEL, VLM_SLUG, QDRANT_COLLECTION

# ── What to run ──────────────────────────────────────────────────────
# Name of the dataset folder under AgenticOptimization/datasets/ to run,
# or "all" to loop through every dataset folder found.
# Examples: "cifar100", "eeg", "energy", "all"
DATASET_NAME = "attack_detection_cicids2017"

# Number of trials per pathway (warm-start AND cold-start each run this
# many — so total ≈ 2 × N_TRIALS when RUN_COLD_START=True).
#
# Budget math: the search space is
#     11 dimensions × 7 encodings × 3 quantize × 21 retrain values
#   ≈ 4,851 configurations
#
#    20 trials =  0.4% coverage — both arms are essentially random draws,
#                 and any warm-vs-cold difference is noise. Smoke test only.
#    50 trials =  1.0% coverage — enough to see whether the plumbing works.
#   100 trials =  2.1% coverage — minimum for a number you'd publish.
#   200 trials =  4.1% coverage — what the full submission should use.
#
# TPE needs ~10 random startup trials before its model does anything, so
# below ~30 you are measuring random search with extra steps.
N_TRIALS = 20

# Whether to run the three-way validation (agent / cold-start / warm-start).
# False → only call recommend(), skip the search entirely. Useful when you
# only want the agent's reasoning, not empirical numbers.
RUN_VALIDATION = True

# Whether to include the cold-start baseline. Doubles runtime, and without
# it hv_lift_pct is None — the warm-start number alone says nothing about
# whether the agent's prior helped. Leave True for any real result.
RUN_COLD_START = True

# Whether to seed the search with a small neighborhood around the agent's
# config in addition to the config itself. The agent's exact config is
# always trial 0 either way.
WARM_NEIGHBORHOOD = False

# Optional per-pathway timeout in seconds. None = no timeout.
#
# Leave at None for anything reproducible: a wall-clock cap makes the trial
# count depend on machine load, so two runs of the same config can complete
# different numbers of trials and produce different fronts.
TIMEOUT_S = None

# ── Paths (don't usually need to change) ─────────────────────────────
DATASETS_DIR = os.path.join(_ROOT, "datasets")
OUTPUT_TXT   = os.path.join(_ROOT, "ReccoemendedEncodings.txt")


# ── Sanity print ─────────────────────────────────────────────────────
if __name__ == "__main__":
    from config import VLM_TEMPERATURE, VLM_SEED

    print("=" * 60)
    print("hdc_rm run configuration")
    print("=" * 60)
    print(f"VLM_MODEL          : {VLM_MODEL}")
    print(f"VLM_SLUG           : {VLM_SLUG}")
    print(f"QDRANT_COLLECTION  : {QDRANT_COLLECTION}")
    print(f"VLM_TEMPERATURE    : {VLM_TEMPERATURE}"
          + ("" if VLM_TEMPERATURE == 0 else "   <-- not reproducible"))
    print(f"VLM_SEED           : {VLM_SEED}")
    print(f"DATASET_NAME       : {DATASET_NAME}")
    print(f"N_TRIALS           : {N_TRIALS}"
          + (f"   <-- {N_TRIALS / 4851 * 100:.1f}% coverage; HV differences "
             f"are noise" if N_TRIALS < 50 else ""))
    print(f"RUN_VALIDATION     : {RUN_VALIDATION}")
    print(f"RUN_COLD_START     : {RUN_COLD_START}"
          + ("" if RUN_COLD_START else "   <-- no baseline, hv_lift_pct=None"))
    print(f"WARM_NEIGHBORHOOD  : {WARM_NEIGHBORHOOD}")
    print(f"TIMEOUT_S          : {TIMEOUT_S}")
    print(f"DATASETS_DIR       : {DATASETS_DIR}")
    print(f"OUTPUT_TXT         : {OUTPUT_TXT}")