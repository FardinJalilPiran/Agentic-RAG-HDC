"""
Loads each dataset folder's preprocessed_dataset.csv and
dataset_description.txt into the shapes the runner needs.

Expected folder layout:
  datasets/<name>/
    preprocessed_dataset.csv     # features in all cols except last; last col = "label" (int)
    dataset_description.txt      # key: value, one per line

Recognized description keys (case-insensitive):
  task        : free-text problem statement (ONE long line — the parser
                splits on the first ':' per line, so a multi-line task
                would be silently truncated)
  modality    : tabular / time-series / image / text / biosignal / sensor / imu / multimodal
  hardware    : GPU / CPU / edge FPGA / MCU / ASIC / neuromorphic chip / mobile device
                NOTE: the validator measures on GPU/CPU only. Naming a target
                it cannot measure makes the agent reason about hardware this
                pipeline does not have.
  objectives  : comma-separated, e.g. "accuracy, memory efficiency"
  memory_kb   : integer — max inference memory (KB). Exact, portable.
  latency_ms  : integer — max inference latency (ms). Machine-specific.
"""
import os

import numpy as np
import pandas as pd
from loguru import logger


def parse_dataset_description(path: str) -> dict:
    """Parse a key: value file into recommend(**kwargs) plus raw text.

    Output keys: task, modality, hardware, objectives, constraints, _raw_text
    """
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    raw = {}
    for line in raw_text.splitlines():
        line = line.rstrip()
        if not line.strip() or ":" not in line:
            continue
        key, _, value = line.partition(":")
        raw[key.strip().lower()] = value.strip()

    task     = raw.get("task",     "")
    modality = raw.get("modality", "tabular")

    # GPU by default. "edge FPGA" tells the model to reason about XNOR and
    # popcount hardware this pipeline does not have; it then picks
    # quantization for that hardware, and the GPU evaluation punishes it.
    hardware = raw.get("hardware", "GPU")
    if hardware not in ("GPU", "CPU"):
        logger.warning(
            f"hardware='{hardware}' in {os.path.basename(path)} cannot be "
            f"measured by the validator (it runs on GPU). The agent will "
            f"target hardware that is never evaluated — accuracy from this "
            f"run is not a fair test of the recommendation."
        )

    obj_str    = raw.get("objectives", "accuracy, memory efficiency")
    objectives = [o.strip() for o in obj_str.split(",") if o.strip()]

    constraints = {}
    for k in ("latency_ms", "memory_kb"):
        if k in raw:
            try:
                constraints[k] = int(raw[k])
            except ValueError:
                logger.warning(f"Could not parse {k}={raw[k]!r} as int in {path}")

    if not task:
        logger.warning(
            f"Empty task field in {path} — the agent gets no problem context"
        )
    if "[" in task and "]" in task:
        logger.warning(
            f"task in {os.path.basename(path)} contains '[...]' — check for "
            f"unfilled template placeholders. The VLM receives them verbatim."
        )

    return {
        "task":        task,
        "modality":    modality,
        "hardware":    hardware,
        "objectives":  objectives,
        "constraints": constraints,
        "_raw_text":   raw_text.rstrip(),
    }


def load_preprocessed_csv(path: str):
    """Load preprocessed_dataset.csv into NumPy arrays.

    Returns:
      features : (n_samples, n_features) float32
      labels   : (n_samples,) int64 — guaranteed contiguous 0..n_classes-1
    """
    df = pd.read_csv(path)

    if "label" not in df.columns:
        raise ValueError(
            f"Expected a 'label' column as the last column in {path}, "
            f"but found columns: {list(df.columns)[:5]}..."
        )

    raw_labels = df["label"].astype(np.int64).values
    features   = df.drop(columns=["label"]).astype(np.float32).values

    # Re-encode labels to contiguous 0..n_classes-1. Majority-vote windowing
    # (e.g. CICIDS2017) can leave the label set sparse — {0,1,2,5,7,9,10,12}.
    # The validator assumes labels live in [0, n_classes).
    unique_labels = np.unique(raw_labels)
    expected      = np.arange(len(unique_labels))
    if not np.array_equal(unique_labels, expected):
        logger.warning(
            f"Labels in {os.path.basename(path)} are not contiguous 0..N-1. "
            f"Found {unique_labels.tolist()} — remapping to {expected.tolist()}."
        )
        lut = np.full(int(unique_labels.max()) + 1, -1, dtype=np.int64)
        for new, old in enumerate(unique_labels):
            lut[old] = new
        labels = lut[raw_labels]
    else:
        labels = raw_labels

    n_classes = len(np.unique(labels))
    logger.info(
        f"Loaded {os.path.basename(path)}: "
        f"{features.shape[0]:,} samples x {features.shape[1]:,} features, "
        f"{n_classes} classes"
    )

    # The validator calls train_test_split(..., stratify=labels), which needs
    # every class to have >= 2 samples.
    _, counts = np.unique(labels, return_counts=True)
    if counts.min() < 2:
        logger.warning(
            f"Some classes have <2 samples (min={counts.min()}). "
            f"Stratified train/test split will fail during validation."
        )

    return features, labels


def dataset_stats(features: np.ndarray, labels: np.ndarray) -> dict:
    """
    Facts every entry needs recorded next to its accuracy number.

    The majority-class rate is the score a constant classifier gets. Without
    it, "91% accuracy" on a 63%-majority dataset is unreadable — it could be
    a good model or it could be BENIGN-plus-three-big-attacks with every
    minority class at zero.
    """
    uniq, counts = np.unique(labels, return_counts=True)
    n_samples    = int(len(labels))
    maj_idx      = int(np.argmax(counts))

    return {
        "n_samples":       n_samples,
        "n_features":      int(features.shape[1]),
        "n_classes":       int(len(uniq)),
        "class_counts":    {int(k): int(v) for k, v in zip(uniq, counts)},
        "majority_class":  int(uniq[maj_idx]),
        "majority_rate":   float(counts[maj_idx] / n_samples * 100),
        "imbalance_ratio": float(counts.max() / counts.min()),
        "tiny_classes":    {
            int(k): int(v) for k, v in zip(uniq, counts) if v < 20
        },
    }


def log_dataset_stats(stats: dict) -> None:
    """Print the stats that decide how the results must be read."""
    logger.info(
        f"Dataset: {stats['n_samples']:,} samples, {stats['n_features']} "
        f"features, {stats['n_classes']} classes"
    )
    logger.warning(
        f"Majority-class baseline: {stats['majority_rate']:.2f}% "
        f"(class {stats['majority_class']}). Accuracy at or below this is a "
        f"constant classifier — read macro-F1."
    )
    logger.info(f"Imbalance ratio: {stats['imbalance_ratio']:.1f}:1")
    if stats["tiny_classes"]:
        logger.warning(
            f"Classes with <20 samples: {stats['tiny_classes']}. Under an "
            f"80/20 split these have a handful of test samples each — their "
            f"per-class metrics are noise, and they dominate macro-F1."
        )