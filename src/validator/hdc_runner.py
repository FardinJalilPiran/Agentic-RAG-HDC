"""
╔══════════════════════════════════════════════════════════════════════╗
║  THIS FILE GOES AT:   src/validator/hdc_runner.py                     ║
║  NOT at hdc_rm/runner.py — that is a different file.                  ║
║  Verify: grep -c "def run_hdc" src/validator/hdc_runner.py   -> 1     ║
╚══════════════════════════════════════════════════════════════════════╝

HDC experiment runner.

Runs a single HDC training + inference cycle on user-provided data.
Called by the optimizer and the validator. Has NO main() — running it
directly executes only the synthetic self-test at the bottom.

MODEL (fixed; only the encoding config is searched):
    encode(x) -> bundle per class -> perceptron retrain (LR=1) ->
    quantize class HVs + queries -> cosine argmax

This is the canonical HDC classifier (OnlineHD / AdaptHD lineage). It is held
fixed on purpose: the research question is whether a VLM can pick its encoding
parameters, so the classifier is a controlled variable.

REPORTED METRICS (inference-side only):
  - accuracy (%)             — measured, hardware-independent
  - macro_f1 (%)             — measured, hardware-independent
  - balanced_accuracy (%)    — measured, hardware-independent
  - hv_memory_kb             — exact closed form, hardware-independent
  - infer_time_ms            — MEASURED ON THIS MACHINE ONLY. Not portable.
  - bit_ops_per_inference    — operation count. Reported, never optimized:
                               it is ~(n_features x 32) x dimension, i.e.
                               almost pure dimension, so it carries little
                               information beyond D. It exists to document
                               why quantization saves ~7% of the WORK but
                               32x of the MEMORY.

Nothing here measures power or energy. That would require hardware.

Training is ALWAYS full precision. Only class hypervectors and query
encodings are quantized, and only at inference. This means the encoder runs
in float32 regardless of `quantize`. Real HDC hardware binarizes the item
memory too; this is a stated limitation, not an oversight.

ENCODINGS
  Direct (x -> HV, no ID binding):
    sinusoid   — torchhd Sinusoid (random Fourier features)
    density    — torchhd Density
    projection — torchhd Projection (rows on the unit sphere; preserves
                 input-space similarity)
  ID-bind (per-feature value HV bound with a position ID HV, then bundled):
    level       — Level HVs: adjacent bins are SIMILAR (ordinal)
    thermometer — Thermometer HVs: monotone code (ordinal)
    circular    — Circular HVs: wraps around (periodic values only)
    random      — unstructured random HVs per bin: adjacent bins are
                  DISSIMILAR (categorical treatment)

  NOTE: every encoder consumes a FLAT (batch, n_features) vector. There is no
  image/sequence encoder in HDC — structure would have to enter through the ID
  hypervectors, and these IDs are unstructured. The encoder is therefore a bag
  of features: it does not model time or spatial adjacency, whatever the data
  originally was.

QUANTIZATION (inference only):
  none    — float32, cosine similarity           (32 bits/elem)
  bipolar — {-1, +1}, cosine similarity          ( 1 bit/elem)
  binary  — { 0,  1}, Hamming similarity         ( 1 bit/elem)

  binary+Hamming and bipolar+cosine are argmax-equivalent (matches =
  (dot + D)/2 is monotone in dot, and bipolar HVs all have norm sqrt(D)).
  Expect identical accuracy. The real axis is quantized vs full precision.
"""
import time

import torch
import numpy as np
from loguru import logger
from torchhd import embeddings
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

from config import DEVICE as CFG_DEVICE

# ── Config ────────────────────────────────────────────────────────────
DEVICE = CFG_DEVICE if torch.cuda.is_available() else "cpu"
SEED   = 42

# Number of quantization levels for ID-bind encoders. Fixed, not searched —
# adding it to the search space would multiply an already 4,851-config space.
N_LEVELS = 100

# The level grid's bounds are NOT hardcoded. They are derived from the TRAIN
# split at runtime, because different modalities produce different ranges:
# StandardScaler leaves ~[-3, 3] with heavy tails; MinMaxScaler leaves [0, 1];
# L2 row-normalization leaves something else again. A fixed [-3, 3] would put
# min-max'd image data into ~17 of 100 levels and silently discard 83% of the
# encoder's resolution. Percentiles rather than min/max, because a single
# outlier would stretch the grid and collapse all real data into a few levels.
LEVEL_QUANTILE      = 0.01        # clip the extreme 1% per side
LEVEL_SAMPLE_VALUES = 5_000_000   # cap for the percentile computation

# Storage cost per hypervector element, by quantization mode.
# bipolar {-1,+1} and binary {0,1} are both a single bit.
QUANT_BITS = {"binary": 1, "bipolar": 1, "none": 32}

# Target byte budget for the (B, n_features, D) intermediate in ID-bind
# encoders. At D=100000 with n_features=1024, the unchunked intermediate for a
# full split would be petabytes; this caps it.
ENCODE_CHUNK_BYTES = 2e9

DIRECT_ENCODERS  = {"sinusoid", "density", "projection"}
ID_BIND_ENCODERS = {"level", "thermometer", "circular", "random"}
VALID_ENCODINGS  = DIRECT_ENCODERS | ID_BIND_ENCODERS


# ── Cost model ───────────────────────────────────────────────────────
def _bit_ops_per_inference(dimension: int, n_features: int,
                           n_classes: int, quantize: str) -> int:
    """
    Bit-operations for ONE query at inference.

    Two stages, and they do NOT share a bit-width:
      encode     : always float32 -> dimension x n_features x 32
      similarity : quantized      -> dimension x n_classes  x bits

    This is why quantization saves so little work here: the encoder dominates
    and is never quantized.
    """
    bits = QUANT_BITS.get(quantize, 32)
    encode_ops = dimension * n_features * 32
    sim_ops    = dimension * n_classes * bits
    return int(encode_ops + sim_ops)


def memory_kb(dimension: int, n_classes: int, quantize: str) -> float:
    """
    Inference memory: quantized class HVs + one quantized query.

    Closed form, no hardware term. This is the ONLY efficiency metric that
    transfers off this machine unchanged.
    """
    bits = QUANT_BITS.get(quantize, 32)
    return (
        (dimension * n_classes * bits) / 8 / 1024
        + (dimension * bits) / 8 / 1024
    )


# ── Modality-aware preprocessing (fit / apply split, no leakage) ─────
def preprocess_fit(X: np.ndarray, modality: str = "tabular"):
    """Fit preprocessing on TRAIN only. Returns (X_transformed, transform).

    Preprocessing is FIXED, not recommended by the agent. No dimensionality
    reduction: the encoder always sees the full feature vector.
    """
    modality  = modality.lower()
    transform = {"modality": modality, "steps": []}

    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
        transform["steps"].append(("flatten", None))

    if modality == "image":
        scaler = MinMaxScaler()
    elif modality in ["text", "language"]:
        scaler = None  # L2 normalize below
    else:
        scaler = StandardScaler()

    if scaler is not None:
        X = scaler.fit_transform(X)
        transform["steps"].append(("scaler", scaler))
    else:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1
        X = X / norms
        transform["steps"].append(("l2norm", None))

    logger.info(f"Preprocess fit: modality={modality} shape={X.shape}")
    return X.astype(np.float32), transform


def preprocess_apply(X: np.ndarray, transform: dict) -> np.ndarray:
    """Apply a previously fitted preprocessing pipeline to new data."""
    for name, obj in transform["steps"]:
        if name == "flatten":
            X = X.reshape(X.shape[0], -1)
        elif name == "scaler":
            X = obj.transform(X)
        elif name == "l2norm":
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1
            X = X / norms
    return X.astype(np.float32)


# ── Dataset loader (custom ONLY) ──────────────────────────────────────
def _to_tensors(X_train, X_test, y_train, y_test):
    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(X_test,  dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(y_test,  dtype=torch.long),
    )


def load_custom_dataset(
    data:     np.ndarray,
    labels:   np.ndarray,
    modality: str = "tabular",
) -> tuple:
    """Load and preprocess user data. Fit on train, apply to test.

    Also returns the level-grid bounds derived from the TRAIN split, so the
    ID-bind encoders never see a value derived from test data.
    """
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        data, labels, test_size=0.2, random_state=SEED, stratify=labels,
    )
    X_train, transform = preprocess_fit(X_train_raw, modality)
    X_test             = preprocess_apply(X_test_raw, transform)

    low, high = _level_bounds(X_train)

    Xtr, Xte, ytr, yte = _to_tensors(X_train, X_test, y_train, y_test)
    return (
        Xtr, Xte, ytr, yte,
        len(np.unique(labels)), X_train.shape[1],
        low, high,
    )


# ── Level grid bounds (data-driven, train-only) ──────────────────────
def _level_bounds(X_train: np.ndarray) -> tuple[float, float]:
    """
    Bounds for the ID-bind encoders' value grid, from TRAIN only.

    Works for any dataset and any modality: whatever range the scaler
    produced, the grid lands on it. Percentile-based so a lone outlier cannot
    stretch the grid and squash every real value into a handful of levels.
    """
    sample = X_train
    n_values = sample.shape[0] * sample.shape[1]
    if n_values > LEVEL_SAMPLE_VALUES:
        rng  = np.random.default_rng(SEED)
        rows = max(1, LEVEL_SAMPLE_VALUES // sample.shape[1])
        rows = min(rows, sample.shape[0])
        idx  = rng.choice(sample.shape[0], size=rows, replace=False)
        sample = sample[idx]

    low  = float(np.percentile(sample, LEVEL_QUANTILE * 100))
    high = float(np.percentile(sample, (1.0 - LEVEL_QUANTILE) * 100))

    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError(
            "Non-finite values in the training split — the level grid cannot "
            "be derived. Clean NaN/Inf before handing the data over; nothing "
            "downstream does it for you."
        )
    if high - low < 1e-6:
        # Degenerate (constant or near-constant) features. Widen so the grid
        # is still well-formed; the encoding will be uninformative regardless.
        logger.warning(
            f"Training data spans < 1e-6 ({low:.6g}..{high:.6g}). Widening the "
            f"level grid, but the features look constant."
        )
        low, high = low - 1.0, high + 1.0

    logger.info(
        f"Level grid: [{low:.4f}, {high:.4f}] over {N_LEVELS} levels "
        f"(from train, {LEVEL_QUANTILE:.0%}/{1 - LEVEL_QUANTILE:.0%} percentiles)"
    )
    return low, high


# ── Quantization ──────────────────────────────────────────────────────
def quantize_hv(hv: torch.Tensor, mode: str) -> torch.Tensor:
    """binary -> {0,1} | bipolar -> {-1,+1} | none -> float32"""
    if mode == "binary":
        return (hv > 0).float()
    elif mode == "bipolar":
        return torch.where(hv >= 0, 1.0, -1.0)
    return hv


# ── Similarity ────────────────────────────────────────────────────────
def similarity(query_hvs: torch.Tensor,
               class_hvs: torch.Tensor,
               quantize:  str) -> torch.Tensor:
    """
    (N, D) queries vs (C, D) class HVs -> (N, C).

    Cosine, not raw dot product: class HVs bundle wildly different sample
    counts, so their norms differ by orders of magnitude and the majority
    class would win on magnitude alone. Normalizing is what gives minority
    classes a chance under severe imbalance.

    Uses matmul, not an (N, C, D) broadcast — at N=18k, D=8192 the broadcast
    form allocates ~6 GB.
    """
    if quantize == "binary":
        # Hamming similarity on {0,1}: count of agreeing positions.
        return query_hvs @ class_hvs.T + (1.0 - query_hvs) @ (1.0 - class_hvs).T

    qn = torch.nn.functional.normalize(query_hvs, dim=1)
    cn = torch.nn.functional.normalize(class_hvs, dim=1)
    return qn @ cn.T


# ── Encoders ──────────────────────────────────────────────────────────
def _chunk_size(n_features: int, dimension: int) -> int:
    """Rows per chunk so the (B, n_features, D) intermediate stays bounded."""
    per_row = n_features * dimension * 4  # float32
    return max(1, int(ENCODE_CHUNK_BYTES / per_row))


def build_encoder(
    encoding:   str,
    n_features: int,
    dimension:  int,
    low:        float,
    high:       float,
):
    """
    Return encode_fn: (B, n_features) float -> (B, dimension) HVs.

    `low`/`high` bound the value grid for ID-bind encoders and come from
    _level_bounds(X_train). Direct encoders ignore them.
    """
    if encoding not in VALID_ENCODINGS:
        raise ValueError(
            f"Unknown encoding: {encoding!r}. "
            f"Expected one of: {sorted(VALID_ENCODINGS)}"
        )

    torch.manual_seed(SEED)

    # ── Direct encoders: x -> HV in one shot ─────────────────────────
    if encoding in DIRECT_ENCODERS:
        if encoding == "sinusoid":
            enc = embeddings.Sinusoid(n_features, dimension, device=DEVICE)
        elif encoding == "density":
            enc = embeddings.Density(n_features, dimension, device=DEVICE)
        else:  # projection
            enc = embeddings.Projection(n_features, dimension, device=DEVICE)

        def encode_fn(x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return enc(x).as_subclass(torch.Tensor)

        return encode_fn

    # ── ID-bind encoders: bundle_i( ID_i (x) Value(x_i) ) ────────────
    ids = embeddings.Random(n_features, dimension, device=DEVICE)

    if encoding == "level":
        val = embeddings.Level(
            N_LEVELS, dimension, low=low, high=high, device=DEVICE,
        )
        value_hv = lambda xc: val(xc)

    elif encoding == "thermometer":
        val = embeddings.Thermometer(
            N_LEVELS, dimension, low=low, high=high, device=DEVICE,
        )
        value_hv = lambda xc: val(xc)

    elif encoding == "circular":
        val = embeddings.Circular(
            N_LEVELS, dimension, low=low, high=high, device=DEVICE,
        )
        value_hv = lambda xc: val(xc)

    else:  # random — unstructured HV per bin; adjacent bins dissimilar
        codebook = embeddings.Random(N_LEVELS, dimension, device=DEVICE)
        span     = high - low

        def value_hv(xc: torch.Tensor) -> torch.Tensor:
            idx = ((xc - low) / span * (N_LEVELS - 1)).round().long()
            return codebook(idx.clamp(0, N_LEVELS - 1))

    id_w  = ids.weight.as_subclass(torch.Tensor).unsqueeze(0)  # (1, n_feat, D)
    chunk = _chunk_size(n_features, dimension)

    def encode_fn(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = torch.empty(x.shape[0], dimension, device=x.device)
            for s in range(0, x.shape[0], chunk):
                xc = x[s:s + chunk].clamp(low, high)
                v  = value_hv(xc).as_subclass(torch.Tensor)   # (b, n_feat, D)
                out[s:s + chunk] = (id_w * v).sum(dim=-2)     # bind + bundle
            return out

    return encode_fn


# ── Training loop (full precision) ────────────────────────────────────
def _train_class_hvs(
    train_hvs:     torch.Tensor,
    y_train:       torch.Tensor,
    n_classes:     int,
    dimension:     int,
    retrain_iters: int,
) -> torch.Tensor:
    """
    Class HVs via bundling + online perceptron retraining (LR = 1).

    Sample order is reshuffled each epoch; stops early on a clean epoch.
    Full precision throughout; caller quantizes for inference.
    """
    class_hvs = torch.zeros(n_classes, dimension, device=train_hvs.device)

    # Initial bundling: class HV = sum of its training HVs
    for cls in range(n_classes):
        mask = y_train == cls
        if mask.any():
            class_hvs[cls] = train_hvs[mask].sum(dim=0)

    # Iterative retraining
    for _ in range(retrain_iters):
        any_wrong = False
        perm = torch.randperm(len(train_hvs), device=train_hvs.device)

        for i in perm:
            hv     = train_hvs[i]
            target = y_train[i].item()

            sims = torch.nn.functional.cosine_similarity(
                hv.unsqueeze(0), class_hvs, dim=1,
            )
            pred = sims.argmax().item()

            if pred != target:
                any_wrong = True
                class_hvs[target] += hv   # pull true class toward sample
                class_hvs[pred]   -= hv   # push wrong class away

        if not any_wrong:
            break

    return class_hvs


# ── Error result helper ───────────────────────────────────────────────
def _failed(dimension, encoding, quantize, retrain_iters, modality, error):
    return {
        "dataset":               "custom",
        "dimension":             dimension,
        "encoding":              encoding,
        "quantize":              quantize,
        "retrain_iters":         retrain_iters,
        "modality":              modality,
        "accuracy":              0.0,
        "macro_f1":              0.0,
        "balanced_accuracy":     0.0,
        "infer_time_ms":         0.0,
        "hv_memory_kb":          0.0,
        "bit_ops_per_inference": 0,
        "device":                DEVICE,
        "success":               False,
        "error":                 error,
    }


# ── HDC experiment entry point ────────────────────────────────────────
def run_hdc(
    custom_data:   np.ndarray,
    custom_labels: np.ndarray,
    dimension:     int  = 4096,
    encoding:      str  = "sinusoid",
    quantize:      str  = "none",
    retrain_iters: int  = 10,
    modality:      str  = "tabular",
) -> dict:
    """Run one HDC training + inference cycle on user-provided data."""
    if custom_data is None or custom_labels is None:
        return _failed(
            dimension, encoding, quantize, retrain_iters, modality,
            "run_hdc requires custom_data and custom_labels. "
            "This system has no inner/benchmark datasets by design.",
        )

    logger.info(
        f"Running HDC: dim={dimension} encoding={encoding} "
        f"quantize={quantize} modality={modality} retrain={retrain_iters}"
    )

    try:
        (X_train, X_test, y_train, y_test,
         n_classes, n_features, low, high) = load_custom_dataset(
            custom_data, custom_labels, modality,
        )

        logger.info(
            f"Split: train={X_train.shape[0]} test={X_test.shape[0]} "
            f"n_features={n_features} n_classes={n_classes}"
        )

        X_train = X_train.to(DEVICE)
        X_test  = X_test.to(DEVICE)
        y_train = y_train.to(DEVICE)
        y_test  = y_test.to(DEVICE)

        encode_fn = build_encoder(encoding, n_features, dimension, low, high)

        # ── Training (full precision) ─────────────────────────────────
        train_hvs   = encode_fn(X_train)
        class_hvs   = _train_class_hvs(
            train_hvs, y_train, n_classes, dimension, retrain_iters,
        )
        class_hvs_q = quantize_hv(class_hvs, quantize)

        del train_hvs
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        # ── Inference ─────────────────────────────────────────────────
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        infer_start = time.time()
        with torch.no_grad():
            test_hvs   = encode_fn(X_test)
            test_hvs_q = quantize_hv(test_hvs, quantize)
            sims       = similarity(test_hvs_q, class_hvs_q, quantize)
            preds      = sims.argmax(dim=1)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        infer_time = time.time() - infer_start

        # ── Metrics ───────────────────────────────────────────────────
        y_true_np = y_test.cpu().numpy()
        y_pred_np = preds.cpu().numpy()

        accuracy = float((preds == y_test).float().mean().item() * 100)
        macro_f1 = float(f1_score(y_true_np, y_pred_np,
                                  average="macro", zero_division=0) * 100)
        bal_acc  = float(balanced_accuracy_score(y_true_np, y_pred_np) * 100)

        mem_kb  = memory_kb(dimension, n_classes, quantize)
        bit_ops = _bit_ops_per_inference(dimension, n_features,
                                         n_classes, quantize)

        result = {
            "dataset":       "custom",
            "dimension":     dimension,
            "encoding":      encoding,
            "quantize":      quantize,
            "retrain_iters": retrain_iters,
            "modality":      modality,
            "n_features":    n_features,
            "n_classes":     n_classes,
            "level_low":     round(low, 4),
            "level_high":    round(high, 4),

            # Hardware-independent, portable
            "accuracy":          round(accuracy, 2),
            "macro_f1":          round(macro_f1, 2),
            "balanced_accuracy": round(bal_acc, 2),
            "hv_memory_kb":      round(mem_kb, 2),

            # Machine-specific — only meaningful relative, on this box
            "infer_time_ms": round(infer_time * 1000, 4),

            # Reported, never optimized. See module docstring.
            "bit_ops_per_inference": bit_ops,

            "device":  DEVICE,
            "success": True,
        }

        logger.success(
            f"acc={accuracy:.2f}% f1={macro_f1:.2f}% bal={bal_acc:.2f}% "
            f"infer={infer_time * 1000:.2f}ms mem={mem_kb:.2f}KB"
        )
        return result

    except Exception as e:
        logger.error(f"HDC run failed: {e}")
        import traceback
        traceback.print_exc()
        return _failed(
            dimension, encoding, quantize, retrain_iters, modality, str(e),
        )


# ── Self-test (synthetic data only) ───────────────────────────────────
if __name__ == "__main__":
    logger.info(f"Testing HDC runner on {DEVICE}")

    rng    = np.random.default_rng(SEED)
    data   = rng.standard_normal((300, 20)).astype(np.float32)
    labels = (data[:, 0] > 0).astype(np.int64)

    print("\n--- every encoding, D=512, quantize=none, modality=tabular ---")
    for enc in sorted(VALID_ENCODINGS):
        r = run_hdc(
            custom_data=data, custom_labels=labels, modality="tabular",
            encoding=enc, dimension=512, quantize="none", retrain_iters=3,
        )
        status = "ok" if r["success"] else f"FAIL: {r.get('error')}"
        print(
            f"  {enc:12s} acc={r['accuracy']:6.2f}% f1={r['macro_f1']:6.2f}% "
            f"mem={r['hv_memory_kb']:8.2f}KB  {status}"
        )

    # Level bounds must adapt to the scaler, not to a hardcoded constant.
    print("\n--- level bounds adapt to modality (same data) ---")
    img = rng.integers(0, 256, size=(300, 20)).astype(np.float32)
    ilb = (img[:, 0] > 128).astype(np.int64)
    for mod in ("tabular", "image"):
        r = run_hdc(
            custom_data=img, custom_labels=ilb, modality=mod,
            encoding="level", dimension=512, quantize="none", retrain_iters=3,
        )
        print(
            f"  modality={mod:8s} -> level grid "
            f"[{r.get('level_low')}, {r.get('level_high')}]  "
            f"acc={r['accuracy']:.2f}%"
        )
    print("  (tabular -> StandardScaler ~[-3,3]; image -> MinMax ~[0,1])")

    print("\n--- quantization, sinusoid D=512 ---")
    for q in ("none", "binary", "bipolar"):
        r = run_hdc(
            custom_data=data, custom_labels=labels, modality="tabular",
            encoding="sinusoid", dimension=512, quantize=q, retrain_iters=3,
        )
        print(
            f"  {q:8s} acc={r['accuracy']:6.2f}% mem={r['hv_memory_kb']:8.2f}KB "
            f"bit_ops={r['bit_ops_per_inference']:,}"
        )