"""Streamlit UI for the HDC encoding recommendation system."""
import os
import json
import time
from collections import Counter

import pandas as pd
import requests
import streamlit as st

# ── Config ────────────────────────────────────────────────────────────
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Above this many cells, the JSON round-trip to the API is the bottleneck
# (a 90k x 128 dataset is ~11.6M floats => >100 MB request body).
MAX_UI_CELLS = 2_000_000

st.set_page_config(
    page_title = "HDC Encoding Recommender",
    page_icon  = "🧠",
    layout     = "wide",
)

# ── Session state init ───────────────────────────────────────────────
for key, default in [
    ("dataset_features", None),
    ("dataset_labels",   None),
    ("dataset_name",     None),
    ("last_result",      None),
    ("health",           None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ──────────────────────────────────────────────────────────
def call_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=10)
        return r.json(), None
    except Exception as e:
        return None, str(e)


def figure_url(figure_png_path: str) -> str | None:
    """Map a local figure path from the API to a /figures/{name} URL.
    Handles both POSIX and Windows path separators."""
    if not figure_png_path:
        return None
    filename = figure_png_path.replace("\\", "/").split("/")[-1]
    return f"{API_URL}/figures/{filename}"


def fmt_metric(value, unit: str = "", decimals: int = 2) -> str:
    """Format a numeric metric, or return em-dash if None (skipped mode)."""
    if value is None:
        return "—"
    try:
        return f"{float(value):.{decimals}f}{unit}"
    except (TypeError, ValueError):
        return str(value)


ARM_LABEL = {
    "agent_recommended": "Agent (single config)",
    "optuna_warm_start": "Warm-start search",
    "optuna_cold_start": "Cold-start search",
}


# ── Header ────────────────────────────────────────────────────────────
st.title("🧠 HDC Encoding Recommendation System")
st.caption(
    "Agentic RAG over HDC research literature. Recommends an encoding method "
    "and hyperparameters, then uses that recommendation to warm-start a "
    "multi-objective search (maximize accuracy, minimize inference memory)."
)

# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ System Status")

    if st.session_state.health is None:
        st.session_state.health, _ = call_health()

    if st.button("Refresh Status", use_container_width=True):
        st.session_state.health, _ = call_health()

    health = st.session_state.health
    if health is None:
        st.error("API not reachable")
        st.caption(f"URL: `{API_URL}`")
        st.info("Start API with:\n`uvicorn src.api.main:app --port 8000`")
    else:
        if health.get("status") == "ok":
            st.success("✅ System Ready")
        else:
            st.warning("⚠️ Degraded")
        st.caption(f"**Qdrant:** {health.get('qdrant', '?')}")
        st.caption(f"**Ollama:** {health.get('ollama', '?')}")
        st.caption(f"**VLM:** `{health.get('vlm_model', '?')}`")
        st.caption(f"**Vectors:** {health.get('vectors', 0):,}")
        st.caption(f"**Collection:** `{health.get('collection', '?')}`")

        counts = health.get("chunk_types") or {}
        if counts:
            st.caption(
                "**Chunks:** " +
                " · ".join(f"{k} {v:,}" for k, v in counts.items())
            )
            if not counts.get("figure"):
                st.warning(
                    "No figure chunks in this collection — figure grounding "
                    "(the reason to use a VLM over an LLM) does not apply here."
                )

    st.divider()

    # ── Paper search ─────────────────────────────────────────────────
    st.header("📚 Quick Paper Search")
    search_query = st.text_input(
        "Search HDC corpus:",
        placeholder="hypervector encoding architecture",
    )
    search_type = st.selectbox(
        "Chunk type",
        ["(any)", "abstract", "text", "table", "figure"],
    )
    search_top_k = st.slider("Results", 1, 20, 5)

    if st.button("Search", use_container_width=True) and search_query:
        try:
            params = {"query": search_query, "top_k": search_top_k}
            if search_type != "(any)":
                params["chunk_type"] = search_type
            r = requests.get(f"{API_URL}/search", params=params, timeout=30)
            if r.status_code != 200:
                st.error(f"Search failed: {r.status_code}")
            else:
                results = r.json()
                st.caption(
                    f"{results['n_results']} results in "
                    f"{results.get('elapsed_s', 0)}s"
                )
                for res in results["results"]:
                    with st.expander(
                        f"[{res['score']:.3f}] {res['title'][:50]}..."
                    ):
                        st.caption(
                            f"**Year:** {res.get('year') or 'n.d.'} | "
                            f"**Type:** {res.get('chunk_type', '')} | "
                            f"**Section:** {res.get('section', '') or 'n/a'}"
                        )
                        st.write(res["text"])
        except Exception as e:
            st.error(f"Search failed: {e}")


# ── Main form ─────────────────────────────────────────────────────────
st.header("🔍 Get Encoding Recommendation")

col1, col2 = st.columns(2)

with col1:
    task = st.text_area(
        "Task Description *",
        placeholder=(
            "Describe the data, the number of features and classes, and the "
            "class balance. The agent picks dimension partly from the class "
            "count, so vague descriptions produce vague recommendations."
        ),
        height=140,
    )
    modality = st.selectbox(
        "Data Modality",
        ["tabular", "time-series", "image", "text",
         "biosignal", "sensor", "imu", "multimodal"],
    )
    hardware = st.selectbox(
        "Target Hardware",
        ["GPU", "CPU", "edge FPGA", "MCU", "ASIC",
         "neuromorphic chip", "mobile device"],
        help=(
            "The validator measures on GPU/CPU only. Naming a target it "
            "cannot measure makes the agent reason about XNOR/popcount "
            "hardware this pipeline does not have — it will pick "
            "quantization for that hardware, and the GPU evaluation will "
            "punish it. Pick GPU unless you intend to report the gap."
        ),
    )
    if hardware not in ("GPU", "CPU"):
        st.warning(
            f"⚠️ **{hardware}** cannot be measured by this validator. "
            f"Recommendations will target hardware that is never evaluated. "
            f"Accuracy numbers from this run are not a fair test of the agent."
        )

with col2:
    st.subheader("Objectives")
    st.caption(
        "The search maximizes accuracy and minimizes inference memory. "
        "Both transfer to any machine. Latency is measured and reported, "
        "but not optimized — it is a property of config × machine."
    )
    obj_accuracy = st.checkbox("Accuracy",          value=True)
    obj_memory   = st.checkbox("Memory Efficiency", value=True)

    st.subheader("Inference-Side Constraints")
    st.caption(
        "Training is always full-precision. Only class hypervectors and "
        "query encodings are quantized at inference — so quantization buys "
        "memory, not speed."
    )
    memory_kb = st.number_input(
        "Max Inference Memory (KB)",
        min_value=0, max_value=100000, value=128,
        help=(
            "Exact: (dim × n_classes × bits + dim × bits) / 8 / 1024. "
            "Hardware-independent. This is the constraint that actually "
            "shapes the Pareto front — set it tight enough to bite."
        ),
    )
    latency_ms = st.number_input(
        "Max Inference Time (ms), 0 = off",
        min_value=0, max_value=10000, value=0,
        help=(
            "MEASURED ON THE SERVER'S HARDWARE. Not portable. Leave at 0 "
            "unless you specifically want to constrain it."
        ),
    )

# ── Custom dataset upload ─────────────────────────────────────────────
st.divider()
st.subheader("📊 Custom Dataset")
st.caption(
    "CSV format: all columns except last = numeric features, "
    "last column = integer class label starting at 0. "
    "**Required for experimental validation.** "
    "Without a dataset, the system returns the agent's reasoned "
    "recommendation only — no numbers."
)

uploaded_file = st.file_uploader(
    "Upload CSV dataset",
    type=["csv"],
    help="Numeric features + integer labels in last column",
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        feature_cols = df.columns[:-1]
        label_col    = df.columns[-1]
        non_numeric  = [
            c for c in feature_cols
            if not pd.api.types.is_numeric_dtype(df[c])
        ]
        if non_numeric:
            st.error(f"Non-numeric feature columns: {non_numeric}")
            st.stop()
        if df[feature_cols].isna().any().any():
            st.error("Dataset contains missing values. Please clean first.")
            st.stop()

        labels_int = pd.to_numeric(df[label_col], errors="coerce")
        if labels_int.isna().any() or (labels_int % 1 != 0).any():
            st.error("Label column must contain integers only.")
            st.stop()

        n_cells = df.shape[0] * (df.shape[1] - 1)
        if n_cells > MAX_UI_CELLS:
            st.error(
                f"Dataset is {df.shape[0]:,} × {df.shape[1] - 1} = "
                f"{n_cells:,} cells. This UI sends the dataset to the API as "
                f"JSON, which would produce a request body of roughly "
                f"{n_cells * 9 / 1e6:.0f} MB and is not workable.\n\n"
                f"For datasets this size, call `validate()` directly from a "
                f"script instead of going through the API."
            )
            st.stop()

        st.success(
            f"✅ Dataset loaded: {df.shape[0]:,} samples, "
            f"{df.shape[1] - 1} features, "
            f"{df.iloc[:, -1].nunique()} classes"
        )
        st.dataframe(df.head(5))

        st.session_state.dataset_features = df.iloc[:, :-1].values.tolist()
        st.session_state.dataset_labels   = labels_int.astype(int).tolist()
        st.session_state.dataset_name     = uploaded_file.name

        class_dist = Counter(st.session_state.dataset_labels)
        st.caption(f"**Class distribution:** {dict(sorted(class_dist.items()))}")

        # Majority-class baseline — the number accuracy must beat to mean
        # anything. Without this, "91% accuracy" on an imbalanced set is
        # indistinguishable from a constant classifier.
        n_total   = len(st.session_state.dataset_labels)
        maj_count = max(class_dist.values())
        maj_rate  = maj_count / n_total * 100
        if maj_rate > 40:
            st.warning(
                f"⚠️ **Majority-class baseline: {maj_rate:.1f}%** — a model "
                f"that always predicts class {max(class_dist, key=class_dist.get)} "
                f"scores this. Accuracy below it is worse than a constant. "
                f"Read macro-F1, not accuracy."
            )

        tiny = {k: v for k, v in class_dist.items() if v < 20}
        if tiny:
            st.warning(
                f"⚠️ Classes with <20 samples: {tiny}. Under an 80/20 split "
                f"these have a handful of test samples each — per-class "
                f"metrics on them are noise, and they dominate macro-F1."
            )

        if df.shape[0] < 50:
            st.warning("⚠️ Small dataset (<50 samples). Results may be unreliable.")

    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.session_state.dataset_features = None
        st.session_state.dataset_labels   = None
        st.session_state.dataset_name     = None


# ── Validation options ────────────────────────────────────────────────
st.divider()
st.subheader("🧪 Experimental Validation")

run_validation = st.checkbox(
    "Run experimental validation",
    value=False,
    help=(
        "Runs real HDC experiments on your dataset. Compares three arms by "
        "hypervolume: the agent's single config, a cold-start search, and a "
        "search warm-started from the agent's config."
    ),
)

n_trials       = 100
run_cold_start = True

if run_validation:
    colv1, colv2 = st.columns(2)
    with colv1:
        n_trials = st.slider(
            "Search trials per pathway", 5, 500, 100,
            help=(
                "The space is 11 dimensions × 7 encodings × 3 quantize × 21 "
                "retrain values ≈ 4,851 configs. 20 trials samples 0.4% of "
                "it — both arms are mostly random draws, and any difference "
                "between them is noise. Use 100+ for anything publishable."
            ),
        )
        if n_trials < 50:
            st.warning(
                f"⚠️ {n_trials} trials over ~4,851 configs is "
                f"{n_trials / 4851 * 100:.1f}% coverage. Warm vs cold "
                f"differences at this budget are not meaningful."
            )
    with colv2:
        run_cold_start = st.checkbox(
            "Run cold-start baseline",
            value = True,
            help  = (
                "Without it there is no comparison — the warm-start number "
                "alone says nothing about whether the agent's prior helped."
            ),
        )
        if not run_cold_start:
            st.warning("⚠️ No baseline → no hypervolume lift can be computed.")

    if st.session_state.dataset_features is not None:
        st.info(
            f"✅ Validation will use: **{st.session_state.dataset_name}** "
            f"({len(st.session_state.dataset_features):,} samples)"
        )
    else:
        st.warning(
            "⚠️ No dataset uploaded. Validation will be skipped — "
            "you'll get the agent's reasoned recommendation only. "
            "Upload a CSV above to run experiments."
        )


# ── Submit ────────────────────────────────────────────────────────────
st.divider()

if st.button("🚀 Get Recommendation", type="primary", use_container_width=True):
    if not task.strip():
        st.error("Please enter a task description.")
        st.stop()

    objectives = []
    if obj_accuracy: objectives.append("accuracy")
    if obj_memory:   objectives.append("memory efficiency")
    if not objectives:
        objectives = ["accuracy"]

    constraints = {}
    if memory_kb  > 0: constraints["memory_kb"]  = memory_kb
    if latency_ms > 0: constraints["latency_ms"] = latency_ms

    payload = {
        "task":             task,
        "modality":         modality,
        "hardware":         hardware,
        "objectives":       objectives,
        "constraints":      constraints,
        "run_validation":   run_validation,
        "run_cold_start":   run_cold_start,
        "n_trials":         n_trials,
        "dataset_features": st.session_state.dataset_features,
        "dataset_labels":   st.session_state.dataset_labels,
        "dataset_name":     st.session_state.dataset_name,
    }

    with st.spinner("🔍 Retrieving papers and generating recommendation..."):
        start = time.time()
        try:
            r = requests.post(f"{API_URL}/recommend", json=payload, timeout=3600)
            elapsed = time.time() - start

            if r.status_code == 422:
                st.error(
                    "The VLM's output could not be parsed — it did not "
                    "produce a valid `## Hyperparameters` block. This is a "
                    "model-behavior result, not a crash: record it as a "
                    "format-compliance failure for this VLM."
                )
                try:
                    st.json(r.json())
                except Exception:
                    st.code(r.text)
                st.stop()

            if r.status_code != 200:
                st.error(f"API error {r.status_code}")
                try:
                    st.json(r.json())
                except Exception:
                    st.code(r.text)
                st.stop()

            result = r.json()
            st.session_state.last_result = result
            st.success(f"✅ Recommendation generated in {elapsed:.1f}s")

        except requests.exceptions.Timeout:
            st.error("Request timed out. The model may still be loading.")
            st.stop()
        except Exception as e:
            st.error(f"Error: {e}")
            st.info(f"Check that the API is running at {API_URL}")
            st.stop()


# ── Render result (survives reruns via session_state) ─────────────────
result = st.session_state.last_result

if result is not None:
    # ── Recommendation ───────────────────────────────────────────────
    st.header("📋 Recommendation")
    st.markdown(result["recommendation"])

    st.download_button(
        "💾 Download recommendation (JSON)",
        data      = json.dumps(result, indent=2),
        file_name = "hdc_recommendation.json",
        mime      = "application/json",
    )

    # ── Validation ───────────────────────────────────────────────────
    val = result.get("validation")
    if val:
        st.header("🧪 Experimental Validation")

        # ── No-dataset / skipped mode ────────────────────────────────
        if val.get("validation_skipped"):
            st.info(
                f"📝 **Validation skipped** — "
                f"{val.get('skip_reason', 'no dataset provided')}. "
                f"Only the agent's parsed recommendation is shown. "
                f"Upload a dataset and re-run to get numbers."
            )
            st.subheader("Parsed Parameters (from agent)")
            st.json(val["validated_params"])

        # ── Full validation mode ─────────────────────────────────────
        else:
            if val.get("dataset_used") == "custom":
                st.success(
                    f"✅ Validated on your dataset: "
                    f"**{st.session_state.dataset_name or 'custom'}**"
                )

            # ── Headline: hypervolume lift ───────────────────────────
            st.subheader("Headline: does the agent's prior help?")
            lift = val.get("hv_lift_pct")
            hvs  = val.get("hypervolumes") or {}
            h1, h2, h3 = st.columns(3)
            h1.metric(
                "Hypervolume lift (warm vs cold)",
                fmt_metric(lift, "%", 2),
                help=(
                    "How much more of objective space the warm-start Pareto "
                    "front dominates versus cold-start, at the same trial "
                    "budget. Positive = the agent's recommendation carried "
                    "information. This is the research claim."
                ),
            )
            h2.metric("Warm-start HV",
                      fmt_metric(hvs.get("optuna_warm_start"), "", 0))
            h3.metric("Cold-start HV",
                      fmt_metric(hvs.get("optuna_cold_start"), "", 0))
            st.caption(
                f"Hypervolume reference point: accuracy 0%, memory "
                f"{fmt_metric(val.get('ref_memory_kb'), ' KB')}. "
                f"Units are %-accuracy × KB. Only constraint-compliant "
                f"configs count toward a front."
            )

            # ── Winner's metrics ─────────────────────────────────────
            st.subheader("Winning configuration")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", fmt_metric(val.get("accuracy"), "%"))
            c2.metric(
                "Macro F1", fmt_metric(val.get("macro_f1"), "%"),
                help=(
                    "Read this, not accuracy, on imbalanced data. Accuracy "
                    "can sit at the majority-class rate while every minority "
                    "class scores zero."
                ),
            )
            c3.metric("Inference Memory",
                      fmt_metric(val.get("hv_memory_kb"), " KB"))
            c4.metric(
                "Inference Time",
                fmt_metric(val.get("infer_time_ms"), " ms"),
                help="Measured on the server's hardware. Not portable.",
            )
            st.caption(f"**Winner (by hypervolume):** `{val.get('source', '?')}`")

            st.subheader("Validated Parameters")
            st.json(val["validated_params"])

            # ── Three-way comparison table ───────────────────────────
            st.subheader("Three-Way Comparison")
            arms = val.get("arms") or {}
            if arms:
                rows = []
                for name, arm in arms.items():
                    rows.append({
                        "Arm":            ARM_LABEL.get(name, name),
                        "Kind":           arm.get("kind"),
                        "Hypervolume":    arm.get("hypervolume"),
                        "Front size":     arm.get("n_front"),
                        "Best accuracy %": arm.get("best_accuracy"),
                        "Macro F1 %":     arm.get("macro_f1"),
                        "Memory KB":      arm.get("hv_memory_kb"),
                        "Compliant":      arm.get("compliant"),
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
                st.caption(
                    "The agent produces a single point; the searches produce "
                    "Pareto fronts. A point has a hypervolume too, which is "
                    "what makes them comparable — comparing a point's "
                    "accuracy to a front's best accuracy would not be a "
                    "comparison. An arm whose config violates the memory "
                    "budget has hypervolume 0."
                )

                # ── Pareto front chart ───────────────────────────────
                pts = []
                for name, arm in arms.items():
                    for p in (arm.get("pareto_front") or []):
                        if len(p) >= 2:
                            pts.append({
                                "Accuracy (%)": p[0],
                                "Memory (KB)":  p[1],
                                "Arm":          ARM_LABEL.get(name, name),
                            })
                if pts:
                    st.subheader("Pareto Fronts: accuracy vs memory")
                    st.scatter_chart(
                        pd.DataFrame(pts),
                        x="Memory (KB)", y="Accuracy (%)", color="Arm",
                    )
                    st.caption(
                        "Up and to the left is better. Each point is a "
                        "non-dominated, constraint-compliant configuration."
                    )

            # ── Full front detail ────────────────────────────────────
            front = val.get("pareto_front") or []
            if front:
                with st.expander(
                    f"Warm-start Pareto front ({len(front)} configs)"
                ):
                    for f in front:
                        st.write(
                            f"**{f.get('accuracy'):.2f}%** @ "
                            f"**{f.get('hv_memory_kb'):.2f} KB** — "
                            f"`{f.get('params')}`"
                        )

    # ── Evidence ─────────────────────────────────────────────────────
    st.header("📚 Supporting Evidence")
    n_fig = result.get("n_figure_chunks_used", 0)
    st.caption(
        f"Retrieved **{result['total_chunks_retrieved']}** chunks, "
        f"**{result.get('total_chunks_used', len(result['evidence']))}** "
        f"used in context — of which **{n_fig}** are figures."
    )
    if n_fig == 0:
        st.warning(
            "⚠️ No figure chunks reached the model. The figure-grounding "
            "rationale for using a VLM rather than an LLM does not apply to "
            "this run."
        )

    for ev in result["evidence"]:
        citation = ev.get("citation_index", "?")
        header = (
            f"[{citation}] [{ev['score']}] "
            f"{ev['title'][:70]}... "
            f"({ev.get('year') or 'n.d.'}) | "
            f"{ev.get('chunk_type', '')}"
        )
        with st.expander(header):
            col_meta, col_img = st.columns([2, 1])

            with col_meta:
                st.write(f"**Venue:** {ev.get('venue') or 'N/A'}")
                st.write(f"**Citations:** {ev.get('citations', 0)}")
                st.write(f"**Section:** {ev.get('section') or 'n/a'}")
                st.write(f"**Relevance Score:** {ev['score']}")
                if ev.get("caption"):
                    st.write(f"**Caption:** {ev['caption']}")
                if ev.get("arxiv_id"):
                    st.write(
                        f"**arXiv:** "
                        f"[{ev['arxiv_id']}](https://arxiv.org/abs/{ev['arxiv_id']})"
                    )
                if ev.get("doi"):
                    st.write(
                        f"**DOI:** "
                        f"[{ev['doi']}](https://doi.org/{ev['doi']})"
                    )

            with col_img:
                if ev.get("chunk_type") == "figure" and ev.get("figure_png"):
                    url = figure_url(ev["figure_png"])
                    if url:
                        try:
                            st.image(url, use_container_width=True)
                        except Exception:
                            st.caption("Figure unavailable")