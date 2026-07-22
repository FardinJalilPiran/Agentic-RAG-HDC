# hdc_rm — Batch Recommendation Runner

Bypasses the Streamlit UI and the FastAPI layer. Calls `recommend()` and
`validate()` directly, then appends a formatted entry to
`ReccoemendedEncodings.txt`.

**This is what produced the results reported in the paper.** The UI is for
exploration; use this for anything you intend to publish, because it gives
reproducible batch runs and a permanent append-only record.

It also sidesteps a hard limit of the API path: datasets are serialized as JSON
there, so CICIDS2017 at 48,056 × 128 becomes a request body of roughly 6.15
million floats and exceeds what the endpoint accepts. This runner reads the CSV
directly.

---

## Requirements

Everything the main system needs, already running:

- **Qdrant** up, with the collection for your VLM populated: `hdc_papers_{VLM_SLUG}`
- **Ollama** up, with `VLM_MODEL` pulled
- Project root `.env` configured — the VLM comes from there, not from `hdc_rm/config.py`

The API server does **not** need to be running.

Verify the collection first:

```bash
python -m src.agent.retriever
```

It prints chunk counts by type. For the released index this should report
49,296 chunks: 1,332 abstract, 45,991 text, 218 table, 1,755 figure.
**If `figure: 0`, that collection has no figure grounding** — the reason for
using a VLM over an LLM does not apply to runs against it.

---

## Folder layout

```
hdc_rm/
├── __init__.py
├── config.py          # ← the ONE file you edit
├── dataset_loader.py  # CSV + description parsing, dataset stats
├── log_writer.py      # entry formatting + numbering
├── runner.py          # orchestration
└── README.md
```

Datasets live outside this folder:

```
datasets/
└── <dataset_name>/
    ├── preprocessed_dataset.csv    # features + last col "label" (int)
    └── dataset_description.txt     # key: value pairs
```

---

## Configuration

Edit `hdc_rm/config.py`:

| Setting | Meaning | Paper used |
|---|---|---|
| `DATASET_NAME` | folder under `datasets/`, or `"all"` | per dataset |
| `N_TRIALS` | trials **per pathway** (warm and cold each run this many) | `20` |
| `RUN_VALIDATION` | `False` → recommendation only, no search | `True` |
| `RUN_COLD_START` | `False` → no baseline, **`hv_lift_pct` becomes `None`** | `True` |
| `WARM_NEIGHBORHOOD` | also seed configurations adjacent to the agent's | `False` |
| `TIMEOUT_S` | per-pathway wall-clock cap; `None` for reproducible runs | `None` |

The VLM is **not** set here. It comes from `.env` (`VLM_MODEL=...`) and must
match the Qdrant collection built for it upstream.

```bash
python -m hdc_rm.config     # sanity check
```

### `WARM_NEIGHBORHOOD` — read this before changing it

With `False`, the warm-start arm enqueues **only** the agent's exact
configuration as trial 0. Warm and cold then differ in exactly one evaluation
out of `N_TRIALS`, which is what makes `hv_lift_pct` attributable to the prior
alone. **This is the setting used for every number in the paper.**

With `True`, three neighbouring configurations are seeded as well, consuming
four of the `N_TRIALS` evaluations. The comparison is still budget-matched, but
the manipulation is no longer a single variable, and the lift then reflects a
hand-designed neighbourhood as much as the recommendation.

### Trial budget

The search space is `9 dimensions × 7 encodings × 3 quantize × 21 retrain`
= **3,969 configurations**. Binary and bipolar are indistinguishable on both
objectives, so **2,646** are behaviourally distinct.

| `N_TRIALS` | Coverage of 2,646 | Note |
|---|---|---|
| 20 | 0.76% | the paper's budget; see below |
| 50 | 1.9% | |
| 100 | 3.8% | |
| 200 | 7.6% | |

The paper reports `N_TRIALS = 20` deliberately: the regime of interest is the
one where a practitioner cannot afford a long search. Two consequences follow,
both stated in the paper's limitations. The informed fraction of the budget is
`1/N_TRIALS`, so the measured lift is specific to a small budget and should be
expected to shrink as the budget grows. And TPE runs roughly 10 random startup
trials before its surrogate influences sampling, so at 20 trials half the
budget is unguided in both arms.

If you extend this work, report lift as a function of `N_TRIALS` rather than at
a single value.

### Runtime

Roughly `N_TRIALS × 2 arms × per-trial time`. The bottleneck is the perceptron
retrain loop, which iterates sample by sample in Python with a device
synchronization per sample. On CICIDS2017 that is 38,444 training samples ×
up to 20 epochs per trial. Batching this update is the single change that would
most reduce wall-clock time.

```bash
mkdir -p logs
nohup python -m hdc_rm.runner > logs/hdc_rm.log 2>&1 &
tail -f logs/hdc_rm.log
```

---

## Dataset description format

`datasets/<name>/dataset_description.txt`, one `key: value` per line:

```
task: 10-class network intrusion detection on the CICIDS2017 benchmark, posed as multivariate time-series window classification. [...one long single line...]
modality: time-series
hardware: GPU
objectives: accuracy, memory efficiency
memory_kb: 256
```

| Key | Notes |
|---|---|
| `task` | **must be ONE line.** The parser splits on the first `:` per line; a multi-line task is silently truncated. |
| `modality` | tabular / time-series / image / text / biosignal / sensor / imu / multimodal |
| `hardware` | **use GPU or CPU.** See below. |
| `objectives` | comma-separated |
| `memory_kb` | max inference memory. Exact and portable. **This is the constraint that shapes the Pareto front, and it is also the hypervolume reference point.** |
| `latency_ms` | max inference latency. Measured on *this* machine only. |

### Three things that will quietly distort a run

**Placeholders.** If `task` still contains `[n_windows]`, `[K]`, or any other
`[...]`, the VLM receives them verbatim and picks a dimension without knowing
how many classes exist. The loader warns on `[` + `]`.

**`hardware: edge FPGA`.** The validator measures on GPU. Naming FPGA makes the
agent reason about XNOR and popcount hardware this pipeline does not have; it
picks quantization for that hardware and the GPU evaluation punishes it. Use
GPU unless you specifically intend to report the gap.

**Description length.** The embedding model truncates at 512 tokens. Task
descriptions longer than roughly 380 words are cut part way through in the one
retrieval query that uses them, so the tail of a long description never reaches
the encoder. Retrieval is then driven mostly by `modality`, `hardware`, and
`objectives`.

Write the description so the model knows what it is choosing for: feature
count, class count, class balance, and feature scale.

---

## Running

```bash
# one dataset
python -m hdc_rm.runner

# all datasets — set DATASET_NAME = "all" first
python -m hdc_rm.runner
```

Each dataset appends one entry to `ReccoemendedEncodings.txt` at the project
root. **Append-only** — entry numbers auto-increment by scanning existing
`ENTRY #N` headers. Nothing is overwritten. Delete the file to reset.

---

## What each entry records

```
================================================================================
ENTRY #1
Timestamp: 2026-07-15 14:22:09
================================================================================

VLM              : mistral-small3.2:24b
Dataset          : attack_detection_cicids2017
N_TRIALS         : 20
Run Validation   : True
Run Cold Start   : True
VLM temperature  : 0.0
VLM seed         : 42
Device           : cuda
Qdrant collection: hdc_papers_mistral-small3-2-24b

----------------------------------------
DATASET STATS
----------------------------------------
Samples          : 48,056
Features         : 128
Classes          : 10
Majority baseline: 30.90 %   (class 0)
                   ^ accuracy at or below this is a constant classifier.
Imbalance ratio  : 1856.0:1
Classes <20 samp : {1: 10, 9: 8}

----------------------------------------
DATASET DESCRIPTION (as sent to the VLM)   [verbatim]
RECOMMENDATION (agent output — Stage 1 + 2 + 3)
REFERENCES        (12 chunks in context — 3 figure, 9 text/table/abstract)
----------------------------------------

----------------------------------------
VALIDATION RESULTS
----------------------------------------
HEADLINE — does the agent's prior improve the search?
  Hypervolume lift (warm vs cold): +17.38 %
  Warm-start HV : 24936.1
  Cold-start HV : 21243.3
  Agent HV      :  3446.7
  HV reference  : accuracy 0 %, memory 256.00 KB | units: %-accuracy x KB

Three-way comparison (objectives: max accuracy, min memory):
  Arm                              HV  Front    Acc %  MacroF1    Mem KB    OK
  Agent (point)                3446.7      1    83.74    40.89    214.84  True
  Cold-start (front)          21243.3      3    86.31    59.49     67.14  True
  Warm-start (front)          24936.1      4    98.09    73.32     67.14  True

Winner source (by HV): optuna_warm_start
Validated params     : {'dimension': 50000, 'encoding': 'random',
                        'quantize': 'binary', 'retrain_iters': 16}
================================================================================
```

*(Real values from the paper's CICIDS2017 run.)*

### How to read it

**`hv_lift_pct` is the research number.** Positive means the agent's
literature-grounded prior improved the search at the same trial budget.

**Read `Macro F1`, not `Accuracy`.** The majority baseline is printed directly
above. On CICIDS2017 a constant classifier scores 30.90%, so accuracy alone
cannot distinguish a model that detects rare attacks from one that ignores
them.

**Agent = one point, searches = fronts.** Comparable only via hypervolume.
A singleton's hypervolume is `accuracy × (memory_budget − memory)`, so a
recommendation is rewarded for the headroom it leaves as well as its accuracy.
Comparing a point's accuracy to a front's best accuracy is not a comparison.

**An arm with HV 0 has no compliant configuration.** Infeasible configs do not
enter a front, and that includes the agent's.

**The agent's recommendation need not appear on the warm front.** In the
paper's CICIDS2017 run it was dominated by configurations found later, so the
lift there came entirely from redirected sampling. On CWRU it survived as
non-dominated. Both outcomes are informative.

---

## Special entry types

**`VALIDATION RESULTS: SKIPPED`** — no `preprocessed_dataset.csv`, or
`RUN_VALIDATION=False`. You get the agent's reasoning, no numbers.

**`FORMAT-COMPLIANCE FAILURE`** — the VLM did not emit a parseable
`## Hyperparameters` block, so `parse_recommendation()` raised. **This is a
result, not a crash**, and it is attributable to the model. The parser raises
rather than substituting a default, because a silent default means scoring a
configuration the model never recommended.

---

## Adding a new dataset

1. `mkdir datasets/my_dataset`
2. Write `preprocessed_dataset.csv` — numeric features, last column `label`,
   integer, contiguous from 0. The loader remaps non-contiguous labels and warns.
3. Write `dataset_description.txt` — one-line `task`, no placeholders,
   `hardware: GPU`.
4. Set `DATASET_NAME = "my_dataset"` in `hdc_rm/config.py`.
5. `python -m hdc_rm.runner`

**No train/test splitting on your side.** The validator does a stratified 80/20
split and fits `StandardScaler` on train only. Splitting beforehand leaks test
statistics into preprocessing.

**No normalization on your side either.** Same reason. The level-grid bounds
for the identifier-binding encoders are also derived from the training split
only, as the 1st and 99th percentiles.

Every class needs at least 2 samples or the stratified split fails. Classes
with fewer than 20 samples end up with a handful of test samples each and
dominate macro-F1; the loader warns.

---

## Troubleshooting

**`No '## Hyperparameters' block in agent output`** — see FORMAT-COMPLIANCE
FAILURE above. Not a bug.

**`Collection 'hdc_papers_x' not found`** — the per-VLM pipeline never ran for
this VLM. Run `describe_figures` → `chunker` → `embedder` with that
`VLM_MODEL` set.

**Every entry has `figure: 0`** — that collection has no figure chunks. Check
with `python -m src.agent.retriever`.

**`Some classes have <2 samples`** — stratified split will fail. Merge or drop
those classes upstream.

**`Labels are not contiguous 0..N-1`** — informational; the loader remaps
automatically. Majority-vote windowing commonly produces sparse label sets.

**`task contains '[...]'`** — unfilled template placeholders.

**Warm-start HV lower than agent HV** — should not occur. The agent's
configuration is trial 0 of the warm arm, so the warm front contains either it
or something dominating it. If you see this, seeding is broken.

**Runs are slow** — expected. See Runtime above.