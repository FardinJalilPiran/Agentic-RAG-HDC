# Agentic RAG for Hyperdimensional Encoding Optimization

An agentic Retrieval-Augmented Generation (RAG) recommendation system that
converts the Hyperdimensional Computing (HDC) literature into a prior for
automated encoder search.

You describe a deployment task in natural language. The system retrieves
evidence from a multimodal index of 1,518 HDC papers, in which figures have
been rendered from source PDFs and described by a vision-language model, and
returns an encoding configuration with the citations supporting it. That
configuration is **not** the answer. It is enqueued as the first trial of a
constrained multi-objective search over accuracy and inference memory, and
every candidate the search proposes is measured.

This repository accompanies the paper *[An Agentic Retrieval-Augmented
Vision-Language Recommendation System for Hyperdimensional Encoding
Optimization](https://www.preprints.org/manuscript/202608.1849/v1)*.

---

## What the system does

```
Task profile  ──►  Retrieval  ──►  VLM agent  ──►  Projection  ──►  Search  ──►  Pareto front
(data, hardware,   (11 queries,     (3 stages,      (onto Θ)         (warm vs      (measured,
 objectives,        3 channels,      stage 1                          cold,         hypervolume
 memory budget)     12 chunks)       parsed)                          T trials)     scored)
```

The central design commitment: **the language model supplies a hypothesis, an
external validator supplies the measurement.** Constraint feasibility is
computed in closed form, never taken from the model. In both runs reported in
the paper, the model's own memory arithmetic was wrong despite the formula
appearing verbatim in its prompt.

---

## Architecture

Extraction is split into two tiers so that several vision-language models can
be compared against byte identical source artifacts.

| Tier | Stage | Depends on the VLM? | Output |
|---|---|---|---|
| 1 | Collection, filtering, deduplication | No | `data/papers/master_index.json` |
| 1 | PDF download, text and table extraction | No | `data/processed/text/`, `tables/` |
| 1 | Figure region rendering | No | `data/processed/figure_pngs/` |
| 2 | Figure description | **Yes** | `vlm_runs/{slug}/figure_descriptions.json` |
| 2 | Chunking | **Yes** | `vlm_runs/{slug}/chunks_index.json` |
| 2 | Embedding and indexing | **Yes** | Qdrant collection `hdc_papers_{slug}` |

Switching `VLM_MODEL` in `.env` automatically redirects all tier-2 paths and
creates a separate Qdrant collection, so results from different models never
mix.

---

## Corpus

Built from four bibliographic sources. Figures reported are for the released
snapshot.

| Stage | Count |
|---|---|
| Raw records retrieved | 25,898 |
| After relevance filtering | 3,552 |
| Unique works after deduplication | **1,518** |
| Works exposing a PDF link | 778 |
| PDFs retrieved and verified | **415** (53.3% of links) |
| Body text extracted | 367 |
| Tables retained | 218 (from 104 works) |
| Figure regions rendered | 1,874 (from 333 works) |
| Figures described as technical | 1,755 (119 rejected, 6.4%) |

Index composition, 49,296 chunks total:

| Type | Count | Share |
|---|---|---|
| Abstract | 1,332 | 2.7% |
| Body text | 45,991 | 93.3% |
| Table | 218 | 0.4% |
| Figure | 1,755 | 3.6% |

Roughly three quarters of the index is represented by title and abstract only,
because most open-access links resolve to landing pages or are refused by
publishers. Retrieval over those works surfaces what a paper claims but not the
experimental detail behind it.

**The corpus is released as a dated artifact, not as a reproducible
derivation.** Bibliographic sources paginate over a collection that changes
during a crawl, so re-running the collectors will not reproduce this exact set.

---

## Search space

A configuration is `(dimension, encoder, quantize, retrain_iters)`.

| Parameter | Values | Count |
|---|---|---|
| Dimension | 1000, 2000, 5000, 8000, 10000, 20000, 50000, 80000, 100000 | 9 |
| Encoder | direct: `projection`, `sinusoid`, `density`<br>bind: `level`, `thermometer`, `circular`, `random` | 7 |
| Quantize | `none`, `binary`, `bipolar` | 3 |
| Retrain | 0 … 20 | 21 |

**Total: 3,969 configurations.** Binary and bipolar induce the same class
ranking and occupy the same memory, so they are indistinguishable on both
objectives: **2,646 behaviourally distinct configurations.**

Inference memory is exact and hardware independent:

```
M(D, C, q) = D · (C + 1) · b(q) / (8 · 1024)   KB
b(none) = 32 bits,  b(binary) = b(bipolar) = 1 bit
```

---

## Installation

Requires Python 3.10+, a CUDA GPU, Docker, and Ollama.

```bash
git clone https://github.com/FardinJalilPiran/Agentic-RAG-HDC.git
cd Agentic-RAG-HDC
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Vector store
docker run -d --name qdrant -p 6333:6333 \
  -v $(pwd)/data/qdrant_storage:/qdrant/storage qdrant/qdrant

# Vision-language model
ollama pull mistral-small3.2:24b

cp .env.example .env       # then fill in API keys
python config.py           # sanity check
```

API keys are optional but improve collection coverage: `SEMANTIC_SCHOLAR_API_KEY`,
`IEEE_API_KEY`, `OPENALEX_EMAIL`, `HF_TOKEN`.

---

## Building the index

Run in order. Every stage is incremental and safe to re-run.

```bash
# Tier 1 — shared across all VLMs
python -m src.collectors.arxiv_collector
python -m src.collectors.openalex_collector
python -m src.collectors.semantic_collector
python -m src.collectors.ieee_collector

python -m src.collectors.clean_arxiv
python -m src.collectors.clean_openalex
python -m src.collectors.clean_semantic
python -m src.collectors.clean_ieee
python -m src.collectors.merge_collector

python -m src.processing.pdf_downloader
python -m src.processing.pdf_extractor
python -m src.processing.table_extractor
python -m src.processing.render_figure_pngs

# Tier 2 — per VLM, redirected by VLM_MODEL in .env
python -m src.processing.describe_figures
python -m src.processing.chunker
python -m src.processing.embedder

# Verify
python -m src.agent.retriever
```

The last command prints chunk counts by type. **If `figure: 0`, that
collection has no figure grounding**, and the reason for using a VLM rather
than an LLM does not apply to any run against it.

Tier 1 is the slow part, dominated by PDF download with rate limiting. Tier 2
is dominated by figure description, at roughly 1,874 VLM calls.

---

## Running

**Web interface**

```bash
uvicorn src.api.main:app --reload      # API on :8000
streamlit run src/ui/app.py            # UI on :8501
```

**Batch runs (this is what produced the paper's numbers)**

```bash
# edit hdc_rm/config.py, then
python -m hdc_rm.runner
```

See `hdc_rm/README.md`. Use the batch runner rather than the UI for anything
you intend to report: the API serializes datasets as JSON and cannot accept a
dataset the size of CICIDS2017.

---

## Reproducing the paper

Both runs use `mistral-small3.2:24b`, `VLM_TEMPERATURE=0`, `VLM_SEED=42`,
`N_TRIALS=20`, `RUN_COLD_START=True`, `WARM_NEIGHBORHOOD=False`, and a 256 KB
memory budget.

| Dataset | Samples × Features | Classes | Majority | Imbalance | HV lift |
|---|---|---|---|---|---|
| CICIDS2017 | 48,056 × 128 | 10 | 30.90% | 1856:1 | **+17.38%** |
| CWRU Bearing | 2,379 × 256 | 4 | 40.02% | 2.01:1 | **+19.14%** |

Every stochastic component is pinned to seed 42 — the split, the random basis
and identifier hypervectors, the level codebook, the retraining permutation,
the sampler, and VLM decoding. Re-executing reproduces both numbers exactly.

Dataset preprocessing scripts are under `datasets/`. Neither dataset is
redistributed here; the scripts download and prepare them.

---

## Known limitations

These are stated at length in Section 7 of the paper. In brief:

1. **One seed, two datasets, one VLM.** The reported lifts are two
   measurements, not an effect estimate. No variance, no significance test.
2. **The prompt contains a hand-written encoder specification.** The
   experiments cannot separate its contribution from the retrieved corpus. The
   deciding ablation — specification without retrieval — has not been run.
3. **The lift is budget dependent by construction.** The informed fraction of
   the budget is `1/T`. At `T=20` that is 5%; it must diminish as `T` grows.
4. **Figure retrieval is not task conditional.** Two of three figure queries
   contain no task-dependent terms, so the same figures are retrieved
   regardless of the task. Figure grounding is present but not adaptive.
5. **Long task descriptions are truncated by the embedder** at 512 tokens,
   below the ~700-word descriptions used here.
6. **No encoder models sequence or spatial structure.** Inputs are treated as
   unordered multisets; permuting feature columns changes nothing.
7. **Only stage 1 of the agent is parsed.** Stages 2 and 3 are shown to the
   user and never evaluated.
8. **Figure descriptions are unverified** against the figures they describe.
9. **Latency is machine specific.** Memory is exact and portable; latency is
   not. Quantization's compute benefit is not realized on GPU, since the
   encoding term dominates and is never quantized.
10. **The relevance filter is single-tier substring matching** with no manual
    precision audit.

---

## Repository layout

```
config.py                  # paths and derived constants
.env                       # values (models, keys, tunables)
src/
├── collectors/            # four sources, cleaning, merge
├── processing/            # PDF → text/tables/figures → chunks → Qdrant
├── agent/                 # retriever, LLM loader, recommendation agent
├── validator/             # HDC runner, optimizer, three-arm validation
├── api/                   # FastAPI
└── ui/                    # Streamlit
hdc_rm/                    # batch runner (produced the paper's results)
datasets/                  # preprocessing scripts
data/papers/               # master_index.json (released)
```

---

## Citation

If you use this work, please cite:

```bibtex
@article{piran2026agentic,
  title   = {An Agentic Retrieval-Augmented Vision-Language Recommendation System for Hyperdimensional Encoding Optimization},
  author  = {Jalil Piran, Fardin and Malhotra, Rajiv and Imani, Farhad},
  journal = {Preprints},
  year    = {2026},
  note    = {Preprint 202608.1849},
  url     = {https://www.preprints.org/manuscript/202608.1849/v1}
}
```
