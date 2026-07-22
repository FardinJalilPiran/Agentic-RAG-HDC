"""
Qdrant-based retrieval for the HDC recommendation agent.

- One cached embedder + client (no reload per call).
- Typed filters that actually work (hdc_relevant, year range, chunk types, sources).
- Per-paper deduplication.
- Figure chunks surfaced with their PNG path, caption, and VLM description.
"""
from typing import Optional

import torch
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue, MatchAny, Range,
)
from sentence_transformers import SentenceTransformer

from config import (
    QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION,
    EMBEDDING_MODEL, DEVICE,
)

TOP_K_DEFAULT = 10

# ── Singletons ───────────────────────────────────────────────────────
_MODEL:  Optional[SentenceTransformer] = None
_CLIENT: Optional[QdrantClient]        = None


def _get_device() -> str:
    return DEVICE if torch.cuda.is_available() and DEVICE == "cuda" else "cpu"


def load_retriever() -> tuple[SentenceTransformer, QdrantClient]:
    """Load (or return cached) embedder + Qdrant client. Raises on failure."""
    global _MODEL, _CLIENT

    if _MODEL is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL} on {_get_device()}")
        _MODEL = SentenceTransformer(EMBEDDING_MODEL, device=_get_device())

    if _CLIENT is None:
        logger.info(f"Connecting to Qdrant: {QDRANT_URL}")
        kwargs = {"url": QDRANT_URL}
        if QDRANT_API_KEY:
            kwargs["api_key"] = QDRANT_API_KEY
        _CLIENT = QdrantClient(**kwargs)

        existing = [c.name for c in _CLIENT.get_collections().collections]
        if QDRANT_COLLECTION not in existing:
            raise RuntimeError(
                f"Collection '{QDRANT_COLLECTION}' not found in Qdrant. "
                f"Run src/processing/embedder.py first."
            )
        count = _CLIENT.count(collection_name=QDRANT_COLLECTION).count
        logger.success(f"Qdrant connected. Vectors in collection: {count}")

    return _MODEL, _CLIENT


# ── Collection introspection ─────────────────────────────────────────
def chunk_type_counts(client: QdrantClient = None) -> dict:
    """
    Count vectors by chunk_type. Run this once per collection.

    If 'figure' or 'table' come back at zero, the figure/table pipeline
    never populated this collection — which means any claim that the
    system is grounded in figures is false for this VLM.
    """
    if client is None:
        _, client = load_retriever()

    counts = {}
    for ct in ("abstract", "text", "table", "figure"):
        n = client.count(
            collection_name = QDRANT_COLLECTION,
            count_filter    = Filter(must=[
                FieldCondition(key="chunk_type", match=MatchValue(value=ct)),
            ]),
        ).count
        counts[ct] = n
    logger.info(f"Chunk types in '{QDRANT_COLLECTION}': {counts}")
    return counts


# ── Filter builder ───────────────────────────────────────────────────
def _build_filter(
    filter_hdc_relevant: bool           = True,
    min_year:            Optional[int]  = None,
    max_year:            Optional[int]  = None,
    chunk_types:         Optional[list] = None,
    sources:             Optional[list] = None,
    min_citations:       Optional[int]  = None,
) -> Optional[Filter]:
    must = []

    if filter_hdc_relevant:
        must.append(FieldCondition(
            key="hdc_relevant", match=MatchValue(value=True),
        ))

    if min_year is not None or max_year is not None:
        year_range = {}
        if min_year is not None: year_range["gte"] = min_year
        if max_year is not None: year_range["lte"] = max_year
        must.append(FieldCondition(key="year", range=Range(**year_range)))

    if chunk_types:
        must.append(FieldCondition(
            key="chunk_type", match=MatchAny(any=list(chunk_types)),
        ))

    if sources:
        must.append(FieldCondition(
            key="source", match=MatchAny(any=list(sources)),
        ))

    if min_citations is not None:
        must.append(FieldCondition(
            key="citations", range=Range(gte=min_citations),
        ))

    return Filter(must=must) if must else None


def _record_to_dict(point) -> dict:
    p = point.payload or {}
    return {
        "score":         point.score,
        "chunk_id":      p.get("chunk_id", ""),
        "text":          p.get("text", ""),
        "chunk_type":    p.get("chunk_type", ""),
        "section":       p.get("section", ""),
        "title":         p.get("title", ""),
        "year":          p.get("year"),
        "authors":       p.get("authors", []),
        "venue":         p.get("venue", ""),
        "citations":     p.get("citations", 0),
        "source":        p.get("source", ""),
        "table_metrics": p.get("table_metrics", []),

        # Paper identity — needed by _paper_key for dedup. These were
        # referenced by the dedup logic but never populated here, so dedup
        # silently fell back to title matching.
        "arxiv_id":      p.get("arxiv_id", ""),
        "doi":           p.get("doi", ""),
        "semantic_id":   p.get("semantic_id", ""),
        "openalex_id":   p.get("openalex_id", ""),
        "ieee_id":       p.get("ieee_id", ""),

        # Figure-specific (only populated for figure chunks)
        "figure_page":   p.get("figure_page"),
        "figure_png":    p.get("figure_png", ""),
        "caption":       p.get("caption", ""),
    }


# ── Search ───────────────────────────────────────────────────────────
def search(
    query:               str,
    model:               SentenceTransformer = None,
    client:              QdrantClient        = None,
    top_k:               int                 = TOP_K_DEFAULT,
    filter_hdc_relevant: bool                = True,
    min_year:            Optional[int]       = None,
    max_year:            Optional[int]       = None,
    chunk_types:         Optional[list]      = None,
    sources:             Optional[list]      = None,
    min_citations:       Optional[int]       = None,
) -> list[dict]:
    """Semantic search over the Qdrant collection."""
    if model is None or client is None:
        model, client = load_retriever()

    query_vector = model.encode(
        query,
        normalize_embeddings = True,
        device               = _get_device(),
    ).tolist()

    search_filter = _build_filter(
        filter_hdc_relevant = filter_hdc_relevant,
        min_year            = min_year,
        max_year            = max_year,
        chunk_types         = chunk_types,
        sources             = sources,
        min_citations       = min_citations,
    )

    results = client.query_points(
        collection_name = QDRANT_COLLECTION,
        query           = query_vector,
        limit           = top_k,
        query_filter    = search_filter,
        with_payload    = True,
    ).points

    return [_record_to_dict(r) for r in results]


def search_figures(
    query:    str,
    model:    SentenceTransformer = None,
    client:   QdrantClient        = None,
    top_k:    int                 = 3,
    min_year: Optional[int]       = None,
) -> list[dict]:
    """
    Retrieve FIGURE chunks only.

    Figures carry the encoding diagrams and accuracy-vs-dimension curves
    that motivate using a VLM at all. On raw similarity score they lose to
    abstracts almost every time, so they need a reserved budget rather than
    open competition, or they never reach the context window.
    """
    return search(
        query       = query,
        model       = model,
        client      = client,
        top_k       = top_k,
        chunk_types = ["figure"],
        min_year    = min_year,
    )


# ── Metric-aware table search ────────────────────────────────────────
def search_by_metric(
    query:  str,
    metric: str,
    model:  SentenceTransformer = None,
    client: QdrantClient        = None,
    top_k:  int                 = TOP_K_DEFAULT,
) -> list[dict]:
    """
    Retrieve TABLE chunks whose table_metrics include the given metric.
    Filtering happens server-side so we don't discard half the results
    after retrieval.

    Returns [] silently if the collection has no table chunks — call
    chunk_type_counts() to check before relying on this.
    """
    if model is None or client is None:
        model, client = load_retriever()

    query_vector = model.encode(
        query,
        normalize_embeddings = True,
        device               = _get_device(),
    ).tolist()

    filt = Filter(must=[
        FieldCondition(key="chunk_type",    match=MatchValue(value="table")),
        FieldCondition(key="table_metrics", match=MatchValue(value=metric)),
    ])

    results = client.query_points(
        collection_name = QDRANT_COLLECTION,
        query           = query_vector,
        limit           = top_k,
        query_filter    = filt,
        with_payload    = True,
    ).points

    return [_record_to_dict(r) for r in results]


# ── De-duplication by paper ──────────────────────────────────────────
def _paper_key(chunk: dict) -> str:
    return (
        chunk.get("arxiv_id") or chunk.get("doi") or
        chunk.get("semantic_id") or chunk.get("openalex_id") or
        chunk.get("ieee_id") or chunk.get("title", "")
    )


def dedupe_by_paper(chunks: list[dict], max_per_paper: int = 2) -> list[dict]:
    """
    Keep up to `max_per_paper` highest-scoring chunks per paper.
    Prevents one long paper from dominating the context window.
    """
    seen: dict = {}
    out  = []
    for c in sorted(chunks, key=lambda x: x.get("score", 0.0), reverse=True):
        k = _paper_key(c)
        count = seen.get(k, 0)
        if count < max_per_paper:
            out.append(c)
            seen[k] = count + 1
    return out


# ── Context formatting ───────────────────────────────────────────────
def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a context string for the LLM."""
    if not chunks:
        return ""

    parts = []
    for i, c in enumerate(chunks, start=1):
        authors    = c.get("authors") or []
        author_str = authors[0] if authors else "Unknown"
        if len(authors) > 1:
            author_str += " et al."

        type_tag = {
            "abstract": "ABSTRACT",
            "text":     "BODY",
            "table":    "TABLE",
            "figure":   "FIGURE",
        }.get(c.get("chunk_type", ""), "EXCERPT")

        header = (
            f"[{i}] ({type_tag}) {c['title']} — "
            f"{author_str}, {c.get('year', 'n.d.')} "
            f"[relevance={c['score']:.3f}]"
        )

        body = c["text"]

        # Figure chunks: the caption is the author's own description of the
        # figure and is often more precise than the VLM's rendering of it.
        if c.get("chunk_type") == "figure" and c.get("caption"):
            body = f"Caption: {c['caption']}\nDescription: {body}"

        parts.append(f"{header}\n{body}")

    return "\n\n---\n\n".join(parts)


# ── Self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, client = load_retriever()

    # Test 0 — what is actually IN this collection?
    print("\n" + "=" * 62)
    print("COLLECTION COMPOSITION")
    print("=" * 62)
    counts = chunk_type_counts(client)
    for ct, n in counts.items():
        flag = "" if n else "   <-- EMPTY"
        print(f"  {ct:10s}: {n:6d}{flag}")
    if not counts.get("figure"):
        print(
            "\n  WARNING: no figure chunks. The VLM/figure-grounding claim "
            "does not hold for this collection."
        )
    if not counts.get("table"):
        print("  WARNING: no table chunks. search_by_metric() will return [].")

    # Test 1 — general search
    query = "HDC encoding methods for edge classification energy efficiency"
    logger.info(f"Test query: {query}")
    chunks = search(query, model, client, top_k=10, min_year=2018)
    print(f"\nFound {len(chunks)} chunks:")
    for i, c in enumerate(chunks, start=1):
        print(
            f"  [{i}] score={c['score']:.3f} | {c['chunk_type']:8s} | "
            f"{c['year']} | {c['title'][:55]}..."
        )

    # Test 2 — per-paper dedup
    deduped = dedupe_by_paper(chunks, max_per_paper=1)
    print(f"\nAfter dedup (1/paper): {len(deduped)} chunks")

    # Test 3 — table metric filter (server-side)
    logger.info("Searching accuracy tables...")
    tables = search_by_metric(
        "accuracy vs dimension tradeoff", metric="accuracy", top_k=5,
    )
    print(f"Found {len(tables)} accuracy tables:")
    for c in tables:
        print(f"  {c['title'][:55]} | metrics: {c['table_metrics']}")

    # Test 4 — figure chunks only
    logger.info("Searching figures only...")
    figs = search_figures("HDC encoding architecture diagram", top_k=5)
    print(f"Found {len(figs)} figure chunks:")
    for c in figs:
        print(f"  page={c.get('figure_page')} | {c.get('caption', '')[:60]}")