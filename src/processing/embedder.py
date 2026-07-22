"""
Embed chunks from chunks_index.json into Qdrant.

Per-VLM: reads CHUNKS_INDEX from the active VLM's folder, writes to
the auto-derived QDRANT_COLLECTION name (hdc_papers_{VLM_SLUG}).

Key properties:
  - Deterministic UUID5 point IDs — no randomized hash() collisions.
  - Incremental: resumes cleanly from prior runs by checking existing
    chunk_ids already in the collection.
  - Atomic upserts with exponential-backoff retry on transient failures.
  - Separates embedding batch size (GPU) from upsert batch size (network).
"""
import os
import json
import time
import uuid

import torch
from tqdm import tqdm
from loguru import logger
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    OptimizersConfigDiff,
)

from config import (
    CHUNKS_INDEX, QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION,
    EMBEDDING_MODEL, EMBEDDING_DIM, EMBEDDING_BATCH_SIZE,
    QDRANT_UPSERT_BATCH, DEVICE, VLM_SLUG,
)

# ── Point ID namespace (keep constant forever) ────────────────────────
# Changing this would make all existing points unreachable by the
# dedup logic — never change once any collection has data.
CHUNK_UUID_NS = uuid.UUID("6f7a1d3c-9b8e-4a2f-bd11-0c3e8a7d5f20")


# ── Helpers ──────────────────────────────────────────────────────────
def chunk_point_id(chunk_id: str) -> str:
    """Deterministic UUID5 — same chunk_id always maps to same point id."""
    return str(uuid.uuid5(CHUNK_UUID_NS, chunk_id))


def load_chunks() -> list:
    if not os.path.exists(CHUNKS_INDEX):
        raise FileNotFoundError(
            f"{CHUNKS_INDEX} not found. Run chunker.py first:\n"
            f"  python -m src.processing.chunker"
        )
    logger.info(f"Loading chunks from {CHUNKS_INDEX}")
    with open(CHUNKS_INDEX, "r", encoding="utf-8") as f:
        return json.load(f)


def load_embedding_model() -> SentenceTransformer:
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL} on {DEVICE}")
    if DEVICE == "cuda" and torch.cuda.is_available():
        logger.info(f"GPU  : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"VRAM : {vram:.1f} GB")
    return SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)


def setup_qdrant() -> QdrantClient:
    kwargs = {"url": QDRANT_URL}
    if QDRANT_API_KEY:
        kwargs["api_key"] = QDRANT_API_KEY
    client = QdrantClient(**kwargs)

    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in existing:
        logger.info(f"Creating Qdrant collection: {QDRANT_COLLECTION}")
        client.create_collection(
            collection_name = QDRANT_COLLECTION,
            vectors_config  = VectorParams(
                size=EMBEDDING_DIM, distance=Distance.COSINE,
            ),
            optimizers_config = OptimizersConfigDiff(
                indexing_threshold=50000,
            ),
        )
        logger.success(f"Collection created: {QDRANT_COLLECTION}")
    else:
        count = client.count(collection_name=QDRANT_COLLECTION).count
        logger.info(f"Collection exists: {QDRANT_COLLECTION} ({count} vectors)")
    return client


def get_existing_chunk_ids(client: QdrantClient) -> set:
    """
    Pull chunk_id from every point's payload. Used for incremental resume —
    re-runs only process chunks not yet embedded.
    """
    existing = set()
    offset   = None
    try:
        while True:
            records, offset = client.scroll(
                collection_name = QDRANT_COLLECTION,
                limit           = 2000,
                offset          = offset,
                with_payload    = ["chunk_id"],
                with_vectors    = False,
            )
            for r in records:
                cid = r.payload.get("chunk_id") if r.payload else None
                if cid:
                    existing.add(cid)
            if offset is None:
                break
    except Exception as e:
        logger.warning(
            f"Scroll failed (empty/new collection is fine): {e}. "
            f"Treating as zero existing chunks."
        )
    return existing


def build_payload(chunk: dict) -> dict:
    """Compact payload — only fields the retriever / UI needs."""
    return {
        "chunk_id":      chunk.get("chunk_id", ""),
        "text":          chunk.get("text", ""),
        "chunk_type":    chunk.get("chunk_type", ""),
        "section":       chunk.get("section", ""),
        "hdc_relevant":  chunk.get("hdc_relevant", False),
        "title":         chunk.get("title", ""),
        "year":          chunk.get("year"),
        "authors":       chunk.get("authors", []),
        "venue":         chunk.get("venue", ""),
        "citations":     chunk.get("citations", 0),
        "source":        chunk.get("source", ""),
        "arxiv_id":      chunk.get("arxiv_id", ""),
        "doi":           chunk.get("doi", ""),
        "semantic_id":   chunk.get("semantic_id", ""),
        "openalex_id":   chunk.get("openalex_id", ""),
        "ieee_id":       chunk.get("ieee_id", ""),
        "table_metrics": chunk.get("table_metrics", []),
        # Figure-specific (only populated on figure chunks)
        "figure_page":   chunk.get("figure_page"),
        "figure_png":    chunk.get("figure_png", ""),
        "caption":       chunk.get("caption", ""),
        "vlm_model":     chunk.get("vlm_model", ""),
    }


def upsert_with_retry(
    client:      QdrantClient,
    points:      list,
    max_retries: int = 5,
) -> None:
    for attempt in range(max_retries):
        try:
            client.upsert(collection_name=QDRANT_COLLECTION, points=points)
            return
        except Exception as exc:
            wait = 2 ** attempt
            logger.warning(
                f"  Upsert failed (attempt {attempt + 1}/{max_retries}): "
                f"{exc}. Retrying in {wait}s."
            )
            time.sleep(wait)
    raise RuntimeError(f"Qdrant upsert failed after {max_retries} attempts")


# ── Embed & Upload ───────────────────────────────────────────────────
def embed_and_upload(
    chunks: list,
    model:  SentenceTransformer,
    client: QdrantClient,
) -> None:
    logger.info("Checking for already-indexed chunks...")
    existing = get_existing_chunk_ids(client)
    logger.info(f"Already indexed: {len(existing)} chunks")

    new_chunks = [c for c in chunks if c.get("chunk_id") not in existing]
    logger.info(f"New chunks to embed: {len(new_chunks)}")

    if not new_chunks:
        logger.success("Nothing to do — all chunks already indexed.")
        return

    indexed = 0
    total   = len(new_chunks)
    pbar    = tqdm(total=total, desc="Embedding + upserting")

    batch_num = 0
    for start in range(0, total, QDRANT_UPSERT_BATCH):
        batch = new_chunks[start:start + QDRANT_UPSERT_BATCH]
        texts = [c["text"] for c in batch]

        embeddings = model.encode(
            texts,
            batch_size           = EMBEDDING_BATCH_SIZE,
            show_progress_bar    = False,
            normalize_embeddings = True,
            convert_to_numpy     = True,
            device               = DEVICE,
        )

        points = [
            PointStruct(
                id      = chunk_point_id(c["chunk_id"]),
                vector  = emb.tolist(),
                payload = build_payload(c),
            )
            for c, emb in zip(batch, embeddings)
        ]

        upsert_with_retry(client, points)
        indexed += len(batch)
        batch_num += 1
        pbar.update(len(batch))

        # Log GPU memory every ~10 batches
        if DEVICE == "cuda" and batch_num % 10 == 0:
            used  = torch.cuda.memory_allocated(0) / 1e9
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            pbar.set_postfix_str(f"GPU {used:.1f}/{total_mem:.1f} GB")

    pbar.close()

    count = client.count(collection_name=QDRANT_COLLECTION).count
    logger.success(f"\n{'=' * 50}")
    logger.success("Embedding complete.")
    logger.success(f"  New chunks indexed   : {indexed}")
    logger.success(f"  Total in collection  : {count}")
    logger.success(f"{'=' * 50}")


# ── Main ─────────────────────────────────────────────────────────────
def main():
    logger.info(f"Embedding → Qdrant (VLM slug: {VLM_SLUG})")
    logger.info(f"Collection      : {QDRANT_COLLECTION}")
    logger.info(f"Embedding model : {EMBEDDING_MODEL}")
    logger.info(f"Embed batch     : {EMBEDDING_BATCH_SIZE}")
    logger.info(f"Upsert batch    : {QDRANT_UPSERT_BATCH}")

    chunks = load_chunks()
    logger.info(f"Total chunks in index: {len(chunks)}")

    model  = load_embedding_model()
    client = setup_qdrant()

    embed_and_upload(chunks, model, client)


if __name__ == "__main__":
    main()