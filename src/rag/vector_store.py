import os
import threading
from contextlib import nullcontext

# ==============================================================================
# Create or Recreate Qdrant Client
# ==============================================================================
import sys
from pathlib import Path
from typing import Any

from llama_index.core.schema import TextNode
from qdrant_client import QdrantClient, models
from qdrant_client.qdrant_remote import QdrantRemote

from .core.config import DEFAULT_COLLECTION_NAME, QDRANT_STORAGE_PATH
from .embedding import (
    embed_query_dense,
    embed_query_sparse,
    prepare_qdrant_points,
)

_client_lock = threading.Lock()
_local_operation_lock = threading.RLock()


def vector_operation(client: QdrantClient):
    return nullcontext() if isinstance(client, QdrantClient) and isinstance(client._client, QdrantRemote) else _local_operation_lock
_client_cache: dict[str, QdrantClient] = getattr(sys, "_qdrant_client_cache", None)
if _client_cache is None:
    _client_cache = {}
    sys._qdrant_client_cache = _client_cache


def get_qdrant_client(
    path: str | None = QDRANT_STORAGE_PATH,
    url: str | None = None,
    api_key: str | None = None,
) -> QdrantClient:
    """
    Returns an initialized QdrantClient.
    Priority:
    1. Explicit url/path parameter
    2. QDRANT_URL from environment (e.g. Docker container or cloud)
    3. Local persistent storage path on disk (data/qdrant_db)
    """
    with _client_lock:
        return _get_qdrant_client(path, url, api_key)


def _get_qdrant_client(path, url, api_key):
    env_url = os.getenv("QDRANT_URL")
    env_api_key = os.getenv("QDRANT_API_KEY") or None

    effective_url = url or env_url
    if effective_url:
        cache_key = f"remote:{effective_url}"
        if cache_key in _client_cache:
            return _client_cache[cache_key]
        client = QdrantClient(
            url=effective_url,
            api_key=api_key or env_api_key,
            timeout=60,
        )
        _client_cache[cache_key] = client
        return client

    cache_key = str(path)
    if cache_key in _client_cache:
        return _client_cache[cache_key]

    if path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(path), force_disable_check_same_thread=True)
    _client_cache[cache_key] = client
    return client


def close_qdrant_client(client: QdrantClient) -> None:
    with _client_lock:
        for key in [key for key, cached in _client_cache.items() if cached is client]:
            del _client_cache[key]
        client.close()


CATALOG_INDEXES = {
    name: models.PayloadSchemaType.KEYWORD
    for name in ("index_revision", "textbook_id", "title", "document_name")
}


# ==============================================================================
# Create a collection in Qdrant Vector base
# ==============================================================================


def init_textbook_collection(
    client: QdrantClient,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    recreate: bool = False,
) -> None:
    """
    Initializes a Qdrant collection configured for dual-vector hybrid search:
    - Dense vectors: 384 dimensions, Cosine distance (BAAI/bge-small-en-v1.5)
    - Sparse vectors: BM25 index (Qdrant/bm25)
    - Payload field indexes for fast filtering
    """
    exists = client.collection_exists(collection_name)
    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False)
                )
            },
        )
        print(f"[QDRANT] Collection '{collection_name}' created.")

    # Apply these even on existing collections when indexing the first managed revision.
    fields = {
        **CATALOG_INDEXES,
        "grade": models.PayloadSchemaType.INTEGER,
        "subject": models.PayloadSchemaType.KEYWORD,
        "medium": models.PayloadSchemaType.KEYWORD,
        "edition": models.PayloadSchemaType.KEYWORD,
        "chapter_number": models.PayloadSchemaType.INTEGER,
        "book_page": models.PayloadSchemaType.INTEGER,

    }
    if isinstance(client, QdrantClient) and isinstance(client._client, QdrantRemote):
        existing = client.get_collection(collection_name).payload_schema or {}
        for field_name, field_type in fields.items():
            if field_name not in existing:
                client.create_payload_index(
                    collection_name=collection_name, field_name=field_name,
                    field_schema=field_type, wait=True,
                )


# ==============================================================================
# Embed and store chunks
# ==============================================================================


def upsert_chunks(
    chunks: list[TextNode],
    client: QdrantClient | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 64,
) -> int:
    """
    Embeds chunks (dense + sparse BM25) and upserts them into Qdrant in batches.
    """
    if not chunks:
        print("[QDRANT] No chunks provided for upsert.")
        return 0

    if client is None:
        client = get_qdrant_client()

    init_textbook_collection(client, collection_name=collection_name)

    total_chunks = len(chunks)
    print(f"[QDRANT] Embedding and preparing {total_chunks} points...")
    points = prepare_qdrant_points(chunks, batch_size=batch_size)

    # Upsert in safe batches of 32 points to avoid write timeouts over WAN
    upsert_batch_size = 32
    for i in range(0, len(points), upsert_batch_size):
        batch = points[i : i + upsert_batch_size]
        with vector_operation(client):
            client.upsert(collection_name=collection_name, points=batch, wait=True)
        print(
            f"[QDRANT UPSERT] Indexed {min(i + upsert_batch_size, total_chunks)}/{total_chunks} points."
        )

    print(
        f"[QDRANT SUCCESS] Successfully indexed {len(points)} points into '{collection_name}'."
    )
    return len(points)


# ==============================================================================
# Perform Hybrid search for given query
# ==============================================================================


# Filenames used by the original English Grade 10 index before title metadata was added.
LEGACY_PDF_NAMES = {
    "Business and Accounting Studies Grade 10": "Business and Accounting Studies G-10 E.pdf",
    "Catholicism Grade 10": "CATHOLICISM G-10 E.pdf",
    "Prayer at Gethsemane": "CATHOLICISM G-10 E.pdf",
    "Civic Grade 10": "CIVIC G-10 E.pdf",
    "English Literary texts Grade 10": "English Literary texts G-10 E.pdf",
    "Entrepreneurial Studies Grade 10": "Entrepreneurial Studies G-10 E.pdf",
    "Health Science Grade 10": "HEALTH_SCIENCE G-10 E.pdf",
    "Science Grade 10 Part 1": "SCIENCE G-10 P1 E.pdf",
    "Science Grade 10 Part 2": "SCIENCE G-10 P2 E.pdf",
}


def catalog_filter(revisions, legacy_titles):
    choices = []
    if revisions:
        choices.append(models.FieldCondition(key="index_revision", match=models.MatchAny(any=revisions)))
    if legacy_titles:
        names = sorted(set(legacy_titles) | {LEGACY_PDF_NAMES[t] for t in legacy_titles if t in LEGACY_PDF_NAMES})
        choices.append(models.Filter(
            must=[models.IsEmptyCondition(is_empty=models.PayloadField(key=key))
                  for key in ("index_revision", "textbook_id")],
            should=[
                models.FieldCondition(key="title", match=models.MatchAny(any=legacy_titles)),
                models.FieldCondition(key="document_name", match=models.MatchAny(any=names)),
            ],
        ))
    return models.Filter(should=choices)


def hybrid_search(
    query: str,
    client: QdrantClient | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 5,
    filter_conditions: dict[str, Any] | None = None,
    active_revisions: list[str] | None = None,
    legacy_titles: list[str] | None = None,
) -> list[models.ScoredPoint]:
    """
    Executes hybrid search combining Dense (semantic) + Sparse (BM25 keyword)
    using Reciprocal Rank Fusion (RRF).
    """
    if active_revisions == [] and not legacy_titles:
        return []
    if client is None:
        client = get_qdrant_client()

    dense_query = embed_query_dense(query)
    sparse_query = embed_query_sparse(query)

    must = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in (filter_conditions or {}).items()
    ]
    if active_revisions is not None or legacy_titles:
        must.append(catalog_filter(active_revisions, legacy_titles))
    query_filter = models.Filter(must=must) if must else None

    with vector_operation(client):
        results = client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=sparse_query,
                    using="sparse",
                    limit=top_k * 2,
                    filter=query_filter,
                ),
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    limit=top_k * 2,
                    filter=query_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
        )
    return results.points


# ==============================================================================
# Delete Textbook Points by Title
# ==============================================================================


def indexed_revision_count(textbook_id: str, revision: str) -> int:
    client = get_qdrant_client()
    filters = models.Filter(must=[
        models.FieldCondition(key="textbook_id", match=models.MatchValue(value=textbook_id)),
        models.FieldCondition(key="index_revision", match=models.MatchValue(value=revision)),
    ])
    with vector_operation(client):
        return client.count(DEFAULT_COLLECTION_NAME, count_filter=filters, exact=True).count


def delete_textbook_points(
    title: str | None = None,
    client: QdrantClient | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    *,
    textbook_id: str | None = None,
    revision: str | None = None,
) -> None:
    """Remove the selected book or revision, surfacing deletion failures to the caller."""
    if title is None and textbook_id is None:
        raise ValueError("A textbook ID or title is required.")
    client = client if client is not None else get_qdrant_client()
    if not client.collection_exists(collection_name):
        return

    if textbook_id is None:
        filters = models.Filter(must=[
            models.FieldCondition(key="title", match=models.MatchValue(value=title)),
        ])
    else:
        book = models.FieldCondition(key="textbook_id", match=models.MatchValue(value=textbook_id))
        if revision is not None:
            filters = models.Filter(must=[
                book, models.FieldCondition(key="index_revision", match=models.MatchValue(value=revision)),
            ])
        elif title is not None:
            legacy = models.Filter(
                must=[
                    models.FieldCondition(key="title", match=models.MatchValue(value=title)),
                    models.IsEmptyCondition(is_empty=models.PayloadField(key="textbook_id")),
                ],
            )
            filters = models.Filter(should=[book, legacy])
        else:
            filters = models.Filter(must=[book])
    with vector_operation(client):
        client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(filter=filters),
            wait=True,
        )
