import argparse
import asyncio
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import httpx

# Ensure project root is in sys.path
ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from rag import (
    DEFAULT_COLLECTION_NAME,
    ROOT_DIR,
    create_chunks_from_dataset,
    get_qdrant_client,
    init_textbook_collection,
    upsert_chunks,
)
from rag.vector_store import close_qdrant_client

EXTRACTED_DIR = ROOT_DIR / "data" / "extracted"


def resolve_dataset_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    # Try looking directly in data/extracted/
    p_in_extracted = EXTRACTED_DIR / path_str
    if p_in_extracted.exists():
        return p_in_extracted
    if not path_str.endswith(".json"):
        p_with_json = EXTRACTED_DIR / f"{path_str}.json"
        if p_with_json.exists():
            return p_with_json
    raise FileNotFoundError(f"Extracted dataset not found: '{path_str}'")


def book_payload(path: Path, chunks) -> dict:
    with path.open(encoding="utf-8") as dataset_file:
        data = json.load(dataset_file)
    metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
    if not metadata.get("title"):
        metadata = chunks[0].metadata
    return {
        "title": metadata["title"],
        "source_document": path.stem,
        "grade": metadata.get("grade"),
        "subject": metadata.get("subject"),
        "medium": metadata.get("medium") or "english",
        "edition": str(metadata["edition"]) if metadata.get("edition") is not None else None,
    }


def index_book(client, args, path: Path, chunks, api: httpx.Client) -> int:
    if args.no_register:
        return upsert_chunks(chunks, client, args.collection, args.batch_size)

    payload = book_payload(path, chunks)
    if args.offline:
        return asyncio.run(index_offline(client, args, chunks, payload))

    reservation = api.post("textbooks/", json=payload)
    reservation.raise_for_status()
    book = reservation.json()
    book_id, revision = book["textbook_id"], book["pending_revision"]
    count = 0
    try:
        count = upload_revision(client, args, chunks, book_id, revision)
        published = api.put(f"textbooks/{book_id}/revision", json={"revision": revision, "chunk_count": count})
        published.raise_for_status()
        return count
    except Exception:
        try:
            cleanup = api.delete(f"textbooks/{book_id}/revisions/{revision}")
            if count and cleanup.status_code == 409 and cleanup.json().get("detail") == (
                "The revision is already published."
            ):
                return count
            cleanup.raise_for_status()
        except Exception as cleanup_error:
            print(f"  [WARNING] Could not clean up revision {revision}: {cleanup_error}", file=sys.stderr)
        raise


def upload_revision(client, args, chunks, book_id: str, revision: str) -> int:
    for chunk in chunks:
        chunk.metadata.update(textbook_id=book_id, index_revision=revision)
    return upsert_chunks(chunks, client, args.collection, args.batch_size)


async def index_offline(client, args, chunks, payload: dict) -> int:
    from src.api.v1.textbook import begin_indexing, discard_revision, publish_index
    from src.db.session import async_session, engine, init_db
    from src.schema.textbook import TextBookCreate, TextBookPublish

    try:
        await init_db()
        async with async_session() as session:
            book = await begin_indexing(TextBookCreate(**payload), session)
            book_id, revision = book.textbook_id, book.pending_revision
            try:
                count = upload_revision(client, args, chunks, str(book_id), str(revision))
                await publish_index(book_id, TextBookPublish(revision=revision, chunk_count=count), session)
                return count
            except Exception:
                await session.rollback()
                async with async_session() as cleanup_session:
                    try:
                        await discard_revision(book_id, revision, cleanup_session)
                    except Exception as cleanup_error:
                        print(f"  [WARNING] Could not clean up revision {revision}: {cleanup_error}", file=sys.stderr)
                raise
    finally:
        await engine.dispose()


def main():
    parser = argparse.ArgumentParser(
        description="Textbook Ingestion Step 2: Embed (Dense + BM25), upsert to Qdrant, and register in SQL API."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--dataset",
        "-d",
        type=str,
        help="Path or name of extracted dataset JSON (e.g. 'SCIENCE_G-10_P1_E.json').",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Embed and index all extracted dataset JSONs found in data/extracted/.",
    )

    parser.add_argument(
        "--collection",
        "-c",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help=f"Qdrant collection name (default: '{DEFAULT_COLLECTION_NAME}').",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=64,
        help="Embedding batch size for FastEmbed (default: 64).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Clear an isolated experimental collection before reindexing.",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=os.getenv("API_URL", "http://localhost:8000"),
        help="Base URL of the FastAPI query server (default: $API_URL or 'http://localhost:8000').",
    )
    parser.add_argument(
        "--admin-key",
        type=str,
        default=os.getenv("ADMIN_API_KEY"),
        help="Admin secret key for X-Admin-Key header (default: $ADMIN_API_KEY).",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="Build an experimental index without publishing to the API catalog.",
    )

    parser.add_argument(
        "--offline", action="store_true",
        help="Publish using the configured SQL database directly (stop the API if using local Qdrant).",
    )
    args = parser.parse_args()
    if args.offline and args.no_register:
        parser.error("--offline and --no-register cannot be combined")
    if not args.no_register:
        if args.collection != DEFAULT_COLLECTION_NAME:
            parser.error("Publishing requires the API's default collection")
        if args.recreate:
            parser.error("--recreate is for isolated, non-default collections with --no-register")
        if not args.offline and not os.getenv("QDRANT_URL"):
            parser.error("Use --offline with the API stopped when using local Qdrant")
        if not args.offline and (not args.admin_key or not args.admin_key.strip()):
            parser.error("ADMIN_API_KEY or --admin-key is required to publish via the API")
    if args.recreate and args.collection == DEFAULT_COLLECTION_NAME:
        parser.error("Use a separate --collection when recreating an experimental index")


    # 1. Resolve which datasets to process
    target_files: list[Path] = []
    if args.all:
        target_files = sorted(EXTRACTED_DIR.glob("*.json"))
        if not target_files:
            print(f"[ERROR] No extracted dataset JSONs found in: {EXTRACTED_DIR}")
            sys.exit(1)
    else:
        try:
            target_files = [resolve_dataset_path(args.dataset)]
        except FileNotFoundError as err:
            print(f"[ERROR] {err}")
            sys.exit(1)

    print("\n" + "=" * 70)
    print("  QDRANT DUAL-VECTOR INDEXER (DENSE BGE-SMALL + SPARSE BM25)")
    print("=" * 70)
    print(f"Target Collection : '{args.collection}'")
    print(f"Total Datasets    : {len(target_files)}")
    print(f"Embedding Batch   : {args.batch_size}")
    if not args.no_register:
        print(f"API Target        : {args.api_url}")
    if args.recreate:
        print("Collection Mode   : RECREATE (Wiping old collection)")
    print("-" * 70)

    total_chunks_indexed = 0
    failures = 0
    start = time.monotonic()
    headers = {"X-Admin-Key": args.admin_key} if args.admin_key else {}
    with ExitStack() as stack:
        client = get_qdrant_client()
        stack.callback(close_qdrant_client, client)
        init_textbook_collection(
            client, collection_name=args.collection, recreate=args.recreate
        )
        api = stack.enter_context(
            httpx.Client(base_url=f"{args.api_url.rstrip('/')}/api/v1/", headers=headers, timeout=90)
        )
        for idx, json_file in enumerate(target_files, 1):
            print(f"[{idx}/{len(target_files)}] Processing {json_file.name}")
            try:
                chunks = create_chunks_from_dataset(json_file)
                if not chunks:
                    raise ValueError("No chunks produced")
                count = index_book(client, args, json_file, chunks, api)
                total_chunks_indexed += count
                print(f"  Indexed {count} chunks" + ("" if args.no_register else " and published the book"))
            except httpx.HTTPStatusError as exc:
                failures += 1
                print(f"  [ERROR] HTTP {exc.response.status_code}: {exc.response.text[:300]}", file=sys.stderr)
            except Exception as exc:
                failures += 1
                print(f"  [ERROR] {exc}", file=sys.stderr)

    print(f"Indexed {total_chunks_indexed} chunks in {time.monotonic() - start:.1f}s. Failed books: {failures}.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
