import argparse
import json
import os
import sys
import time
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


def register_textbook_in_api(
    metadata: dict,
    api_url: str,
    admin_key: str | None = None,
) -> bool:
    """
    Sends an HTTP POST to /api/v1/textbooks/ to register textbook metadata in SQL.
    Returns True if registered or already exists, False on failure.
    """
    endpoint = f"{api_url.rstrip('/')}/api/v1/textbooks/"
    headers = {"Content-Type": "application/json"}
    if admin_key:
        headers["X-Admin-Key"] = admin_key

    title = metadata.get("title")
    if not title:
        print("  -> [API SKIP] Missing textbook title; skipping API registration.")
        return False

    payload = {
        "title": title,
        "grade": metadata.get("grade"),
        "subject": metadata.get("subject"),
        "medium": metadata.get("medium", "english"),
        "edition": str(metadata["edition"])
        if metadata.get("edition") is not None
        else None,
    }

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(endpoint, json=payload, headers=headers)
            if resp.status_code == 201:
                book_id = resp.json().get("textbook_id")
                print(f"  -> [API REGISTERED] Saved in SQL catalog (ID: {book_id})")
                return True
            elif resp.status_code == 400 and "already registered" in resp.text.lower():
                print(
                    f"  -> [API CATALOG] Textbook '{title}' is already registered in SQL."
                )
                return True
            elif resp.status_code == 401:
                print(
                    "  -> [API WARNING] Registration unauthorized (HTTP 401). Check --admin-key or ADMIN_API_KEY."
                )
                return False
            else:
                print(
                    f"  -> [API WARNING] Registration failed (HTTP {resp.status_code}): {resp.text[:150]}"
                )
                return False
    except Exception as e:
        print(f"  -> [API OFFLINE] Could not connect to API server at {endpoint}: {e}")
        # Direct database fallback if API is not running
        try:
            import asyncio

            from src.crud.textbook import create_textbook_record, get_textbook_by_title
            from src.db.session import async_session, engine
            from src.schema.textbook import TextBookCreate

            async def _direct_register():
                async with async_session() as session:
                    existing = await get_textbook_by_title(session, title=title)
                    if existing:
                        print(
                            f"  -> [SQL CATALOG] Textbook '{title}' is already registered in database."
                        )
                        await engine.dispose()
                        return True
                    tb_in = TextBookCreate(**payload)
                    rec = await create_textbook_record(session, tb_in)
                    print(
                        f"  -> [SQL REGISTERED] Saved directly into database (ID: {rec.textbook_id})"
                    )
                await engine.dispose()
                return True

            return asyncio.run(_direct_register())
        except Exception as db_err:
            print(f"  -> [SQL WARNING] Direct DB registration failed: {db_err}")
            return False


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
        help="Recreate/clear collection before indexing (WARNING: removes existing points in this collection).",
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
        help="Skip registering the textbook in the FastAPI SQL catalog after indexing.",
    )

    args = parser.parse_args()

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

    # 2. Initialize persistent Qdrant client
    client = get_qdrant_client()
    init_textbook_collection(
        client, collection_name=args.collection, recreate=args.recreate
    )

    total_chunks_indexed = 0
    total_registered = 0
    t_start_all = time.time()

    for idx, json_file in enumerate(target_files, 1):
        print(f"\n[{idx}/{len(target_files)}] Processing: {json_file.name}")
        t0 = time.time()

        # Chunk the dataset
        chunks = create_chunks_from_dataset(str(json_file))
        if not chunks:
            print(f"  [SKIP] No chunks produced for {json_file.name}")
            continue

        # Embed and upsert into Qdrant
        count = upsert_chunks(
            chunks=chunks,
            client=client,
            collection_name=args.collection,
            batch_size=args.batch_size,
        )
        total_chunks_indexed += count
        print(f"  -> Indexed {count} chunks in {time.time() - t0:.1f}s")

        # 3. Automatically register in SQL database via API
        if not args.no_register:
            # Extract book metadata from JSON root or from chunk metadata
            book_meta = {}
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    d = json.load(f)
                    if isinstance(d, dict) and d.get("metadata"):
                        book_meta = dict(d["metadata"])
            except Exception:
                pass

            if not book_meta.get("title") and chunks:
                book_meta = chunks[0].metadata

            registered = register_textbook_in_api(
                metadata=book_meta,
                api_url=args.api_url,
                admin_key=args.admin_key,
            )
            if registered:
                total_registered += 1

    col_info = client.get_collection(args.collection)
    total_in_col = col_info.points_count

    print("\n" + "=" * 70)
    print("✅ INDEXING COMPLETE")
    print(f"   • Datasets Processed  : {len(target_files)}")
    print(f"   • New Chunks Indexed  : {total_chunks_indexed}")
    print(f"   • Total Points in DB  : {total_in_col}")
    if not args.no_register:
        print(f"   • Textbooks Registered: {total_registered}/{len(target_files)}")
    print(f"   • Elapsed Time        : {time.time() - t_start_all:.1f}s")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
