import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from rag.vector_store import catalog_filter

from rag.core.config import DEFAULT_COLLECTION_NAME, ROOT_DIR
from rag.vector_store import (
    get_qdrant_client,
    hybrid_search,
)

BENCHMARK_FILE = ROOT_DIR / "eval" / "benchmark_queries.json"
RESULTS_FILE = ROOT_DIR / "eval" / "benchmark_results.json"


def normalize_page_list(pages: Any) -> list[int]:
    """Converts a single int or list of ints/strings into a clean list of ints."""
    if pages is None:
        return []
    if isinstance(pages, int):
        return [pages]
    if isinstance(pages, (list, tuple)):
        result = []
        for p in pages:
            try:
                result.append(int(p))
            except (ValueError, TypeError):
                continue
        return result
    try:
        return [int(pages)]
    except (ValueError, TypeError):
        return []


def benchmark_document_lookup(all_cases: list[dict]) -> dict[str, str]:
    """Resolve old title-based payloads as well as stable source filenames."""
    aliases = {}
    for stem in sorted({Path(case.get("document_name", "")).stem for case in all_cases}):
        aliases[stem] = stem
        dataset_path = ROOT_DIR / "data" / "extracted" / f"{stem}.json"
        if not dataset_path.exists():
            continue
        with dataset_path.open(encoding="utf-8") as dataset_file:
            dataset = json.load(dataset_file)
        metadata = dataset.get("metadata", {}) if isinstance(dataset, dict) else (dataset[0] if dataset else {})
        title = metadata.get("title") or metadata.get("document_name")
        if title:
            aliases[str(title)] = stem
            aliases[re.sub(r"[^\w\-]", "_", str(title))] = stem
    return aliases


def textbook_key(payload: dict, aliases: dict[str, str]) -> str:
    source = payload.get("source_document")
    if source:
        return source
    chunk_id = payload.get("chunk_id") or ""
    stem = chunk_id.rsplit("_p", 1)[0] if "_p" in chunk_id else ""
    name = payload.get("document_name") or payload.get("title") or ""
    return aliases.get(stem) or aliases.get(name) or stem or Path(name).stem


async def published_scope() -> tuple[list[str], list[str]]:
    from src.crud.textbook import get_search_books
    from src.db.session import async_session, engine

    try:
        async with async_session() as session:
            books = await get_search_books(session, grade=None, subject=None, title=None)
            return ([str(book.active_revision) for book in books if book.active_revision],
                    [book.title for book in books if book.legacy_catalog and not book.active_revision])
    finally:
        await engine.dispose()


def run_evaluation(collection_name: str = DEFAULT_COLLECTION_NAME, top_k: int = 5, *, published_only: bool = False):
    print("\n" + "=" * 75)
    print("      ATQAS RETRIEVAL BENCHMARK EVALUATOR (HIT RATE & MRR)")
    print("=" * 75)

    if not BENCHMARK_FILE.exists():
        print(f"[ERROR] Benchmark file not found at: {BENCHMARK_FILE}")
        return False

    with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
        all_cases: list[dict] = json.load(f)

    if not all_cases:
        print(f"[ERROR] Benchmark file '{BENCHMARK_FILE.name}' is empty.")
        return False

    # 1. Connect to persistent Qdrant
    client = get_qdrant_client()

    if not client.collection_exists(collection_name):
        print(f"\n[ERROR] Qdrant collection '{collection_name}' does not exist.")
        print("Please embed and store your textbooks first by running:")
        print("   python scripts/index_to_qdrant.py --all")
        print("   (or: python scripts/index_to_qdrant.py --dataset <filename>)\n")
        return False

    col_info = client.get_collection(collection_name)
    if col_info.points_count == 0:
        print(f"\n[ERROR] Collection '{collection_name}' has 0 points.")
        print("Please index textbooks using 'python scripts/index_to_qdrant.py --all'\n")
        return False

    print(f"Connected to Qdrant Collection: '{collection_name}' ({col_info.points_count} points in DB)")

    aliases = benchmark_document_lookup(all_cases)
    all_docs = {Path(case.get("document_name", "")).stem for case in all_cases}
    active_revisions, legacy_titles = asyncio.run(published_scope()) if published_only else (None, None)
    if active_revisions == [] and not legacy_titles:
        print("[ERROR] No published textbook revisions are available.")
        return False
    filters = None
    if active_revisions is not None:
        filters = catalog_filter(active_revisions, legacy_titles)

    indexed_docs = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=filters,
            offset=offset,
            limit=512,
            with_payload=["chunk_id", "document_name", "source_document", "title"],
            with_vectors=False,
        )
        indexed_docs.update(textbook_key(point.payload or {}, aliases) for point in points)
        if offset is None:
            break

    covered_docs = indexed_docs & all_docs
    for stem in sorted(all_docs - covered_docs):
        print(f"[MISSING BOOK] {stem}.json")

    active_cases = [
        case for case in all_cases
        if Path(case.get("document_name", "")).stem in covered_docs
    ]
    if not active_cases:
        print("\n[ERROR] None of the documents in benchmark_queries.json are indexed in Qdrant.")
        print("Please run: python scripts/index_to_qdrant.py --all\n")
        return False

    total_active = len(active_cases)
    total_in_file = len(all_cases)
    print(f"\n[EVALUATION SCOPE] Running {total_active} active queries out of {total_in_file} in benchmark.")
    print(f"Scoring will be calculated out of {total_active} (100% = {total_active}/{total_active}).")
    print("-" * 75)

    # 4. Run Evaluation Queries
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    rr_scores = []
    latencies = []
    failures = []

    for idx, item in enumerate(active_cases, 1):
        query = item.get("query", "").strip()
        expected_doc = Path(item.get("document_name", "")).stem
        expected_kw = str(item.get("expected_keyword", "")).strip().lower()
        expected_ch = item.get("expected_chapter")
        expected_pages = normalize_page_list(item.get("expected_book_page"))
        query_filter = item.get("filter")

        t0 = time.time()
        results = hybrid_search(
            query=query,
            client=client,
            collection_name=collection_name,
            top_k=top_k,
            filter_conditions=query_filter,
            active_revisions=active_revisions,
            legacy_titles=legacy_titles,
        )
        latency = (time.time() - t0) * 1000.0
        latencies.append(latency)

        hit_rank = None
        for rank, point in enumerate(results, 1):
            p_payload = point.payload
            p_doc = textbook_key(p_payload, aliases)
            p_ch = p_payload.get("chapter_number")
            p_page = p_payload.get("book_page")
            p_text = p_payload.get("text", "").lower()

            doc_ok = (not expected_doc) or (p_doc == expected_doc)
            ch_ok = (expected_ch is None) or (p_ch == expected_ch)
            page_ok = (not expected_pages) or (p_page in expected_pages)
            kw_ok = (not expected_kw) or (expected_kw in p_text)

            if doc_ok and ch_ok and page_ok and kw_ok:
                hit_rank = rank
                break

        # Tally metrics
        if hit_rank == 1:
            hits_at_1 += 1
        if hit_rank is not None and hit_rank <= 3:
            hits_at_3 += 1
        if hit_rank is not None and hit_rank <= 5:
            hits_at_5 += 1

        reciprocal_rank = 1.0 / hit_rank if hit_rank is not None and hit_rank <= 5 else 0.0
        rr_scores.append(reciprocal_rank)

        # Status badge
        if hit_rank == 1:
            status = "🥇 Rank 1"
        elif hit_rank in (2, 3):
            status = f"✅ Rank {hit_rank}"
        elif hit_rank in (4, 5):
            status = f"⚠️ Rank {hit_rank}"
        else:
            status = "❌ MISS"
            failures.append({
                "index": idx,
                "query": query,
                "doc": expected_doc,
                "expected_chapter": expected_ch,
                "expected_pages": expected_pages,
                "expected_keyword": expected_kw,
                "retrieved_top_chunk": results[0].payload.get("chunk_id") if results else None,
                "retrieved_text": results[0].payload.get("text", "")[:150] if results else None,
            })

        print(f"[{idx:03d}/{total_active:03d}] {status:10} | {latency:5.1f}ms | \"{query[:50]}\"")

    hit_rate_1 = (hits_at_1 / total_active) * 100.0
    hit_rate_3 = (hits_at_3 / total_active) * 100.0
    hit_rate_5 = (hits_at_5 / total_active) * 100.0
    mrr_5 = sum(rr_scores) / total_active
    avg_latency = sum(latencies) / total_active

    # 5. Display Final Summary
    print("\n" + "=" * 75)
    print("                    FINAL BENCHMARK EVALUATION REPORT")
    print("=" * 75)
    print(f" Active Queries Tested   : {total_active} / {total_in_file}")
    print(f" Documents Evaluated     : {len(covered_docs)} (of {len(all_docs)} total)")
    print(f" Average Latency         : {avg_latency:.2f} ms")
    print("-" * 75)
    print(f" 🎯 Hit Rate @ 1         : {hit_rate_1:.2f}%  ({hits_at_1}/{total_active})")
    print(f" 🎯 Hit Rate @ 3         : {hit_rate_3:.2f}%  ({hits_at_3}/{total_active})")
    print(f" 🎯 Hit Rate @ 5         : {hit_rate_5:.2f}%  ({hits_at_5}/{total_active})")
    print(f" 📈 Mean Reciprocal Rank : {mrr_5:.4f}")
    print("=" * 75)

    if failures:
        print(f"\n[MISS ANALYSIS] {len(failures)} queries missed target criteria in Top-5:")
        for f_item in failures[:5]:
            print(f"  • Q#{f_item['index']}: \"{f_item['query']}\"")
            print(f"    Target: Doc '{f_item['doc']}', Ch.{f_item['expected_chapter']}, Pages {f_item['expected_pages']}, Kw '{f_item['expected_keyword']}'")
            print(f"    Got   : ID '{f_item['retrieved_top_chunk']}'\n")

    summary_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "active_queries": total_active,
        "total_benchmark_queries": total_in_file,
        "indexed_documents": sorted(list(indexed_docs)),
        "hit_rate_at_1": round(hit_rate_1, 2),
        "hit_rate_at_3": round(hit_rate_3, 2),
        "hit_rate_at_5": round(hit_rate_5, 2),
        "mrr_at_5": round(mrr_5, 4),
        "avg_latency_ms": round(avg_latency, 2),
        "failures_count": len(failures),
    }
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"[REPORT] Saved summary metrics to: {RESULTS_FILE}\n")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Hybrid Search Retrieval with Hit Rate and MRR.")
    parser.add_argument("--collection", "-c", type=str, default=DEFAULT_COLLECTION_NAME, help="Qdrant collection name.")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Top-K retrieval limit (default: 5).")
    parser.add_argument("--published-only", action="store_true", help="Evaluate only revisions published to the API catalog.")
    args = parser.parse_args()
    if args.top_k < 5:
        parser.error("--top-k must be at least 5 to report Hit Rate @ 5 and MRR @ 5")
    if args.published_only and args.collection != DEFAULT_COLLECTION_NAME:
        parser.error("--published-only requires the API's default collection")

    raise SystemExit(0 if run_evaluation(args.collection, args.top_k, published_only=args.published_only) else 1)
