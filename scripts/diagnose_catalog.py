"""Inspect catalog and vector counts and optionally add missing catalog filter indexes."""
import argparse
import asyncio
import os
from uuid import UUID

from qdrant_client.http.exceptions import UnexpectedResponse
from sqlalchemy import text

from rag.core.config import DEFAULT_COLLECTION_NAME
from rag.vector_store import CATALOG_INDEXES, catalog_filter, close_qdrant_client, get_qdrant_client
from src.db.session import async_session, engine


async def catalog_rows(timeout=60):
    try:
        for attempt in range(2):
            try:
                async with async_session() as session:
                    result = await asyncio.wait_for(
                        session.execute(text("SELECT * FROM textbooks ORDER BY title")),
                        timeout=timeout,
                    )
                    return result.mappings().all()
            except TimeoutError:
                if attempt:
                    raise
                print(f"SQL catalog read timed out after {timeout}s; retrying once.", flush=True)
    finally:
        # Connection cleanup has its own lifetime after a successful or timed-out read.
        await engine.dispose()


def response_error(exc):
    try:
        status = exc.structured().get("status")
        reason = status.get("error") if isinstance(status, dict) else None
    except (ValueError, AttributeError):
        reason = None
    return f"HTTP {exc.status_code}: {str(reason or exc.reason_phrase)[:800]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-indexes", action="store_true",
                        help="Create missing keyword indexes on the existing Qdrant collection.")
    args = parser.parse_args()
    client = None
    rows = None
    ok = True
    try:
        rows = asyncio.run(catalog_rows())
        print(f"SQL catalog: {len(rows)} textbooks")
    except Exception as exc:
        print(f"SQL catalog unavailable ({type(exc).__name__})")
        ok = False
    try:
        client = get_qdrant_client()
        name = DEFAULT_COLLECTION_NAME
        if not client.collection_exists(name):
            print(f"Qdrant collection {name!r} is missing")
            return 1
        total = client.count(name, exact=True).count
        print(f"Qdrant collection {name!r}: {total} points")
        if os.getenv("QDRANT_URL"):
            schema = client.get_collection(name).payload_schema or {}
            for field, expected in CATALOG_INDEXES.items():
                if field in schema:
                    if schema[field].data_type != expected:
                        print(f"  Index {field}: {schema[field].data_type}; expected {expected.value}")
                    continue
                if args.repair_indexes:
                    client.create_payload_index(name, field_name=field, field_schema=expected, wait=True)
                    print(f"  Created {expected.value} index for {field}")
                else:
                    print(f"  Missing {expected.value} index for {field}")
        if rows is None:
            print("Per-textbook counts skipped because the SQL catalog could not be read.")
        for row in rows or []:
            title = row["title"]
            revision = row.get("active_revision")
            legacy = row.get("legacy_catalog", not row.get("source_document") and not row.get("pending_revision"))
            if row.get("deleting") or not (revision or legacy):
                print(f"  {title}: hidden (deleting or unpublished)")
                continue
            revisions = [str(UUID(str(revision)))] if revision else []
            scope = catalog_filter(revisions, [] if revision else [title])
            try:
                count = client.count(name, count_filter=scope, exact=True).count
            except UnexpectedResponse as exc:
                print(f"  {title}: filtered count rejected ({response_error(exc)})")
                ok = False
                continue
            print(f"  {title}: {count} matching points ({'revision' if revision else 'legacy'})")
            ok = ok and count > 0
        return 0 if ok and rows and total else 1
    except UnexpectedResponse as exc:
        print(f"Qdrant request failed ({response_error(exc)})")
        return 1
    except Exception as exc:
        print(f"Qdrant collection or filtered count unavailable ({type(exc).__name__})")
        return 1

    finally:
        if client is not None:
            close_qdrant_client(client)


if __name__ == "__main__":
    raise SystemExit(main())
