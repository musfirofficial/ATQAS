import asyncio
import json
from pathlib import Path

from src.crud.textbook import (
    create_textbook_record,
    get_textbook_by_title,
    get_textbooks,
)
from src.db.session import async_session, engine
from src.schema.textbook import TextBookCreate


async def sync():
    print("--- Syncing Textbooks to Neon PostgreSQL ---")
    extracted_dir = Path("data/extracted")
    json_files = sorted(extracted_dir.glob("*.json"))

    async with async_session() as session:
        for json_file in json_files:
            with open(json_file, "r", encoding="utf-8") as f:
                d = json.load(f)
            meta = d.get("metadata", {})
            title = meta.get("title")
            if not title:
                continue

            existing = await get_textbook_by_title(session, title=title)
            if existing:
                print(f"  [ALREADY REGISTERED] '{title}' (ID: {existing.textbook_id})")
            else:
                tb = TextBookCreate(
                    title=title,
                    grade=meta.get("grade"),
                    subject=meta.get("subject"),
                    medium=meta.get("medium", "english"),
                    edition=str(meta["edition"])
                    if meta.get("edition") is not None
                    else None,
                )
                rec = await create_textbook_record(session, tb)
                print(f"  [SUCCESSFULLY REGISTERED] '{title}' (ID: {rec.textbook_id})")

        all_books = await get_textbooks(session)
        print(f"\nTotal Textbooks in Catalog: {len(all_books)}/{len(json_files)}")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(sync())
