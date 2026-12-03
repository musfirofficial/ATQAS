import re
from typing import Any

from rag.core.config import (
    DEFAULT_COLLECTION_NAME,
    GROQ_MAIN_MODEL,
    get_groq_client,
)
from rag.core.citations import SOURCE_MARKER
from rag.core.prompts import main_prompt
from rag.vector_store import hybrid_search


def _format_context(points: list) -> tuple[str, list[dict]]:
    """Formats retrieved chunks into clean prompt context and citations."""
    blocks, citations = [], []
    for idx, p in enumerate(points, 1):
        meta = p.payload or {}
        chunk_id = meta.get("chunk_id", "")
        book_title = meta.get("title") or meta.get("document_name") or (
            chunk_id.rsplit("_p", 1)[0]
            if "_p" in chunk_id
            else meta.get("document_name", "Textbook")
        )
        ch_num = meta.get("chapter_number")
        ch_title = meta.get("chapter_title", "General")
        page = meta.get("book_page")

        blocks.append(
            f"[Source {idx} | {book_title} | Chapter {ch_num}: {ch_title} | Book Page {page}]\n{meta.get('text', '')}"
        )
        citations.append(
            {
                "source": idx,
                "title": book_title,
                "document": book_title,
                "chapter_number": ch_num,
                "chapter_title": ch_title,
                "book_page": page,
                "pdf_page": meta.get("pdf_page"),
                "chunk_id": chunk_id,
            }
        )
    return "\n\n---------------------\n\n".join(blocks), citations


class EmptyTextbookIndexError(RuntimeError):
    """The catalog matched books but retrieval found no passages."""


def cited_sources(answer: str, sources: list[dict]) -> list[dict]:
    referenced = {
        str(int(number))
        for marker in SOURCE_MARKER.finditer(answer)
        for number in re.findall(r"[0-9]+", marker[1])
    }
    if referenced - {str(source["source"]) for source in sources}:
        raise ValueError("The answer cited a source outside the retrieved excerpts.")
    return [source for source in sources if str(source["source"]) in referenced]


def query(
    question: str,
    top_k: int = 5,
    filter_conditions: dict[str, Any] | None = None,
    stream: bool = False,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    active_revisions: list[str] | None = None,
    legacy_titles: list[str] | None = None,
):
    """
    RAG Query:
    - stream=False -> returns: (answer_string, citations_list)
    - stream=True  -> returns: (token_generator, citations_list)
    """
    points = hybrid_search(
        query=question,
        collection_name=collection_name,
        top_k=top_k,
        filter_conditions=filter_conditions,
        active_revisions=active_revisions,
        legacy_titles=legacy_titles,
    )

    if not points and active_revisions is not None:
        raise EmptyTextbookIndexError("Qdrant returned no passages for the selected catalog books. Check the textbook index.")

    if not points:
        fallback = "Based on the provided textbook excerpt, there is not enough information to answer this question."
        return (iter([fallback]), []) if stream else (fallback, [])

    context, citations = _format_context(points)
    prompt = (
        main_prompt().replace("{context_str}", context).replace("{query_str}", question)
    )

    groq = get_groq_client()
    response = groq.chat.completions.create(
        model=GROQ_MAIN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        stream=stream,
    )

    if stream:

        def stream_gen():
            try:
                for chunk in response:
                    if chunk.choices and (content := chunk.choices[0].delta.content):
                        yield content
            finally:
                response.close()

        return stream_gen(), citations

    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("The answer model returned no content.")
    return answer, cited_sources(answer, citations)
