# ATQAS

**Automated Textbook Question Answering System**

ATQAS helps Sri Lankan students below Grade 11 ask questions about their school textbooks. It searches English-medium textbook passages and generates answers with references to the books and pages it used. In a 400-question local benchmark, ATQAS retrieved a matching passage in its top five results for 90.50% of questions.

**Textbook copyright** remains with the rights holders credited in each edition. Sri Lanka’s [Educational Publications Department](https://www.edupub.gov.lk/BooksDownload.php) publishes the school textbooks.

## Architecture

Textbook ingestion runs on a local computer. It extracts PDF content, splits it into passages, generates dense and sparse embeddings, and upserts them into Qdrant. The relational database stores the searchable textbook catalog, user accounts, and chat history. At query time, the FastAPI backend combines dense and sparse search and sends the retrieved passages to Groq to generate an answer.

**Stack** · Python, FastAPI, PyMuPDF, Gemini, FastEmbed, Qdrant, SQLAlchemy, PostgreSQL or SQLite, Groq, React, and Vite.

```mermaid
flowchart LR
    subgraph Local["Local textbook ingestion"]
        PDF["Textbook PDFs"] --> Parse["Extract and chunk pages"]
        Parse --> Embed["Generate dense and sparse embeddings"]
    end

    Embed -->|"Upsert passage vectors"| Qdrant[("Qdrant")]
    Embed -->|"Publish textbook metadata"| API["FastAPI backend"]
    API <-->|"Catalog, accounts, and chats"| SQL[("PostgreSQL or SQLite")]

    UI["React chat"] -->|"Ask a question"| API
    API -->|"Hybrid search"| Qdrant
    Qdrant -->|"Matching passages"| API
    API -->|"Question and passages"| Groq["Groq"]
    Groq -->|"Generated answer"| API
    API -->|"Answer and textbook citations"| UI
```

## Project layout

| Path                                        | Purpose                                                             |
| ------------------------------------------- | ------------------------------------------------------------------- |
| [src/rag/](src/rag/)                        | PDF parsing, chunking, embeddings, retrieval, and answer generation |
| [src/api/](src/api/) and [src/db/](src/db/) | Backend endpoints and relational storage                            |
| [scripts/](scripts/)                        | Local ingestion, indexing, and catalog diagnostics                  |
| [frontend/](frontend/)                      | React chat interface                                                |
| [eval/](eval/)                              | Retrieval benchmark and evaluator                                   |

## Ingest and index a textbook

Use Python 3.11+ and `uv`. Copy `.env.example` to `.env` and fill in the settings for your databases and API keys. With the API running and both the API and indexer pointed at the same databases, run the following from the project root.

```bash
uv run python scripts/parse_and_chunk.py --file path/to/textbook.pdf
uv run python scripts/index_to_qdrant.py --dataset textbook.json
```

Replace `textbook.json` with the dataset filename reported by the parser. For on-disk Qdrant, stop the API and add `--offline` to the indexing command.

## Future improvements

- Strengthen authentication and expand role-based access.
- Add textbooks across more subjects and grades.
- Evaluate answer accuracy and citation quality alongside retrieval.

## Retrieval benchmark

Local Qdrant index · 400 questions · December 3, 2026

```text
Hit Rate @ 1    63.00% (252/400)
Hit Rate @ 3    86.75% (347/400)
Hit Rate @ 5    90.50% (362/400)
MRR @ 5          0.7452
```

To evaluate the published textbook catalog, run:

```bash
uv run python eval/evaluate_retrieval.py --published-only
```
