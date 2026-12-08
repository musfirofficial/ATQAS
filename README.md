<h1 align="center">ATQAS</h1>

<h1 align="center">
  <strong>Automated Textbook Question Answering System</strong>
</h1>

ATQAS is a textbook-based question answering system designed for Sri Lankan
school students below Grade 11. It enables students to ask questions based
on English-medium school textbooks and receive generated answers supported
by references to the relevant textbooks and pages.

The system uses Retrieval-Augmented Generation (RAG) with hybrid search
to retrieve relevant textbook passages and generate grounded answers.

## Features

- Textbook-based question answering
- Hybrid retrieval using dense and sparse embeddings
- Textbook and page-level citations
- Local PDF processing and indexing pipeline
- Searchable textbook catalog
- User accounts and chat history
- Retrieval evaluation and benchmarking

## Architecture

The system consists of two main workflows: textbook ingestion and
question answering.

### Textbook Ingestion

Textbook ingestion is performed locally. PDF content is extracted, split
into passages, converted into dense and sparse embeddings, and indexed
in Qdrant. Textbook metadata is published to the relational database
through the backend API.

### Question Answering

At query time, the FastAPI backend performs hybrid retrieval against
Qdrant and sends the retrieved passages along with the user's question
to Groq. The generated answer is returned with relevant textbook
citations.

```mermaid
flowchart TD
    subgraph Local["Local Textbook Ingestion"]
        PDF["Textbook PDFs"] --> Parse["Extract and Chunk Pages"]
        Parse --> Embed["Generate Dense and Sparse Embeddings"]
    end

    Embed -->|"Upsert Passage Vectors"| Qdrant[("Qdrant")]
    Embed -->|"Publish Textbook Metadata"| API["FastAPI Backend"]

    API <-->|"Catalog, Accounts, and Chats"| SQL[("PostgreSQL / SQLite")]

    UI["React Chat Interface"] -->|"Ask a Question"| API
    API -->|"Hybrid Search"| Qdrant
    Qdrant -->|"Matching Passages"| API
    API -->|"Question and Passages"| Groq["Groq"]
    Groq -->|"Generated Answer"| API
    API -->|"Answer and Textbook Citations"| UI
```

## Technology Stack

| Category             | Technologies        |
| -------------------- | ------------------- |
| Programming Language | Python              |
| Backend              | FastAPI             |
| PDF Processing       | PyMuPDF             |
| Embeddings           | Gemini, FastEmbed   |
| Vector Database      | Qdrant              |
| ORM                  | SQLAlchemy          |
| Relational Database  | PostgreSQL / SQLite |
| Answer Generation    | Groq                |
| Frontend             | React, Vite         |

## Project Structure

| Directory                | Description                                                         |
| ------------------------ | ------------------------------------------------------------------- |
| [`src/rag/`](src/rag/)   | PDF parsing, chunking, embeddings, retrieval, and answer generation |
| [`src/api/`](src/api/)   | Backend API endpoints                                               |
| [`src/db/`](src/db/)     | Relational database storage                                         |
| [`scripts/`](scripts/)   | Local ingestion, indexing, and catalog diagnostics                  |
| [`frontend/`](frontend/) | React-based chat interface                                          |
| [`eval/`](eval/)         | Retrieval benchmark and evaluation tools                            |

## Getting Started

### Prerequisites

- Python 3.11+
- uv
- Qdrant
- PostgreSQL or SQLite
- Required API keys

### Environment Configuration

Copy `.env.example` to `.env` and configure the required database
connections and API keys.

Ensure that the backend API is running and that both the API and
indexing scripts are configured to use the same databases.

### Textbook Ingestion and Indexing

Run the following commands from the project root.

**1. Extract and chunk a textbook**

```bash
uv run python scripts/parse_and_chunk.py --file path/to/textbook.pdf
```

**2. Index the processed textbook in Qdrant**

```bash
uv run python scripts/index_to_qdrant.py --dataset textbook.json
```

Replace `textbook.json` with the dataset filename reported by the
parser.

When using on-disk Qdrant, stop the backend API and run the indexing
command with the `--offline` flag.

```bash
uv run python scripts/index_to_qdrant.py --dataset textbook.json --offline
```

## Retrieval Evaluation

A curated benchmark is used to evaluate the retrieval performance
of the system.

### Benchmark Dataset

| Metric            | Value |
| ----------------- | ----: |
| Total Questions   |   136 |
| Textbooks Covered |     8 |

Each benchmark question includes a reference textbook, chapter, page,
and keyword for retrieval scoring.

### Running the Evaluation

To evaluate retrieval against the published textbook catalog, run:

```bash
uv run python eval/evaluate_retrieval.py --published-only
```

### Benchmark Results

The following results were obtained using local Qdrant against the
curated benchmark dataset.

![Retrieval Benchmark Results](assets/image.png)

## Future Improvements

- Strengthen authentication and expand role-based access control.
- Expand textbook coverage across additional subjects, language
  mediums, and grade levels.

## Textbook Sources and Copyright

The school textbooks used by this project are published by the
[Educational Publications Department of Sri Lanka](https://www.edupub.gov.lk/BooksDownload.php).

Textbook copyright remains with the respective rights holders
credited in each edition.
