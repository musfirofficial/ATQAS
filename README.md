# 📚 TextbookMind: Academic Hybrid RAG System

TextbookMind is an intelligent Retrieval-Augmented Generation (RAG) system designed to help students study and query academic textbooks. It combines **dual-vector hybrid search** (Dense Semantic Embeddings + Sparse BM25 Keyword Search) with high-speed LLM reasoning to provide grounded answers with exact textbook citations (chapter and page numbers).

---

## 🎯 Architecture Philosophy: The $0 Showcase Model

When building AI applications that process hundreds of textbook pages, you typically face a major problem:

### The Problem: Heavy Ingestion vs. Lightweight Querying
1. **Ingestion (Heavy Math & Time-Consuming)**:
   - Parsing 200+ page textbook PDFs.
   - Splitting pages into semantic chunks.
   - Running neural embedding models on CPU/RAM to create dense 384-dimensional vectors and sparse BM25 token weights.
   - If an online cloud server had to do this, you would need an expensive 24/7 cloud server with high CPU and RAM, costing tens or hundreds of dollars a month.
2. **Querying (Fast & Lightweight)**:
   - When a student asks: *"What is a balance sheet?"*, the server only needs to search the existing index and call an LLM (Groq) to stream the answer. This requires almost no CPU or RAM.

### The Solution: Decoupled $0 Architecture
We split the system into two independent components:
- **Your Local PC (The Builder)**: Does all the heavy neural embedding offline and pushes the resulting vectors directly to the cloud.
- **The Cloud (The Host - $0/month)**:
  - **Qdrant Cloud (Free Tier)**: Stores the indexed vectors.
  - **Neon Serverless PostgreSQL (Free Tier)**: Stores textbook catalog records, chat sessions, and message histories.
  - **Hugging Face Spaces (Free 16 GB RAM Docker)**: Runs the 24/7 FastAPI query server.

```
┌─────────────────────────────────────────────────────────────┐
│                 LOCAL PC (Heavy Ingestion)                  │
│                                                             │
│  [Textbook JSON] ──► [Chunking] ──► [Dense + BM25 Embed]    │
└──────────────────────────────┬──────────────────────────────┘
                               │ Streams over HTTPS
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                  CLOUD INFRASTRUCTURE ($0)                  │
│                                                             │
│   ┌───────────────────┐             ┌───────────────────┐   │
│   │   Qdrant Cloud    │             │   Neon Postgres   │   │
│   │ (1,864 Vectors)   │             │ (Textbook Catalog)│   │
│   └─────────▲─────────┘             └─────────▲─────────┘   │
│             │                                 │             │
│             └────────────────┬────────────────┘             │
│                              │                              │
│                 ┌────────────┴────────────┐                 │
│                 │ FastAPI Query Server    │                 │
│                 │ (Hugging Face Spaces)   │                 │
│                 └────────────▲────────────┘                 │
│                              │                              │
└──────────────────────────────┼──────────────────────────────┘
                               │
                       [Student / Client]
```

---

## 🛠️ Deep Dive: The Challenges Faced, Causes & Fixes

Below is a thorough explanation of every major obstacle encountered during development, why it happened, and how we solved it—explained simply so anyone can understand.

---

### Challenge 1: The "Textbook Status" Dilemma & Catalog Refactoring

#### 1. What was the symptom?
The database model initially had a `status` field with values like `PENDING`, `PROCESSING`, and `READY`. The API endpoints also attempted to trigger background chunking and embedding tasks whenever an admin registered a textbook.

#### 2. Why did this cause a problem?
In our architecture, the cloud server **never** chunks or embeds textbooks. The local PC does all the embedding *before* the textbook ever reaches the cloud.
Therefore, having a `status` field made no sense—by the time a textbook is saved in the database, it is already 100% processed and indexed in Qdrant. Leaving `status` in the code added unnecessary database columns, confusion, and complexity.

#### 3. How we fixed it:
- Removed `status` and `TextBookStatus` enum from [src/db/models.py](src/db/models.py).
- Cleaned [src/schema/textbook.py](src/schema/textbook.py) to remove status fields.
- Refactored [src/api/v1/textbook.py](src/api/v1/textbook.py) into a clean, lightweight catalog router that simply stores metadata (`title`, `grade`, `subject`, `medium`, `edition`).

---

### Challenge 2: The Qdrant Cloud Upload Timeout (`WriteTimeout`)

#### 1. What was the symptom?
When uploading textbook vectors to Qdrant Cloud using `scripts/index_to_qdrant.py`, the upload crashed with:
```text
httpcore.WriteTimeout: The write operation timed out
httpx.WriteTimeout: The write operation timed out
qdrant_client.http.exceptions.ResponseHandlingException: The write operation timed out
```

#### 2. What was the cause? (Explain like I'm 5)
Imagine sending 100 heavy textbook packages through the post office all at once over the internet to a server across the globe.
By default, the `qdrant-client` Python library sets an aggressive **5-second timeout**. Because each chunk contained:
- A 384-dimensional dense vector
- A sparse BM25 vector with dozens of token indices and scores
- The full textbook text and metadata

Uploading 100 of these at once took about 8 to 10 seconds over standard home internet. Because it took longer than 5 seconds, the library gave up and killed the connection.

#### 3. How we fixed it:
1. **Increased Client Timeout**: In [src/rag/vector_store.py](src/rag/vector_store.py), we configured `QdrantClient` with `timeout=60` seconds.
2. **Reduced Batch Size**: In `upsert_chunks()`, we changed the upload batch size from **100 points to 32 points**.
   - Uploading 32 points takes only ~1–2 seconds per request, fitting easily within network limits and providing smooth progress updates.

---

### Challenge 3: Neon PostgreSQL Event Loop Collision (`Future attached to a different loop`)

#### 1. What was the symptom?
When the ingestion script ran across all 8 textbooks:
- Textbook 1 registered in Neon database successfully.
- Textbooks 2 through 8 failed with:
```text
Direct DB registration failed: Task <Task-5> got Future <Future pending> attached to a different loop
cannot perform operation: another operation is in progress
```

#### 2. What was the cause? (Explain like I'm 5)
Python's asynchronous programming (`async/await`) relies on an **Event Loop**—think of it like a single chef working in a kitchen.
- When you run `asyncio.run()`, Python hires a chef, creates an event loop, connects to the Neon database through a connection pool, and finishes the task. Then `asyncio.run()` closes the kitchen and fires the chef.
- In a loop over 8 textbooks, the script called `asyncio.run()` again for book #2.
- A **new chef** entered the kitchen. But the SQLAlchemy connection pool was still holding open database connections created by the **old chef**!
- When the new chef tried to use the old chef's database connections, Python raised an alarm: *"You cannot use a connection created by a different event loop!"*

#### 3. How we fixed it:
1. In [scripts/index_to_qdrant.py](scripts/index_to_qdrant.py), inside `_direct_register()`, we added:
   ```python
   await engine.dispose()
   ```
   This tells SQLAlchemy: *"Before closing this event loop, cleanly disconnect all pooled database connections."* The next iteration starts with a clean slate.
2. Created [scripts/sync_catalog_to_sql.py](scripts/sync_catalog_to_sql.py), which runs inside a **single** `asyncio.run()` session and registered all 8 textbooks in seconds.

---

### Challenge 4: Neon PgBouncer Pooler & Connection String Quirks

#### 1. What was the symptom?
When copying the database URL from the Neon console:
- The URL contained `?sslmode=require&channel_binding=require`.
- Python's `asyncpg` driver immediately crashed with:
  ```text
  TypeError: connect() got an unexpected keyword argument 'channel_binding'
  TypeError: connect() got an unexpected keyword argument 'sslmode'
  ```
- Additionally, Neon's connection pooler uses **PgBouncer** in transaction mode, which causes `DuplicatePreparedStatementError` when `asyncpg` caches SQL prepared statements.

#### 2. How we fixed it:
In [src/db/session.py](src/db/session.py), we added automatic connection sanitization so users can paste whatever Neon gives them without errors:
1. **Driver Prefix Normalization**: Automatically replaces `postgresql://` or `postgres://` with `postgresql+asyncpg://`.
2. **Parameter Cleaning**: Automatically replaces `sslmode=require` with `ssl=require` and strips `channel_binding=require` using regular expressions.
3. **Pooler Statement Cache Disable**:
   ```python
   connect_args = (
       {"check_same_thread": False}
       if "sqlite" in DATABASE_URL
       else {"statement_cache_size": 0}
   )
   ```
   Setting `statement_cache_size: 0` ensures 100% compatibility with Neon's connection pooler.

---

### Challenge 5: Google Gemini Vision Copyright Recitation Filter

#### 1. What was the symptom?
During PDF extraction of certain pages (e.g., page 19 of Grade 10 Catholicism), Google Gemini Vision returned HTTP 200 with no text parts (`finishReason: RECITATION`), causing the parser to cache empty pages and skip them on rerun.

#### 2. How we fixed it:
1. In `src/rag/parser/vision.py`, if Gemini returns empty text due to `RECITATION`, we raise a `VisionAPIError`.
2. In `src/rag/parser/parser.py`, the `except` block catches `VisionAPIError` and automatically falls back to **digital PyMuPDF markdown extraction**, recovering the full page content without dropping text.
3. In `load_checkpoint()`, empty page entries are ignored so they are re-extracted automatically.

---

## 🚀 API Endpoints Overview

| Method | Endpoint | Description | Auth Required |
|---|---|---|---|
| `GET` | `/health` | Health check probe | No |
| `GET` | `/api/v1/textbooks/` | List all registered textbooks in catalog | No |
| `GET` | `/api/v1/textbooks/{id}` | Get metadata for a specific textbook | No |
| `POST` | `/api/v1/textbooks/` | Register an indexed textbook | `X-Admin-Key` |
| `DELETE` | `/api/v1/textbooks/{id}` | Delete textbook from SQL & Qdrant | `X-Admin-Key` |
| `POST` | `/api/v1/chats/` | Create a new student chat session | No (Open for showcase) |
| `GET` | `/api/v1/chats/` | List recent chat sessions | No |
| `GET` | `/api/v1/chats/{id}` | Fetch chat message history + citations | No |
| `DELETE` | `/api/v1/chats/{id}` | Delete a chat session | No |
| `POST` | `/api/v1/chats/{id}/messages` | Ask question (supports JSON or SSE stream) | No |

### Streaming Question Example (Server-Sent Events)
Send a POST request with `stream: true`:
```json
{
  "content": "What is the difference between debit and credit?",
  "stream": true,
  "grade": 10,
  "subject": "Business and Accounting Studies"
}
```
The server will stream real-time tokens:
```text
data: {"token": "In"}
data: {"token": " accounting,"}
...
data: {"citations": [{"chapter": 3, "page": 42, "text": "..."}]}
data: [DONE]
```

---

## 🏃 How to Run the Project

### 1. Prerequisites
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

### 2. Configure Environment Variables
Create a `.env` file in the project root:
```env
# Database (Neon PostgreSQL or SQLite)
DATABASE_URL=postgresql://<user>:<password>@<host>/neondb?ssl=require

# Vector Database (Qdrant Cloud)
QDRANT_URL=https://<your-cluster>.cloud.qdrant.io
QDRANT_API_KEY=<your-qdrant-api-key>

# LLM Reasoning
GROQ_API_KEY=<your-groq-api-key>

# Admin Protection
ADMIN_API_KEY=your-secure-admin-key
```

### 3. Ingest All Textbooks from Your PC
```bash
uv run python scripts/index_to_qdrant.py --all
```

### 4. Run the API Server
```bash
uv run uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API docs will be live at: **`http://localhost:8000/docs`**

---

## 🐳 Deployment (Hugging Face Spaces - $0)

The project includes a production-ready [Dockerfile](Dockerfile):

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose **Docker** $\rightarrow$ **Blank** (16 GB RAM, $0/month).
3. Under **Settings $\rightarrow$ Secrets**, add:
   - `DATABASE_URL`
   - `QDRANT_URL`
   - `QDRANT_API_KEY`
   - `GROQ_API_KEY`
   - `ADMIN_API_KEY`
4. Push your code. The container automatically builds and launches FastAPI!
