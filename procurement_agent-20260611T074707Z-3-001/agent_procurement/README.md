# AI Procurement Operations Agent

A production-ready, AI-powered procurement operations platform featuring RAG (Retrieval-Augmented Generation), multi-agent orchestration, tool calling, persistent memory, and an evaluation framework.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                         FastAPI Server                         │
├──────────┬──────────┬──────────────┬─────────────────────────┤
│ /docs/   │  /chat   │  /agent/run  │      /evaluate          │
│ upload   │          │              │                          │
└────┬─────┴────┬─────┴──────┬───────┴──────────────┬──────────┘
     │          │             │                       │
     ▼          ▼             ▼                       ▼
┌─────────┐ ┌──────┐  ┌─────────────────┐  ┌──────────────────┐
│   RAG   │ │Memory│  │  Orchestrator   │  │   Evaluator      │
│ Engine  │ │(SQLit│  │ ┌─────────────┐ │  │ relevancy        │
│ ┌─────┐ │ │  e)  │  │ │DocumentAgt  │ │  │ faithfulness     │
│ │FAISS│ │ │      │  │ │ResearchAgt  │ │  │ hallucination    │
│ │/Chr │ │ │Short │  │ │DecisionAgt  │ │  │ precision/recall │
│ │oma  │ │ │+Long │  │ └─────────────┘ │  └──────────────────┘
│ └─────┘ │ │ term │  └────────┬────────┘
└─────────┘ └──────┘           │
                          ┌────▼──────────────┐
                          │      Tools        │
                          │ vector_search     │
                          │ web_search        │
                          │ contract_summary  │
                          │ risk_analyzer     │
                          └───────────────────┘
```

---

## Features

| Feature | Implementation |
|---|---|
| Document Intelligence (RAG) | PDF, DOCX, XLSX, TXT → chunk → embed → FAISS/ChromaDB |
| Conversational Q&A | RAG with source citations, session memory |
| Multi-Agent Workflow | DocumentAgent + ResearchAgent + DecisionAgent |
| Tool Calling | VectorSearch, WebSearch, ContractSummarizer, RiskAnalyzer |
| Workflow Planning | OrchestratorAgent plans and routes tasks |
| Short-term Memory | In-process session store (last 20 messages) |
| Long-term Memory | SQLite (or Postgres) via SQLAlchemy async |
| Evaluation Framework | Relevancy, faithfulness, precision, recall, hallucination |
| Streaming Responses | SSE streaming for `/chat` and `/agent/run` |
| Agent Observability | Thought → Action → Observation → Result tracing |
| Human Approval | `/agent/approve/{task_id}` gate |
| Docker | `Dockerfile` + `docker-compose.yml` |

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- An API key from Anthropic **or** OpenAI

### 2. Clone and install

```bash
cd procurement_agent
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
# Edit .env and set your ANTHROPIC_API_KEY (or OPENAI_API_KEY + LLM_PROVIDER=openai)
```

### 4. Run

```bash
python run.py
# Server starts at http://localhost:8000
# Swagger UI: http://localhost:8000/docs
```

### 5. Docker

```bash
docker-compose up --build
```

---

## API Reference

### `POST /documents/upload`
Upload a procurement document (PDF, DOCX, XLSX, TXT).
```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@contract.pdf"
# Returns: { "doc_id": "...", "filename": "...", "chunk_count": 42 }
```

### `POST /chat`
Conversational Q&A over uploaded documents with source citations.
```bash
curl -X POST http://localhost:8000/chat/ \
  -H "Content-Type: application/json" \
  -d '{"message": "What are the payment terms?", "session_id": "my-session"}'
```
Add `"stream": true` for SSE streaming.

### `POST /agent/run`
Run the full multi-agent procurement workflow.
```bash
curl -X POST http://localhost:8000/agent/run \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Analyze vendor ABC Corp risk and recommend procurement decision",
    "session_id": "my-session",
    "require_approval": false
  }'
```
Returns full observability trace: plan → thought → action → observation → result.

### `POST /evaluate`
Evaluate RAG quality with precision, recall, relevancy, hallucination metrics.
```bash
curl -X POST http://localhost:8000/evaluate/ \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      {
        "question": "What are the SLA penalties?",
        "expected_answer": "2% per day of delay, capped at 10%"
      }
    ]
  }'
```

### Other endpoints
- `GET /documents/` — list all documents
- `DELETE /documents/{doc_id}` — remove a document
- `GET /chat/history/{session_id}` — get conversation history
- `DELETE /chat/history/{session_id}` — clear session
- `GET /agent/tools` — list available tools
- `POST /agent/approve/{task_id}` — human approval gate
- `GET /health` — system health check

---

## Multi-Agent Observability

Every `/agent/run` response includes a full execution trace:

```json
{
  "plan": {
    "strategy": "document lookup + market research + synthesis",
    "plan": [
      {"agent": "DocumentAgent", "subtask": "..."},
      {"agent": "ResearchAgent", "subtask": "..."},
      {"agent": "DecisionAgent", "subtask": "..."}
    ]
  },
  "steps": [
    {"type": "thought", "content": "I need to search documents for vendor terms"},
    {"type": "action",  "content": "vector_search", "tool": "vector_search"},
    {"type": "observation", "content": "Found 5 relevant sections"},
    {"type": "result",  "content": "Final recommendation..."}
  ],
  "final_answer": "...",
  "success": true
}
```

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` | — | Required for Anthropic |
| `OPENAI_API_KEY` | — | Required for OpenAI |
| `VECTOR_DB` | `faiss` | `faiss` or `chroma` |
| `DATABASE_URL` | SQLite | SQLite or Postgres URL |
| `CHUNK_SIZE` | `512` | Words per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `MAX_CHUNKS_PER_QUERY` | `5` | Retrieved chunks per query |
| `MAX_AGENT_ITERATIONS` | `10` | Max ReAct loop iterations |
| `ENABLE_WEB_SEARCH` | `true` | Enable DuckDuckGo web search |

---

## Running Tests

```bash
python -m pytest tests/test_all.py -v
# 28 tests covering: document processing, embeddings, vector store,
# memory, tools, agent orchestration, and all API endpoints
```

---

## Project Structure

```
procurement_agent/
├── app/
│   ├── main.py                 # FastAPI app, lifespan, middleware
│   ├── core/
│   │   ├── config.py           # Pydantic settings
│   │   ├── llm.py              # Anthropic/OpenAI client
│   │   ├── logging.py          # Structured logging
│   │   └── exceptions.py       # Custom exceptions
│   ├── rag/
│   │   ├── document_processor.py  # PDF/DOCX/XLSX/TXT extraction + chunking
│   │   ├── embeddings.py          # Sentence-transformers (TF-IDF fallback)
│   │   ├── vector_store.py        # FAISS + ChromaDB backends
│   │   └── retriever.py           # RAG query engine
│   ├── agents/
│   │   └── orchestrator.py        # DocumentAgent, ResearchAgent, DecisionAgent, Orchestrator
│   ├── tools/
│   │   └── tools.py               # VectorSearch, WebSearch, ContractSummarizer, RiskAnalyzer
│   ├── memory/
│   │   └── manager.py             # Short-term + long-term memory (SQLite)
│   ├── evaluation/
│   │   └── evaluator.py           # Relevancy, faithfulness, precision, recall, hallucination
│   └── api/
│       ├── schemas.py             # Pydantic request/response models
│       ├── documents.py           # /documents endpoints
│       ├── chat.py                # /chat endpoints
│       ├── agent.py               # /agent endpoints
│       └── evaluation.py          # /evaluate endpoints
├── tests/
│   └── test_all.py                # 28-test suite
├── data/                          # Auto-created: uploads, vectordb, memory.db
├── .env.example                   # Configuration template
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── run.py                         # Entry point
```
