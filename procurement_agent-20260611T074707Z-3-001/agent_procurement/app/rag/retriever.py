"""
RAG retrieval engine: retrieves context and generates grounded answers.
"""
from typing import List, Optional, Dict, Any
from app.core.config import settings
from app.core.logging import get_logger
from app.core.llm import llm_client
from app.rag.vector_store import vector_store, SearchResult

logger = get_logger(__name__)

RAG_SYSTEM = """You are an expert AI Procurement Operations Assistant. 
Answer the question based ONLY on the provided context. Be precise and factual.
Always cite your sources using [Source: filename, page X] format.
If the context doesn't contain enough information, say so clearly."""


class RAGEngine:
    async def query(
        self,
        question: str,
        doc_ids: Optional[List[str]] = None,
        k: int = None,
        conversation_history: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        k = k or settings.MAX_CHUNKS_PER_QUERY
        results = vector_store.search(question, k=k, doc_ids=doc_ids)

        if not results:
            return {
                "answer": "No relevant documents found. Please upload procurement documents first.",
                "sources": [],
                "context_used": [],
            }

        context_parts = []
        sources = []
        for i, r in enumerate(results):
            context_parts.append(
                f"[Context {i+1} | Source: {r.chunk.filename}, Page {r.chunk.page_num}]\n{r.chunk.content}"
            )
            sources.append({
                "filename": r.chunk.filename,
                "page": r.chunk.page_num,
                "score": round(r.score, 4),
                "doc_id": r.chunk.doc_id,
            })

        context_str = "\n\n".join(context_parts)
        messages = []

        if conversation_history:
            messages.extend(conversation_history[-6:])  # last 3 turns

        messages.append({
            "role": "user",
            "content": f"Context:\n{context_str}\n\nQuestion: {question}"
        })

        answer = await llm_client.complete(messages=messages, system=RAG_SYSTEM, max_tokens=1024)
        return {"answer": answer, "sources": sources, "context_used": context_parts}

    def format_sources(self, sources: List[Dict]) -> str:
        if not sources:
            return ""
        lines = ["\n\n**Sources:**"]
        for s in sources:
            lines.append(f"- {s['filename']} (page {s['page']}, relevance: {s['score']:.2f})")
        return "\n".join(lines)


rag_engine = RAGEngine()
