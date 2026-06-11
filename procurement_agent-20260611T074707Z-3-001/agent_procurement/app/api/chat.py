"""
/chat endpoint: conversational Q&A with RAG and streaming.
"""
import json
import asyncio
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.core.logging import get_logger
from app.api.schemas import ChatRequest, ChatResponse, ChatSource
from app.rag.retriever import rag_engine
from app.memory.manager import memory_manager

logger = get_logger(__name__)
router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Conversational Q&A over uploaded procurement documents."""
    if request.stream:
        return await _stream_chat(request)
    try:
        history = memory_manager.get_session_history(request.session_id)
        result = await rag_engine.query(
            question=request.message,
            doc_ids=request.doc_ids,
            conversation_history=history,
        )
        # Update memory
        memory_manager.add_to_session(request.session_id, "user", request.message)
        memory_manager.add_to_session(request.session_id, "assistant", result["answer"])
        # Persist to DB
        await memory_manager.save_message(request.session_id, "user", request.message)
        await memory_manager.save_message(request.session_id, "assistant", result["answer"],
                                           metadata={"sources": result["sources"]})
        return ChatResponse(
            answer=result["answer"],
            sources=[ChatSource(**s) for s in result["sources"]],
            session_id=request.session_id,
        )
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(500, f"Chat error: {str(e)}")


async def _stream_chat(request: ChatRequest):
    """Stream chat response using SSE."""
    from app.rag.vector_store import vector_store
    from app.core.llm import llm_client

    history = memory_manager.get_session_history(request.session_id)
    results = vector_store.search(request.message, k=5, doc_ids=request.doc_ids)

    if not results:
        async def no_docs():
            yield f"data: {json.dumps({'text': 'No relevant documents found.'})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(no_docs(), media_type="text/event-stream")

    context_parts = []
    sources = []
    for i, r in enumerate(results):
        context_parts.append(f"[Context {i+1} | {r.chunk.filename}, p{r.chunk.page_num}]\n{r.chunk.content}")
        sources.append({"filename": r.chunk.filename, "page": r.chunk.page_num,
                         "score": round(r.score, 4), "doc_id": r.chunk.doc_id})

    messages = list(history[-6:])
    messages.append({"role": "user", "content": f"Context:\n{chr(10).join(context_parts)}\n\nQuestion: {request.message}"})

    system = "You are an expert procurement assistant. Answer based on the provided context with source citations."
    full_answer = []

    async def generate():
        try:
            async for chunk in llm_client.stream(messages=messages, system=system):
                full_answer.append(chunk)
                yield f"data: {json.dumps({'text': chunk})}\n\n"
            # Send sources
            yield f"data: {json.dumps({'sources': sources, 'done': True})}\n\n"
            yield "data: [DONE]\n\n"
            # Save to memory after stream
            answer = "".join(full_answer)
            memory_manager.add_to_session(request.session_id, "user", request.message)
            memory_manager.add_to_session(request.session_id, "assistant", answer)
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.get("/history/{session_id}")
async def get_history(session_id: str, limit: int = 20):
    """Get conversation history for a session."""
    messages = await memory_manager.get_session_messages(session_id, limit=limit)
    return {"session_id": session_id, "messages": messages, "count": len(messages)}


@router.delete("/history/{session_id}")
async def clear_history(session_id: str):
    """Clear in-memory conversation history for a session."""
    memory_manager.clear_session(session_id)
    return {"message": f"Session {session_id} cleared"}
