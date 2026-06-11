"""
AI Procurement Operations Agent - FastAPI Application
"""
import os
import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.memory.manager import init_db, memory_manager
from app.rag.vector_store import vector_store
from app.api.documents import router as documents_router
from app.api.chat import router as chat_router
from app.api.agent import router as agent_router
from app.api.evaluation import router as evaluation_router

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs("data/vectordb", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    await init_db()
    logger.info(f"LLM Provider: {settings.LLM_PROVIDER}")
    logger.info(f"Vector DB: {settings.VECTOR_DB}")
    logger.info("Server ready")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-powered procurement operations with RAG, multi-agent orchestration, and evaluation",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    logger.info(f"{request.method} {request.url.path} -> {response.status_code} ({duration:.2f}s)")
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# Include routers
app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(agent_router)
app.include_router(evaluation_router)


@app.get("/health", tags=["System"])
async def health_check():
    """Health check with system status."""
    docs = vector_store.list_documents()
    return {
        "status": "healthy",
        "version": settings.APP_VERSION,
        "provider": settings.LLM_PROVIDER,
        "vector_db": settings.VECTOR_DB,
        "documents_indexed": len(docs),
        "embedding_model": settings.EMBEDDING_MODEL,
    }


@app.get("/", tags=["System"])
async def root():
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }
