from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


# ── Documents ──────────────────────────────────────────────────────────────

class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    chunk_count: int
    message: str


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    chunk_count: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total: int


# ── Chat ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4096)
    session_id: str = Field(default="default")
    doc_ids: Optional[List[str]] = None
    stream: bool = False


class ChatSource(BaseModel):
    filename: str
    page: int
    score: float
    doc_id: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[ChatSource]
    session_id: str


# ── Agent ──────────────────────────────────────────────────────────────────

class AgentRunRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=4096)
    session_id: str = Field(default="default")
    doc_ids: Optional[List[str]] = None
    require_approval: bool = False
    stream: bool = False


class AgentStep(BaseModel):
    type: str
    content: str
    tool: Optional[str] = None


class AgentRunResponse(BaseModel):
    task: str
    plan: Dict[str, Any]
    agent_results: Dict[str, Any]
    steps: List[AgentStep]
    final_answer: str
    success: bool


# ── Evaluation ─────────────────────────────────────────────────────────────

class EvalSampleRequest(BaseModel):
    question: str
    expected_answer: Optional[str] = None
    context: Optional[str] = None


class EvaluateRequest(BaseModel):
    samples: List[EvalSampleRequest] = Field(..., min_length=1)
    doc_ids: Optional[List[str]] = None


class EvaluateResponse(BaseModel):
    total_samples: int
    metrics: Dict[str, float]
    per_sample: List[Dict[str, Any]]


# ── Health ─────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    provider: str
    vector_db: str
    documents_indexed: int
