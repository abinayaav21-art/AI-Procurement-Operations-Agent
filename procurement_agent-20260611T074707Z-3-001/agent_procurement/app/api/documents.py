"""
/documents endpoints: upload, list, delete, search.
"""
import os
import uuid
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse
from app.core.config import settings
from app.core.logging import get_logger
from app.api.schemas import DocumentUploadResponse, DocumentListResponse, DocumentInfo
from app.rag.document_processor import document_processor
from app.rag.vector_store import vector_store
from app.memory.manager import memory_manager

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xls", ".txt"}
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document (PDF, DOCX, XLSX, TXT)."""
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {ALLOWED_EXTENSIONS}")

    # Check file size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(400, f"File too large: {size_mb:.1f}MB > {settings.MAX_FILE_SIZE_MB}MB limit")

    doc_id = str(uuid.uuid4())
    safe_name = f"{doc_id}_{file.filename}"
    filepath = os.path.join(settings.UPLOAD_DIR, safe_name)

    with open(filepath, "wb") as f:
        f.write(content)

    try:
        chunks = await document_processor.process(filepath, doc_id)
        if not chunks:
            raise HTTPException(422, "No text could be extracted from the document")

        vector_store.add_chunks(chunks)
        await memory_manager.register_document(
            doc_id=doc_id,
            filename=file.filename,
            filepath=filepath,
            file_type=ext.lstrip("."),
            chunk_count=len(chunks),
            metadata={"original_name": file.filename, "size_mb": round(size_mb, 2)},
        )
        logger.info(f"Uploaded: {file.filename} -> {len(chunks)} chunks")
        return DocumentUploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            file_type=ext.lstrip("."),
            chunk_count=len(chunks),
            message=f"Successfully processed {len(chunks)} chunks",
        )
    except HTTPException:
        raise
    except Exception as e:
        os.remove(filepath)
        logger.error(f"Upload error: {e}")
        raise HTTPException(500, f"Processing failed: {str(e)}")


@router.get("/", response_model=DocumentListResponse)
async def list_documents():
    """List all uploaded documents."""
    docs = await memory_manager.list_documents()
    return DocumentListResponse(
        documents=[DocumentInfo(**d) for d in docs],
        total=len(docs),
    )


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document from the system."""
    doc = await memory_manager.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    try:
        vector_store.delete_doc(doc_id)
        await memory_manager.delete_document(doc_id)
        if os.path.exists(doc["filepath"]):
            os.remove(doc["filepath"])
        return {"message": f"Document {doc['filename']} deleted successfully"}
    except Exception as e:
        raise HTTPException(500, f"Delete failed: {str(e)}")


@router.get("/{doc_id}")
async def get_document(doc_id: str):
    """Get document metadata."""
    doc = await memory_manager.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc
