"""
Vector store abstraction: FAISS (default) or ChromaDB.
"""
import os
import json
import pickle
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import VectorStoreError
from app.rag.embeddings import embedding_service
from app.rag.document_processor import DocumentChunk

logger = get_logger(__name__)


class SearchResult:
    def __init__(self, chunk: DocumentChunk, score: float):
        self.chunk = chunk
        self.score = score


class FAISSVectorStore:
    def __init__(self):
        self.index_path = settings.FAISS_INDEX_PATH
        self._index = None
        self._chunks: List[DocumentChunk] = []
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        self._load()

    def _load(self):
        idx_file = self.index_path + ".index"
        meta_file = self.index_path + ".meta"
        if os.path.exists(idx_file) and os.path.exists(meta_file):
            try:
                import faiss
                self._index = faiss.read_index(idx_file)
                with open(meta_file, "rb") as f:
                    self._chunks = pickle.load(f)
                logger.info(f"Loaded FAISS index with {self._index.ntotal} vectors")
            except Exception as e:
                logger.warning(f"Could not load existing FAISS index: {e}")

    def _save(self):
        import faiss
        faiss.write_index(self._index, self.index_path + ".index")
        with open(self.index_path + ".meta", "wb") as f:
            pickle.dump(self._chunks, f)

    def add_chunks(self, chunks: List[DocumentChunk]):
        import faiss
        texts = [c.content for c in chunks]
        vectors = embedding_service.embed(texts)

        if self._index is None:
            self._index = faiss.IndexFlatIP(settings.EMBEDDING_DIM)
            # Normalize for cosine similarity
        faiss.normalize_L2(vectors)
        self._index.add(vectors)
        self._chunks.extend(chunks)
        self._save()
        logger.info(f"Added {len(chunks)} chunks. Total: {self._index.ntotal}")

    def search(self, query: str, k: int = 5, doc_ids: Optional[List[str]] = None) -> List[SearchResult]:
        import faiss
        if self._index is None or self._index.ntotal == 0:
            return []
        qvec = embedding_service.embed([query]).astype(np.float32)
        faiss.normalize_L2(qvec)
        scores, indices = self._index.search(qvec, min(k * 3, self._index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if doc_ids and chunk.doc_id not in doc_ids:
                continue
            results.append(SearchResult(chunk=chunk, score=float(score)))
            if len(results) >= k:
                break
        return results

    def delete_doc(self, doc_id: str):
        self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
        # Rebuild index
        import faiss
        self._index = faiss.IndexFlatIP(settings.EMBEDDING_DIM)
        if self._chunks:
            vecs = embedding_service.embed([c.content for c in self._chunks]).astype(np.float32)
            faiss.normalize_L2(vecs)
            self._index.add(vecs)
        self._save()

    def list_documents(self) -> List[Dict]:
        seen = {}
        for c in self._chunks:
            if c.doc_id not in seen:
                seen[c.doc_id] = {"doc_id": c.doc_id, "filename": c.filename, "chunks": 0}
            seen[c.doc_id]["chunks"] += 1
        return list(seen.values())


class ChromaVectorStore:
    def __init__(self):
        import chromadb
        os.makedirs(settings.CHROMA_DB_PATH, exist_ok=True)
        self._client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        self._collection = self._client.get_or_create_collection(
            "procurement_docs",
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: List[DocumentChunk]):
        ids = [c.chunk_id for c in chunks]
        texts = [c.content for c in chunks]
        vectors = embedding_service.embed(texts).tolist()
        metadatas = [c.metadata for c in chunks]
        self._collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)
        logger.info(f"Added {len(chunks)} chunks to ChromaDB")

    def search(self, query: str, k: int = 5, doc_ids: Optional[List[str]] = None) -> List[SearchResult]:
        qvec = embedding_service.embed([query]).tolist()
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        results = self._collection.query(
            query_embeddings=qvec, n_results=k, where=where, include=["documents", "metadatas", "distances"]
        )
        out = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            chunk = DocumentChunk(
                chunk_id=meta.get("chunk_id", ""),
                doc_id=meta.get("doc_id", ""),
                filename=meta.get("source", ""),
                content=doc,
                metadata=meta,
            )
            out.append(SearchResult(chunk=chunk, score=1 - dist))
        return out

    def delete_doc(self, doc_id: str):
        self._collection.delete(where={"doc_id": doc_id})

    def list_documents(self) -> List[Dict]:
        results = self._collection.get(include=["metadatas"])
        seen = {}
        for meta in results["metadatas"]:
            doc_id = meta.get("doc_id", "")
            if doc_id not in seen:
                seen[doc_id] = {"doc_id": doc_id, "filename": meta.get("source", ""), "chunks": 0}
            seen[doc_id]["chunks"] += 1
        return list(seen.values())


def get_vector_store():
    if settings.VECTOR_DB == "chroma":
        return ChromaVectorStore()
    return FAISSVectorStore()


# Singleton
vector_store = get_vector_store()
