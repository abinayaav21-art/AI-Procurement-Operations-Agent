"""
Document processor: extract text from PDF, DOCX, XLSX, TXT and chunk it.
"""
import os
import re
import io
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, field
from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import DocumentProcessingError

logger = get_logger(__name__)


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    filename: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    page_num: int = 0
    chunk_index: int = 0


class DocumentProcessor:
    def __init__(self):
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP

    async def process(self, filepath: str, doc_id: str) -> List[DocumentChunk]:
        path = Path(filepath)
        ext = path.suffix.lower()
        filename = path.name
        logger.info(f"Processing document: {filename} ({ext})")

        try:
            if ext == ".pdf":
                pages = self._extract_pdf(filepath)
            elif ext == ".docx":
                pages = self._extract_docx(filepath)
            elif ext in (".xlsx", ".xls"):
                pages = self._extract_xlsx(filepath)
            elif ext == ".txt":
                pages = self._extract_txt(filepath)
            else:
                raise DocumentProcessingError(f"Unsupported file type: {ext}")

            chunks = []
            for page_num, text in enumerate(pages):
                page_chunks = self._chunk_text(text, page_num)
                for i, chunk_text in enumerate(page_chunks):
                    if not chunk_text.strip():
                        continue
                    chunk = DocumentChunk(
                        chunk_id=f"{doc_id}_p{page_num}_c{i}",
                        doc_id=doc_id,
                        filename=filename,
                        content=chunk_text.strip(),
                        page_num=page_num,
                        chunk_index=i,
                        metadata={
                            "source": filename,
                            "page": page_num,
                            "doc_id": doc_id,
                        },
                    )
                    chunks.append(chunk)

            logger.info(f"Extracted {len(chunks)} chunks from {filename}")
            return chunks

        except DocumentProcessingError:
            raise
        except Exception as e:
            raise DocumentProcessingError(f"Failed to process {filename}: {e}") from e

    def _extract_pdf(self, filepath: str) -> List[str]:
        import PyPDF2
        pages = []
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text = page.extract_text() or ""
                pages.append(text)
        return pages

    def _extract_docx(self, filepath: str) -> List[str]:
        from docx import Document
        doc = Document(filepath)
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [full_text]

    def _extract_xlsx(self, filepath: str) -> List[str]:
        import openpyxl
        wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
        pages = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            for row in ws.iter_rows(values_only=True):
                row_str = "\t".join(str(c) if c is not None else "" for c in row)
                if row_str.strip():
                    rows.append(row_str)
            if rows:
                pages.append(f"Sheet: {sheet_name}\n" + "\n".join(rows))
        wb.close()
        return pages

    def _extract_txt(self, filepath: str) -> List[str]:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return [f.read()]

    def _chunk_text(self, text: str, page_num: int) -> List[str]:
        """Split text into overlapping chunks by word count."""
        words = text.split()
        if not words:
            return []
        chunks = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + self.chunk_size])
            chunks.append(chunk)
        return chunks


document_processor = DocumentProcessor()
