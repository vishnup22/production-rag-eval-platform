from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfReader

from src.config import get_settings
from src.ingestion.chunker import Chunk, chunk_document, iter_paragraph_chunks
from src.ingestion.embeddings import EmbeddingModel
from src.retrieval.vector_store import VectorStore


def load_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_pdf(path: Path) -> list[tuple[str, int | None]]:
    reader = PdfReader(str(path))
    pages: list[tuple[str, int | None]] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((text, i + 1))
    return pages


def load_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def ingest_file(path: Path, settings=None) -> list[Chunk]:
    settings = settings or get_settings()
    suffix = path.suffix.lower()
    chunks: list[Chunk] = []
    source = path.name

    if suffix in {".txt", ".md", ".json"}:
        text = load_text_file(path)
        if suffix == ".json":
            try:
                data = json.loads(text)
                text = json.dumps(data, indent=2)
            except json.JSONDecodeError:
                pass
        chunks.extend(
            chunk_document(text, source, settings.chunk_size, settings.chunk_overlap)
        )
    elif suffix == ".pdf":
        for page_text, page_num in load_pdf(path):
            chunks.extend(
                chunk_document(
                    page_text,
                    source,
                    settings.chunk_size,
                    settings.chunk_overlap,
                    page=page_num,
                )
            )
    elif suffix == ".docx":
        text = load_docx(path)
        chunks.extend(iter_paragraph_chunks(text, source))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return chunks


class IngestionPipeline:
    def __init__(self, vector_store: VectorStore | None = None):
        self.settings = get_settings()
        self.embedder = EmbeddingModel(self.settings.embedding_model)
        self.vector_store = vector_store or VectorStore(self.embedder)

    def ingest_directory(self, directory: Path) -> dict:
        directory = Path(directory)
        all_chunks: list[Chunk] = []
        ingested_files: list[str] = []

        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".txt", ".md", ".pdf", ".docx", ".json"}:
                continue
            try:
                chunks = ingest_file(path, self.settings)
                all_chunks.extend(chunks)
                ingested_files.append(path.name)
            except Exception as exc:
                ingested_files.append(f"{path.name} (error: {exc})")

        if all_chunks:
            self.vector_store.add_chunks(all_chunks)
            self.vector_store.rebuild_bm25(all_chunks)

        return {
            "files_ingested": len([f for f in ingested_files if "error" not in f]),
            "chunks_created": len(all_chunks),
            "files": ingested_files,
        }

    def ingest_upload(self, filename: str, content: bytes) -> dict:
        from src.config import DOCUMENTS_DIR

        dest = DOCUMENTS_DIR / filename
        dest.write_bytes(content)
        chunks = ingest_file(dest, self.settings)
        if chunks:
            self.vector_store.add_chunks(chunks)
            self.vector_store.rebuild_bm25(chunks)
        return {
            "filename": filename,
            "chunks_created": len(chunks),
        }
