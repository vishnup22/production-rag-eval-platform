from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator


@dataclass
class Chunk:
    text: str
    chunk_id: str
    source: str
    page: int | None = None
    metadata: dict | None = None


def split_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def chunk_document(
    text: str,
    source: str,
    chunk_size: int = 512,
    overlap: int = 64,
    page: int | None = None,
) -> list[Chunk]:
    parts = split_text(text, chunk_size, overlap)
    return [
        Chunk(
            text=part,
            chunk_id=f"{source}::chunk_{i}",
            source=source,
            page=page,
            metadata={"chunk_index": i},
        )
        for i, part in enumerate(parts)
    ]


def iter_paragraph_chunks(text: str, source: str, max_chars: int = 800) -> Iterator[Chunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    buffer = ""
    idx = 0
    for para in paragraphs:
        candidate = f"{buffer}\n\n{para}".strip() if buffer else para
        if len(candidate) <= max_chars:
            buffer = candidate
            continue
        if buffer:
            yield Chunk(
                text=buffer,
                chunk_id=f"{source}::para_{idx}",
                source=source,
                metadata={"chunk_index": idx},
            )
            idx += 1
        buffer = para
    if buffer:
        yield Chunk(
            text=buffer,
            chunk_id=f"{source}::para_{idx}",
            source=source,
            metadata={"chunk_index": idx},
        )
