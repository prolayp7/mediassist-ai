from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.normalization import NormalizationResult


class ChunkOverlap(BaseModel):
    previous_chunk_overlap_tokens: int = 0
    next_chunk_overlap_tokens: int = 0


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    document_version_id: str
    sequence_number: int
    chunk_text: str
    token_count: int
    source_block_ids: list[int]
    page_numbers: list[int]
    section: str | None
    heading_hierarchy: list[str]
    start_source_offset: int | None
    end_source_offset: int | None
    previous_chunk_id: str | None
    next_chunk_id: str | None
    overlap: ChunkOverlap
    chunker_name: str
    chunker_version: str
    tokenizer_name: str
    tokenizer_version: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkingResult(BaseModel):
    document_id: str
    document_version_id: str
    chunks: list[DocumentChunk]
    chunk_count: int
    chunker_name: str
    chunker_version: str
    tokenizer_name: str
    tokenizer_version: str
    warnings: list[str] = Field(default_factory=list)
    normalized_input: NormalizationResult
