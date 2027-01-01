from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EmbeddingRequestItem(BaseModel):
    document_id: str
    document_version_id: str
    chunk_id: str
    chunk_sequence: int
    text: str
    source_metadata: dict[str, Any] = Field(default_factory=dict)


class EmbeddingResult(BaseModel):
    document_id: str
    document_version_id: str
    chunk_id: str
    chunk_sequence: int
    model_identifier: str
    embedding_dimensions: int
    task_type: str
    vector: list[float]
    provider_request_metadata: dict[str, Any] = Field(default_factory=dict)
    processing_duration_ms: int
    warnings: list[str] = Field(default_factory=list)


class EmbeddingBatchResult(BaseModel):
    document_id: str
    document_version_id: str
    model_identifier: str
    embedding_dimensions: int
    task_type: str
    configuration_fingerprint: str
    embeddings: list[EmbeddingResult]
    processing_duration_ms: int
    warnings: list[str] = Field(default_factory=list)


class ValidatedEmbeddingPair(BaseModel):
    chunk_id: str
    chunk_sequence: int
    document_id: str
    document_version_id: str
    vector: list[float]
    model_identifier: str
    embedding_dimensions: int
    task_type: str
    configuration_fingerprint: str
    source_block_ids: list[int] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    section: str | None = None
    heading_hierarchy: list[str] = Field(default_factory=list)
    chunker_name: str
    chunker_version: str


class EmbeddingRunResult(BaseModel):
    document_id: str
    document_version_id: str
    embedding_run_id: str
    provider: str
    model_identifier: str
    embedding_dimensions: int
    task_type: str
    configuration_fingerprint: str
    total_chunks: int
    successful_batch_count: int
    total_token_count: int
    embedding_count: int
    processing_duration_ms: int
    warnings: list[str] = Field(default_factory=list)
    completion_status: str
    embeddings: list[ValidatedEmbeddingPair]
