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
