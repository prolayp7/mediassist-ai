from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel


IndexingStatus = Literal[
    "completed",
    "failed",
]


class VectorIndexRequest(BaseModel):
    document_id: str
    document_version_id: str
    generation_id: str
    collection_name: str
    tenant_id: str
    embedding_configuration_fingerprint: str


class VectorIndexResult(BaseModel):
    generation_id: str
    collection_name: str
    document_id: str
    document_version_id: str
    total_chunks_received: int
    total_vectors_written: int
    failed_chunk_count: int
    batch_count: int
    embedding_model: str
    embedding_configuration_fingerprint: str
    indexing_duration_ms: int
    overall_status: IndexingStatus
    failure_information: list[dict[str, Any]]
