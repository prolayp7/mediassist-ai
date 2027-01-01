from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel


IndexingStatus = Literal[
    "completed",
    "failed",
]


class VectorIndexRequest(BaseModel):
    contract_version: Literal["5f-p6a-v1"]
    operation_id: str
    correlation_id: str
    organization_id: str
    document_id: str
    document_version_id: str
    generation_id: str
    collection_name: str
    tenant_id: str
    embedding_configuration_fingerprint: str
    expected_content_hash: str
    expected_byte_length: int
    chunker_config_fingerprint: str
    vector_config_fingerprint: str


class IndexingOperationRequest(BaseModel):
    contract_version: Literal["5f-p6a-v1"]
    operation_id: str
    correlation_id: str
    organization_id: str
    generation_id: str
    document_id: str
    document_version_id: str
    expected_content_hash: str
    expected_byte_length: int
    expected_chunk_count: int | None = None
    embedding_model: str
    embedding_config_fingerprint: str
    chunker_config_fingerprint: str
    vector_config_fingerprint: str


class VectorIndexResult(BaseModel):
    contract_version: Literal["5f-p6a-v1"]
    operation_id: str
    correlation_id: str
    organization_id: str
    generation_id: str
    collection_name: str
    document_id: str
    document_version_id: str
    expected_content_hash: str
    expected_chunk_count: int
    indexed_vector_count: int
    failed_chunk_count: int
    embedding_model: str
    embedding_config_fingerprint: str
    chunker_config_fingerprint: str
    vector_config_fingerprint: str
    qdrant_verification_status: Literal["verified", "failed"]
    qdrant_verification_details: dict[str, Any]
    overall_status: IndexingStatus
    completed_at: str
    failure_information: list[dict[str, Any]]
    indexing_duration_ms: int
    outbox_event_id: str = ""
    claim_owner: str = ""
    fencing_token: int = 0
    claim_attempt: int = 0
