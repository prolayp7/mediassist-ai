from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr


IndexingStatus = Literal[
    "completed",
    "failed",
]

IndexExecutionOutcome = Literal[
    "completed",
    "failure_accepted",
]

IndexExecutionErrorOutcome = Literal[
    "request_rejected",
    "authorization_rejected",
    "execution_error",
    "outcome_unknown",
]


class IndexExecutionResponseData(BaseModel):
    contract_version: Literal["5f-p6e-a-v1"]
    outcome: IndexExecutionOutcome
    operation_id: str
    correlation_id: str
    result_status: IndexingStatus


class IndexExecutionResponse(BaseModel):
    success: Literal[True] = True
    data: IndexExecutionResponseData


class IndexExecutionErrorData(BaseModel):
    contract_version: Literal["5f-p6e-a-v1"] = "5f-p6e-a-v1"
    outcome: IndexExecutionErrorOutcome
    operation_id: str | None = None
    correlation_id: str | None = None


class IndexExecutionError(BaseModel):
    code: str
    message: str


class IndexExecutionErrorResponse(BaseModel):
    success: Literal[False] = False
    error: IndexExecutionError
    data: IndexExecutionErrorData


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


class IndexingResultSubmissionRequest(VectorIndexResult):
    model_config = ConfigDict(extra="forbid")

    outbox_event_id: StrictStr = Field(min_length=36, max_length=36)
    claim_owner: StrictStr = Field(min_length=1, max_length=191)
    fencing_token: StrictInt = Field(gt=0)
    claim_attempt: StrictInt = Field(gt=0)
