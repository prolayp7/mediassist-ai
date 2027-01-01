from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class QdrantCollectionConfig(BaseModel):
    tenant_id: str
    index_generation_id: str
    collection_name: str
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    distance_metric: str
    embedding_configuration_fingerprint: str


class QdrantPayloadSchema(BaseModel):
    schema_version: int
    tenant_id: str
    document_id: str
    document_version_id: str
    chunk_id: str
    chunk_sequence: int
    page_numbers: list[int]
    section: str | None
    heading_hierarchy: list[str]
    chunker_name: str
    chunker_version: str
    embedding_model: str
    embedding_configuration_fingerprint: str
    index_generation_id: str
    metadata: dict[str, Any]
