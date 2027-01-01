from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.chunking import ChunkingResult
from app.schemas.extraction import ExtractionResult
from app.schemas.normalization import NormalizationResult


PipelineStatus = Literal[
    "completed",
    "failed",
]


class StageTiming(BaseModel):
    stage: str
    started_at: str
    completed_at: str
    duration_ms: int
    status: Literal["success", "failed"]
    error_code: str | None = None


class IngestionRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=128)
    document_version_id: str = Field(min_length=1, max_length=128)
    document_format: str = Field(min_length=1, max_length=32)
    pipeline_version: str = Field(default="4e-1")
    processing_configuration: dict[str, str | int | float | bool] = Field(
        default_factory=dict
    )


class IngestionResult(BaseModel):
    document_id: str
    document_version_id: str
    processing_identity: str
    configuration_fingerprint: str
    pipeline_status: PipelineStatus
    extraction_summary: dict
    normalization_summary: dict
    chunking_summary: dict
    chunk_count: int
    total_token_count: int
    total_character_count: int
    processing_duration_ms: int
    warnings: list[str] = Field(default_factory=list)
    safe_error_code: str | None = None
    pipeline_version: str
    component_versions: dict[str, str]
    stage_timings: list[StageTiming]
    chunks: list
