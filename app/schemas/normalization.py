from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.extraction import ExtractionBlock, ExtractionResult


NormalizationStatus = Literal[
    "success",
    "completed_with_warnings",
]


class NormalizedBlock(ExtractionBlock):
    source_block_index: int
    source_block_type: str
    source_page_number: int | None = None


class NormalizationResult(BaseModel):
    document_id: str
    version_id: str
    normalization_status: NormalizationStatus
    normalized_text: str
    structured_normalized_blocks: list[NormalizedBlock]
    original_extraction: ExtractionResult
    character_count: int
    block_count: int
    normalization_warnings: list[str] = Field(default_factory=list)
    normalizer_name: str
    normalizer_version: str
    metadata: dict[str, Any] = Field(default_factory=dict)
