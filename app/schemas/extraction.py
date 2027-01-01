from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ExtractionStatus = Literal[
    "success",
    "empty",
    "textless",
    "completed_with_warnings",
]


class ExtractionBlock(BaseModel):
    block_type: str
    text: str
    page_number: int | None = None
    section: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    document_id: str
    version_id: str
    detected_format: str
    extraction_status: ExtractionStatus
    extracted_text: str
    structured_blocks: list[ExtractionBlock]
    character_count: int
    warnings: list[str] = Field(default_factory=list)
    ocr_required: bool = False
    extractor_name: str
    extractor_version: str
