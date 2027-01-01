from __future__ import annotations

from app.core.config import Settings
from app.schemas.ingestion import IngestionResult
from app.services.chunking.chunking_service import ChunkingService
from app.services.extraction.extraction_service import ExtractionService
from app.services.ingestion.pipeline import IngestionPipeline
from app.services.normalization.normalization_service import NormalizationService


class IngestionService:
    def __init__(
        self,
        config: Settings,
        extraction_service: ExtractionService,
        normalization_service: NormalizationService,
        chunking_service: ChunkingService,
    ):
        self.pipeline = IngestionPipeline(
            config,
            extraction_service,
            normalization_service,
            chunking_service,
        )

    def process(
        self,
        *,
        document_id: str,
        document_version_id: str,
        document_format: str,
        content: bytes,
        pipeline_version: str = "4e-1",
        processing_configuration: dict | None = None,
    ) -> IngestionResult:
        return self.pipeline.process(
            document_id=document_id,
            document_version_id=document_version_id,
            document_format=document_format,
            content=content,
            pipeline_version=pipeline_version,
            processing_configuration=processing_configuration,
        )
