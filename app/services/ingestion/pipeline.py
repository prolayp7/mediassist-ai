from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Any

from app.core.config import Settings
from app.schemas.ingestion import IngestionResult, StageTiming
from app.schemas.chunking import ChunkingResult
from app.schemas.extraction import ExtractionResult
from app.schemas.normalization import NormalizationResult
from app.services.chunking.chunking_service import ChunkingService
from app.services.chunking.exceptions import ChunkingError
from app.services.extraction.exceptions import ExtractionError
from app.services.extraction.extraction_service import ExtractionService
from app.services.ingestion.exceptions import (
    InvalidIngestionRequestError,
    PipelineStageError,
)
from app.services.normalization.exceptions import NormalizationError
from app.services.normalization.normalization_service import NormalizationService


PIPELINE_NAME = "mediassist-document-ingestion"
PIPELINE_VERSION = "4e-1"


class IngestionPipeline:
    def __init__(
        self,
        config: Settings,
        extraction_service: ExtractionService,
        normalization_service: NormalizationService,
        chunking_service: ChunkingService,
    ):
        self.config = config
        self.extraction_service = extraction_service
        self.normalization_service = normalization_service
        self.chunking_service = chunking_service

    def process(
        self,
        *,
        document_id: str,
        document_version_id: str,
        document_format: str,
        content: bytes,
        pipeline_version: str = PIPELINE_VERSION,
        processing_configuration: dict[str, Any] | None = None,
    ) -> IngestionResult:
        started = time.monotonic()
        timings: list[StageTiming] = []
        warnings: list[str] = []
        extraction: ExtractionResult | None = None
        normalized: NormalizationResult | None = None
        chunked: ChunkingResult | None = None

        self._validate_request(
            document_id,
            document_version_id,
            document_format,
            content,
        )
        configuration = dict(processing_configuration or {})
        fingerprint = self._configuration_fingerprint(
            document_format,
            pipeline_version,
            configuration,
        )
        processing_identity = self._processing_identity(
            document_id,
            document_version_id,
            fingerprint,
        )

        try:
            extraction = self._run_stage(
                "extraction",
                timings,
                lambda: self.extraction_service.extract(
                    document_id=document_id,
                    version_id=document_version_id,
                    document_format=document_format,
                    content=content,
                ),
            )

            if extraction.extraction_status in {"empty", "textless"}:
                error = PipelineStageError(
                    "extraction",
                    "EMPTY_EXTRACTED_CONTENT",
                )
                raise error

            normalized = self._run_stage(
                "normalization",
                timings,
                lambda: self.normalization_service.normalize(extraction),
            )
            chunked = self._run_stage(
                "chunking",
                timings,
                lambda: self.chunking_service.chunk(normalized),
            )

            if not chunked.chunks:
                raise PipelineStageError(
                    "chunking",
                    "EMPTY_CHUNK_OUTPUT",
                )

            warnings.extend(extraction.warnings)
            warnings.extend(normalized.normalization_warnings)
            warnings.extend(chunked.warnings)

            duration_ms = int((time.monotonic() - started) * 1000)
            return IngestionResult(
                document_id=document_id,
                document_version_id=document_version_id,
                processing_identity=processing_identity,
                configuration_fingerprint=fingerprint,
                pipeline_status="completed",
                extraction_summary=self._extraction_summary(extraction),
                normalization_summary=self._normalization_summary(normalized),
                chunking_summary=self._chunking_summary(chunked),
                chunk_count=len(chunked.chunks),
                total_token_count=sum(
                    chunk.token_count for chunk in chunked.chunks
                ),
                total_character_count=sum(
                    len(chunk.chunk_text) for chunk in chunked.chunks
                ),
                processing_duration_ms=duration_ms,
                warnings=sorted(set(warnings)),
                safe_error_code=None,
                pipeline_version=pipeline_version,
                component_versions={
                    "extraction": extraction.extractor_version,
                    "normalization": normalized.normalizer_version,
                    "chunking": chunked.chunker_version,
                    "tokenizer": chunked.tokenizer_version,
                },
                stage_timings=timings,
                chunks=chunked.chunks,
            )
        except (ExtractionError, NormalizationError, ChunkingError) as exc:
            raise PipelineStageError(
                self._current_stage(timings),
                exc.code,
            ) from exc
        except PipelineStageError:
            raise
        except Exception as exc:
            raise PipelineStageError(
                self._current_stage(timings),
                "PROCESSING_FAILED",
            ) from exc

    def _run_stage(
        self,
        stage: str,
        timings: list[StageTiming],
        operation,
    ):
        started = time.monotonic()
        started_at = datetime.now(timezone.utc).isoformat()

        try:
            result = operation()
        except Exception as exc:
            completed_at = datetime.now(timezone.utc).isoformat()
            duration_ms = int((time.monotonic() - started) * 1000)
            timings.append(
                StageTiming(
                    stage=stage,
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_ms=duration_ms,
                    status="failed",
                    error_code=getattr(exc, "code", "PROCESSING_FAILED"),
                )
            )
            raise

        timings.append(
            StageTiming(
                stage=stage,
                started_at=started_at,
                completed_at=datetime.now(timezone.utc).isoformat(),
                duration_ms=int((time.monotonic() - started) * 1000),
                status="success",
            )
        )
        return result

    def _validate_request(
        self,
        document_id: str,
        document_version_id: str,
        document_format: str,
        content: bytes,
    ) -> None:
        if (
            not document_id.strip()
            or not document_version_id.strip()
            or not document_format.strip()
            or not content
        ):
            raise InvalidIngestionRequestError()

    def _configuration_fingerprint(
        self,
        document_format: str,
        pipeline_version: str,
        configuration: dict[str, Any],
    ) -> str:
        canonical = json.dumps(
            {
                "pipeline_version": pipeline_version,
                "document_format": document_format.lower(),
                "normalization_unicode_form": self.config.normalization_unicode_form,
                "chunk_target_tokens": self.config.chunk_target_tokens,
                "chunk_max_tokens": self.config.chunk_max_tokens,
                "chunk_overlap_tokens": self.config.chunk_overlap_tokens,
                "chunk_max_input_tokens": self.config.chunk_max_input_tokens,
                "chunk_max_chunks": self.config.chunk_max_chunks,
                "tokenizer_name": self.config.chunk_tokenizer_name,
                "tokenizer_version": self.config.chunk_tokenizer_version,
                "processing_configuration": configuration,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _processing_identity(
        self,
        document_id: str,
        document_version_id: str,
        configuration_fingerprint: str,
    ) -> str:
        identity = "|".join([
            document_id,
            document_version_id,
            configuration_fingerprint,
        ])
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def _extraction_summary(
        self,
        extraction: ExtractionResult,
    ) -> dict:
        return {
            "status": extraction.extraction_status,
            "format": extraction.detected_format,
            "character_count": extraction.character_count,
            "ocr_required": extraction.ocr_required,
            "warnings": extraction.warnings,
        }

    def _normalization_summary(
        self,
        normalized: NormalizationResult,
    ) -> dict:
        return {
            "status": normalized.normalization_status,
            "character_count": normalized.character_count,
            "block_count": normalized.block_count,
            "warnings": normalized.normalization_warnings,
        }

    def _chunking_summary(
        self,
        chunked: ChunkingResult,
    ) -> dict:
        return {
            "chunk_count": chunked.chunk_count,
            "tokenizer": chunked.tokenizer_name,
            "tokenizer_version": chunked.tokenizer_version,
            "warnings": chunked.warnings,
        }

    def _current_stage(self, timings: list[StageTiming]) -> str:
        if not timings:
            return "request"
        return timings[-1].stage
