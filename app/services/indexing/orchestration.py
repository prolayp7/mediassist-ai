from __future__ import annotations

import hashlib
from pathlib import Path

from app.core.config import Settings
from app.core.execution_deadline import ExecutionDeadline
from app.schemas.authorization import P2ClaimContext
from app.schemas.indexing import (
    IndexingOperationRequest,
    VectorIndexRequest,
    VectorIndexResult,
)
from app.schemas.chunking import ChunkingResult
from app.schemas.extraction import ExtractionResult
from app.schemas.normalization import NormalizationResult
from app.services.embedding.embedding_service import EmbeddingService
from app.services.file_transfer.private_file_client import PrivateFileClient
from app.services.generation_authorization.client import (
    GenerationAuthorizationClient,
)
from app.services.indexing.exceptions import IndexingConfigurationError
from app.services.ingestion.ingestion_service import IngestionService
from app.services.indexing.indexing_service import VectorIndexingService
from app.services.indexing.result_submission import (
    IndexingResultSubmissionError,
    IndexingResultSubmissionClient,
)
from app.services.indexing.authorization import (
    AuthorizedIndexingCredentials,
)
from app.services.indexing.execution_lifecycle import (
    ExecutionLifecycleCallbackClient,
)


class IndexingAuthorizationOrchestrator:
    def __init__(
        self,
        config: Settings,
        generation_authorization_client: GenerationAuthorizationClient,
        private_file_client: PrivateFileClient,
        embedding_service: EmbeddingService,
        indexing_service: VectorIndexingService,
        ingestion_service: IngestionService,
        result_base_url: str,
        result_timeout_seconds: float,
        result_verify_tls: bool = True,
    ):
        self.config = config
        self.generation_authorization_client = generation_authorization_client
        self.private_file_client = private_file_client
        self.embedding_service = embedding_service
        self.indexing_service = indexing_service
        self.ingestion_service = ingestion_service
        self.result_base_url = result_base_url.rstrip("/")
        self.result_timeout_seconds = result_timeout_seconds
        self.result_verify_tls = result_verify_tls

    def execute(
        self,
        request: IndexingOperationRequest,
        authorized_credentials: AuthorizedIndexingCredentials,
        temporary_directory: Path,
        deadline: ExecutionDeadline | None = None,
        lifecycle_client: ExecutionLifecycleCallbackClient | None = None,
    ) -> VectorIndexResult:
        if (
            request.contract_version != "5f-p6a-v1"
            or authorized_credentials.operation_id != request.operation_id
            or authorized_credentials.correlation_id != request.correlation_id
        ):
            raise IndexingConfigurationError()

        def report_progress(sequence: int) -> None:
            if lifecycle_client is None:
                return
            timeout = (
                deadline.timeout_for_operation(
                    self.config.mediassist_php_request_timeout_seconds
                )
                if deadline is not None
                else None
            )
            lifecycle_client.progress(sequence, timeout_seconds=timeout)

        generation_token = authorized_credentials.tokens["generation_verify"]
        file_token = authorized_credentials.tokens["file_read"]
        if deadline is not None:
            deadline.check_work_budget()
        report_progress(1)

        authorization_context = {
            "organization_id": request.organization_id,
            "generation_id": request.generation_id,
            "document_id": request.document_id,
            "document_version_id": request.document_version_id,
            "operation_id": request.operation_id,
            "correlation_id": request.correlation_id,
            "expected_sha256": request.expected_content_hash,
            "expected_length": request.expected_byte_length,
            "embedding_config_fingerprint": (
                request.embedding_config_fingerprint
            ),
            "chunking_config_fingerprint": (
                request.chunker_config_fingerprint
            ),
            "vector_config_fingerprint": (
                request.vector_config_fingerprint
            ),
        }

        authorization = self.generation_authorization_client.authorize(
            delegated_token=generation_token,
            context=authorization_context,
            correlation_id=request.correlation_id,
            timeout_seconds=(
                deadline.timeout_for_operation(
                    self.config.mediassist_php_request_timeout_seconds
                )
                if deadline is not None
                else None
            ),
        )
        authorized_collection = str(
            authorization.get("authorized_collection_id") or ""
        )
        if (
            authorized_collection
            != authorized_credentials.result_collection_name
        ):
            raise IndexingConfigurationError()

        self.generation_authorization_client.validate_authorization(
            authorization,
            organization_id=request.organization_id,
            generation_id=request.generation_id,
            collection_name=authorized_collection,
            document_id=request.document_id,
            document_version_id=request.document_version_id,
            operation_id=request.operation_id,
            embedding_config_fingerprint=(
                request.embedding_config_fingerprint
            ),
            chunking_config_fingerprint=(
                request.chunker_config_fingerprint
            ),
            vector_config_fingerprint=(
                request.vector_config_fingerprint
            ),
            expected_sha256=request.expected_content_hash,
            expected_length=request.expected_byte_length,
        )

        if deadline is not None:
            deadline.check_work_budget()
        report_progress(2)
        downloaded_file = self.private_file_client.download(
            delegated_token=file_token,
            organization_id=request.organization_id,
            document_id=request.document_id,
            document_version_id=request.document_version_id,
            expected_sha256=request.expected_content_hash,
            expected_length=request.expected_byte_length,
            operation_id=request.operation_id,
            correlation_id=request.correlation_id,
            temporary_directory=temporary_directory,
            timeout_seconds=(
                deadline.timeout_for_operation(
                    self.config.mediassist_php_request_timeout_seconds
                )
                if deadline is not None
                else None
            ),
        )

        try:
            if deadline is not None:
                deadline.check_work_budget()
            content = downloaded_file.read_bytes()
        finally:
            downloaded_file.unlink(missing_ok=True)
        if deadline is not None:
            deadline.check_work_budget()

        if len(content) != request.expected_byte_length:
            raise IndexingConfigurationError()

        actual_hash = hashlib.sha256(content).hexdigest()
        if actual_hash != request.expected_content_hash:
            raise IndexingConfigurationError()

        if deadline is not None:
            deadline.check_work_budget()
        report_progress(3)
        document_format = self._detect_format(content)
        ingestion = self.ingestion_service.process(
            document_id=request.document_id,
            document_version_id=request.document_version_id,
            document_format=document_format,
            content=content,
            pipeline_version="4e-1",
        )
        if deadline is not None:
            deadline.check_work_budget()
        report_progress(4)

        if ingestion.pipeline_status != "completed":
            raise IndexingConfigurationError()

        normalized_text = "\n\n".join(
            chunk.chunk_text for chunk in ingestion.chunks
        )
        extraction = ExtractionResult(
            document_id=request.document_id,
            version_id=request.document_version_id,
            detected_format=document_format,
            extraction_status="success",
            extracted_text=normalized_text,
            structured_blocks=[],
            character_count=len(normalized_text),
            warnings=[],
            ocr_required=False,
            extractor_name="stage4-pipeline",
            extractor_version="1",
        )
        normalized = NormalizationResult(
            document_id=request.document_id,
            version_id=request.document_version_id,
            normalization_status="success",
            normalized_text=normalized_text,
            structured_normalized_blocks=[],
            original_extraction=extraction,
            character_count=len(normalized_text),
            block_count=len(ingestion.chunks),
            normalizer_name="mediassist-deterministic-normalizer",
            normalizer_version="1.0",
        )
        chunking_result = ChunkingResult(
            document_id=request.document_id,
            document_version_id=request.document_version_id,
            chunks=ingestion.chunks,
            chunk_count=len(ingestion.chunks),
            chunker_name="mediassist-structure-chunker",
            chunker_version="1.0",
            tokenizer_name=self.config.chunk_tokenizer_name,
            tokenizer_version=self.config.chunk_tokenizer_version,
            normalized_input=normalized,
        )
        embedding_run = self.embedding_service.run_batch(
            chunking_result,
            self.config,
            deadline,
        )
        if deadline is not None:
            deadline.check_work_budget()
        report_progress(5)

        vector_request = VectorIndexRequest(
            contract_version="5f-p6a-v1",
            operation_id=request.operation_id,
            correlation_id=request.correlation_id,
            organization_id=request.organization_id,
            document_id=request.document_id,
            document_version_id=request.document_version_id,
            generation_id=request.generation_id,
            collection_name=authorized_collection,
            tenant_id=request.organization_id,
            embedding_configuration_fingerprint=(
                request.embedding_config_fingerprint
            ),
            expected_content_hash=request.expected_content_hash,
            expected_byte_length=request.expected_byte_length,
            chunker_config_fingerprint=(
                request.chunker_config_fingerprint
            ),
            vector_config_fingerprint=(
                request.vector_config_fingerprint
            ),
        )

        indexing_result = self.indexing_service.index(
            vector_request,
            embedding_run,
            authorized_collection,
            deadline,
        )

        if not indexing_result.completed_at:
            raise IndexingConfigurationError()

        result_timeout = (
            deadline.timeout_for_result_submission(
                self.result_timeout_seconds
            )
            if deadline is not None
            else self.result_timeout_seconds
        )
        submitted = self._submit_result(
            authorized_credentials.tokens["indexing_result"],
            request.correlation_id,
            indexing_result,
            authorized_credentials.claim_context,
            result_timeout,
        )

        if not submitted:
            raise IndexingResultSubmissionError(
                "RESULT_SUBMISSION_OUTCOME_UNKNOWN",
                "The indexing result acceptance could not be confirmed.",
            )

        return indexing_result

    def _detect_format(self, content: bytes) -> str:
        if content.startswith(b"%PDF-"):
            return "pdf"
        if content.startswith(b"PK\x03\x04"):
            return "docx"
        if b"\0" not in content[:1024]:
            return "txt"
        raise IndexingConfigurationError()

    def _submit_result(
        self,
        delegated_token: str,
        correlation_id: str,
        payload: VectorIndexResult,
        claim_context: P2ClaimContext,
        timeout_seconds: float,
    ) -> bool:
        client = IndexingResultSubmissionClient(
            self.result_base_url,
            self.result_timeout_seconds,
            self.result_verify_tls,
        )
        return client.submit(
            delegated_token=delegated_token,
            correlation_id=correlation_id,
            payload=payload,
            claim_context=claim_context,
            timeout_seconds=timeout_seconds,
        )
