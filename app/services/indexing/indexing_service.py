from __future__ import annotations

import hashlib
import math
import time
import uuid
from datetime import datetime, timezone

from qdrant_client.http import models

from app.core.config import Settings
from app.core.execution_deadline import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
)
from app.schemas.embedding import EmbeddingRunResult
from app.schemas.indexing import VectorIndexRequest, VectorIndexResult
from app.schemas.qdrant import QdrantCollectionConfig, QdrantPayloadSchema
from app.services.indexing.exceptions import (
    IndexingConfigurationError,
    IndexingProviderError,
    IndexingValidationError,
)
from app.services.qdrant.client import MediAssistQdrantClient
from app.services.qdrant.naming import generate_collection_name


class VectorIndexingService:
    def __init__(
        self,
        config: Settings,
        qdrant_client: MediAssistQdrantClient,
    ):
        self.config = config
        self.qdrant = qdrant_client

    def index(
        self,
        request: VectorIndexRequest,
        embedding_run: EmbeddingRunResult,
        authorized_collection_name: str,
        deadline: ExecutionDeadline | None = None,
    ) -> VectorIndexResult:
        started = time.monotonic()
        if deadline is not None:
            deadline.check_work_budget()

        if (
            not authorized_collection_name
            or request.collection_name
            != authorized_collection_name
        ):
            raise IndexingConfigurationError()

        if (
            request.embedding_configuration_fingerprint
            != embedding_run.configuration_fingerprint
        ):
            raise IndexingConfigurationError()

        self._validate_request(request, embedding_run)
        collection_config = QdrantCollectionConfig(
            tenant_id=request.tenant_id,
            index_generation_id=request.generation_id,
            collection_name=request.collection_name,
            embedding_provider="google-gemini",
            embedding_model=embedding_run.model_identifier,
            embedding_dimensions=embedding_run.embedding_dimensions,
            distance_metric="COSINE",
            embedding_configuration_fingerprint=(
                embedding_run.configuration_fingerprint
            ),
        )

        collection_timeout = self._qdrant_timeout(deadline)
        if not self.qdrant.collection_exists(
            request.collection_name,
            timeout_seconds=collection_timeout,
        ):
            raise IndexingConfigurationError()

        self.qdrant.verify_compatibility(
            collection_config,
            timeout_seconds=self._qdrant_timeout(deadline),
        )
        if deadline is not None:
            deadline.check_work_budget()
        points = self._build_points(request, embedding_run)
        if deadline is not None:
            deadline.check_work_budget()
        batches = [
            points[index:index + self.config.qdrant_index_batch_size]
            for index in range(
                0,
                len(points),
                self.config.qdrant_index_batch_size,
            )
        ]

        failed_chunks: list[dict] = []

        for batch in batches:
            try:
                self._upsert_with_retry(
                    request.collection_name,
                    batch,
                    deadline,
                )
            except (ExecutionDeadlineExceeded, IndexingProviderError):
                raise
            except Exception as exc:
                failed_chunks.extend([
                    {
                        "chunk_id": point.payload["chunk_id"],
                        "error_code": getattr(
                            exc,
                            "code",
                            "INDEXING_PROVIDER_FAILED",
                        ),
                    }
                    for point in batch
                ])
                break

        expected_ids = {
            point.id
            for point in points
        }
        verified_ids = self._verify_points(
            request.collection_name,
            expected_ids,
            deadline,
        )
        missing_ids = expected_ids - verified_ids

        if missing_ids:
            failed_chunks.extend([
                {
                    "chunk_id": self._point_chunk_id(
                        points,
                        point_id,
                    ),
                    "error_code": "POINT_VERIFICATION_FAILED",
                }
                for point_id in sorted(missing_ids)
            ])

        failed_count = len({
            item["chunk_id"]
            for item in failed_chunks
        })
        overall_status = (
            "completed"
            if failed_count == 0
            and verified_ids == expected_ids
            else "failed"
        )

        return VectorIndexResult(
            contract_version="5f-p6a-v1",
            operation_id=request.operation_id,
            correlation_id=request.correlation_id,
            organization_id=request.organization_id,
            generation_id=request.generation_id,
            collection_name=request.collection_name,
            document_id=request.document_id,
            document_version_id=request.document_version_id,
            expected_content_hash=request.expected_content_hash,
            expected_chunk_count=len(points),
            indexed_vector_count=len(verified_ids),
            failed_chunk_count=failed_count,
            embedding_model=embedding_run.model_identifier,
            embedding_config_fingerprint=(
                embedding_run.configuration_fingerprint
            ),
            chunker_config_fingerprint=request.chunker_config_fingerprint,
            vector_config_fingerprint=request.vector_config_fingerprint,
            qdrant_verification_status=(
                "verified"
                if overall_status == "completed"
                else "failed"
            ),
            qdrant_verification_details={
                "expected_point_count": len(points),
                "verified_point_count": len(verified_ids),
                "missing_point_count": len(missing_ids),
            },
            overall_status=overall_status,
            completed_at=datetime.now(timezone.utc).isoformat(),
            failure_information=failed_chunks,
            indexing_duration_ms=int(
                (time.monotonic() - started) * 1000
            ),
        )

    def _validate_request(
        self,
        request: VectorIndexRequest,
        embedding_run: EmbeddingRunResult,
    ) -> None:
        if (
            request.document_id != embedding_run.document_id
            or request.document_version_id
            != embedding_run.document_version_id
            or request.embedding_configuration_fingerprint
            != embedding_run.configuration_fingerprint
            or not request.generation_id.strip()
            or not request.collection_name.strip()
            or not request.tenant_id.strip()
        ):
            raise IndexingValidationError()

        if (
            not request.operation_id
            or not request.correlation_id
            or len(request.expected_content_hash) != 64
            or request.expected_byte_length <= 0
        ):
            raise IndexingValidationError()

        expected_collection = generate_collection_name(
            request.tenant_id,
            request.generation_id,
        )
        if request.collection_name != expected_collection:
            raise IndexingConfigurationError()

        if (
            embedding_run.embedding_dimensions
            != self.config.gemini_embedding_dimensions
            or embedding_run.task_type
            != self.config.gemini_embedding_task_type
            or embedding_run.model_identifier
            != self.config.gemini_embedding_model
        ):
            raise IndexingConfigurationError()

    def _build_points(
        self,
        request: VectorIndexRequest,
        embedding_run: EmbeddingRunResult,
    ) -> list[models.PointStruct]:
        points: list[models.PointStruct] = []
        seen_chunk_ids: set[str] = set()

        for embedding in embedding_run.embeddings:
            if (
                embedding.chunk_id in seen_chunk_ids
                or embedding.document_id != request.document_id
                or embedding.document_version_id
                != request.document_version_id
                or embedding.embedding_dimensions
                != self.config.gemini_embedding_dimensions
                or any(
                    not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in embedding.vector
                )
            ):
                raise IndexingValidationError()

            seen_chunk_ids.add(embedding.chunk_id)
            point_id = self._deterministic_point_id(
                request.generation_id,
                request.document_id,
                request.document_version_id,
                embedding.chunk_id,
            )
            payload = QdrantPayloadSchema(
                schema_version=1,
                tenant_id=request.tenant_id,
                document_id=request.document_id,
                document_version_id=request.document_version_id,
                chunk_id=embedding.chunk_id,
                chunk_sequence=embedding.chunk_sequence,
                page_numbers=embedding.page_numbers,
                section=embedding.section,
                heading_hierarchy=embedding.heading_hierarchy,
                chunker_name=embedding.chunker_name,
                chunker_version=embedding.chunker_version,
                embedding_model=embedding.model_identifier,
                embedding_configuration_fingerprint=(
                    embedding.configuration_fingerprint
                ),
                index_generation_id=request.generation_id,
                metadata={},
            )
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding.vector,
                    payload=payload.model_dump(mode="json"),
                )
            )

        if len(points) != embedding_run.embedding_count:
            raise IndexingValidationError()

        return points

    def _upsert_with_retry(
        self,
        collection_name: str,
        points: list[models.PointStruct],
        deadline: ExecutionDeadline | None = None,
    ) -> None:
        attempts = 0
        last_error: Exception | None = None

        while attempts <= self.config.qdrant_index_max_retries:
            attempts += 1
            try:
                self.qdrant.upsert(
                    collection_name=collection_name,
                    points=points,
                    wait=True,
                    timeout_seconds=self._qdrant_timeout(deadline),
                )
                return
            except ExecutionDeadlineExceeded:
                raise
            except Exception as exc:
                last_error = exc
                if (
                    attempts
                    > self.config.qdrant_index_max_retries
                    or not self._is_retryable(exc)
                ):
                    break
                retry_delay = (
                    self.config.qdrant_index_retry_base_seconds
                    * (2 ** (attempts - 1))
                )
                if deadline is None:
                    time.sleep(retry_delay)
                else:
                    deadline.sleep_before_retry(retry_delay)

        raise IndexingProviderError() from last_error

    def _verify_points(
        self,
        collection_name: str,
        expected_ids: set[str],
        deadline: ExecutionDeadline | None = None,
    ) -> set[str]:
        found: set[str] = set()
        point_ids = sorted(expected_ids)

        for index in range(
            0,
            len(point_ids),
            self.config.qdrant_index_batch_size,
        ):
            batch = point_ids[
                index:index + self.config.qdrant_index_batch_size
            ]
            try:
                records = self.qdrant.retrieve(
                    collection_name=collection_name,
                    ids=batch,
                    with_payload=True,
                    with_vectors=False,
                    timeout_seconds=self._qdrant_timeout(deadline),
                )
            except ExecutionDeadlineExceeded:
                raise
            except Exception as exc:
                raise IndexingProviderError() from exc

            found.update(
                str(record.id)
                for record in records
                if record.id is not None
            )

        return found

    def _qdrant_timeout(
        self,
        deadline: ExecutionDeadline | None,
    ) -> float | None:
        if deadline is None:
            return None
        return deadline.timeout_for_operation(
            self.config.qdrant_timeout_seconds,
            minimum_timeout_seconds=1.0,
        )

    @staticmethod
    def _deterministic_point_id(
        generation_id: str,
        document_id: str,
        document_version_id: str,
        chunk_id: str,
    ) -> str:
        identity = "|".join([
            generation_id,
            document_id,
            document_version_id,
            chunk_id,
        ])
        digest = hashlib.sha256(identity.encode("utf-8")).digest()
        return str(uuid.UUID(bytes=digest[:16]))

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        status_code = getattr(error, "status_code", None)
        if status_code is None:
            status_code = getattr(error, "code", None)
        return status_code in {
            408,
            429,
            500,
            502,
            503,
            504,
        }

    @staticmethod
    def _point_chunk_id(
        points: list[models.PointStruct],
        point_id: str,
    ) -> str:
        for point in points:
            if point.id == point_id:
                payload = point.payload or {}
                return str(payload.get("chunk_id", "unknown"))
        return "unknown"
