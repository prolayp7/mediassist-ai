from __future__ import annotations

import hashlib
import json
import math
import time

from app.core.config import Settings
from app.core.execution_deadline import ExecutionDeadline
from app.schemas.chunking import ChunkingResult, DocumentChunk
from app.schemas.embedding import (
    EmbeddingRequestItem,
    EmbeddingRunResult,
    ValidatedEmbeddingPair,
)
from app.services.embedding.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingResponseError,
)
from app.services.embedding.provider import EmbeddingProvider


class EmbeddingBatchPipeline:
    def __init__(
        self,
        config: Settings,
        provider: EmbeddingProvider,
    ):
        self.config = config
        self.provider = provider

    def run(
        self,
        chunking_result: ChunkingResult,
        deadline: ExecutionDeadline | None = None,
    ) -> EmbeddingRunResult:
        started = time.monotonic()
        chunks = chunking_result.chunks

        self._validate_chunks(chunking_result, chunks)
        fingerprint = self._configuration_fingerprint(
            chunking_result,
        )
        run_id = self._run_identity(
            chunking_result,
            fingerprint,
        )
        batches = self._partition_batches(chunks)
        all_embeddings: list[ValidatedEmbeddingPair] = []
        warnings: list[str] = []

        for batch_index, batch in enumerate(batches):
            if deadline is not None:
                deadline.check_work_budget()
            batch_result = self.provider.embed_batch(
                [
                    EmbeddingRequestItem(
                        document_id=chunk.document_id,
                        document_version_id=chunk.document_version_id,
                        chunk_id=chunk.chunk_id,
                        chunk_sequence=chunk.sequence_number,
                        text=chunk.chunk_text,
                        source_metadata={
                            "page_numbers": chunk.page_numbers,
                            "section": chunk.section,
                            "heading_hierarchy": chunk.heading_hierarchy,
                        },
                    )
                    for chunk in batch
                ],
                deadline=deadline,
            )

            if (
                batch_result.configuration_fingerprint
                != self.provider.configuration_fingerprint()
                or batch_result.model_identifier
                != self.config.gemini_embedding_model
                or batch_result.embedding_dimensions
                != self.config.gemini_embedding_dimensions
                or batch_result.task_type
                != self.config.gemini_embedding_task_type
            ):
                raise EmbeddingResponseError()

            batch_pairs = self._validate_and_pair(
                batch,
                batch_result.embeddings,
                fingerprint,
            )
            all_embeddings.extend(batch_pairs)
            warnings.extend(batch_result.warnings)

            if (
                batch_index + 1 < len(batches)
                and self.config.embedding_batch_delay_seconds > 0
            ):
                if deadline is None:
                    time.sleep(self.config.embedding_batch_delay_seconds)
                else:
                    deadline.sleep_before_retry(
                        self.config.embedding_batch_delay_seconds
                    )

        all_embeddings.sort(
            key=lambda item: item.chunk_sequence
        )
        expected_ids = [
            chunk.chunk_id
            for chunk in sorted(
                chunks,
                key=lambda item: item.sequence_number,
            )
        ]
        actual_ids = [
            item.chunk_id
            for item in all_embeddings
        ]

        if actual_ids != expected_ids:
            raise EmbeddingResponseError()

        return EmbeddingRunResult(
            document_id=chunking_result.document_id,
            document_version_id=chunking_result.document_version_id,
            embedding_run_id=run_id,
            provider="google-gemini",
            model_identifier=self.config.gemini_embedding_model,
            embedding_dimensions=self.config.gemini_embedding_dimensions,
            task_type=self.config.gemini_embedding_task_type,
            configuration_fingerprint=fingerprint,
            total_chunks=len(chunks),
            successful_batch_count=len(batches),
            total_token_count=sum(
                chunk.token_count for chunk in chunks
            ),
            embedding_count=len(all_embeddings),
            processing_duration_ms=int(
                (time.monotonic() - started) * 1000
            ),
            warnings=sorted(set(warnings)),
            completion_status="completed",
            embeddings=all_embeddings,
        )

    def _validate_chunks(
        self,
        chunking_result: ChunkingResult,
        chunks: list[DocumentChunk],
    ) -> None:
        if not chunks:
            raise EmbeddingResponseError()

        if chunking_result.document_id != chunks[0].document_id:
            raise EmbeddingResponseError()

        if (
            chunking_result.document_version_id
            != chunks[0].document_version_id
        ):
            raise EmbeddingResponseError()

        chunk_ids = [chunk.chunk_id for chunk in chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise EmbeddingResponseError()

        sequences = [
            chunk.sequence_number
            for chunk in chunks
        ]
        if sorted(sequences) != list(range(len(sequences))):
            raise EmbeddingResponseError()

        if any(
            chunk.document_id != chunking_result.document_id
            or chunk.document_version_id
            != chunking_result.document_version_id
            or chunk.token_count
            > self.config.embedding_batch_max_single_chunk_tokens
            or not chunk.chunk_text.strip()
            for chunk in chunks
        ):
            raise EmbeddingConfigurationError()

    def _partition_batches(
        self,
        chunks: list[DocumentChunk],
    ) -> list[list[DocumentChunk]]:
        batches: list[list[DocumentChunk]] = []
        current: list[DocumentChunk] = []
        current_tokens = 0

        for chunk in chunks:
            if (
                current
                and (
                    len(current)
                    >= self.config.embedding_batch_max_chunks
                    or current_tokens + chunk.token_count
                    > self.config.embedding_batch_max_input_tokens
                )
            ):
                batches.append(current)
                current = []
                current_tokens = 0

            current.append(chunk)
            current_tokens += chunk.token_count

        if current:
            batches.append(current)

        return batches

    def _validate_and_pair(
        self,
        chunks: list[DocumentChunk],
        embeddings: list,
        configuration_fingerprint: str,
    ) -> list[ValidatedEmbeddingPair]:
        if len(chunks) != len(embeddings):
            raise EmbeddingResponseError()

        chunk_by_id = {
            chunk.chunk_id: chunk
            for chunk in chunks
        }
        seen: set[str] = set()
        pairs: list[ValidatedEmbeddingPair] = []

        for embedding in embeddings:
            chunk_id = embedding.chunk_id
            chunk = chunk_by_id.get(chunk_id)

            if (
                chunk is None
                or chunk_id in seen
                or embedding.chunk_sequence
                != chunk.sequence_number
                or embedding.document_id
                != chunk.document_id
                or embedding.document_version_id
                != chunk.document_version_id
                or embedding.model_identifier
                != self.config.gemini_embedding_model
                or embedding.embedding_dimensions
                != self.config.gemini_embedding_dimensions
                or embedding.task_type
                != self.config.gemini_embedding_task_type
            ):
                raise EmbeddingResponseError()

            vector = embedding.vector
            if (
                not vector
                or len(vector)
                != self.config.gemini_embedding_dimensions
                or any(
                    not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in vector
                )
            ):
                raise EmbeddingResponseError()

            seen.add(chunk_id)
            pairs.append(
                ValidatedEmbeddingPair(
                    chunk_id=chunk.chunk_id,
                    chunk_sequence=chunk.sequence_number,
                    document_id=chunk.document_id,
                    document_version_id=chunk.document_version_id,
                    vector=[float(value) for value in vector],
                    model_identifier=embedding.model_identifier,
                    embedding_dimensions=len(vector),
                    task_type=embedding.task_type,
                    configuration_fingerprint=configuration_fingerprint,
                    source_block_ids=list(chunk.source_block_ids),
                    page_numbers=list(chunk.page_numbers),
                    section=chunk.section,
                    heading_hierarchy=list(chunk.heading_hierarchy),
                    chunker_name=chunk.chunker_name,
                    chunker_version=chunk.chunker_version,
                )
            )

        if seen != set(chunk_by_id):
            raise EmbeddingResponseError()

        return pairs

    def _configuration_fingerprint(
        self,
        chunking_result: ChunkingResult,
    ) -> str:
        canonical = json.dumps(
            {
                "provider": "google-gemini",
                "model": self.config.gemini_embedding_model,
                "dimensions": self.config.gemini_embedding_dimensions,
                "task_type": self.config.gemini_embedding_task_type,
                "chunker_name": chunking_result.chunker_name,
                "chunker_version": chunking_result.chunker_version,
                "tokenizer_name": chunking_result.tokenizer_name,
                "tokenizer_version": chunking_result.tokenizer_version,
                "normalizer_name": (
                    chunking_result.normalized_input.normalizer_name
                ),
                "normalizer_version": (
                    chunking_result.normalized_input.normalizer_version
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _run_identity(
        self,
        chunking_result: ChunkingResult,
        configuration_fingerprint: str,
    ) -> str:
        canonical = json.dumps(
            {
                "document_id": chunking_result.document_id,
                "document_version_id": (
                    chunking_result.document_version_id
                ),
                "configuration_fingerprint": configuration_fingerprint,
                "chunk_ids": [
                    chunk.chunk_id
                    for chunk in sorted(
                        chunking_result.chunks,
                        key=lambda item: item.sequence_number,
                    )
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
