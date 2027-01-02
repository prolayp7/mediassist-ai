from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from typing import Any

from google import genai
from google.genai import types

from app.core.config import Settings
from app.core.execution_deadline import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
)
from app.schemas.embedding import (
    EmbeddingBatchResult,
    EmbeddingRequestItem,
    EmbeddingResult,
)
from app.services.embedding.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingPrivacyGateError,
    EmbeddingProviderError,
    EmbeddingResponseError,
)
from app.services.embedding.provider import EmbeddingProvider


class GeminiEmbeddingProvider(EmbeddingProvider):
    def __init__(self, config: Settings):
        self.config = config
        self.model_identifier = config.gemini_embedding_model
        self.dimensions = config.gemini_embedding_dimensions
        self.task_type = config.gemini_embedding_task_type

        if (
            not config.gemini_embedding_is_configured
            or not config.gemini_embedding_is_enabled
        ):
            return

    def embed_batch(
        self,
        items: list[EmbeddingRequestItem],
        *,
        deadline: ExecutionDeadline | None = None,
    ) -> EmbeddingBatchResult:
        started = time.monotonic()

        if not items:
            raise EmbeddingResponseError()

        if not self.config.gemini_embedding_is_configured:
            raise EmbeddingConfigurationError()

        if not self.config.gemini_embedding_transmission_enabled:
            raise EmbeddingPrivacyGateError()

        if len(items) > self.config.gemini_embedding_batch_size:
            raise EmbeddingConfigurationError()

        if any(
            len(item.text) > self.config.gemini_embedding_max_input_tokens
            for item in items
        ):
            raise EmbeddingConfigurationError()

        for item in items:
            if not item.text.strip():
                raise EmbeddingResponseError()

        response = self._request_with_retry(items, deadline)
        embeddings = getattr(response, "embeddings", None)

        if embeddings is None:
            raise EmbeddingResponseError()

        embeddings = list(embeddings)

        if len(embeddings) != len(items):
            raise EmbeddingResponseError()

        results: list[EmbeddingResult] = []
        for item, embedding in zip(items, embeddings, strict=True):
            vector = list(getattr(embedding, "values", []) or [])

            if (
                not vector
                or len(vector) != self.dimensions
                or any(
                    not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in vector
                )
            ):
                raise EmbeddingResponseError()

            results.append(
                EmbeddingResult(
                    document_id=item.document_id,
                    document_version_id=item.document_version_id,
                    chunk_id=item.chunk_id,
                    chunk_sequence=item.chunk_sequence,
                    model_identifier=self.model_identifier,
                    embedding_dimensions=len(vector),
                    task_type=self.task_type,
                    vector=[float(value) for value in vector],
                    provider_request_metadata={
                        "batch_size": len(items),
                    },
                    processing_duration_ms=int(
                        (time.monotonic() - started) * 1000
                    ),
                    warnings=[],
                )
            )

        document_id = items[0].document_id
        document_version_id = items[0].document_version_id
        if any(
            item.document_id != document_id
            or item.document_version_id != document_version_id
            for item in items
        ):
            raise EmbeddingResponseError()

        return EmbeddingBatchResult(
            document_id=document_id,
            document_version_id=document_version_id,
            model_identifier=self.model_identifier,
            embedding_dimensions=self.dimensions,
            task_type=self.task_type,
            configuration_fingerprint=self.configuration_fingerprint(),
            embeddings=results,
            processing_duration_ms=int(
                (time.monotonic() - started) * 1000
            ),
            warnings=[],
        )

    def configuration_fingerprint(self) -> str:
        canonical = json.dumps(
            {
                "provider": "google-gemini",
                "model": self.model_identifier,
                "dimensions": self.dimensions,
                "task_type": self.task_type,
                "chunker": "mediassist-structure-chunker",
                "chunker_version": "1.0",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def embed_chunks(
        self,
        chunks: list,
    ) -> EmbeddingBatchResult:
        items = [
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
            for chunk in chunks
        ]
        return self.embed_batch(items)

    def _request_with_retry(
        self,
        items: list[EmbeddingRequestItem],
        deadline: ExecutionDeadline | None = None,
    ) -> Any:
        attempts = 0
        last_error: Exception | None = None

        while attempts <= self.config.gemini_embedding_max_retries:
            attempts += 1

            try:
                timeout_seconds = self.config.gemini_embedding_timeout_seconds
                if deadline is not None:
                    timeout_seconds = deadline.timeout_for_operation(
                        timeout_seconds
                    )
                return self._request_once(items, timeout_seconds)
            except ExecutionDeadlineExceeded:
                raise
            except Exception as exc:
                last_error = exc

                if attempts > self.config.gemini_embedding_max_retries:
                    break

                retryable = self._is_retryable(exc)
                if not retryable:
                    break

                retry_delay = (
                    self.config.gemini_embedding_retry_base_seconds
                    * (2 ** (attempts - 1))
                )
                if deadline is None:
                    time.sleep(retry_delay)
                else:
                    deadline.sleep_before_retry(retry_delay)

        if last_error is not None:
            raise EmbeddingProviderError() from last_error

        raise EmbeddingProviderError()

    def _request_once(
        self,
        items: list[EmbeddingRequestItem],
        timeout_seconds: float,
    ) -> Any:
        timeout_milliseconds = int(timeout_seconds * 1000)
        if timeout_milliseconds < 1:
            raise TimeoutError("Gemini request budget is exhausted.")

        client = genai.Client(
            api_key=self.config.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=timeout_milliseconds,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

        async def request() -> Any:
            try:
                return await client.aio.models.embed_content(
                    model=self.model_identifier,
                    contents=[item.text for item in items],
                    config=types.EmbedContentConfig(
                        task_type=self.task_type,
                        output_dimensionality=self.dimensions,
                    ),
                )
            finally:
                try:
                    await client.aio.aclose()
                finally:
                    client.close()

        return asyncio.run(
            asyncio.wait_for(request(), timeout=timeout_seconds)
        )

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
