from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from google.genai import types
from pydantic import ValidationError

from app.core.config import Settings
from app.core.execution_deadline import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
)
from app.schemas.authorization import P2ClaimContext
from app.schemas.embedding import EmbeddingRequestItem
from app.schemas.indexing import VectorIndexResult
from app.services.embedding.gemini_embedding_provider import (
    GeminiEmbeddingProvider,
)
from app.services.indexing.result_submission import (
    IndexingResultSubmissionClient,
    IndexingResultSubmissionError,
)
from app.services.qdrant.client import MediAssistQdrantClient


class MutableClock:
    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        return self.value


class ExecutionDeadlineTests(unittest.TestCase):
    def test_operation_budget_reserves_callback_and_safety_margin(self) -> None:
        clock = MutableClock()
        deadline = ExecutionDeadline(180, 30, 30, clock)

        self.assertEqual(deadline.timeout_for_operation(30), 30)
        clock.value += 100
        self.assertEqual(deadline.timeout_for_operation(30), 20)

        clock.value += 20
        with self.assertRaises(ExecutionDeadlineExceeded):
            deadline.timeout_for_operation(30)

        self.assertEqual(deadline.timeout_for_result_submission(30), 30)

    def test_result_callback_is_refused_when_safety_margin_is_exhausted(self) -> None:
        clock = MutableClock()
        deadline = ExecutionDeadline(180, 30, 30, clock)
        clock.value += 151

        with self.assertRaises(ExecutionDeadlineExceeded):
            deadline.timeout_for_result_submission(30)

    def test_settings_reject_inconsistent_execution_and_request_budgets(self) -> None:
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, rag_ai_request_timeout_seconds=200)

    def test_gemini_uses_sdk_timeout_and_disables_nested_retries(self) -> None:
        config = Settings(
            _env_file=None,
            gemini_api_key="synthetic-test-key",
            gemini_embedding_transmission_enabled=True,
        )
        provider = GeminiEmbeddingProvider(config)
        item = EmbeddingRequestItem(
            document_id="17",
            document_version_id="28",
            chunk_id="chunk-1",
            chunk_sequence=0,
            text="synthetic test text",
            source_metadata={},
        )
        models = SimpleNamespace(
            embed_content=AsyncMock(return_value="synthetic-response")
        )
        async_client = SimpleNamespace(
            models=models,
            aclose=AsyncMock(),
        )
        client = SimpleNamespace(
            aio=async_client,
            close=Mock(),
        )

        with patch(
            "app.services.embedding.gemini_embedding_provider.genai.Client",
            return_value=client,
        ) as client_factory:
            response = provider._request_once([item], 1.25)

        self.assertEqual(response, "synthetic-response")
        options = client_factory.call_args.kwargs["http_options"]
        self.assertIsInstance(options, types.HttpOptions)
        self.assertEqual(options.timeout, 1250)
        self.assertEqual(options.retry_options.attempts, 1)
        models.embed_content.assert_awaited_once()
        async_client.aclose.assert_awaited_once()
        client.close.assert_called_once()

    def test_gemini_async_request_is_cancelled_at_timeout(self) -> None:
        config = Settings(
            _env_file=None,
            gemini_api_key="synthetic-test-key",
            gemini_embedding_transmission_enabled=True,
        )
        provider = GeminiEmbeddingProvider(config)
        item = EmbeddingRequestItem(
            document_id="17",
            document_version_id="28",
            chunk_id="chunk-1",
            chunk_sequence=0,
            text="synthetic test text",
            source_metadata={},
        )
        cancellation_observed = False

        async def blocked_request(**kwargs: object) -> None:
            nonlocal cancellation_observed
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancellation_observed = True
                raise

        async_client = SimpleNamespace(
            models=SimpleNamespace(embed_content=blocked_request),
            aclose=AsyncMock(),
        )
        client = SimpleNamespace(
            aio=async_client,
            close=Mock(),
        )

        with (
            patch(
                "app.services.embedding.gemini_embedding_provider.genai.Client",
                return_value=client,
            ),
            self.assertRaises(TimeoutError),
        ):
            provider._request_once([item], 0.01)

        self.assertTrue(cancellation_observed)
        async_client.aclose.assert_awaited_once()
        client.close.assert_called_once()

    def test_qdrant_upsert_propagates_transport_and_server_timeouts(self) -> None:
        config = Settings(_env_file=None)
        sync_client = Mock()

        class FakeAsyncQdrantClient:
            def __init__(self, **kwargs: object) -> None:
                self.options = kwargs
                self.upsert = AsyncMock(return_value="accepted")
                self.close = AsyncMock()

        async_clients: list[FakeAsyncQdrantClient] = []

        def create_async_client(**kwargs: object) -> FakeAsyncQdrantClient:
            client = FakeAsyncQdrantClient(**kwargs)
            async_clients.append(client)
            return client

        with (
            patch(
                "app.services.qdrant.client.QdrantClient",
                return_value=sync_client,
            ),
            patch(
                "app.services.qdrant.client.AsyncQdrantClient",
                side_effect=create_async_client,
            ) as client_factory,
        ):
            qdrant = MediAssistQdrantClient(config)
            result = qdrant.upsert(
                collection_name="authorized_collection",
                points=[],
                timeout_seconds=2.5,
            )

        self.assertEqual(result, "accepted")
        self.assertEqual(client_factory.call_args.kwargs["timeout"], 3)
        async_client = async_clients[0]
        async_client.upsert.assert_awaited_once()
        self.assertEqual(
            async_client.upsert.call_args.kwargs["timeout"],
            2,
        )
        async_client.close.assert_awaited_once()

    def test_php_callback_timeout_remains_unconfirmed(self) -> None:
        class FakeAsyncHttpClient:
            def __init__(self, **kwargs: object) -> None:
                self.options = kwargs

            async def __aenter__(self) -> FakeAsyncHttpClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def post(self, *args: object, **kwargs: object) -> None:
                await asyncio.sleep(10)

        payload = VectorIndexResult(
            contract_version="5f-p6a-v1",
            operation_id="11111111-1111-4111-8111-111111111111",
            correlation_id="22222222-2222-4222-8222-222222222222",
            organization_id="synthetic-org",
            generation_id="33333333-3333-4333-8333-333333333333",
            collection_name="synthetic-collection",
            document_id="17",
            document_version_id="28",
            expected_content_hash="a" * 64,
            expected_chunk_count=1,
            indexed_vector_count=1,
            failed_chunk_count=0,
            embedding_model="synthetic-model",
            embedding_config_fingerprint="b" * 64,
            chunker_config_fingerprint="c" * 64,
            vector_config_fingerprint="d" * 64,
            qdrant_verification_status="verified",
            qdrant_verification_details={},
            overall_status="completed",
            completed_at="2027-01-01T00:00:00+00:00",
            failure_information=[],
            indexing_duration_ms=1,
        )
        claim_context = P2ClaimContext(
            outbox_event_id="44444444-4444-4444-8444-444444444444",
            claim_owner="synthetic-worker",
            fencing_token=1,
            claim_attempt=1,
        )
        http_client = FakeAsyncHttpClient(timeout=0.01)

        with (
            patch(
                "app.services.indexing.result_submission.httpx.AsyncClient",
                return_value=http_client,
            ) as client_factory,
            self.assertRaises(IndexingResultSubmissionError) as raised,
        ):
            IndexingResultSubmissionClient(
                "https://php.internal",
                timeout_seconds=30,
            ).submit(
                delegated_token="synthetic-result-token",
                correlation_id=payload.correlation_id,
                payload=payload,
                claim_context=claim_context,
                timeout_seconds=0.01,
            )

        self.assertEqual(
            raised.exception.code,
            "RESULT_SUBMISSION_OUTCOME_UNKNOWN",
        )
        self.assertEqual(
            client_factory.call_args.kwargs["timeout"],
            0.01,
        )


if __name__ == "__main__":
    unittest.main()
