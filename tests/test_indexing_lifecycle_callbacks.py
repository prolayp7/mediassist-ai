from __future__ import annotations

import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
)
from fastapi import HTTPException
from pydantic import SecretStr

from app.api import internal
from app.core.config import Settings
from app.schemas.authorization import (
    CredentialBundle,
    IndexExecutionCredentials,
    P2ClaimContext,
)
from app.schemas.indexing import IndexingOperationRequest
from app.security.internal_auth import (
    OPERATION_AUDIENCES,
    Ed25519InternalAuthenticator,
)
from app.services.indexing.authorization import (
    TOKEN_SCOPES,
    validate_execution_credentials,
)
from app.services.indexing.execution_lifecycle import (
    ExecutionLifecycleCallbackClient,
    ExecutionLifecycleCallbackError,
)
from app.services.indexing.orchestration import (
    IndexingAuthorizationOrchestrator,
)


OPERATION_ID = "11111111-1111-4111-8111-111111111111"
CORRELATION_ID = "22222222-2222-4222-8222-222222222222"
OUTBOX_EVENT_ID = "33333333-3333-4333-8333-333333333333"
EXECUTION_ATTEMPT_UUID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
GENERATION_ID = "44444444-4444-4444-8444-444444444444"


class LifecycleCredentialTests(unittest.TestCase):
    def setUp(self) -> None:
        self.private_key = Ed25519PrivateKey.generate()
        private_pem = self.private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()
        public_pem = self.private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode()
        self.config = Settings(
            _env_file=None,
            rag_internal_auth_issuer="mediassist-codeigniter",
            rag_internal_auth_audience="test-audience",
            rag_internal_auth_public_key=public_pem,
            rag_internal_auth_public_keys_json=json.dumps([
                {"kid": "callback-test", "public_key": public_pem},
            ]),
        )
        self.authenticator = Ed25519InternalAuthenticator(self.config)

    def test_attempt_bound_lifecycle_token_is_accepted(self) -> None:
        context = lifecycle_context()
        identity = self.authenticator.authenticate(
            "Bearer "
            + self.issue_token(
                "knowledge:indexing:lifecycle",
                context,
            )
        )

        self.assertEqual(
            identity.scopes,
            ("knowledge:indexing:lifecycle",),
        )
        self.assertEqual(
            identity.audience,
            "mediassist-ai-rag-indexing-lifecycle",
        )
        self.assertEqual(
            identity.context["execution_attempt_uuid"],
            EXECUTION_ATTEMPT_UUID,
        )

    def test_lifecycle_token_rejects_wrong_scope_or_audience(self) -> None:
        context = lifecycle_context()
        wrong_scope = self.issue_token(
            "knowledge:index:execute",
            context,
        )
        wrong_audience = self.issue_token(
            "knowledge:indexing:lifecycle",
            context,
            audience="mediassist-ai-rag-index-execute",
        )

        for token in (wrong_scope, wrong_audience):
            with self.subTest(token=token[:8]), self.assertRaises(HTTPException):
                self.authenticator.authenticate(f"Bearer {token}")

    def test_execution_credentials_reject_attempt_or_claim_mismatch(self) -> None:
        execution = make_execution(self.issue_token)
        authorized = validate_execution_credentials(
            execution,
            token_authenticator=self.authenticator,
        )
        self.assertEqual(
            authorized.execution_attempt_uuid,
            EXECUTION_ATTEMPT_UUID,
        )
        self.assertEqual(
            authorized.tokens["execution_lifecycle"],
            execution.credentials.tokens[
                "execution_lifecycle"
            ].get_secret_value(),
        )

        bad_context = lifecycle_context()
        bad_context["claim_attempt"] = 8
        bad_execution = make_execution(
            self.issue_token,
            lifecycle_token_context=bad_context,
        )
        with self.assertRaisesRegex(
            ValueError,
            "execution_lifecycle token context",
        ):
            validate_execution_credentials(
                bad_execution,
                token_authenticator=self.authenticator,
            )

        wrong_attempt = lifecycle_context()
        wrong_attempt["execution_attempt_uuid"] = (
            "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
        )
        bad_execution = make_execution(
            self.issue_token,
            lifecycle_token_context=wrong_attempt,
        )
        with self.assertRaisesRegex(
            ValueError,
            "execution_lifecycle token context",
        ):
            validate_execution_credentials(
                bad_execution,
                token_authenticator=self.authenticator,
            )

    def issue_token(
        self,
        scope: str,
        context: dict[str, object],
        *,
        audience: str | None = None,
    ) -> str:
        now = int(time.time())
        return jwt.encode(
            {
                "iss": self.config.rag_internal_auth_issuer,
                "sub": "mediassist-codeigniter-service",
                "aud": audience or OPERATION_AUDIENCES[scope],
                "iat": now,
                "nbf": now,
                "exp": now + 300,
                "jti": "synthetic-jti-" + scope.replace(":", "-"),
                "scope": [scope],
                "roles": [],
                "permission_version": 1,
                "user_status": "active",
                "token_type": "knowledge",
                "operation_id": OPERATION_ID,
                "context": context,
            },
            self.private_key,
            algorithm="EdDSA",
            headers={"kid": "callback-test", "typ": "JWT"},
        )


class LifecycleCallbackFlowTests(unittest.TestCase):
    def test_start_timeout_prevents_indexing_orchestration(self) -> None:
        execution = make_execution(
            lambda scope, context, **kwargs: "synthetic-token"
        )
        claim_context = execution.credentials.claim_context
        authorized = SimpleNamespace(
            operation_id=OPERATION_ID,
            correlation_id=CORRELATION_ID,
            execution_attempt_uuid=EXECUTION_ATTEMPT_UUID,
            tokens={"execution_lifecycle": "synthetic-lifecycle-token"},
            claim_context=claim_context,
        )
        identity = SimpleNamespace(
            scopes=("knowledge:index:execute",),
            audience=OPERATION_AUDIENCES["knowledge:index:execute"],
            operation_id=OPERATION_ID,
        )
        callback = Mock()
        callback.start.side_effect = ExecutionLifecycleCallbackError(
            "CALLBACK_OUTCOME_UNKNOWN",
            "PHP lifecycle callback outcome could not be confirmed.",
            outcome="outcome_unknown",
        )

        with (
            patch.object(
                internal.authenticator,
                "authenticate",
                return_value=identity,
            ),
            patch(
                "app.api.internal.validate_execution_credentials",
                return_value=authorized,
            ),
            patch(
                "app.api.internal.ExecutionLifecycleCallbackClient",
                return_value=callback,
            ),
            patch.object(internal.indexing_orchestrator, "execute") as execute,
        ):
            response = internal.execute_indexing(
                execution,
                authorization="Bearer synthetic-token",
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            json.loads(response.body)["data"]["outcome"],
            "outcome_unknown",
        )
        execute.assert_not_called()

    def test_progress_rejection_stops_before_generation_authorization(self) -> None:
        config = Settings(_env_file=None)
        generation_authorization = Mock()
        orchestrator = IndexingAuthorizationOrchestrator(
            config,
            generation_authorization,
            Mock(),
            Mock(),
            Mock(),
            Mock(),
            "https://php.internal",
            30.0,
        )
        request = operation_request()
        credentials = SimpleNamespace(
            operation_id=OPERATION_ID,
            correlation_id=CORRELATION_ID,
            tokens={
                "generation_verify": "synthetic-generation-token",
                "file_read": "synthetic-file-token",
            },
        )
        lifecycle = Mock()
        lifecycle.progress.side_effect = ExecutionLifecycleCallbackError(
            "CALLBACK_REJECTED",
            "PHP rejected the execution lifecycle callback.",
            outcome="rejected",
            status_code=409,
        )

        with self.assertRaises(ExecutionLifecycleCallbackError):
            orchestrator.execute(
                request,
                credentials,
                temporary_directory=Mock(),
                lifecycle_client=lifecycle,
            )

        generation_authorization.authorize.assert_not_called()

    def test_progress_timeout_stops_before_generation_authorization(self) -> None:
        config = Settings(_env_file=None)
        generation_authorization = Mock()
        orchestrator = IndexingAuthorizationOrchestrator(
            config,
            generation_authorization,
            Mock(),
            Mock(),
            Mock(),
            Mock(),
            "https://php.internal",
            30.0,
        )
        lifecycle = Mock()
        lifecycle.progress.side_effect = ExecutionLifecycleCallbackError(
            "CALLBACK_OUTCOME_UNKNOWN",
            "PHP lifecycle callback outcome could not be confirmed.",
            outcome="outcome_unknown",
        )

        with self.assertRaises(ExecutionLifecycleCallbackError):
            orchestrator.execute(
                operation_request(),
                SimpleNamespace(
                    operation_id=OPERATION_ID,
                    correlation_id=CORRELATION_ID,
                    tokens={
                        "generation_verify": "synthetic-generation-token",
                        "file_read": "synthetic-file-token",
                    },
                ),
                temporary_directory=Mock(),
                lifecycle_client=lifecycle,
            )

        generation_authorization.authorize.assert_not_called()

    def test_callback_client_requires_exact_php_attempt_confirmation(self) -> None:
        identity = lifecycle_context()
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "success": True,
            "data": {
                "status": "accepted",
                "execution_state": "STARTED",
                **identity,
                "progress_sequence": None,
            },
        }
        http_client = Mock()
        http_client.__enter__ = Mock(return_value=http_client)
        http_client.__exit__ = Mock(return_value=None)
        http_client.post.return_value = response

        with patch(
            "app.services.indexing.execution_lifecycle.httpx.Client",
            return_value=http_client,
        ):
            client = ExecutionLifecycleCallbackClient(
                "https://php.internal",
                5.0,
                True,
                delegated_token="synthetic-callback-token",
                identity=identity,
            )
            client.start()

        request_args = http_client.post.call_args.kwargs
        self.assertEqual(
            request_args["json"]["execution_attempt_uuid"],
            EXECUTION_ATTEMPT_UUID,
        )
        self.assertNotIn(
            "synthetic-callback-token",
            json.dumps(request_args["json"]),
        )


def operation_request() -> IndexingOperationRequest:
    return IndexingOperationRequest(
        contract_version="5f-p6a-v1",
        operation_id=OPERATION_ID,
        correlation_id=CORRELATION_ID,
        organization_id="mediassist",
        generation_id=GENERATION_ID,
        document_id="17",
        document_version_id="28",
        expected_content_hash="a" * 64,
        expected_byte_length=4096,
        expected_chunk_count=3,
        embedding_model="gemini-embedding-001",
        embedding_config_fingerprint="b" * 64,
        chunker_config_fingerprint="c" * 64,
        vector_config_fingerprint="d" * 64,
    )


def p2_claim_context() -> dict[str, object]:
    return {
        "outbox_event_id": OUTBOX_EVENT_ID,
        "claim_owner": "synthetic-worker",
        "fencing_token": 9,
        "claim_attempt": 2,
    }


def lifecycle_context() -> dict[str, object]:
    return {
        "execution_attempt_uuid": EXECUTION_ATTEMPT_UUID,
        "operation_id": OPERATION_ID,
        "correlation_id": CORRELATION_ID,
        "organization_id": "mediassist",
        **p2_claim_context(),
    }


def make_execution(
    issue_token,
    *,
    lifecycle_token_context: dict[str, object] | None = None,
) -> IndexExecutionCredentials:
    request = operation_request()
    claim = p2_claim_context()
    generation = {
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
        "chunking_config_fingerprint": request.chunker_config_fingerprint,
        "vector_config_fingerprint": request.vector_config_fingerprint,
    }
    contexts: dict[str, dict[str, object]] = {
        "file_read": {
            "organization_id": request.organization_id,
            "document_id": request.document_id,
            "document_version_id": request.document_version_id,
            "operation_id": request.operation_id,
            "correlation_id": request.correlation_id,
            "expected_sha256": request.expected_content_hash,
            "expected_length": request.expected_byte_length,
        },
        "generation_verify": generation,
        "index_execute": {**generation, **claim},
        "indexing_result": {
            "organization_id": request.organization_id,
            "generation_id": request.generation_id,
            "collection_name": "synthetic-collection",
            "document_id": request.document_id,
            "document_version_id": request.document_version_id,
            "operation_id": request.operation_id,
            "correlation_id": request.correlation_id,
            "expected_sha256": request.expected_content_hash,
            "embedding_config_fingerprint": (
                request.embedding_config_fingerprint
            ),
            "chunker_config_fingerprint": (
                request.chunker_config_fingerprint
            ),
            "vector_config_fingerprint": request.vector_config_fingerprint,
            **claim,
        },
        "execution_lifecycle": (
            lifecycle_context()
            if lifecycle_token_context is None
            else lifecycle_token_context
        ),
    }
    tokens = {
        name: SecretStr(
            issue_token(TOKEN_SCOPES[name], context)
        )
        for name, context in contexts.items()
    }
    bundle = CredentialBundle(
        contract_version="5f-p6e-pre-b-v1",
        operation_id=OPERATION_ID,
        correlation_id=CORRELATION_ID,
        claim_context=P2ClaimContext(**claim),
        execution_attempt_uuid=EXECUTION_ATTEMPT_UUID,
        tokens=tokens,
    )
    return IndexExecutionCredentials(request=request, credentials=bundle)


if __name__ == "__main__":
    unittest.main()
