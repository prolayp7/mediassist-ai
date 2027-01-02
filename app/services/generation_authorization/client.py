from __future__ import annotations

import asyncio
from typing import Any
from datetime import datetime, timezone

import httpx


class GenerationAuthorizationError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class GenerationAuthorizationClient:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        verify_tls: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.verify_tls = verify_tls

    def authorize(
        self,
        *,
        delegated_token: str,
        context: dict[str, Any],
        correlation_id: str,
        timeout_seconds: float | None = None,
    ) -> dict:
        timeout = (
            self.timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )

        async def send_request() -> httpx.Response:
            async with httpx.AsyncClient(
                timeout=timeout,
                verify=self.verify_tls,
            ) as client:
                return await client.post(
                    f"{self.base_url}/api/v1/internal/knowledge/generations/authorize",
                    headers={
                        "Authorization": f"Bearer {delegated_token}",
                        "X-Correlation-ID": correlation_id,
                    },
                    json=context,
                )

        try:
            response = asyncio.run(
                asyncio.wait_for(send_request(), timeout=timeout)
            )
        except (httpx.HTTPError, TimeoutError) as exc:
            raise GenerationAuthorizationError(
                "AUTHORIZATION_UNAVAILABLE",
                "Generation authorization is unavailable.",
            ) from exc

        if response.status_code != 200:
            raise GenerationAuthorizationError(
                "AUTHORIZATION_FAILED",
                "Generation authorization failed.",
            )

        payload = response.json()
        data = payload.get("data")
        if (
            not isinstance(payload, dict)
            or payload.get("success") is not True
            or not isinstance(data, dict)
            or data.get("authorization_contract_version")
            != "5f-p4-v1"
        ):
            raise GenerationAuthorizationError(
                "AUTHORIZATION_RESPONSE_INVALID",
                "Generation authorization response is invalid.",
            )

        return data

    @staticmethod
    def validate_authorization(
        authorization: dict,
        *,
        organization_id: str,
        generation_id: str,
        collection_name: str,
        document_id: str,
        document_version_id: str,
        operation_id: str,
        embedding_config_fingerprint: str,
        chunking_config_fingerprint: str,
        vector_config_fingerprint: str,
        expected_sha256: str,
        expected_length: int,
    ) -> None:
        expected = {
            "organization_id": organization_id,
            "generation_id": generation_id,
            "authorized_collection_id": collection_name,
            "document_id": document_id,
            "document_version_id": document_version_id,
            "expected_operation_id": operation_id,
            "permitted_embedding_config_fingerprint": embedding_config_fingerprint,
            "permitted_chunking_config_fingerprint": chunking_config_fingerprint,
            "permitted_vector_config_fingerprint": vector_config_fingerprint,
            "expected_sha256": expected_sha256,
            "expected_length": expected_length,
        }

        for field, value in expected.items():
            if str(authorization.get(field) or "") != str(value):
                raise GenerationAuthorizationError(
                    "AUTHORIZATION_CONTEXT_MISMATCH",
                    "Generation authorization context is inconsistent.",
                )

        expires_at = authorization.get("expires_at")
        if not isinstance(expires_at, str) or not expires_at:
            raise GenerationAuthorizationError(
                "AUTHORIZATION_RESPONSE_INVALID",
                "Generation authorization validity is missing.",
            )
        try:
            expiry = datetime.fromisoformat(expires_at)
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise GenerationAuthorizationError(
                "AUTHORIZATION_RESPONSE_INVALID",
                "Generation authorization validity is invalid.",
            ) from exc

        if expiry <= datetime.now(timezone.utc):
            raise GenerationAuthorizationError(
                "AUTHORIZATION_EXPIRED",
                "Generation authorization has expired.",
            )
