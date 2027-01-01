from __future__ import annotations

from typing import Any

import httpx


class OperationStatusError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class OperationStatusClient:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        verify_tls: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.verify_tls = verify_tls

    def get_status(
        self,
        *,
        delegated_token: str,
        operation_id: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        try:
            with httpx.Client(
                timeout=self.timeout_seconds,
                verify=self.verify_tls,
            ) as client:
                response = client.get(
                    f"{self.base_url}/api/v1/internal/knowledge/operations/"
                    f"{operation_id}/status",
                    headers={
                        "Authorization": f"Bearer {delegated_token}",
                        "X-Correlation-ID": correlation_id,
                        "Accept": "application/json",
                    },
                )
        except httpx.HTTPError as exc:
            raise OperationStatusError(
                "STATUS_UNAVAILABLE",
                "Operation status is unavailable.",
            ) from exc

        if response.status_code != 200:
            raise OperationStatusError(
                "STATUS_AUTHORIZATION_FAILED",
                "Operation status could not be retrieved.",
            )

        body = response.json()
        data = body.get("data") if isinstance(body, dict) else None
        if (
            not isinstance(body, dict)
            or body.get("success") is not True
            or not isinstance(data, dict)
            or data.get("contract_version") != "5f-p6d-v1"
            or data.get("operation_id") != operation_id
        ):
            raise OperationStatusError(
                "STATUS_RESPONSE_INVALID",
                "Operation status response is invalid.",
            )

        return data
