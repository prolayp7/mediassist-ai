from __future__ import annotations

from typing import Any

import httpx


class ExecutionLifecycleCallbackError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        outcome: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.safe_message = message
        self.outcome = outcome
        self.status_code = status_code


class ExecutionLifecycleCallbackClient:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        verify_tls: bool,
        *,
        delegated_token: str,
        identity: dict[str, Any],
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.verify_tls = verify_tls
        self._delegated_token = delegated_token
        self._identity = dict(identity)

    def start(self, timeout_seconds: float | None = None) -> None:
        self._post(
            "start",
            {},
            expected_state="STARTED",
            expected_status="accepted",
            timeout_seconds=timeout_seconds,
        )

    def progress(
        self,
        sequence: int,
        timeout_seconds: float | None = None,
    ) -> None:
        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence < 1
        ):
            raise ValueError("Execution progress sequence is invalid.")
        self._post(
            "progress",
            {"progress_sequence": sequence},
            expected_state="RUNNING",
            expected_status="accepted",
            expected_sequence=sequence,
            timeout_seconds=timeout_seconds,
        )

    def failure(
        self,
        classification: str,
        timeout_seconds: float | None = None,
    ) -> None:
        self._post(
            "failure",
            {"failure_classification": classification},
            expected_state="FAILURE_REPORTED",
            expected_status="reported",
            timeout_seconds=timeout_seconds,
        )

    def _post(
        self,
        action: str,
        extra: dict[str, Any],
        *,
        expected_state: str,
        expected_status: str,
        expected_sequence: int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        try:
            with httpx.Client(
                timeout=(
                    self.timeout_seconds
                    if timeout_seconds is None
                    else timeout_seconds
                ),
                verify=self.verify_tls,
                follow_redirects=False,
            ) as client:
                response = client.post(
                    f"{self.base_url}/api/v1/internal/knowledge/"
                    f"indexing/execution/{action}",
                    headers={
                        "Authorization": f"Bearer {self._delegated_token}",
                        "X-Correlation-ID": self._identity["correlation_id"],
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json={**self._identity, **extra},
                )
        except httpx.HTTPError as exc:
            raise ExecutionLifecycleCallbackError(
                "CALLBACK_OUTCOME_UNKNOWN",
                "PHP lifecycle callback outcome could not be confirmed.",
                outcome="outcome_unknown",
            ) from exc

        if response.status_code != 200:
            rejected = 400 <= response.status_code < 500
            raise ExecutionLifecycleCallbackError(
                "CALLBACK_REJECTED" if rejected else "CALLBACK_OUTCOME_UNKNOWN",
                "PHP rejected the execution lifecycle callback."
                if rejected
                else "PHP lifecycle callback outcome could not be confirmed.",
                outcome="rejected" if rejected else "outcome_unknown",
                status_code=response.status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise ExecutionLifecycleCallbackError(
                "CALLBACK_RESPONSE_INVALID",
                "PHP lifecycle callback response could not be confirmed.",
                outcome="outcome_unknown",
                status_code=response.status_code,
            ) from exc

        data = body.get("data") if isinstance(body, dict) else None
        if (
            not isinstance(body, dict)
            or body.get("success") is not True
            or not isinstance(data, dict)
            or data.get("status") != expected_status
            or data.get("execution_state") != expected_state
            or any(
                data.get(field) != value
                for field, value in self._identity.items()
            )
            or (
                expected_sequence is not None
                and data.get("progress_sequence") != expected_sequence
            )
        ):
            raise ExecutionLifecycleCallbackError(
                "CALLBACK_RESPONSE_INVALID",
                "PHP lifecycle callback response could not be confirmed.",
                outcome="outcome_unknown",
                status_code=response.status_code,
            )
