from __future__ import annotations

import httpx


class IndexingResultSubmissionError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class IndexingResultSubmissionClient:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        verify_tls: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.verify_tls = verify_tls

    def submit(
        self,
        *,
        delegated_token: str,
        correlation_id: str,
        payload: dict,
    ) -> bool:
        try:
            with httpx.Client(
                timeout=self.timeout_seconds,
                verify=self.verify_tls,
            ) as client:
                response = client.post(
                    f"{self.base_url}/api/v1/internal/knowledge/indexing/results",
                    headers={
                        "Authorization": f"Bearer {delegated_token}",
                        "X-Correlation-ID": correlation_id,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise IndexingResultSubmissionError(
                "RESULT_SUBMISSION_UNAVAILABLE",
                "The indexing result endpoint is unavailable.",
            ) from exc

        if response.status_code != 200:
            raise IndexingResultSubmissionError(
                "RESULT_SUBMISSION_FAILED",
                "The indexing result was rejected.",
            )

        body = response.json()
        return (
            isinstance(body, dict)
            and body.get("success") is True
        )
