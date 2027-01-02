from __future__ import annotations

import httpx

from app.schemas.authorization import P2ClaimContext
from app.schemas.indexing import (
    IndexingResultSubmissionRequest,
    VectorIndexResult,
)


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
        payload: VectorIndexResult,
        claim_context: P2ClaimContext,
    ) -> bool:
        submission = IndexingResultSubmissionRequest(
            **payload.model_dump(),
            **claim_context.model_dump(),
        )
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
                    json=submission.model_dump(mode="json"),
                )
        except httpx.HTTPError as exc:
            raise IndexingResultSubmissionError(
                "RESULT_SUBMISSION_OUTCOME_UNKNOWN",
                "The indexing result endpoint is unavailable.",
            ) from exc

        if response.status_code != 200:
            if response.status_code in {401, 403}:
                raise IndexingResultSubmissionError(
                    "RESULT_SUBMISSION_AUTHORIZATION_REJECTED",
                    "PHP rejected the indexing result authorization.",
                )
            if 400 <= response.status_code < 500:
                raise IndexingResultSubmissionError(
                    "RESULT_SUBMISSION_REJECTED",
                    "The indexing result was rejected.",
                )
            raise IndexingResultSubmissionError(
                "RESULT_SUBMISSION_OUTCOME_UNKNOWN",
                "The indexing result acceptance could not be confirmed.",
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise IndexingResultSubmissionError(
                "RESULT_SUBMISSION_OUTCOME_UNKNOWN",
                "The indexing result acceptance could not be confirmed.",
            ) from exc

        data = body.get("data") if isinstance(body, dict) else None
        accepted = (
            isinstance(body, dict)
            and body.get("success") is True
            and isinstance(data, dict)
            and data.get("status") in {"accepted", "duplicate"}
            and data.get("operation_id") == payload.operation_id
            and data.get("correlation_id") == correlation_id
        )
        if not accepted:
            raise IndexingResultSubmissionError(
                "RESULT_SUBMISSION_OUTCOME_UNKNOWN",
                "The indexing result acceptance could not be confirmed.",
            )
        return True
