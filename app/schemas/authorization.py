from __future__ import annotations

from uuid import UUID
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from app.schemas.indexing import IndexingOperationRequest


class P2ClaimContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    outbox_event_id: str = Field(
        strict=True,
        min_length=36,
        max_length=36,
    )
    claim_owner: str = Field(
        strict=True,
        min_length=1,
        max_length=191,
    )
    fencing_token: int = Field(strict=True, gt=0)
    claim_attempt: int = Field(strict=True, gt=0)

    @field_validator("outbox_event_id")
    @classmethod
    def validate_event_id(cls, value: str) -> str:
        try:
            parsed = UUID(value)
        except ValueError as exc:
            raise ValueError("The P2 outbox event identifier is invalid.") from exc
        if str(parsed) != value:
            raise ValueError("The P2 outbox event identifier is invalid.")
        return value


class CredentialBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["5f-p6e-pre-b-v1"]
    operation_id: str
    correlation_id: str
    claim_context: P2ClaimContext
    execution_attempt_uuid: str = Field(
        strict=True,
        min_length=36,
        max_length=36,
    )
    tokens: dict[str, SecretStr] = Field(min_length=5, max_length=5)

    @field_validator("execution_attempt_uuid")
    @classmethod
    def validate_execution_attempt_uuid(cls, value: str) -> str:
        try:
            parsed = UUID(value)
        except ValueError as exc:
            raise ValueError(
                "The execution-attempt identifier is invalid."
            ) from exc
        if str(parsed) != value:
            raise ValueError(
                "The execution-attempt identifier is invalid."
            )
        return value

    @field_validator("tokens")
    @classmethod
    def validate_token_set(
        cls,
        value: dict[str, SecretStr],
    ) -> dict[str, SecretStr]:
        expected = {
            "index_execute",
            "generation_verify",
            "file_read",
            "indexing_result",
            "execution_lifecycle",
        }
        if set(value) != expected or any(
            not token.get_secret_value()
            for token in value.values()
        ):
            raise ValueError("The delegated credential bundle is invalid.")
        return value


class IndexExecutionCredentials(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request: IndexingOperationRequest
    credentials: CredentialBundle
