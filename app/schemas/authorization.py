from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CredentialBundle(BaseModel):
    contract_version: Literal["5f-p6a-v1"]
    operation_id: str
    correlation_id: str
    tokens: dict[str, str] = Field(min_length=4, max_length=4)


class IndexExecutionCredentials(BaseModel):
    request: "IndexingOperationRequest"
    credentials: CredentialBundle
