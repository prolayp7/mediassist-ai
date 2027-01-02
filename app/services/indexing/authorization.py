from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from app.schemas.authorization import IndexExecutionCredentials, P2ClaimContext
from app.security.internal_auth import (
    OPERATION_AUDIENCES,
    Ed25519InternalAuthenticator,
    authenticator,
)


TOKEN_SCOPES = {
    "index_execute": "knowledge:index:execute",
    "generation_verify": "knowledge:generation:verify",
    "file_read": "knowledge:file:read",
    "indexing_result": "knowledge:indexing:result",
    "execution_lifecycle": "knowledge:indexing:lifecycle",
}


@dataclass(frozen=True)
class AuthorizedIndexingCredentials:
    operation_id: str
    correlation_id: str
    execution_attempt_uuid: str
    tokens: Mapping[str, str] = field(repr=False)
    claim_context: P2ClaimContext
    result_collection_name: str


def validate_execution_credentials(
    execution: IndexExecutionCredentials,
    token_authenticator: Ed25519InternalAuthenticator = authenticator,
) -> AuthorizedIndexingCredentials:
    request = execution.request
    bundle = execution.credentials

    if (
        request.contract_version != "5f-p6a-v1"
        or bundle.contract_version != "5f-p6e-pre-b-v1"
        or bundle.operation_id != request.operation_id
        or bundle.correlation_id != request.correlation_id
        or set(bundle.tokens) != set(TOKEN_SCOPES)
    ):
        raise ValueError("The operation and credential envelope do not match.")

    claim_context = bundle.claim_context
    execution_attempt_uuid = bundle.execution_attempt_uuid
    claim_values = claim_context.model_dump()
    expected_contexts = {
        "file_read": {
            "organization_id": request.organization_id,
            "document_id": request.document_id,
            "document_version_id": request.document_version_id,
            "operation_id": request.operation_id,
            "correlation_id": request.correlation_id,
            "expected_sha256": request.expected_content_hash,
            "expected_length": request.expected_byte_length,
        },
        "generation_verify": {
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
            "chunking_config_fingerprint": (
                request.chunker_config_fingerprint
            ),
            "vector_config_fingerprint": (
                request.vector_config_fingerprint
            ),
        },
        "index_execute": {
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
            "chunking_config_fingerprint": (
                request.chunker_config_fingerprint
            ),
            "vector_config_fingerprint": (
                request.vector_config_fingerprint
            ),
            **claim_values,
        },
        "execution_lifecycle": {
            "organization_id": request.organization_id,
            "operation_id": request.operation_id,
            "correlation_id": request.correlation_id,
            "execution_attempt_uuid": execution_attempt_uuid,
            **claim_values,
        },
    }

    verified_tokens: dict[str, str] = {}
    verified_subject: str | None = None
    verified_issuer: str | None = None
    result_collection_name: str | None = None

    for token_name, required_scope in TOKEN_SCOPES.items():
        token = bundle.tokens[token_name].get_secret_value()
        identity = token_authenticator.authenticate(f"Bearer {token}")

        if (
            identity.scopes != (required_scope,)
            or identity.audience != OPERATION_AUDIENCES[required_scope]
            or identity.operation_id != request.operation_id
        ):
            raise ValueError("A delegated token is not bound to this operation.")

        if verified_subject is None:
            verified_subject = identity.subject
            verified_issuer = identity.issuer
        elif (
            identity.subject != verified_subject
            or identity.issuer != verified_issuer
        ):
            raise ValueError("Delegated token identities do not match.")

        if token_name == "indexing_result":
            result_collection_name = identity.context.get("collection_name")
            if (
                not isinstance(result_collection_name, str)
                or not result_collection_name
            ):
                raise ValueError("The result token collection context is invalid.")
            expected_contexts[token_name] = {
                "organization_id": request.organization_id,
                "generation_id": request.generation_id,
                "collection_name": result_collection_name,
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
                "vector_config_fingerprint": (
                    request.vector_config_fingerprint
                ),
                **claim_values,
            }

        if identity.context != expected_contexts[token_name]:
            raise ValueError(
                f"The {token_name} token context does not match the operation."
            )

        verified_tokens[token_name] = token

    if result_collection_name is None:
        raise ValueError("The result token collection context is missing.")

    return AuthorizedIndexingCredentials(
        operation_id=request.operation_id,
        correlation_id=request.correlation_id,
        execution_attempt_uuid=execution_attempt_uuid,
        tokens=MappingProxyType(verified_tokens),
        claim_context=claim_context,
        result_collection_name=result_collection_name,
    )
