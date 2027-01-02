from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import jwt
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from fastapi import Depends, Header, HTTPException, status

from app.core.config import Settings, settings


ALLOWED_SCOPES = {
    "knowledge:query",
    "knowledge:query:staff",
    "knowledge:ingest:status",
    "knowledge:file:read",
    "knowledge:generation:verify",
    "knowledge:indexing:result",
    "knowledge:index:execute",
    "knowledge:indexing:lifecycle",
}
OPERATION_AUDIENCES = {
    "knowledge:query": "mediassist-ai-rag-query",
    "knowledge:query:staff": "mediassist-ai-rag-query",
    "knowledge:ingest:status": "mediassist-ai-rag-status",
    "knowledge:file:read": "mediassist-ai-rag-file",
    "knowledge:generation:verify": "mediassist-ai-rag-generation",
    "knowledge:indexing:result": "mediassist-ai-rag-indexing-result",
    "knowledge:index:execute": "mediassist-ai-rag-index-execute",
    "knowledge:indexing:lifecycle": (
        "mediassist-ai-rag-indexing-lifecycle"
    ),
}
ALLOWED_OPTIONAL_CLAIMS = {
    "job_id",
    "document_id",
    "document_version_id",
    "generation_id",
    "promotion_id",
    "event_id",
    "fencing_token",
    "context",
}


class AuthenticationUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class AuthenticatedInternalContext:
    issuer: str
    subject: str
    audience: str
    scopes: tuple[str, ...]
    roles: tuple[str, ...]
    permission_version: int
    jti: str
    operation_id: str
    context: dict[str, Any]


def _reject_duplicate_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON member.")
        result[key] = value
    return result


class Ed25519InternalAuthenticator:
    def __init__(self, config: Settings):
        self.config = config
        self.public_key: Ed25519PublicKey | None = None
        self.public_keys: dict[str, Ed25519PublicKey] = {}

        if config.rag_internal_auth_public_key:
            loaded = load_pem_public_key(
                config.rag_internal_auth_public_key.encode("utf-8")
            )
            if not isinstance(loaded, Ed25519PublicKey):
                raise AuthenticationUnavailableError(
                    "The internal authentication key must be Ed25519."
                )
            self.public_key = loaded
            self.public_keys["configured"] = loaded

        try:
            configured_keys = json.loads(
                config.rag_internal_auth_public_keys_json
            )
        except json.JSONDecodeError as exc:
            raise AuthenticationUnavailableError(
                "Invalid public-key configuration."
            ) from exc

        if not isinstance(configured_keys, list):
            raise AuthenticationUnavailableError(
                "Invalid public-key configuration."
            )

        for key_config in configured_keys:
            if not isinstance(key_config, dict):
                continue
            kid = str(key_config.get("kid") or "").strip()
            public_key_pem = str(
                key_config.get("public_key") or ""
            ).strip()
            if not kid or not public_key_pem:
                continue
            loaded = load_pem_public_key(
                public_key_pem.replace("\\n", "\n").encode("utf-8")
            )
            if isinstance(loaded, Ed25519PublicKey):
                self.public_keys[kid] = loaded

    def authenticate(self, authorization: str) -> AuthenticatedInternalContext:
        if not self.config.internal_auth_is_configured or (
            self.public_key is None
            and not self.public_keys
        ):
            raise AuthenticationUnavailableError(
                "Internal authentication is not configured."
            )

        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid internal credentials.",
            )

        try:
            header = jwt.get_unverified_header(token)
            if (
                set(header) != {"alg", "kid", "typ"}
                or header.get("alg") != "EdDSA"
                or header.get("typ") != "JWT"
                or not isinstance(header.get("kid"), str)
                or not header["kid"].strip()
            ):
                raise ValueError("Invalid protected header.")

            verification_key = self.public_keys.get(header["kid"])
            if verification_key is None:
                raise ValueError("Unknown signing key.")

            segments = token.split(".")
            if len(segments) != 3:
                raise ValueError("Invalid compact token.")

            payload = json.loads(
                jwt.utils.base64url_decode(segments[1]),
                object_pairs_hook=_reject_duplicate_json_pairs,
            )
            if not isinstance(payload, dict):
                raise ValueError("Invalid payload.")

            required_claims = {
                "iss",
                "aud",
                "sub",
                "iat",
                "nbf",
                "exp",
                "jti",
                "scope",
                "roles",
                "permission_version",
                "user_status",
                "token_type",
                "operation_id",
            }
            if not required_claims.issubset(payload):
                raise ValueError("Missing required claims.")

            unknown_claims = set(payload) - required_claims - ALLOWED_OPTIONAL_CLAIMS
            if unknown_claims:
                raise ValueError("Unknown claims.")

            claims = jwt.decode(
                token,
                verification_key,
                algorithms=["EdDSA"],
                issuer=self.config.rag_internal_auth_issuer,
                options={
                    "require": sorted(required_claims),
                    "verify_aud": False,
                    "verify_iss": True,
                    "verify_exp": True,
                    "verify_iat": True,
                },
                leeway=self.config.rag_internal_auth_clock_skew_seconds,
            )
            self._validate_claims(claims)

            return AuthenticatedInternalContext(
                issuer=claims["iss"],
                subject=claims["sub"],
                audience=claims["aud"],
                scopes=tuple(claims["scope"]),
                roles=tuple(claims["roles"]),
                permission_version=claims["permission_version"],
                jti=claims["jti"],
                operation_id=claims["operation_id"],
                context=claims.get("context", {}),
            )
        except AuthenticationUnavailableError:
            raise
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid internal credentials.",
            ) from exc

    def _validate_claims(self, claims: dict[str, Any]) -> None:
        if claims.get("token_type") != "knowledge":
            raise ValueError("Invalid token type.")
        if claims.get("user_status") != "active":
            raise ValueError("Inactive user status.")

        sub = claims.get("sub")
        if not isinstance(sub, str) or sub.strip() == "":
            raise ValueError("Invalid subject.")

        jti = claims.get("jti")
        if not isinstance(jti, str) or len(jti) < 22:
            raise ValueError("Invalid token identifier.")

        iat = claims.get("iat")
        nbf = claims.get("nbf")
        exp = claims.get("exp")
        if (
            not isinstance(iat, int)
            or isinstance(iat, bool)
            or not isinstance(nbf, int)
            or isinstance(nbf, bool)
            or not isinstance(exp, int)
            or isinstance(exp, bool)
            or not iat <= nbf < exp
        ):
            raise ValueError("Invalid token timestamps.")

        if iat > int(time.time()) + 60:
            raise ValueError("Token issued in the future.")

        scope = claims.get("scope")
        if (
            not isinstance(scope, list)
            or len(scope) != 1
            or any(not isinstance(item, str) for item in scope)
            or len(scope) != len(set(scope))
            or not set(scope).issubset(ALLOWED_SCOPES)
        ):
            raise ValueError("Invalid scopes.")

        audiences = {
            OPERATION_AUDIENCES[item]
            for item in scope
            if item in OPERATION_AUDIENCES
        }
        if len(audiences) != 1:
            raise ValueError("Inconsistent operation scopes.")

        if claims.get("aud") not in audiences:
            raise ValueError("Invalid operation audience.")

        roles = claims.get("roles")
        if (
            not isinstance(roles, list)
            or any(not isinstance(item, str) or not item for item in roles)
            or len(roles) != len(set(roles))
        ):
            raise ValueError("Invalid roles.")

        permission_version = claims.get("permission_version")
        if (
            not isinstance(permission_version, int)
            or isinstance(permission_version, bool)
            or permission_version <= 0
        ):
            raise ValueError("Invalid permission version.")

        operation_id = claims.get("operation_id")
        if (
            not isinstance(operation_id, str)
            or len(operation_id) < 8
        ):
            raise ValueError("Invalid operation identifier.")

        context = claims.get("context")
        if context is not None and not isinstance(context, dict):
            raise ValueError("Invalid operation context.")

        if "knowledge:file:read" in scope:
            required_context = {
                "organization_id",
                "document_id",
                "document_version_id",
                "operation_id",
                "expected_sha256",
                "expected_length",
                "correlation_id",
            }
            if set(context or {}) != required_context:
                raise ValueError("Incomplete file-read context.")

            if (
                not isinstance(context["expected_sha256"], str)
                or len(context["expected_sha256"]) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in context["expected_sha256"]
                )
                or not isinstance(context["expected_length"], int)
                or isinstance(context["expected_length"], bool)
                or context["expected_length"] <= 0
            ):
                raise ValueError("Invalid file identity.")
            self._validate_context_strings(
                context,
                required_context - {"expected_length"},
            )

        if "knowledge:generation:verify" in scope:
            required_context = {
                "organization_id",
                "generation_id",
                "document_id",
                "document_version_id",
                "operation_id",
                "correlation_id",
                "expected_sha256",
                "expected_length",
                "embedding_config_fingerprint",
                "chunking_config_fingerprint",
                "vector_config_fingerprint",
            }
            if set(context or {}) != required_context:
                raise ValueError("Incomplete generation authorization context.")

            self._validate_context_strings(
                context,
                required_context - {"expected_length"},
            )

            if (
                not isinstance(context["expected_sha256"], str)
                or len(context["expected_sha256"]) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in context["expected_sha256"]
                )
                or not isinstance(context["expected_length"], int)
                or isinstance(context["expected_length"], bool)
                or context["expected_length"] <= 0
            ):
                raise ValueError("Invalid generation authorization file identity.")

        if "knowledge:ingest:status" in scope:
            required_context = {
                "organization_id",
                "operation_id",
                "correlation_id",
            }
            if set(context or {}) != required_context:
                raise ValueError("Incomplete status context.")
            self._validate_context_strings(context, required_context)

        if "knowledge:index:execute" in scope:
            required_context = {
                "organization_id",
                "generation_id",
                "document_id",
                "document_version_id",
                "operation_id",
                "correlation_id",
                "expected_sha256",
                "expected_length",
                "embedding_config_fingerprint",
                "chunking_config_fingerprint",
                "vector_config_fingerprint",
                "outbox_event_id",
                "claim_owner",
                "fencing_token",
                "claim_attempt",
            }
            if set(context or {}) != required_context:
                raise ValueError("Incomplete index execution context.")
            self._validate_context_strings(
                context,
                required_context
                - {"expected_length", "fencing_token", "claim_attempt"},
            )
            self._validate_file_context(context)
            self._validate_claim_context(context)

        if "knowledge:indexing:result" in scope:
            required_context = {
                "organization_id",
                "generation_id",
                "collection_name",
                "document_id",
                "document_version_id",
                "operation_id",
                "correlation_id",
                "expected_sha256",
                "embedding_config_fingerprint",
                "chunker_config_fingerprint",
                "vector_config_fingerprint",
                "outbox_event_id",
                "claim_owner",
                "fencing_token",
                "claim_attempt",
            }
            if set(context or {}) != required_context:
                raise ValueError("Incomplete indexing result context.")
            self._validate_context_strings(
                context,
                required_context
                - {"fencing_token", "claim_attempt"},
            )
            if (
                len(context["expected_sha256"]) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in context["expected_sha256"]
                )
            ):
                raise ValueError("Invalid indexing result file identity.")
            self._validate_claim_context(context)

        if "knowledge:indexing:lifecycle" in scope:
            required_context = {
                "organization_id",
                "operation_id",
                "correlation_id",
                "execution_attempt_uuid",
                "outbox_event_id",
                "claim_owner",
                "fencing_token",
                "claim_attempt",
            }
            if set(context or {}) != required_context:
                raise ValueError(
                    "Incomplete execution lifecycle context."
                )
            if (
                context["operation_id"] != operation_id
                or not isinstance(context["execution_attempt_uuid"], str)
            ):
                raise ValueError(
                    "Execution lifecycle identity does not match the token."
                )
            try:
                attempt_uuid = UUID(context["execution_attempt_uuid"])
            except ValueError as exc:
                raise ValueError(
                    "Invalid execution-attempt identifier."
                ) from exc
            if str(attempt_uuid) != context["execution_attempt_uuid"]:
                raise ValueError("Invalid execution-attempt identifier.")
            self._validate_context_strings(
                context,
                required_context
                - {
                    "fencing_token",
                    "claim_attempt",
                },
            )
            self._validate_claim_context(context)

    @staticmethod
    def _validate_context_strings(
        context: dict[str, Any],
        fields: set[str],
    ) -> None:
        if any(
            not isinstance(context.get(field), str)
            or not context[field]
            for field in fields
        ):
            raise ValueError("Invalid operation context.")

    @staticmethod
    def _validate_file_context(context: dict[str, Any]) -> None:
        expected_length = context.get("expected_length")
        expected_hash = context.get("expected_sha256")
        if (
            not isinstance(expected_length, int)
            or isinstance(expected_length, bool)
            or expected_length <= 0
            or not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in expected_hash
            )
        ):
            raise ValueError("Invalid index execution file identity.")

    @staticmethod
    def _validate_claim_context(context: dict[str, Any]) -> None:
        event_id = context.get("outbox_event_id")
        claim_owner = context.get("claim_owner")
        fencing_token = context.get("fencing_token")
        claim_attempt = context.get("claim_attempt")
        try:
            parsed_event_id = UUID(event_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid P2 outbox event identifier.") from exc

        if (
            str(parsed_event_id) != event_id
            or not isinstance(claim_owner, str)
            or not claim_owner
            or len(claim_owner) > 191
            or not isinstance(fencing_token, int)
            or isinstance(fencing_token, bool)
            or fencing_token < 1
            or not isinstance(claim_attempt, int)
            or isinstance(claim_attempt, bool)
            or claim_attempt < 1
        ):
            raise ValueError("Invalid P2 claim context.")


authenticator = Ed25519InternalAuthenticator(settings)


def require_internal_identity(
    authorization: str | None = Header(default=None),
) -> AuthenticatedInternalContext:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid internal credentials.",
        )

    try:
        return authenticator.authenticate(authorization)
    except AuthenticationUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Internal authentication is unavailable.",
        ) from exc


internal_identity_dependency = Depends(require_internal_identity)


def require_internal_scope(required_scope: str):
    def dependency(
        identity: AuthenticatedInternalContext = internal_identity_dependency,
    ) -> AuthenticatedInternalContext:
        if required_scope not in identity.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="The internal credential lacks the required scope.",
            )
        return identity

    return dependency
