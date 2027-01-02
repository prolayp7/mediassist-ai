from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "MediAssist RAG AI Service"
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8002, ge=1, le=65535)
    app_request_timeout_seconds: float = Field(default=30.0, gt=0)
    app_max_request_size_bytes: int = Field(default=26_214_400, gt=0)
    app_log_level: str = "INFO"
    app_temp_storage_directory: str = "/tmp/mediassist-rag"
    app_processing_limits_json: str = '{"max_documents_per_batch":10,"max_concurrent_jobs":1}'

    extraction_max_file_size_bytes: int = Field(default=20_971_520, gt=0)
    extraction_max_characters: int = Field(default=2_000_000, gt=0)
    extraction_pdf_page_limit: int = Field(default=500, gt=0)
    extraction_processing_timeout_seconds: float = Field(default=30.0, gt=0)
    extraction_allowed_text_encodings: list[str] = Field(
        default_factory=lambda: ["UTF-8", "UTF-16", "UTF-32"]
    )
    normalization_max_characters: int = Field(default=2_000_000, gt=0)
    normalization_max_blocks: int = Field(default=100_000, gt=0)
    normalization_unicode_form: str = "NFC"
    chunk_target_tokens: int = Field(default=500, gt=0)
    chunk_max_tokens: int = Field(default=700, gt=0)
    chunk_overlap_tokens: int = Field(default=75, ge=0)
    chunk_max_input_tokens: int = Field(default=2_000_000, gt=0)
    chunk_max_chunks: int = Field(default=100_000, gt=0)
    chunk_tokenizer_name: str = "fallback-whitespace-v1"
    chunk_tokenizer_version: str = "1"
    chunk_use_embedding_tokenizer: bool = False

    gemini_api_key: str = Field(default="", repr=False)
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dimensions: int = Field(default=768, gt=0)
    gemini_embedding_task_type: str = "RETRIEVAL_DOCUMENT"
    gemini_embedding_batch_size: int = Field(default=100, gt=0)
    gemini_embedding_max_input_tokens: int = Field(default=2048, gt=0)
    gemini_embedding_timeout_seconds: float = Field(default=30.0, gt=0)
    gemini_embedding_max_retries: int = Field(default=3, ge=0)
    gemini_embedding_retry_base_seconds: float = Field(default=1.0, gt=0)
    gemini_embedding_transmission_enabled: bool = False
    embedding_batch_max_chunks: int = Field(default=100, gt=0)
    embedding_batch_max_input_tokens: int = Field(default=8192, gt=0)
    embedding_batch_max_single_chunk_tokens: int = Field(default=2048, gt=0)
    embedding_batch_delay_seconds: float = Field(default=0.0, ge=0)

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str = Field(default="", repr=False)
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0)
    qdrant_required: bool = False
    qdrant_tls_verify: bool = True
    qdrant_tenant_id: str = "mediassist"
    qdrant_index_batch_size: int = Field(default=100, gt=0)
    qdrant_index_max_retries: int = Field(default=3, ge=0)
    qdrant_index_retry_base_seconds: float = Field(default=1.0, gt=0)

    @field_validator("qdrant_url")
    @classmethod
    def validate_qdrant_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("Qdrant URL must use HTTP or HTTPS.")
        return normalized

    @field_validator("qdrant_tenant_id")
    @classmethod
    def validate_qdrant_tenant_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Qdrant tenant identifier is required.")
        return normalized

    @field_validator("gemini_embedding_dimensions")
    @classmethod
    def validate_embedding_dimensions(cls, value: int) -> int:
        if value not in {128, 256, 512, 768, 1536, 3072}:
            raise ValueError(
                "Gemini embedding dimensions must be an explicitly supported value."
            )
        return value

    @field_validator("gemini_embedding_task_type")
    @classmethod
    def validate_embedding_task_type(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in {
            "RETRIEVAL_DOCUMENT",
            "RETRIEVAL_QUERY",
            "SEMANTIC_SIMILARITY",
            "CLASSIFICATION",
            "CLUSTERING",
            "QUESTION_ANSWERING",
            "FACT_VERIFICATION",
            "CODE_RETRIEVAL_QUERY",
        }:
            raise ValueError("Unsupported Gemini embedding task type.")
        return normalized

    @property
    def gemini_embedding_is_configured(self) -> bool:
        return bool(self.gemini_api_key.strip())

    @property
    def gemini_embedding_is_enabled(self) -> bool:
        return (
            self.gemini_embedding_transmission_enabled
            and self.gemini_embedding_is_configured
        )

    def validate_chunking_configuration(self) -> None:
        if self.chunk_target_tokens > self.chunk_max_tokens:
            raise ValueError(
                "Target chunk tokens cannot exceed maximum chunk tokens."
            )
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError(
                "Overlap tokens cannot exceed or equal maximum chunk tokens."
            )

    rag_internal_auth_issuer: str = ""
    rag_internal_auth_audience: str = ""
    rag_internal_auth_public_key: str = ""
    rag_internal_auth_public_keys_json: str = "[]"
    rag_internal_auth_clock_skew_seconds: int = Field(default=60, ge=0)
    rag_internal_auth_replay_enabled: bool = False

    @field_validator("mediassist_php_base_url")
    @classmethod
    def validate_php_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("PHP base URL must use HTTP or HTTPS.")
        return normalized
    mediassist_php_base_url: str = "http://127.0.0.1:8080"
    mediassist_php_request_timeout_seconds: float = Field(default=30.0, gt=0)
    mediassist_php_tls_verify: bool = True
    rag_ai_execution_timeout_seconds: float = Field(
        default=180.0,
        gt=0,
        le=180.0,
    )
    rag_ai_execution_safety_margin_seconds: float = Field(
        default=30.0,
        gt=0,
        le=60.0,
    )
    rag_ai_request_timeout_seconds: float = Field(
        default=240.0,
        gt=0,
        le=270.0,
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @model_validator(mode="after")
    def validate_indexing_execution_budget(self) -> "Settings":
        p2_default_lease_seconds = 300.0
        if (
            self.rag_ai_execution_timeout_seconds
            < self.mediassist_php_request_timeout_seconds
            + self.rag_ai_execution_safety_margin_seconds
        ):
            raise ValueError(
                "The indexing deadline must reserve the PHP result timeout and safety margin."
            )
        if (
            self.rag_ai_execution_timeout_seconds
            + self.rag_ai_execution_safety_margin_seconds
            > self.rag_ai_request_timeout_seconds
        ):
            raise ValueError(
                "The PHP request timeout must cover the indexing deadline and safety margin."
            )
        if (
            self.rag_ai_request_timeout_seconds
            + self.rag_ai_execution_safety_margin_seconds
            > p2_default_lease_seconds
        ):
            raise ValueError(
                "The PHP request timeout and safety margin exceed the default P2 lease."
            )
        return self

    @field_validator("app_env")
    @classmethod
    def validate_environment(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"development", "test", "staging", "production"}:
            raise ValueError("Unsupported application environment.")
        return normalized

    @field_validator("app_log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Unsupported logging level.")
        return normalized

    @field_validator("rag_internal_auth_public_key")
    @classmethod
    def normalize_public_key(cls, value: str) -> str:
        return value.strip().replace("\\n", "\n")

    @property
    def processing_limits(self) -> dict[str, Any]:
        try:
            parsed = json.loads(self.app_processing_limits_json)
        except json.JSONDecodeError as exc:
            raise ValueError("Processing limits must be valid JSON.") from exc

        if not isinstance(parsed, dict):
            raise ValueError("Processing limits must be a JSON object.")

        required = {"max_documents_per_batch", "max_concurrent_jobs"}
        if not required.issubset(parsed):
            raise ValueError("Processing limits are incomplete.")

        for name in required:
            value = parsed[name]
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"Processing limit {name} must be positive.")

        return parsed

    @property
    def temporary_directory(self) -> Path:
        return Path(self.app_temp_storage_directory).expanduser().resolve()

    @property
    def internal_auth_is_configured(self) -> bool:
        return bool(
            self.rag_internal_auth_issuer.strip()
            and self.rag_internal_auth_audience.strip()
            and self.rag_internal_auth_public_key.strip()
        )

    @property
    def production_security_is_valid(self) -> bool:
        if self.app_env != "production":
            return True
        return self.internal_auth_is_configured


settings = Settings()
