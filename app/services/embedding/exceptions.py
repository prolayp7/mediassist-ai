from __future__ import annotations


class EmbeddingError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class EmbeddingConfigurationError(EmbeddingError):
    def __init__(self):
        super().__init__(
            "EMBEDDING_CONFIGURATION_INVALID",
            "Embedding provider configuration is invalid.",
        )


class EmbeddingPrivacyGateError(EmbeddingError):
    def __init__(self):
        super().__init__(
            "EMBEDDING_TRANSMISSION_DISABLED",
            "External embedding transmission is disabled.",
        )


class EmbeddingProviderError(EmbeddingError):
    def __init__(self):
        super().__init__(
            "EMBEDDING_PROVIDER_ERROR",
            "The embedding provider request failed.",
        )


class EmbeddingResponseError(EmbeddingError):
    def __init__(self):
        super().__init__(
            "EMBEDDING_RESPONSE_INVALID",
            "The embedding provider response is invalid.",
        )
