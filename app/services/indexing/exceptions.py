from __future__ import annotations


class IndexingError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class IndexingConfigurationError(IndexingError):
    def __init__(self):
        super().__init__(
            "INDEXING_CONFIGURATION_INVALID",
            "Vector indexing configuration is invalid.",
        )


class IndexingValidationError(IndexingError):
    def __init__(self):
        super().__init__(
            "INDEXING_VALIDATION_FAILED",
            "Vector indexing validation failed.",
        )


class IndexingProviderError(IndexingError):
    def __init__(self):
        super().__init__(
            "INDEXING_PROVIDER_FAILED",
            "Vector indexing failed.",
        )
