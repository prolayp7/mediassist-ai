from __future__ import annotations


class QdrantError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class QdrantConfigurationError(QdrantError):
    def __init__(self):
        super().__init__(
            "QDRANT_CONFIGURATION_INVALID",
            "Qdrant configuration is invalid.",
        )


class QdrantConnectionError(QdrantError):
    def __init__(self):
        super().__init__(
            "QDRANT_UNAVAILABLE",
            "Qdrant is unavailable.",
        )


class QdrantCollectionIncompatibleError(QdrantError):
    def __init__(self):
        super().__init__(
            "QDRANT_COLLECTION_INCOMPATIBLE",
            "The existing Qdrant collection is incompatible.",
        )
