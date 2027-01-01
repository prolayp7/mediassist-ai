from __future__ import annotations


class ChunkingError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class InvalidChunkConfigurationError(ChunkingError):
    def __init__(self):
        super().__init__(
            "INVALID_CHUNK_CONFIGURATION",
            "Chunking configuration is invalid.",
        )


class EmptyChunkInputError(ChunkingError):
    def __init__(self):
        super().__init__(
            "EMPTY_CHUNK_INPUT",
            "The normalized document is empty.",
        )


class ChunkLimitError(ChunkingError):
    def __init__(self):
        super().__init__(
            "CHUNK_LIMIT_EXCEEDED",
            "The document exceeds configured chunking limits.",
        )
