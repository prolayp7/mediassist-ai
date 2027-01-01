from __future__ import annotations


class NormalizationError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class NormalizedContentEmptyError(NormalizationError):
    def __init__(self):
        super().__init__(
            "EMPTY_NORMALIZED_CONTENT",
            "The normalized document content is empty.",
        )


class NormalizationLimitError(NormalizationError):
    def __init__(self):
        super().__init__(
            "NORMALIZATION_LIMIT_EXCEEDED",
            "The normalized document exceeds configured limits.",
        )
