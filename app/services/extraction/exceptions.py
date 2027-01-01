from __future__ import annotations


class ExtractionError(Exception):
    def __init__(self, code: str, message: str = "Document extraction failed."):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class UnsupportedFormatError(ExtractionError):
    def __init__(self):
        super().__init__(
            "UNSUPPORTED_FORMAT",
            "The requested document format is not supported.",
        )


class InputTooLargeError(ExtractionError):
    def __init__(self):
        super().__init__(
            "INPUT_TOO_LARGE",
            "The document exceeds the configured extraction limit.",
        )


class InvalidDocumentError(ExtractionError):
    def __init__(self):
        super().__init__(
            "INVALID_DOCUMENT",
            "The document structure is invalid or unreadable.",
        )


class EncryptedPdfError(ExtractionError):
    def __init__(self):
        super().__init__(
            "ENCRYPTED_PDF",
            "The PDF is encrypted and cannot be extracted.",
        )


class ExtractionLimitError(ExtractionError):
    def __init__(self):
        super().__init__(
            "EXTRACTION_LIMIT_EXCEEDED",
            "The document exceeds configured extraction limits.",
        )
