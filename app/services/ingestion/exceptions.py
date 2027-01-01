from __future__ import annotations


class IngestionError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class InvalidIngestionRequestError(IngestionError):
    def __init__(self):
        super().__init__(
            "INVALID_INGESTION_REQUEST",
            "The document processing request is invalid.",
        )


class PipelineStageError(IngestionError):
    def __init__(self, stage: str, code: str):
        super().__init__(
            code,
            f"The document processing {stage} stage failed.",
        )
