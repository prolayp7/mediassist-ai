from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

from app.core.config import Settings
from app.schemas.extraction import ExtractionResult
from app.services.extraction.docx_extractor import DocxExtractor
from app.services.extraction.exceptions import (
    InputTooLargeError,
    UnsupportedFormatError,
)
from app.services.extraction.markdown_extractor import MarkdownExtractor
from app.services.extraction.pdf_extractor import PdfExtractor
from app.services.extraction.text_extractor import TextExtractor


class ExtractionService:
    def __init__(self, config: Settings):
        self.config = config
        self.pdf_extractor = PdfExtractor(
            max_characters=config.extraction_max_characters,
            page_limit=config.extraction_pdf_page_limit,
        )
        self.docx_extractor = DocxExtractor(
            max_characters=config.extraction_max_characters
        )
        self.text_extractor = TextExtractor(
            allowed_encodings=config.extraction_allowed_text_encodings,
            max_characters=config.extraction_max_characters,
        )
        self.markdown_extractor = MarkdownExtractor(
            max_characters=config.extraction_max_characters
        )

    def extract(
        self,
        *,
        document_id: str,
        version_id: str,
        document_format: str,
        content: bytes,
    ) -> ExtractionResult:
        document_id = document_id.strip()
        version_id = version_id.strip()
        document_format = document_format.strip().lower()

        if not document_id or not version_id:
            raise ValueError("Document and version identifiers are required.")

        if len(content) > self.config.extraction_max_file_size_bytes:
            raise InputTooLargeError()

        normalized_format = {
            "pdf": "pdf",
            "docx": "docx",
            "txt": "txt",
            "text": "txt",
            "md": "md",
            "markdown": "md",
        }.get(document_format)

        if normalized_format is None:
            raise UnsupportedFormatError()

        temporary_path = self._write_temporary_file(
            normalized_format,
            content,
        )
        try:
            if normalized_format == "pdf":
                return self.pdf_extractor.extract(
                    document_id,
                    version_id,
                    content,
                )
            if normalized_format == "docx":
                return self.docx_extractor.extract(
                    document_id,
                    version_id,
                    content,
                )
            if normalized_format == "txt":
                return self.text_extractor.extract(
                    document_id,
                    version_id,
                    content,
                )
            return self.markdown_extractor.extract(
                document_id,
                version_id,
                content,
            )
        finally:
            self._cleanup_temporary_file(temporary_path)

    def _write_temporary_file(
        self,
        document_format: str,
        content: bytes,
    ) -> Path:
        temporary_directory = self.config.temporary_directory
        temporary_directory.mkdir(parents=True, exist_ok=True)

        temporary_path = temporary_directory / (
            f"{uuid4().hex}.{document_format}"
        )
        descriptor = os.open(
            temporary_path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o600,
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        return temporary_path

    def _cleanup_temporary_file(self, temporary_path: Path) -> None:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
