from __future__ import annotations

from app.schemas.extraction import ExtractionBlock, ExtractionResult
from app.services.extraction.exceptions import (
    ExtractionLimitError,
    InvalidDocumentError,
)


EXTRACTOR_NAME = "python-text"
EXTRACTOR_VERSION = "1"


class TextExtractor:
    def __init__(
        self,
        allowed_encodings: list[str],
        max_characters: int,
    ):
        self.allowed_encodings = [
            encoding.upper()
            for encoding in allowed_encodings
        ]
        self.max_characters = max_characters

    def extract(
        self,
        document_id: str,
        version_id: str,
        content: bytes,
    ) -> ExtractionResult:
        if not content:
            return ExtractionResult(
                document_id=document_id,
                version_id=version_id,
                detected_format="txt",
                extraction_status="empty",
                extracted_text="",
                structured_blocks=[],
                character_count=0,
                warnings=["EMPTY_DOCUMENT"],
                ocr_required=False,
                extractor_name=EXTRACTOR_NAME,
                extractor_version=EXTRACTOR_VERSION,
            )

        encoding = self._detect_encoding(content)
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError as exc:
            raise InvalidDocumentError() from exc

        if not text.strip():
            return ExtractionResult(
                document_id=document_id,
                version_id=version_id,
                detected_format="txt",
                extraction_status="empty",
                extracted_text="",
                structured_blocks=[],
                character_count=0,
                warnings=["EMPTY_DOCUMENT"],
                ocr_required=False,
                extractor_name=EXTRACTOR_NAME,
                extractor_version=EXTRACTOR_VERSION,
            )

        if len(text) > self.max_characters:
            raise ExtractionLimitError()

        paragraphs = [
            paragraph.strip()
            for paragraph in text.replace("\r\n", "\n")
            .replace("\r", "\n")
            .split("\n\n")
            if paragraph.strip()
        ]
        blocks = [
            ExtractionBlock(
                block_type="paragraph",
                text=paragraph,
                metadata={
                    "line_number": text[: text.find(paragraph)].count("\n") + 1
                },
            )
            for paragraph in paragraphs
        ]

        return ExtractionResult(
            document_id=document_id,
            version_id=version_id,
            detected_format="txt",
            extraction_status="success",
            extracted_text=text,
            structured_blocks=blocks,
            character_count=len(text),
            warnings=[],
            ocr_required=False,
            extractor_name=EXTRACTOR_NAME,
            extractor_version=EXTRACTOR_VERSION,
        )

    def _detect_encoding(self, content: bytes) -> str:
        if content.startswith(b"\x00\x00\xfe\xff") or content.startswith(
            b"\xff\xfe\x00\x00"
        ):
            if "UTF-32" not in self.allowed_encodings:
                raise InvalidDocumentError()
            return "utf-32"

        if content.startswith(b"\xff\xfe") or content.startswith(b"\xfe\xff"):
            if "UTF-16" not in self.allowed_encodings:
                raise InvalidDocumentError()
            return "utf-16"

        if content.startswith(b"\xef\xbb\xbf"):
            if "UTF-8" not in self.allowed_encodings:
                raise InvalidDocumentError()
            return "utf-8-sig"

        if "UTF-8" not in self.allowed_encodings:
            raise InvalidDocumentError()
        return "utf-8"
