from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.schemas.extraction import ExtractionBlock, ExtractionResult
from app.services.extraction.exceptions import (
    EncryptedPdfError,
    ExtractionLimitError,
    InvalidDocumentError,
)


EXTRACTOR_NAME = "pypdf"
EXTRACTOR_VERSION = "6.x"


class PdfExtractor:
    def __init__(
        self,
        max_characters: int,
        page_limit: int,
    ):
        self.max_characters = max_characters
        self.page_limit = page_limit

    def extract(
        self,
        document_id: str,
        version_id: str,
        content: bytes,
    ) -> ExtractionResult:
        try:
            reader = PdfReader(BytesIO(content), strict=True)
        except PdfReadError as exc:
            raise InvalidDocumentError() from exc
        except Exception as exc:
            raise InvalidDocumentError() from exc

        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
                if decrypted == 0:
                    raise EncryptedPdfError()
            except EncryptedPdfError:
                raise
            except Exception as exc:
                raise EncryptedPdfError() from exc

        page_count = len(reader.pages)
        if page_count > self.page_limit:
            raise ExtractionLimitError()

        blocks: list[ExtractionBlock] = []
        warnings: list[str] = []
        total_characters = 0

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                raise InvalidDocumentError() from exc

            text = text.strip()
            total_characters += len(text)
            if total_characters > self.max_characters:
                raise ExtractionLimitError()

            if text:
                blocks.append(
                    ExtractionBlock(
                        block_type="pdf_page",
                        text=text,
                        page_number=page_number,
                        metadata={"page_number": page_number},
                    )
                )

        extracted_text = "\n\n".join(
            block.text for block in blocks
        )
        ocr_required = not extracted_text.strip()

        if ocr_required:
            warnings.append("NO_TEXT_LAYER")
            status = "textless"
        elif len(blocks) < page_count:
            warnings.append("SOME_PAGES_HAVE_NO_TEXT")
            status = "completed_with_warnings"
        else:
            status = "success"

        return ExtractionResult(
            document_id=document_id,
            version_id=version_id,
            detected_format="pdf",
            extraction_status=status,
            extracted_text=extracted_text,
            structured_blocks=blocks,
            character_count=len(extracted_text),
            warnings=warnings,
            ocr_required=ocr_required,
            extractor_name=EXTRACTOR_NAME,
            extractor_version=EXTRACTOR_VERSION,
        )
