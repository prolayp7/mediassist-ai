from __future__ import annotations

from io import BytesIO

from docx import Document
from docx.document import Document as DocumentType
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.schemas.extraction import ExtractionBlock, ExtractionResult
from app.services.extraction.exceptions import (
    ExtractionLimitError,
    InvalidDocumentError,
)


EXTRACTOR_NAME = "python-docx"
EXTRACTOR_VERSION = "1.x"


class DocxExtractor:
    def __init__(self, max_characters: int):
        self.max_characters = max_characters

    def extract(
        self,
        document_id: str,
        version_id: str,
        content: bytes,
    ) -> ExtractionResult:
        try:
            document: DocumentType = Document(BytesIO(content))
        except Exception as exc:
            raise InvalidDocumentError() from exc

        blocks: list[ExtractionBlock] = []
        section = "body"

        for element in document.element.body.iterchildren():
            if isinstance(element, CT_P):
                paragraph = Paragraph(element, document)
                text = paragraph.text.strip()
                if not text:
                    continue

                style_name = paragraph.style.name if paragraph.style else ""
                block_type = (
                    "heading"
                    if style_name.startswith("Heading")
                    else "paragraph"
                )
                if block_type == "heading":
                    section = text

                blocks.append(
                    ExtractionBlock(
                        block_type=block_type,
                        text=text,
                        section=section,
                        metadata={"style": style_name},
                    )
                )
            elif isinstance(element, CT_Tbl):
                table = Table(element, document)
                rows = []
                for table_row in table.rows:
                    row = [
                        cell.text.replace("\r", "\n").strip()
                        for cell in table_row.cells
                    ]
                    rows.append(row)

                text = "\n".join(
                    " | ".join(row)
                    for row in rows
                )
                blocks.append(
                    ExtractionBlock(
                        block_type="table",
                        text=text,
                        section=section,
                        metadata={"rows": rows},
                    )
                )

        extracted_text = "\n\n".join(
            block.text for block in blocks
        )
        if len(extracted_text) > self.max_characters:
            raise ExtractionLimitError()

        status = "success" if extracted_text.strip() else "empty"
        warnings = [] if extracted_text.strip() else ["EMPTY_DOCUMENT"]

        return ExtractionResult(
            document_id=document_id,
            version_id=version_id,
            detected_format="docx",
            extraction_status=status,
            extracted_text=extracted_text,
            structured_blocks=blocks,
            character_count=len(extracted_text),
            warnings=warnings,
            ocr_required=False,
            extractor_name=EXTRACTOR_NAME,
            extractor_version=EXTRACTOR_VERSION,
        )
