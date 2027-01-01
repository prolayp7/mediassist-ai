from __future__ import annotations

from markdown_it import MarkdownIt

from app.schemas.extraction import ExtractionBlock, ExtractionResult
from app.services.extraction.exceptions import (
    ExtractionLimitError,
    InvalidDocumentError,
)


EXTRACTOR_NAME = "markdown-it-py"
EXTRACTOR_VERSION = "3.x"


class MarkdownExtractor:
    def __init__(self, max_characters: int):
        self.max_characters = max_characters
        self.parser = MarkdownIt("commonmark")

    def extract(
        self,
        document_id: str,
        version_id: str,
        content: bytes,
    ) -> ExtractionResult:
        try:
            source = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidDocumentError() from exc

        if not source.strip():
            raise InvalidDocumentError()

        if len(source) > self.max_characters:
            raise ExtractionLimitError()

        tokens = self.parser.parse(source)
        blocks: list[ExtractionBlock] = []
        active_heading: str | None = None
        paragraph_parts: list[str] = []
        list_items: list[str] = []

        def flush_paragraph() -> None:
            nonlocal paragraph_parts
            if not paragraph_parts:
                return
            text = " ".join(paragraph_parts).strip()
            blocks.append(
                ExtractionBlock(
                    block_type="paragraph",
                    text=text,
                    section=active_heading,
                )
            )
            paragraph_parts = []

        def flush_list() -> None:
            nonlocal list_items
            if not list_items:
                return
            blocks.append(
                ExtractionBlock(
                    block_type="list",
                    text="\n".join(f"- {item}" for item in list_items),
                    section=active_heading,
                )
            )
            list_items = []

        for token in tokens:
            if token.type == "heading_open":
                flush_paragraph()
                flush_list()
            elif token.type == "inline" and token.level == 1:
                text = token.content.strip()
                if text:
                    paragraph_parts.append(text)
            elif token.type == "heading_close":
                if paragraph_parts:
                    active_heading = " ".join(paragraph_parts).strip()
                    blocks.append(
                        ExtractionBlock(
                            block_type="heading",
                            text=active_heading,
                            section=active_heading,
                        )
                    )
                    paragraph_parts = []
            elif token.type == "paragraph_close":
                flush_paragraph()
            elif token.type == "bullet_list_close":
                flush_list()
            elif token.type == "list_item_open":
                flush_list()
            elif token.type == "inline" and token.level == 2:
                text = token.content.strip()
                if text:
                    list_items.append(text)
            elif token.type == "fence":
                flush_paragraph()
                flush_list()
                blocks.append(
                    ExtractionBlock(
                        block_type="code_block",
                        text=token.content.rstrip("\n"),
                        section=active_heading,
                        metadata={"language": token.info.strip() or None},
                    )
                )
            elif token.type == "code_block":
                flush_paragraph()
                flush_list()
                blocks.append(
                    ExtractionBlock(
                        block_type="code_block",
                        text=token.content.rstrip("\n"),
                        section=active_heading,
                        metadata={"language": None},
                    )
                )
            elif token.type in {"html_block", "html_inline"}:
                flush_paragraph()
                blocks.append(
                    ExtractionBlock(
                        block_type="raw_html",
                        text=token.content,
                        section=active_heading,
                        metadata={"executed": False},
                    )
                )

        flush_paragraph()
        flush_list()

        extracted_text = "\n\n".join(
            block.text for block in blocks
        )
        if len(extracted_text) > self.max_characters:
            raise ExtractionLimitError()

        return ExtractionResult(
            document_id=document_id,
            version_id=version_id,
            detected_format="md",
            extraction_status="success",
            extracted_text=extracted_text,
            structured_blocks=blocks,
            character_count=len(extracted_text),
            warnings=[],
            ocr_required=False,
            extractor_name=EXTRACTOR_NAME,
            extractor_version=EXTRACTOR_VERSION,
        )
