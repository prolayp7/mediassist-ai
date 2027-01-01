from __future__ import annotations

from markdown_it import MarkdownIt

from app.schemas.extraction import ExtractionBlock, ExtractionResult
from app.services.extraction.exceptions import (
    ExtractionLimitError,
    InvalidDocumentError,
)


EXTRACTOR_NAME = "markdown-it-py"
EXTRACTOR_VERSION = "4.x"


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
            return ExtractionResult(
                document_id=document_id,
                version_id=version_id,
                detected_format="md",
                extraction_status="empty",
                extracted_text="",
                structured_blocks=[],
                character_count=0,
                warnings=["EMPTY_DOCUMENT"],
                ocr_required=False,
                extractor_name=EXTRACTOR_NAME,
                extractor_version=EXTRACTOR_VERSION,
            )

        if len(source) > self.max_characters:
            raise ExtractionLimitError()

        tokens = self.parser.parse(source)
        blocks: list[ExtractionBlock] = []
        active_heading: str | None = None
        text_buffer: list[str] = []
        link_buffer: list[dict[str, str]] = []
        list_items: list[str] = []
        list_links: list[dict[str, str]] = []
        block_type = "paragraph"
        in_heading = False
        in_list_item = False

        def inline_details(token) -> tuple[str, list[dict[str, str]]]:
            text_parts: list[str] = []
            links: list[dict[str, str]] = []
            active_link: str | None = None
            link_text: list[str] = []

            for child in token.children or []:
                if child.type == "link_open":
                    active_link = str(child.attrGet("href") or "")
                    link_text = []
                elif child.type == "link_close":
                    label = "".join(link_text).strip()
                    if label:
                        text_parts.append(label)
                        links.append({
                            "text": label,
                            "target": active_link or "",
                        })
                    active_link = None
                    link_text = []
                elif child.type == "image":
                    label = str(child.attrGet("alt") or child.content or "")
                    target = str(child.attrGet("src") or "")
                    text_parts.append(label)
                    if label:
                        links.append({"text": label, "target": target})
                elif child.type in {"text", "code_inline"}:
                    if active_link is None:
                        text_parts.append(child.content)
                    else:
                        link_text.append(child.content)
                elif child.type in {"softbreak", "hardbreak"}:
                    if active_link is None:
                        text_parts.append("\n")
                    else:
                        link_text.append("\n")

            return "".join(text_parts).strip(), links

        def flush_paragraph() -> None:
            nonlocal text_buffer, link_buffer
            text = "".join(text_buffer).strip()
            if text:
                blocks.append(
                    ExtractionBlock(
                        block_type=block_type,
                        text=text,
                        section=active_heading,
                        metadata={"links": link_buffer} if link_buffer else {},
                    )
                )
            text_buffer = []
            link_buffer = []

        def flush_list() -> None:
            nonlocal list_items, list_links
            if not list_items:
                return
            blocks.append(
                ExtractionBlock(
                    block_type="list",
                    text="\n".join(f"- {item}" for item in list_items),
                    section=active_heading,
                    metadata={"links": list_links} if list_links else {},
                )
            )
            list_items = []
            list_links = []

        for token in tokens:
            if token.type == "heading_open":
                flush_list()
                block_type = "heading"
                in_heading = True
                text_buffer = []
                link_buffer = []
            elif token.type == "inline" and in_heading:
                text, links = inline_details(token)
                text_buffer.append(text)
                link_buffer.extend(links)
            elif token.type == "heading_close":
                flush_paragraph()
                if blocks:
                    active_heading = blocks[-1].text
                    blocks[-1].section = active_heading
                in_heading = False
                block_type = "paragraph"
            elif token.type == "paragraph_open":
                block_type = "paragraph"
                text_buffer = []
                link_buffer = []
            elif token.type == "inline" and in_list_item:
                text, links = inline_details(token)
                text_buffer.append(text)
                link_buffer.extend(links)
            elif token.type == "inline":
                text, links = inline_details(token)
                text_buffer.append(text)
                link_buffer.extend(links)
            elif token.type == "paragraph_close":
                if in_list_item:
                    item = "".join(text_buffer).strip()
                    if item:
                        list_items.append(item)
                        list_links.extend(link_buffer)
                    text_buffer = []
                    link_buffer = []
                else:
                    flush_paragraph()
            elif token.type == "list_item_open":
                in_list_item = True
                text_buffer = []
                link_buffer = []
            elif token.type == "list_item_close":
                in_list_item = False
            elif token.type == "bullet_list_close":
                flush_list()
            elif token.type == "ordered_list_close":
                flush_list()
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

        extracted_text = "\n\n".join(block.text for block in blocks)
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
