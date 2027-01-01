from __future__ import annotations

import re
import unicodedata

from app.core.config import Settings
from app.schemas.extraction import ExtractionResult
from app.schemas.normalization import NormalizationResult, NormalizedBlock
from app.services.normalization.exceptions import (
    NormalizationLimitError,
    NormalizedContentEmptyError,
)


NORMALIZER_NAME = "mediassist-deterministic-normalizer"
NORMALIZER_VERSION = "1.0"

CONTROL_CHARACTERS = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]"
)
HORIZONTAL_WHITESPACE = re.compile(r"[^\S\r\n]+")
EXCESSIVE_BLANK_LINES = re.compile(r"\n{3,}")


class TextNormalizer:
    def __init__(self, config: Settings):
        self.config = config
        self.unicode_form = config.normalization_unicode_form.upper()
        if self.unicode_form not in {"NFC", "NFD", "NFKC", "NFKD"}:
            raise ValueError("Unsupported Unicode normalization form.")

    def normalize(self, extraction: ExtractionResult) -> NormalizationResult:
        warnings: list[str] = []
        normalized_blocks: list[NormalizedBlock] = []

        for source_index, source_block in enumerate(
            extraction.structured_blocks
        ):
            normalized_text = self._normalize_text(
                source_block.text,
                source_block.block_type,
            )

            if not normalized_text:
                warnings.append("EMPTY_BLOCK_REMOVED")
                continue

            normalized_blocks.append(
                NormalizedBlock(
                    block_type=source_block.block_type,
                    text=normalized_text,
                    page_number=source_block.page_number,
                    section=source_block.section,
                    metadata=dict(source_block.metadata),
                    source_block_index=source_index,
                    source_block_type=source_block.block_type,
                    source_page_number=source_block.page_number,
                )
            )

        if len(normalized_blocks) > self.config.normalization_max_blocks:
            raise NormalizationLimitError()

        normalized_text = "\n\n".join(
            block.text for block in normalized_blocks
        )

        if len(normalized_text) > self.config.normalization_max_characters:
            raise NormalizationLimitError()

        if not normalized_text.strip():
            raise NormalizedContentEmptyError()

        status = (
            "completed_with_warnings"
            if warnings
            else "success"
        )

        return NormalizationResult(
            document_id=extraction.document_id,
            version_id=extraction.version_id,
            normalization_status=status,
            normalized_text=normalized_text,
            structured_normalized_blocks=normalized_blocks,
            original_extraction=extraction,
            character_count=len(normalized_text),
            block_count=len(normalized_blocks),
            normalization_warnings=sorted(set(warnings)),
            normalizer_name=NORMALIZER_NAME,
            normalizer_version=NORMALIZER_VERSION,
            metadata={
                "unicode_form": self.unicode_form,
                "source_extraction_status": extraction.extraction_status,
            },
        )

    def _normalize_text(
        self,
        text: str,
        block_type: str,
    ) -> str:
        text = unicodedata.normalize(self.unicode_form, text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = CONTROL_CHARACTERS.sub("", text)

        if block_type in {"code_block", "table"}:
            text = re.sub(r"[^\S\r\n]+", " ", text)
        else:
            text = HORIZONTAL_WHITESPACE.sub(" ", text)

        text = EXCESSIVE_BLANK_LINES.sub("\n\n", text)

        lines = [
            line.rstrip()
            for line in text.split("\n")
        ]
        text = "\n".join(lines).strip()

        if block_type == "list":
            text = self._normalize_list(text)
        elif block_type in {"heading", "paragraph", "pdf_page", "line"}:
            text = self._normalize_sentence_boundaries(text)

        return text

    def _normalize_list(self, text: str) -> str:
        lines = text.split("\n")
        normalized: list[str] = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if re.match(r"^(?:[-*+]|\d+[.)])\s+", stripped):
                normalized.append(stripped)
            elif normalized:
                normalized.append(stripped)
            else:
                normalized.append(stripped)

        return "\n".join(normalized)

    def _normalize_sentence_boundaries(self, text: str) -> str:
        return re.sub(r"[ \t]{2,}", " ", text)

