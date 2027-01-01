from __future__ import annotations

import hashlib
import re

from app.core.config import Settings
from app.schemas.chunking import ChunkOverlap, ChunkingResult, DocumentChunk
from app.schemas.normalization import NormalizationResult, NormalizedBlock
from app.services.chunking.exceptions import (
    ChunkLimitError,
    EmptyChunkInputError,
    InvalidChunkConfigurationError,
)
from app.services.chunking.token_counter import (
    TokenCounter,
    WhitespaceFallbackTokenCounter,
)


CHUNKER_NAME = "mediassist-structure-chunker"
CHUNKER_VERSION = "1.0"


class StructureAwareChunker:
    def __init__(
        self,
        config: Settings,
        token_counter: TokenCounter | None = None,
    ):
        self.config = config
        self.token_counter = token_counter or WhitespaceFallbackTokenCounter()

        if (
            config.chunk_target_tokens <= 0
            or config.chunk_max_tokens <= 0
            or config.chunk_overlap_tokens < 0
            or config.chunk_overlap_tokens >= config.chunk_max_tokens
            or config.chunk_target_tokens > config.chunk_max_tokens
        ):
            raise InvalidChunkConfigurationError()

    def chunk(
        self,
        normalized: NormalizationResult,
    ) -> ChunkingResult:
        if not normalized.normalized_text.strip():
            raise EmptyChunkInputError()

        input_tokens = self.token_counter.count(
            normalized.normalized_text
        )
        if input_tokens > self.config.chunk_max_input_tokens:
            raise ChunkLimitError()

        units = self._build_units(normalized.structured_normalized_blocks)
        pending: list[dict] = []

        for unit in units:
            unit_tokens = self.token_counter.count(unit["text"])
            if unit_tokens > self.config.chunk_max_tokens:
                pending.extend(self._split_large_unit(unit))
            else:
                pending.append(unit)

        chunks = self._pack_units(pending)

        if len(chunks) > self.config.chunk_max_chunks:
            raise ChunkLimitError()

        chunk_objects: list[DocumentChunk] = []
        for sequence, chunk in enumerate(chunks):
            chunk_id = self._deterministic_chunk_id(
                normalized.document_id,
                normalized.version_id,
                sequence,
            )
            chunk_objects.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=normalized.document_id,
                    document_version_id=normalized.version_id,
                    sequence_number=sequence,
                    chunk_text=chunk["text"],
                    token_count=self.token_counter.count(chunk["text"]),
                    source_block_ids=chunk["source_block_ids"],
                    page_numbers=sorted(set(chunk["page_numbers"])),
                    section=chunk["section"],
                    heading_hierarchy=chunk["heading_hierarchy"],
                    start_source_offset=None,
                    end_source_offset=None,
                    previous_chunk_id=None,
                    next_chunk_id=None,
                    overlap=ChunkOverlap(),
                    chunker_name=CHUNKER_NAME,
                    chunker_version=CHUNKER_VERSION,
                    tokenizer_name=self.config.chunk_tokenizer_name,
                    tokenizer_version=self.config.chunk_tokenizer_version,
                    metadata={
                        "source_format": normalized.original_extraction.detected_format,
                        "normalizer_name": normalized.normalizer_name,
                        "normalizer_version": normalized.normalizer_version,
                    },
                )
            )

        for index, chunk in enumerate(chunk_objects):
            if index > 0:
                chunk.previous_chunk_id = chunk_objects[index - 1].chunk_id
            if index + 1 < len(chunk_objects):
                chunk.next_chunk_id = chunk_objects[index + 1].chunk_id

        self._apply_overlap(chunk_objects)

        return ChunkingResult(
            document_id=normalized.document_id,
            document_version_id=normalized.version_id,
            chunks=chunk_objects,
            chunk_count=len(chunk_objects),
            chunker_name=CHUNKER_NAME,
            chunker_version=CHUNKER_VERSION,
            tokenizer_name=self.config.chunk_tokenizer_name,
            tokenizer_version=self.config.chunk_tokenizer_version,
            warnings=[],
            normalized_input=normalized,
        )

    def _build_units(
        self,
        blocks: list[NormalizedBlock],
    ) -> list[dict]:
        units: list[dict] = []
        heading_stack: list[str] = []

        for block in blocks:
            block_type = block.block_type
            if block_type == "heading":
                heading_stack = self._update_heading_stack(
                    heading_stack,
                    block.text,
                )

            units.append({
                "text": block.text,
                "source_block_ids": [block.source_block_index],
                "page_numbers": (
                    [block.page_number]
                    if block.page_number is not None
                    else []
                ),
                "section": block.section,
                "heading_hierarchy": list(heading_stack),
                "block_type": block_type,
                "start_source_offset": None,
                "end_source_offset": None,
            })

        return units

    def _split_large_unit(self, unit: dict) -> list[dict]:
        text = unit["text"]
        sentences = re.split(r"(?<=[.!?])\s+", text)
        segments: list[str] = []
        current = ""

        for sentence in sentences:
            candidate = sentence if not current else current + " " + sentence
            if (
                current
                and self.token_counter.count(candidate)
                > self.config.chunk_max_tokens
            ):
                segments.append(current)
                current = sentence
            else:
                current = candidate

        if current:
            segments.append(current)

        if all(
            self.token_counter.count(segment)
            <= self.config.chunk_max_tokens
            for segment in segments
        ):
            return [
                {
                    **unit,
                    "text": segment,
                }
                for segment in segments
            ]

        return [
            {
                **unit,
                "text": token_segment,
            }
            for token_segment in self._split_token_fallback(text)
        ]

    def _split_token_fallback(self, text: str) -> list[str]:
        tokens = self.token_counter.split(text)
        segments: list[str] = []

        for index in range(
            0,
            len(tokens),
            self.config.chunk_max_tokens,
        ):
            segments.append(
                " ".join(tokens[index:index + self.config.chunk_max_tokens])
            )

        return segments

    def _pack_units(self, units: list[dict]) -> list[dict]:
        chunks: list[dict] = []
        current: dict | None = None

        for unit in units:
            unit_tokens = self.token_counter.count(unit["text"])
            if unit_tokens > self.config.chunk_max_tokens:
                raise ChunkLimitError()

            if current is None:
                current = self._new_chunk(unit)
                continue

            candidate_text = current["text"] + "\n\n" + unit["text"]
            if (
                self.token_counter.count(candidate_text)
                <= self.config.chunk_target_tokens
            ):
                self._append_unit(current, unit)
            else:
                chunks.append(current)
                current = self._new_chunk(unit)

        if current is not None:
            chunks.append(current)

        return chunks

    def _new_chunk(self, unit: dict) -> dict:
        return {
            **unit,
            "text": unit["text"],
            "source_block_ids": list(unit["source_block_ids"]),
            "page_numbers": list(unit["page_numbers"]),
            "heading_hierarchy": list(unit["heading_hierarchy"]),
        }

    def _append_unit(self, chunk: dict, unit: dict) -> None:
        chunk["text"] += "\n\n" + unit["text"]
        chunk["source_block_ids"].extend(unit["source_block_ids"])
        chunk["page_numbers"].extend(unit["page_numbers"])
        chunk["section"] = unit["section"] or chunk["section"]
        chunk["heading_hierarchy"] = list(
            unit["heading_hierarchy"]
            or chunk["heading_hierarchy"]
        )

    def _apply_overlap(self, chunks: list[DocumentChunk]) -> None:
        for index in range(1, len(chunks)):
            available_overlap_tokens = max(
                0,
                self.config.chunk_max_tokens
                - chunks[index].token_count,
            )
            overlap_tokens = min(
                self.config.chunk_overlap_tokens,
                available_overlap_tokens,
                chunks[index - 1].token_count,
            )
            overlap_text = self._overlap_text(
                chunks[index - 1].chunk_text,
                overlap_tokens,
            )

            if overlap_text:
                chunks[index].chunk_text = (
                    overlap_text
                    + "\n\n"
                    + chunks[index].chunk_text
                )
                chunks[index].token_count = self.token_counter.count(
                    chunks[index].chunk_text
                )

            if chunks[index].token_count > self.config.chunk_max_tokens:
                raise ChunkLimitError()

            actual_overlap = self.token_counter.count(overlap_text)
            chunks[index - 1].overlap.next_chunk_overlap_tokens = actual_overlap
            chunks[index].overlap.previous_chunk_overlap_tokens = actual_overlap

    def _overlap_text(
        self,
        text: str,
        overlap_tokens: int,
    ) -> str:
        tokens = self.token_counter.split(text)
        if overlap_tokens <= 0 or not tokens:
            return ""
        return " ".join(tokens[-overlap_tokens:])

    def _update_heading_stack(
        self,
        stack: list[str],
        heading: str,
    ) -> list[str]:
        if not stack:
            return [heading]
        return [*stack, heading]

    def _deterministic_chunk_id(
        self,
        document_id: str,
        version_id: str,
        sequence_number: int,
    ) -> str:
        identity = "|".join([
            document_id,
            version_id,
            CHUNKER_NAME,
            CHUNKER_VERSION,
            self.config.chunk_tokenizer_name,
            self.config.chunk_tokenizer_version,
            str(sequence_number),
        ])
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return f"{digest[:32]}"
