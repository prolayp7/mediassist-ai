from __future__ import annotations

from app.core.config import Settings
from app.schemas.chunking import ChunkingResult
from app.schemas.normalization import NormalizationResult
from app.services.chunking.chunker import StructureAwareChunker


class ChunkingService:
    def __init__(self, config: Settings):
        self.chunker = StructureAwareChunker(config)

    def chunk(
        self,
        normalized: NormalizationResult,
    ) -> ChunkingResult:
        return self.chunker.chunk(normalized)
