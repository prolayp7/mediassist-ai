from __future__ import annotations

from app.schemas.chunking import ChunkingResult
from app.schemas.embedding import EmbeddingBatchResult
from app.services.embedding.gemini_embedding_provider import (
    GeminiEmbeddingProvider,
)
from app.services.embedding.provider import EmbeddingProvider


class EmbeddingService:
    def __init__(
        self,
        provider: EmbeddingProvider,
    ):
        self.provider = provider

    @classmethod
    def from_gemini_config(cls, config) -> "EmbeddingService":
        return cls(GeminiEmbeddingProvider(config))

    def embed_chunking_result(
        self,
        chunking_result: ChunkingResult,
    ) -> EmbeddingBatchResult:
        return self.provider.embed_chunks(
            chunking_result.chunks
        )
