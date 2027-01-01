from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas.embedding import EmbeddingBatchResult, EmbeddingRequestItem


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_batch(
        self,
        items: list[EmbeddingRequestItem],
    ) -> EmbeddingBatchResult:
        raise NotImplementedError

    @abstractmethod
    def embed_chunks(
        self,
        chunks: list,
    ) -> EmbeddingBatchResult:
        raise NotImplementedError
