from __future__ import annotations

from abc import ABC, abstractmethod

from app.core.execution_deadline import ExecutionDeadline
from app.schemas.embedding import EmbeddingBatchResult, EmbeddingRequestItem


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_batch(
        self,
        items: list[EmbeddingRequestItem],
        *,
        deadline: ExecutionDeadline | None = None,
    ) -> EmbeddingBatchResult:
        raise NotImplementedError

    @abstractmethod
    def embed_chunks(
        self,
        chunks: list,
    ) -> EmbeddingBatchResult:
        raise NotImplementedError
