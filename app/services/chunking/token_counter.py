from __future__ import annotations

import re
from abc import ABC, abstractmethod


class TokenCounter(ABC):
    @abstractmethod
    def count(self, text: str) -> int:
        raise NotImplementedError

    @abstractmethod
    def split(self, text: str) -> list[str]:
        raise NotImplementedError


class WhitespaceFallbackTokenCounter(TokenCounter):
    """Deterministic fallback only; not an embedding-model tokenizer."""

    def count(self, text: str) -> int:
        return len(self.split(text))

    def split(self, text: str) -> list[str]:
        return re.findall(r"\S+", text)
