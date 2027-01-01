from __future__ import annotations

from app.core.config import Settings
from app.schemas.extraction import ExtractionResult
from app.schemas.normalization import NormalizationResult
from app.services.normalization.text_normalizer import TextNormalizer


class NormalizationService:
    def __init__(self, config: Settings):
        self.normalizer = TextNormalizer(config)

    def normalize(
        self,
        extraction: ExtractionResult,
    ) -> NormalizationResult:
        return self.normalizer.normalize(extraction)
