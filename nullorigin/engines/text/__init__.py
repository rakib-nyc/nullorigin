"""
NullOrigin text de-watermarking engine.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

from .kgw_detector import (
    DetectionResult,
    KGWStatisticalDetector,
    KGWWatermarkEmbedder,
    tokenize,
)
from .paraphraser import (
    LexicalBackend,
    LlamaCppBackend,
    LocalNeuralParaphraser,
    NeutralizationResult,
    OllamaBackend,
    OpenAICompatibleBackend,
    StatisticalTextNeutralizer,
)
from .unicode_cleaner import (
    CleanReport,
    clean_unicode_artifacts,
    count_invisible_tokens,
    purge_invisible_tokens,
)

__all__ = [
    "CleanReport",
    "DetectionResult",
    "KGWStatisticalDetector",
    "KGWWatermarkEmbedder",
    "LexicalBackend",
    "LlamaCppBackend",
    "LocalNeuralParaphraser",
    "NeutralizationResult",
    "OllamaBackend",
    "OpenAICompatibleBackend",
    "StatisticalTextNeutralizer",
    "clean_unicode_artifacts",
    "count_invisible_tokens",
    "purge_invisible_tokens",
    "tokenize",
]
