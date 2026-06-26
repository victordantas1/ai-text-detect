"""Core data contract and base class shared by every detector.

``DetectionResult`` is the *only* cross-module data contract. Its fields must
never be broken — every detector and the ensemble produce one.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

Verdict = Literal["AI", "HUMAN", "UNCERTAIN"]


@dataclass
class DetectionResult:
    verdict: Verdict           # "AI" | "HUMAN" | "UNCERTAIN"
    confidence: float          # 0.0 – 1.0 (clamped)
    score: float               # raw detector score (semantics are per-detector)
    detector: str              # name of detector that produced this result
    signals: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.verdict not in ("AI", "HUMAN", "UNCERTAIN"):
            raise ValueError(f"Invalid verdict: {self.verdict}")
        self.confidence = max(0.0, min(1.0, float(self.confidence)))


class DetectorBase(ABC):
    """Every detector must implement this interface.

    ``detect`` performs shared input validation, then delegates to the
    subclass ``_detect``.
    """

    MIN_CHARS = 50
    MAX_TOKENS = 2048

    def detect(self, text: str) -> DetectionResult:
        stripped = text.strip()
        if len(stripped) < self.MIN_CHARS:
            raise ValueError(
                f"Input too short ({len(stripped)} chars). "
                f"Minimum is {self.MIN_CHARS} characters."
            )
        return self._detect(text)

    @abstractmethod
    def _detect(self, text: str) -> DetectionResult:
        ...
