"""Public API for the AI text detection library."""
from __future__ import annotations

from .base import DetectionResult, DetectorBase
from .ensemble import EnsembleDetector

__all__ = ["DetectionResult", "DetectorBase", "EnsembleDetector"]
