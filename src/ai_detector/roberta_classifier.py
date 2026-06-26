"""Supervised classifier detector using the pre-trained MAGE checkpoint.

MAGE (``yaful/MAGE``) is a Longformer fine-tuned for machine-text detection.
Per the MAGE reference implementation, label 0 = machine-generated and
label 1 = human-written.

Reference: Li et al., "MAGE: Machine-generated Text Detection in the Wild"
(arXiv:2305.13242).
"""
from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .base import DetectionResult, DetectorBase
from .config import settings


def _resolve_device() -> torch.device:
    if settings.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(settings.device)


class RoBERTaDetector(DetectorBase):
    """Supervised detector wrapping a sequence-classification checkpoint.

    ``score`` = probability the text is AI-generated (higher → more AI).
    ``verdict == "AI"`` when ``score >= threshold``.
    """

    AI_LABEL = 0  # MAGE: 0 = machine-generated, 1 = human-written

    def __init__(self, model_name: str | None = None, threshold: float = 0.5):
        self.device = _resolve_device()
        self.threshold = threshold
        name = model_name or settings.roberta_model

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(name)
            .to(self.device)
            .eval()
        )

    def _predict_ai_prob(self, text: str) -> float:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=settings.max_tokens,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        return float(probs[self.AI_LABEL].item())

    def _detect(self, text: str) -> DetectionResult:
        p_ai = self._predict_ai_prob(text)
        score = p_ai

        if p_ai >= self.threshold:
            verdict = "AI"
            confidence = p_ai
            signals = [
                f"MAGE classifier P(AI) = {p_ai:.3f} (>= {self.threshold})",
                "Supervised model recognizes machine-generated patterns",
            ]
        else:
            verdict = "HUMAN"
            confidence = 1.0 - p_ai
            signals = [
                f"MAGE classifier P(AI) = {p_ai:.3f} (< {self.threshold})",
                "Supervised model recognizes human-written patterns",
            ]

        return DetectionResult(
            verdict=verdict,
            confidence=confidence,
            score=score,
            detector="roberta",
            signals=signals,
        )
