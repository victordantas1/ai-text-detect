"""Fast-DetectGPT style zero-shot detector.

Compares the scoring model's log-likelihood of the original text against the
distribution of log-likelihoods of perturbed (T5 mask-filled) variants. A large
positive z-score (original far more probable than its perturbations) indicates
machine-generated text.

Reference: Bao et al., "Fast-DetectGPT" (ICLR 2024).
"""
from __future__ import annotations

import re

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    T5ForConditionalGeneration,
    T5Tokenizer,
)

from .base import DetectionResult, DetectorBase
from .config import settings


class FastDetectGPTDetector(DetectorBase):
    """Curvature-based zero-shot detector.

    ``score`` = z-score discrepancy (positive → more AI).
    ``verdict == "AI"`` when ``score > threshold``.
    """

    def __init__(
        self,
        scoring_model: str | None = None,
        mask_model: str | None = None,
        n_perturb: int | None = None,
        threshold: float = 1.0,
        mask_fraction: float = 0.15,
    ):
        self.threshold = threshold
        self.n_perturb = n_perturb or settings.fast_detectgpt_n_perturb
        self.mask_fraction = mask_fraction

        score_name = scoring_model or settings.fast_detectgpt_model
        mask_name = mask_model or settings.fast_detectgpt_mask_model

        self.score_tok = AutoTokenizer.from_pretrained(score_name)
        self.score_mod = AutoModelForCausalLM.from_pretrained(
            score_name, torch_dtype=torch.float32
        ).eval()

        self.mask_tok = T5Tokenizer.from_pretrained(mask_name)
        self.mask_mod = T5ForConditionalGeneration.from_pretrained(mask_name).eval()

    def _log_prob(self, text: str) -> float:
        """Mean per-token log-likelihood of ``text`` under the scoring model."""
        ids = self.score_tok(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=settings.max_tokens,
        ).input_ids
        with torch.no_grad():
            out = self.score_mod(ids, labels=ids)
        # out.loss is mean negative log-likelihood; negate to get log-prob.
        return -out.loss.item()

    def _mask_fill(self, text: str) -> str:
        """Mask a fraction of word spans and fill them with the T5 mask model."""
        words = text.split()
        if len(words) < 4:
            return text

        n_mask = max(1, int(len(words) * self.mask_fraction))
        rng = np.random.default_rng()
        mask_idx = sorted(rng.choice(len(words), size=n_mask, replace=False).tolist())

        masked_words = list(words)
        for sentinel, idx in enumerate(mask_idx):
            masked_words[idx] = f"<extra_id_{sentinel}>"
        masked_text = " ".join(masked_words)

        ids = self.mask_tok(masked_text, return_tensors="pt", truncation=True).input_ids
        with torch.no_grad():
            out = self.mask_mod.generate(ids, max_new_tokens=64, do_sample=True)
        fills = self.mask_tok.decode(out[0], skip_special_tokens=False)

        # Recover the generated span for each sentinel and splice back in.
        spans = re.split(r"<extra_id_\d+>", fills)[1:]
        for sentinel, idx in enumerate(mask_idx):
            if sentinel < len(spans):
                replacement = spans[sentinel].strip()
                if replacement:
                    masked_words[idx] = replacement.split()[0]
        return " ".join(w for w in masked_words if not w.startswith("<extra_id_"))

    def _perturb_and_score(self, text: str) -> list[float]:
        return [self._log_prob(self._mask_fill(text)) for _ in range(self.n_perturb)]

    def _detect(self, text: str) -> DetectionResult:
        original = self._log_prob(text)
        perturbed = np.asarray(self._perturb_and_score(text), dtype=float)

        mu = float(perturbed.mean())
        sigma = float(perturbed.std()) + 1e-8
        z = (original - mu) / sigma
        score = z

        span = 2 * max(abs(self.threshold), 1.0)
        if z > self.threshold:
            verdict = "AI"
            confidence = min(1.0, 0.5 + (z - self.threshold) / span)
            signals = [
                f"Fast-DetectGPT z-score {z:.3f} above threshold {self.threshold}",
                "Original text far more probable than its perturbations (low curvature)",
            ]
        else:
            verdict = "HUMAN"
            confidence = min(1.0, 0.5 + (self.threshold - z) / span)
            signals = [
                f"Fast-DetectGPT z-score {z:.3f} below threshold {self.threshold}",
                "Probability curvature consistent with human writing",
            ]

        return DetectionResult(
            verdict=verdict,
            confidence=confidence,
            score=score,
            detector="fast_detectgpt",
            signals=signals,
        )
