"""Binoculars zero-shot detector.

Uses the ratio of an *observer* model's perplexity to the *observer/performer*
cross-perplexity. A low ratio indicates LLM-generated text.

Reference: Hans et al., "Spotting LLMs With Binoculars" (ICML 2024).
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import DetectionResult, DetectorBase
from .config import settings


def _resolve_device() -> torch.device:
    if settings.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(settings.device)


class BinocularsDetector(DetectorBase):
    """Zero-shot detector using perplexity / cross-perplexity ratio.

    Lower score → more likely AI-generated.
    """

    def __init__(
        self,
        observer_name: str | None = None,
        performer_name: str | None = None,
        threshold: float = 0.9015,
    ):
        self.device = _resolve_device()
        obs = observer_name or settings.binoculars_observer
        per = performer_name or settings.binoculars_performer
        self.threshold = threshold

        self.tokenizer = AutoTokenizer.from_pretrained(obs)
        self.observer = (
            AutoModelForCausalLM.from_pretrained(obs, torch_dtype=torch.bfloat16)
            .to(self.device)
            .eval()
        )
        self.performer = (
            AutoModelForCausalLM.from_pretrained(per, torch_dtype=torch.bfloat16)
            .to(self.device)
            .eval()
        )

    def _perplexity(self, model: AutoModelForCausalLM, input_ids: torch.Tensor) -> float:
        with torch.no_grad():
            out = model(input_ids, labels=input_ids)
        return out.loss.exp().item()

    def _cross_perplexity(self, input_ids: torch.Tensor) -> float:
        with torch.no_grad():
            perf_logits = self.performer(input_ids).logits
            obs_logits = self.observer(input_ids).logits

        shift_perf = perf_logits[:, :-1, :].contiguous()
        shift_obs = obs_logits[:, :-1, :].contiguous()
        probs = torch.softmax(shift_perf, dim=-1)
        log_probs = torch.log_softmax(shift_obs, dim=-1)
        ce = -(probs * log_probs).sum(dim=-1).mean()
        return ce.exp().item()

    def _detect(self, text: str) -> DetectionResult:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=settings.max_tokens,
        ).input_ids.to(self.device)

        ppl = self._perplexity(self.observer, inputs)
        x_ppl = self._cross_perplexity(inputs)
        score = ppl / (x_ppl + 1e-8)

        if score < self.threshold:
            verdict = "AI"
            confidence = min(1.0, (self.threshold - score) / self.threshold + 0.5)
            signals = [
                f"Binoculars score {score:.4f} below threshold {self.threshold}",
                "Observer/performer perplexity ratio indicates LLM origin",
            ]
        else:
            verdict = "HUMAN"
            confidence = min(1.0, (score - self.threshold) / self.threshold + 0.5)
            signals = [
                f"Binoculars score {score:.4f} above threshold {self.threshold}",
                "Natural perplexity pattern consistent with human writing",
            ]

        return DetectionResult(
            verdict=verdict,
            confidence=confidence,
            score=score,
            detector="binoculars",
            signals=signals,
        )
