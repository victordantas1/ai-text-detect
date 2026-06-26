"""Top-level ensemble that aggregates every detector plus the LLM judge."""
from __future__ import annotations

from .base import DetectionResult, DetectorBase

# Default weight per detector name used in the weighted vote.
DEFAULT_WEIGHTS: dict[str, float] = {
    "binoculars": 0.25,
    "fast_detectgpt": 0.20,
    "roberta": 0.30,
    "prompt_judge": 0.25,
}

# Aggregate score (signed, in [-1, 1]) thresholds for the final verdict.
AI_THRESHOLD = 0.2
HUMAN_THRESHOLD = -0.2


class EnsembleDetector(DetectorBase):
    """Runs all detectors, collects ``DetectionResult`` objects, and produces a
    single weighted-vote verdict. An optional ``PromptJudgeChain`` casts an
    additional, explainable vote informed by the statistical detectors.
    """

    def __init__(
        self,
        detectors: list[DetectorBase] | None = None,
        judge=None,
        weights: dict[str, float] | None = None,
        use_judge: bool = True,
    ):
        self.detectors = detectors if detectors is not None else self._default_detectors()
        self.weights = weights or dict(DEFAULT_WEIGHTS)
        self.use_judge = use_judge
        if use_judge and judge is None:
            judge = self._default_judge()
        self.judge = judge if use_judge else None

    @staticmethod
    def _default_detectors() -> list[DetectorBase]:
        # Lazy imports so the heavy model dependencies are only loaded when an
        # actual default ensemble is constructed (tests inject their own).
        from .binoculars import BinocularsDetector
        from .fast_detectgpt import FastDetectGPTDetector
        from .roberta_classifier import RoBERTaDetector

        return [BinocularsDetector(), FastDetectGPTDetector(), RoBERTaDetector()]

    @staticmethod
    def _default_judge():
        from .prompt_judge import PromptJudgeChain

        return PromptJudgeChain()

    @staticmethod
    def _signed_vote(result: DetectionResult) -> float:
        """Map a result to a signed value: +conf toward AI, -conf toward HUMAN."""
        if result.verdict == "AI":
            return result.confidence
        if result.verdict == "HUMAN":
            return -result.confidence
        return 0.0

    def _detect(self, text: str) -> DetectionResult:
        results: list[DetectionResult] = []
        signals: list[str] = []

        for detector in self.detectors:
            try:
                res = detector.detect(text)
            except Exception as exc:  # one failing detector shouldn't sink the vote
                signals.append(f"{type(detector).__name__} failed: {exc}")
                continue
            results.append(res)
            signals.extend(f"[{res.detector}] {s}" for s in res.signals)

        judge_result = None
        if self.judge is not None:
            try:
                judge_result = self.judge.judge(text, results)
                results.append(judge_result)
                signals.extend(f"[prompt_judge] {s}" for s in judge_result.signals)
            except Exception as exc:
                signals.append(f"prompt_judge failed: {exc}")

        if not results:
            raise RuntimeError("No detector produced a result.")

        weighted_sum = 0.0
        total_weight = 0.0
        default_w = 1.0 / len(results)
        for res in results:
            w = self.weights.get(res.detector, default_w)
            weighted_sum += w * self._signed_vote(res)
            total_weight += w

        aggregate = weighted_sum / total_weight if total_weight else 0.0

        if aggregate >= AI_THRESHOLD:
            verdict = "AI"
        elif aggregate <= HUMAN_THRESHOLD:
            verdict = "HUMAN"
        else:
            verdict = "UNCERTAIN"

        confidence = min(1.0, abs(aggregate))
        signals.insert(0, f"Ensemble aggregate score {aggregate:+.3f} → {verdict}")

        return DetectionResult(
            verdict=verdict,
            confidence=confidence,
            score=aggregate,
            detector="ensemble",
            signals=signals,
        )
