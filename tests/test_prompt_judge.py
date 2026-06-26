from unittest.mock import MagicMock

from ai_detector.base import DetectionResult
from ai_detector.prompt_judge import JudgeVerdict, PromptJudgeChain


def _judge_with_mock_chain(verdict, confidence, reasoning):
    judge = PromptJudgeChain.__new__(PromptJudgeChain)
    judge.chain = MagicMock()
    judge.chain.invoke.return_value = JudgeVerdict(
        verdict=verdict, confidence=confidence, reasoning=reasoning
    )
    return judge


def test_judge_returns_detection_result(ai_text):
    judge = _judge_with_mock_chain("AI", 0.92, "Formulaic phrasing and high fluency.")
    result = judge.judge(ai_text, [])
    assert isinstance(result, DetectionResult)
    assert result.detector == "prompt_judge"
    assert result.verdict == "AI"
    assert result.confidence == 0.92
    assert result.signals == ["Formulaic phrasing and high fluency."]


def test_judge_passes_detector_summary(ai_text):
    judge = _judge_with_mock_chain("HUMAN", 0.7, "Personal voice present.")
    detector_results = [
        DetectionResult(
            verdict="AI",
            confidence=0.8,
            score=0.5,
            detector="binoculars",
            signals=["low perplexity ratio"],
        )
    ]
    judge.judge(ai_text, detector_results)
    judge.chain.invoke.assert_called_once()
    payload = judge.chain.invoke.call_args[0][0]
    assert payload["text"] == ai_text
    assert "binoculars" in payload["detector_summary"]
    assert "low perplexity ratio" in payload["detector_summary"]


def test_judge_handles_no_detector_results(human_text):
    judge = _judge_with_mock_chain("UNCERTAIN", 0.5, "Mixed signals.")
    result = judge.judge(human_text, None)
    assert result.verdict == "UNCERTAIN"
    payload = judge.chain.invoke.call_args[0][0]
    assert "no automated detector results" in payload["detector_summary"]


def test_format_results_includes_signals():
    results = [
        DetectionResult(
            verdict="AI", confidence=0.9, score=0.1, detector="roberta",
            signals=["sig-a", "sig-b"],
        )
    ]
    summary = PromptJudgeChain._format_results(results)
    assert "roberta" in summary
    assert "sig-a" in summary and "sig-b" in summary
