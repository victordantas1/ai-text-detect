from unittest.mock import MagicMock

import pytest

from ai_detector.base import DetectionResult
from ai_detector.ensemble import EnsembleDetector


def _result(verdict, conf, detector):
    return DetectionResult(
        verdict=verdict,
        confidence=conf,
        score=0.5,
        detector=detector,
        signals=[f"{detector} says {verdict}"],
    )


def _mock_detector(result):
    d = MagicMock()
    d.detect.return_value = result
    return d


def test_ensemble_majority_ai(ai_text):
    detectors = [
        _mock_detector(_result("AI", 0.9, "binoculars")),
        _mock_detector(_result("AI", 0.8, "fast_detectgpt")),
        _mock_detector(_result("HUMAN", 0.6, "roberta")),
    ]
    ens = EnsembleDetector(detectors=detectors, use_judge=False)
    res = ens.detect(ai_text)
    assert res.verdict == "AI"
    assert res.detector == "ensemble"
    assert res.confidence > 0.0


def test_ensemble_majority_human(human_text):
    detectors = [
        _mock_detector(_result("HUMAN", 0.9, "binoculars")),
        _mock_detector(_result("HUMAN", 0.85, "fast_detectgpt")),
        _mock_detector(_result("AI", 0.5, "roberta")),
    ]
    ens = EnsembleDetector(detectors=detectors, use_judge=False)
    res = ens.detect(human_text)
    assert res.verdict == "HUMAN"
    assert res.score < 0


def test_ensemble_uncertain_when_split(ai_text):
    detectors = [
        _mock_detector(_result("AI", 0.5, "binoculars")),
        _mock_detector(_result("HUMAN", 0.5, "roberta")),
    ]
    ens = EnsembleDetector(
        detectors=detectors, weights={"binoculars": 0.5, "roberta": 0.5}, use_judge=False
    )
    res = ens.detect(ai_text)
    assert res.verdict == "UNCERTAIN"


def test_ensemble_invokes_judge(ai_text):
    detectors = [_mock_detector(_result("AI", 0.9, "binoculars"))]
    judge = MagicMock()
    judge.judge.return_value = _result("AI", 0.95, "prompt_judge")
    ens = EnsembleDetector(detectors=detectors, judge=judge, use_judge=True)
    res = ens.detect(ai_text)
    judge.judge.assert_called_once()
    # judge receives the text and the list of statistical results
    call_args = judge.judge.call_args[0]
    assert call_args[0] == ai_text
    assert res.verdict == "AI"


def test_ensemble_survives_failing_detector(ai_text):
    good = _mock_detector(_result("AI", 0.9, "binoculars"))
    bad = MagicMock()
    bad.detect.side_effect = RuntimeError("model exploded")
    ens = EnsembleDetector(detectors=[good, bad], use_judge=False)
    res = ens.detect(ai_text)
    assert res.verdict == "AI"
    assert any("failed" in s for s in res.signals)


def test_ensemble_raises_when_no_results(ai_text):
    bad = MagicMock()
    bad.detect.side_effect = RuntimeError("boom")
    ens = EnsembleDetector(detectors=[bad], use_judge=False)
    with pytest.raises(RuntimeError, match="No detector produced"):
        ens.detect(ai_text)


def test_ensemble_rejects_short_text(short_text):
    detectors = [_mock_detector(_result("AI", 0.9, "binoculars"))]
    ens = EnsembleDetector(detectors=detectors, use_judge=False)
    with pytest.raises(ValueError, match="too short"):
        ens.detect(short_text)
