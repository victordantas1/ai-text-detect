import pytest

from ai_detector.base import DetectionResult


def test_detection_result_fields():
    r = DetectionResult(
        verdict="AI",
        confidence=0.9,
        score=0.15,
        detector="test",
        signals=["formal tone"],
    )
    assert r.verdict == "AI"
    assert 0.0 <= r.confidence <= 1.0
    assert r.detector == "test"
    assert isinstance(r.signals, list)


def test_detection_result_rejects_bad_verdict():
    with pytest.raises(Exception):
        DetectionResult(
            verdict="MAYBE", confidence=0.5, score=0.5, detector="x", signals=[]
        )


def test_detection_result_clamps_confidence():
    r = DetectionResult(
        verdict="HUMAN", confidence=0.0, score=0.99, detector="x", signals=[]
    )
    assert r.confidence == 0.0


def test_detection_result_clamps_confidence_above_one():
    r = DetectionResult(
        verdict="AI", confidence=5.0, score=0.1, detector="x", signals=[]
    )
    assert r.confidence == 1.0


def test_detection_result_default_signals_empty():
    r = DetectionResult(verdict="UNCERTAIN", confidence=0.5, score=0.5, detector="x")
    assert r.signals == []
