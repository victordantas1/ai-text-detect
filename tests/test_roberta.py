import pytest
from unittest.mock import patch

from ai_detector.base import DetectionResult
from ai_detector.roberta_classifier import RoBERTaDetector


@pytest.fixture
def mock_roberta():
    with patch("ai_detector.roberta_classifier.AutoTokenizer"), patch(
        "ai_detector.roberta_classifier.AutoModelForSequenceClassification"
    ):
        det = RoBERTaDetector.__new__(RoBERTaDetector)
        det.threshold = 0.5
        det.device = "cpu"
        yield det


def test_roberta_ai_verdict_high_prob(mock_roberta, ai_text):
    with patch.object(mock_roberta, "_predict_ai_prob", return_value=0.92):
        result = mock_roberta._detect(ai_text)
    assert result.verdict == "AI"
    assert result.detector == "roberta"
    assert result.confidence == pytest.approx(0.92)
    assert result.score == pytest.approx(0.92)


def test_roberta_human_verdict_low_prob(mock_roberta, human_text):
    with patch.object(mock_roberta, "_predict_ai_prob", return_value=0.12):
        result = mock_roberta._detect(human_text)
    assert result.verdict == "HUMAN"
    assert result.confidence == pytest.approx(0.88)


def test_roberta_returns_detection_result(mock_roberta, ai_text):
    with patch.object(mock_roberta, "_predict_ai_prob", return_value=0.5):
        result = mock_roberta._detect(ai_text)
    assert isinstance(result, DetectionResult)
    assert result.verdict == "AI"  # >= threshold


def test_roberta_rejects_short(mock_roberta, short_text):
    with pytest.raises(ValueError, match="too short"):
        mock_roberta.detect(short_text)
