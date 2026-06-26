import pytest
from unittest.mock import MagicMock, patch

from ai_detector.base import DetectionResult
from ai_detector.binoculars import BinocularsDetector


@pytest.fixture
def mock_bino():
    """BinocularsDetector with mocked model loading."""
    with patch("ai_detector.binoculars.AutoTokenizer") as tok_cls, patch(
        "ai_detector.binoculars.AutoModelForCausalLM"
    ) as mod_cls:

        mock_tok = MagicMock()
        mock_tok.return_value = MagicMock(input_ids=MagicMock())
        tok_cls.from_pretrained.return_value = mock_tok

        mock_model = MagicMock()
        mod_cls.from_pretrained.return_value = mock_model

        detector = BinocularsDetector.__new__(BinocularsDetector)
        detector.tokenizer = mock_tok
        detector.observer = mock_model
        detector.performer = mock_model
        detector.threshold = 0.9015
        detector.device = "cpu"
        yield detector


def test_binoculars_returns_detection_result(mock_bino, ai_text):
    with patch.object(mock_bino, "_perplexity", return_value=5.0), patch.object(
        mock_bino, "_cross_perplexity", return_value=8.0
    ):
        result = mock_bino._detect(ai_text)
    assert isinstance(result, DetectionResult)
    assert result.detector == "binoculars"


def test_binoculars_ai_verdict_when_score_low(mock_bino, ai_text):
    # score = ppl/xppl = 4.0/8.0 = 0.5 < threshold → AI
    with patch.object(mock_bino, "_perplexity", return_value=4.0), patch.object(
        mock_bino, "_cross_perplexity", return_value=8.0
    ):
        result = mock_bino._detect(ai_text)
    assert result.verdict == "AI"
    assert result.score == pytest.approx(0.5)


def test_binoculars_human_verdict_when_score_high(mock_bino, human_text):
    # score = 9.0/8.0 = 1.125 > threshold → HUMAN
    with patch.object(mock_bino, "_perplexity", return_value=9.0), patch.object(
        mock_bino, "_cross_perplexity", return_value=8.0
    ):
        result = mock_bino._detect(human_text)
    assert result.verdict == "HUMAN"


def test_binoculars_rejects_short_text(mock_bino, short_text):
    with pytest.raises(ValueError, match="too short"):
        mock_bino.detect(short_text)
