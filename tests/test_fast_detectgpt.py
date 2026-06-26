import pytest
from unittest.mock import patch

from ai_detector.base import DetectionResult
from ai_detector.fast_detectgpt import FastDetectGPTDetector


@pytest.fixture
def mock_fdgpt():
    with patch("ai_detector.fast_detectgpt.AutoTokenizer"), patch(
        "ai_detector.fast_detectgpt.AutoModelForCausalLM"
    ), patch("ai_detector.fast_detectgpt.T5ForConditionalGeneration"), patch(
        "ai_detector.fast_detectgpt.T5Tokenizer"
    ):
        det = FastDetectGPTDetector.__new__(FastDetectGPTDetector)
        det.threshold = 1.0
        det.n_perturb = 5
        det.mask_fraction = 0.15
        yield det


def test_fdgpt_ai_verdict_positive_z(mock_fdgpt, ai_text):
    with patch.object(mock_fdgpt, "_log_prob", return_value=-1.5), patch.object(
        mock_fdgpt,
        "_perturb_and_score",
        return_value=[-3.0, -3.2, -2.8, -3.1, -2.9],
    ):
        result = mock_fdgpt._detect(ai_text)
    assert result.verdict == "AI"
    assert result.score > 1.0
    assert result.detector == "fast_detectgpt"


def test_fdgpt_human_verdict_negative_z(mock_fdgpt, human_text):
    with patch.object(mock_fdgpt, "_log_prob", return_value=-3.5), patch.object(
        mock_fdgpt,
        "_perturb_and_score",
        return_value=[-1.0, -1.2, -0.9, -1.1, -1.0],
    ):
        result = mock_fdgpt._detect(human_text)
    assert result.verdict == "HUMAN"
    assert result.score < 1.0


def test_fdgpt_returns_detection_result(mock_fdgpt, ai_text):
    with patch.object(mock_fdgpt, "_log_prob", return_value=-2.0), patch.object(
        mock_fdgpt, "_perturb_and_score", return_value=[-3.0] * 5
    ):
        result = mock_fdgpt._detect(ai_text)
    assert isinstance(result, DetectionResult)


def test_fdgpt_rejects_short(mock_fdgpt, short_text):
    with pytest.raises(ValueError, match="too short"):
        mock_fdgpt.detect(short_text)
