"""Pre-download all HuggingFace models used by the detectors.

Run once (with network access) before going offline:

    python scripts/download_models.py
"""
from __future__ import annotations

import sys

from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    T5ForConditionalGeneration,
    T5Tokenizer,
)

# Import after transformers so a missing package fails loudly.
sys.path.insert(0, "src")
from ai_detector.config import settings  # noqa: E402


def _causal(name: str) -> None:
    print(f"  ↓ causal LM: {name}")
    AutoTokenizer.from_pretrained(name)
    AutoModelForCausalLM.from_pretrained(name)


def main() -> None:
    print("Downloading Binoculars models...")
    _causal(settings.binoculars_observer)
    _causal(settings.binoculars_performer)

    print("Downloading Fast-DetectGPT models...")
    _causal(settings.fast_detectgpt_model)
    print(f"  ↓ T5 mask model: {settings.fast_detectgpt_mask_model}")
    T5Tokenizer.from_pretrained(settings.fast_detectgpt_mask_model)
    T5ForConditionalGeneration.from_pretrained(settings.fast_detectgpt_mask_model)

    print("Downloading RoBERTa/MAGE classifier...")
    print(f"  ↓ classifier: {settings.roberta_model}")
    AutoTokenizer.from_pretrained(settings.roberta_model)
    AutoModelForSequenceClassification.from_pretrained(settings.roberta_model)

    print("\nAll models cached to ~/.cache/huggingface")


if __name__ == "__main__":
    main()
