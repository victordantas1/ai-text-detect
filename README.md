# AI Text Detector

A modular library for detecting AI-generated text. It combines three
open-source statistical detectors with a LangChain prompt-based judge running
`gpt-oss-120b` on a local OpenAI-compatible server, then aggregates every signal
into a single explainable verdict.

## Detectors

| Detector | Type | Signal (`score`) | Reference |
|----------|------|------------------|-----------|
| `BinocularsDetector` | Zero-shot | perplexity / cross-perplexity ratio (lower → AI) | Hans et al., ICML 2024 |
| `FastDetectGPTDetector` | Zero-shot | probability-curvature z-score (higher → AI) | Bao et al., ICLR 2024 |
| `RoBERTaDetector` | Supervised | P(AI) from `yaful/MAGE` (higher → AI) | Li et al., arXiv:2305.13242 |
| `PromptJudgeChain` | LLM judge | LLM confidence + reasoning | `gpt-oss-120b` (local) |
| `EnsembleDetector` | Aggregator | signed weighted vote in [-1, 1] | — |

Every detector implements the same interface:

```python
DetectorBase.detect(text: str) -> DetectionResult
```

and returns the single cross-module data contract:

```python
DetectionResult(
    verdict: Literal["AI", "HUMAN", "UNCERTAIN"],
    confidence: float,   # 0.0 – 1.0
    score: float,        # raw detector score (semantics are per-detector)
    detector: str,
    signals: list[str],
)
```

## Architecture

```
EnsembleDetector
├── BinocularsDetector ─────┐
├── FastDetectGPTDetector ──┤→ [DetectionResult, ...] → weighted vote → final verdict
├── RoBERTaDetector ────────┘                                ↑
└── PromptJudgeChain (LangChain → ChatOpenAI → local gpt-oss-120b)
```

The statistical detectors run first; their `DetectionResult`s are passed to the
`PromptJudgeChain`, which casts an additional, explainable vote. All votes are
combined with a configurable weighted average.

## Installation

```bash
pip install -e ".[dev]"
```

Pre-download the HuggingFace models (requires network, runs once):

```bash
python scripts/download_models.py
```

## Configuration

Copy `.env.example` to `.env` and adjust. The LLM judge needs an
OpenAI-compatible server (LM Studio, Ollama, or vLLM) serving `gpt-oss-120b`:

```bash
OPENAI_BASE_URL=http://localhost:1234/v1
OPENAI_API_KEY=local
```

## Usage

```python
from ai_detector import EnsembleDetector

detector = EnsembleDetector()           # loads all models + connects to local LLM
result = detector.detect("Some passage to analyze ...")

print(result.verdict)      # "AI" | "HUMAN" | "UNCERTAIN"
print(result.confidence)   # 0.0 – 1.0
for signal in result.signals:
    print("-", signal)
```

Run a subset (e.g. statistical detectors only, no LLM judge):

```python
from ai_detector.binoculars import BinocularsDetector
from ai_detector.fast_detectgpt import FastDetectGPTDetector
from ai_detector.roberta_classifier import RoBERTaDetector
from ai_detector.ensemble import EnsembleDetector

detector = EnsembleDetector(
    detectors=[BinocularsDetector(), FastDetectGPTDetector(), RoBERTaDetector()],
    use_judge=False,
)
```

## Constraints

- Python `>= 3.11`
- Minimum input length: **50 characters** (raises `ValueError` below this)
- Maximum input length: **2048 tokens** (silently truncated)
- No GPU required — CPU fallback is automatic (`device="auto"`)
- No internet required after models are downloaded

## Testing

All model loading and the LLM are mocked, so the suite runs without GPUs,
network, or a running LLM server:

```bash
pytest -v
```
