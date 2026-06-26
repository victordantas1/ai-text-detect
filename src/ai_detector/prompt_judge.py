"""LangChain prompt-based judge backed by a local ``gpt-oss-120b`` server.

The judge receives the text plus every statistical detector's raw output and
produces an explainable final verdict via structured output.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .base import DetectionResult
from .config import settings

_SYSTEM_PROMPT = (
    "You are an expert forensic linguist specializing in detecting "
    "AI-generated text. You are given a passage and the outputs of several "
    "automated statistical detectors. Weigh the detector signals together with "
    "your own linguistic analysis (burstiness, perplexity cues, formulaic "
    "phrasing, lack of personal voice, factual hedging) and return a final "
    "judgement. Be decisive but use UNCERTAIN when signals genuinely conflict."
)

_HUMAN_PROMPT = (
    "Passage under analysis:\n"
    "\"\"\"\n{text}\n\"\"\"\n\n"
    "Automated detector results:\n{detector_summary}\n\n"
    "Provide your verdict (AI, HUMAN, or UNCERTAIN), a confidence between 0 and "
    "1, and concise reasoning."
)


class JudgeVerdict(BaseModel):
    """Structured response returned by the LLM judge."""

    verdict: Literal["AI", "HUMAN", "UNCERTAIN"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class PromptJudgeChain:
    """LangChain chain wrapping a ``ChatOpenAI`` client for the local model."""

    def __init__(
        self,
        llm=None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ):
        if llm is None:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                base_url=base_url or settings.openai_base_url,
                api_key=api_key or settings.openai_api_key,
                model=model or settings.local_model_name,
                temperature=temperature,
            )
        self.llm = llm
        self.chain = self._build_chain(llm)

    @staticmethod
    def _build_chain(llm):
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages(
            [("system", _SYSTEM_PROMPT), ("human", _HUMAN_PROMPT)]
        )
        return prompt | llm.with_structured_output(JudgeVerdict)

    @staticmethod
    def _format_results(results: list[DetectionResult]) -> str:
        if not results:
            return "(no automated detector results provided)"
        lines = []
        for r in results:
            lines.append(
                f"- {r.detector}: verdict={r.verdict}, "
                f"confidence={r.confidence:.2f}, score={r.score:.4f}"
            )
            for sig in r.signals:
                lines.append(f"    * {sig}")
        return "\n".join(lines)

    def judge(
        self, text: str, detector_results: list[DetectionResult] | None = None
    ) -> DetectionResult:
        detector_results = detector_results or []
        out: JudgeVerdict = self.chain.invoke(
            {
                "text": text,
                "detector_summary": self._format_results(detector_results),
            }
        )
        return DetectionResult(
            verdict=out.verdict,
            confidence=out.confidence,
            score=out.confidence,
            detector="prompt_judge",
            signals=[out.reasoning],
        )
