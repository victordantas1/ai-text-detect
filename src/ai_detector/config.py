"""Runtime configuration loaded from environment variables / ``.env``."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Local LLM server (OpenAI-compatible: LM Studio / Ollama / vLLM)
    openai_base_url: str = "http://localhost:1234/v1"
    openai_api_key: str = "local"
    local_model_name: str = "gpt-oss-120b"

    # HuggingFace models
    binoculars_observer: str = "tiiuae/falcon-7b"
    binoculars_performer: str = "tiiuae/falcon-7b-instruct"
    fast_detectgpt_model: str = "gpt2-medium"
    fast_detectgpt_mask_model: str = "t5-large"
    roberta_model: str = "yaful/MAGE"  # pre-trained AI detector on HF Hub

    # Runtime
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    max_tokens: int = 2048
    fast_detectgpt_n_perturb: int = 20


settings = Settings()
