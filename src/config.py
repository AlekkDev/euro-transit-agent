"""Application configuration and OpenAI-compatible LLM factory.

This module decouples all downstream agent logic from specific model providers.
Both Google Gemini and Groq expose OpenAI-compatible Chat Completions endpoints,
so `get_llm()` always returns a standard `ChatOpenAI` instance configured with
the active provider's `model`, `base_url`, and `api_key`.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from langchain_openai import ChatOpenAI
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["gemini", "groq"]


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Resolved connection parameters for a single LLM provider."""

    provider: LLMProvider
    model: str
    base_url: str
    api_key: SecretStr


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider selection
    llm_provider: LLMProvider = "groq"

    # Google Gemini (OpenAI-compatible endpoint)
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # Groq (OpenAI-compatible endpoint)
    groq_api_key: SecretStr | None = None
    groq_model: str = "qwen/qwen3.8-27b"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Shared inference controls
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    def resolve_provider_config(
        self,
        provider: LLMProvider | None = None,
    ) -> ProviderConfig:
        """Resolve and validate connection details for the requested or default provider."""
        selected = provider or self.llm_provider

        if selected == "gemini":
            api_key = self.gemini_api_key
            env_var = "GEMINI_API_KEY"
            model = self.gemini_model
            base_url = self.gemini_base_url
        elif selected == "groq":
            api_key = self.groq_api_key
            env_var = "GROQ_API_KEY"
            model = self.groq_model
            base_url = self.groq_base_url
        else:
            raise ValueError(
                f"Unsupported LLM provider '{selected}'. Expected 'gemini' or 'groq'."
            )

        if api_key is None or not api_key.get_secret_value().strip():
            raise ValueError(
                f"Missing API key for provider '{selected}'. "
                f"Set {env_var} in your environment or .env file."
            )

        return ProviderConfig(
            provider=selected,
            model=model,
            base_url=base_url,
            api_key=api_key,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance (call `.cache_clear()` in tests if needed)."""
    return Settings()


def get_llm(
    *,
    provider: LLMProvider | None = None,
    temperature: float | None = None,
    settings: Settings | None = None,
) -> ChatOpenAI:
    """Create an OpenAI-compatible ChatOpenAI client for the configured provider.

    Args:
        provider: Optional per-call override (`"gemini"` or `"groq"`).
        temperature: Optional per-call temperature override.
        settings: Optional injected `Settings` instance (useful for testing).

    Returns:
        A configured `ChatOpenAI` instance ready for LangGraph nodes and tool binding.
    """
    cfg = settings or get_settings()
    resolved = cfg.resolve_provider_config(provider=provider)
    effective_temperature = (
        cfg.llm_temperature if temperature is None else temperature
    )

    return ChatOpenAI(
        model=resolved.model,
        api_key=resolved.api_key,
        base_url=resolved.base_url,
        temperature=effective_temperature,
        timeout=cfg.llm_timeout_seconds,
        max_retries=cfg.llm_max_retries,
    )
