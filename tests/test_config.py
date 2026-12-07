"""Offline unit tests for configuration loading and the OpenAI-compatible LLM factory."""

import pytest
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from src.config import Settings, get_llm, get_settings


def _clean_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove LLM-related env vars so tests are isolated from host shell state."""
    for key in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_BASE_URL",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GROQ_BASE_URL",
        "LLM_TEMPERATURE",
        "LLM_TIMEOUT_SECONDS",
        "LLM_MAX_RETRIES",
    ):
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()


def test_get_llm_defaults_to_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_llm_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    settings = Settings(_env_file=None)
    llm = get_llm(settings=settings)

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "qwen/qwen3.8-27b"
    assert llm.openai_api_base == "https://api.groq.com/openai/v1"
    assert llm.openai_api_key is not None
    assert llm.openai_api_key.get_secret_value() == "test-groq-key"
    assert llm.temperature == 0.2


def test_get_llm_switches_to_gemini_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    settings = Settings(_env_file=None)
    llm = get_llm(settings=settings)

    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "gemini-2.5-flash"
    assert llm.openai_api_base == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert llm.openai_api_key is not None
    assert llm.openai_api_key.get_secret_value() == "test-gemini-key"


def test_get_llm_provider_and_temperature_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    settings = Settings(_env_file=None)
    llm = get_llm(provider="groq", temperature=0.7, settings=settings)

    assert llm.model_name == "qwen/qwen3.8-27b"
    assert llm.temperature == 0.7
    # Global settings must remain unchanged by per-call overrides.
    assert settings.llm_provider == "gemini"
    assert settings.llm_temperature == 0.2


@pytest.mark.parametrize(
    ("provider", "env_var", "raw_value"),
    [
        ("gemini", "GEMINI_API_KEY", None),
        ("gemini", "GEMINI_API_KEY", "   "),
        ("groq", "GROQ_API_KEY", None),
        ("groq", "GROQ_API_KEY", ""),
    ],
)
def test_get_llm_raises_clear_error_when_key_missing_or_blank(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    env_var: str,
    raw_value: str | None,
) -> None:
    _clean_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", provider)
    if raw_value is not None:
        monkeypatch.setenv(env_var, raw_value)

    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match=env_var):
        get_llm(settings=settings)


def test_invalid_provider_fails_pydantic_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_llm_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_secret_str_masks_api_keys_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-token")
    monkeypatch.setenv("GROQ_API_KEY", "super-secret-groq-token")

    settings = Settings(_env_file=None)
    rendered = repr(settings)

    assert "super-secret-gemini-token" not in rendered
    assert "super-secret-groq-token" not in rendered
    assert "**********" in rendered
