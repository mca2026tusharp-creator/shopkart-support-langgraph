"""Deterministic unit tests for Gemini LLM initialization (llm.py).

These tests never make live network calls or consume Gemini API quota.
"""

import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAuthenticationError,
    GoogleConnectionError,
    GoogleModelNotFoundError,
    GoogleRateLimitError,
    GoogleTimeoutError,
)

import config
import llm


def test_missing_api_key_raises_configuration_error(monkeypatch, tmp_path) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(config, "BASE_DIR", tmp_path)

    with pytest.raises(llm.LLMConfigurationError) as exc_info:
        llm.get_google_api_key()

    assert "GOOGLE_API_KEY" in str(exc_info.value)


def test_get_gemini_llm_rejects_invalid_model_timeout_and_retries(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-placeholder-not-real")

    with pytest.raises(llm.LLMConfigurationError):
        llm.get_gemini_llm(model_name="   ")

    with pytest.raises(llm.LLMConfigurationError):
        llm.get_gemini_llm(timeout=0)

    with pytest.raises(llm.LLMConfigurationError):
        llm.get_gemini_llm(max_retries=-1)

    with pytest.raises(llm.LLMConfigurationError):
        llm.get_gemini_llm(max_retries=llm.MAX_ALLOWED_RETRIES + 1)


def test_get_gemini_llm_initializes_without_network_call(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-placeholder-not-real")

    client = llm.get_gemini_llm()
    assert isinstance(client, ChatGoogleGenerativeAI)
    assert client.model == config.GEMINI_MODEL_NAME
    assert client.timeout == config.GEMINI_REQUEST_TIMEOUT_SECONDS
    assert client.max_retries == config.GEMINI_MAX_RETRIES


def test_get_gemini_llm_applies_low_temperature_when_model_supports_it(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-placeholder-not-real")

    client = llm.get_gemini_llm(model_name="gemini-3.5-flash", temperature=0.0)
    assert isinstance(client, ChatGoogleGenerativeAI)
    assert client.temperature == 0.0


def test_transient_error_detection_and_safe_descriptions() -> None:
    assert llm.is_transient_llm_error(TimeoutError("timed out")) is True
    assert llm.is_transient_llm_error(ConnectionError("offline")) is True
    assert llm.is_transient_llm_error(GoogleTimeoutError("timeout")) is True
    assert llm.is_transient_llm_error(GoogleConnectionError("network")) is True
    assert llm.is_transient_llm_error(GoogleRateLimitError("429")) is True

    assert llm.is_transient_llm_error(llm.LLMConfigurationError("missing")) is False
    assert llm.is_transient_llm_error(GoogleAuthenticationError("401")) is False
    assert llm.is_transient_llm_error(GoogleModelNotFoundError("404")) is False

    assert "quota" in llm.describe_llm_error(GoogleRateLimitError("429")).lower()
    assert "timed out" in llm.describe_llm_error(TimeoutError("slow")).lower()
    assert "network" in llm.describe_llm_error(ConnectionError("down")).lower()
    assert "model" in llm.describe_llm_error(GoogleModelNotFoundError("404")).lower()
    assert "authentication" in llm.describe_llm_error(GoogleAuthenticationError("401")).lower()
