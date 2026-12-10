"""Gemini LLM initialization module for ShopKart Customer Support.

Handles environment validation and ChatGoogleGenerativeAI configuration
without performing any API calls during import or containing business rules.
"""

import os
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleAuthenticationError,
    GoogleConnectionError,
    GoogleModelNotFoundError,
    GooglePermissionDeniedError,
    GoogleRateLimitError,
    GoogleTimeoutError,
    _uses_fixed_sampling_and_disallows_prefill,
)

import config

MAX_ALLOWED_RETRIES: int = 3


class LLMConfigurationError(ValueError):
    """Raised when Gemini credentials or model settings are invalid or missing."""


def get_google_api_key(env_file: Optional[str] = None) -> str:
    """Load and validate GOOGLE_API_KEY from the environment or .env file.

    Never prints or includes the actual key in error messages.
    """
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(dotenv_path=config.BASE_DIR / ".env", override=False)

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise LLMConfigurationError(
            "GOOGLE_API_KEY is missing. Add GOOGLE_API_KEY to the project root .env file."
        )
    return api_key


def get_gemini_llm(
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance for Gemini calls.

    Args:
        model_name: Gemini model ID. Defaults to config.GEMINI_MODEL_NAME.
        temperature: Sampling temperature where supported by the model.
        timeout: Request timeout in seconds. Defaults to config.GEMINI_REQUEST_TIMEOUT_SECONDS.
        max_retries: Bounded SDK retry count (0 to MAX_ALLOWED_RETRIES).
    """
    selected_model = (model_name if model_name is not None else config.GEMINI_MODEL_NAME).strip()
    if not selected_model:
        raise LLMConfigurationError("Gemini model name cannot be empty.")

    selected_timeout = (
        timeout if timeout is not None else config.GEMINI_REQUEST_TIMEOUT_SECONDS
    )
    if selected_timeout <= 0:
        raise LLMConfigurationError("Gemini request timeout must be positive.")

    selected_retries = (
        max_retries if max_retries is not None else config.GEMINI_MAX_RETRIES
    )
    if selected_retries < 0 or selected_retries > MAX_ALLOWED_RETRIES:
        raise LLMConfigurationError(
            f"max_retries must be between 0 and {MAX_ALLOWED_RETRIES} to avoid unlimited retries."
        )

    api_key = get_google_api_key()

    # Some Gemini 3.5+ models enforce fixed sampling defaults and ignore temperature.
    # Pass low temperature only when supported so no spurious warning is triggered.
    selected_temperature = (
        temperature if temperature is not None else config.GEMINI_TEMPERATURE
    )
    init_kwargs: dict[str, object] = {
        "model": selected_model,
        "google_api_key": api_key,
        "timeout": selected_timeout,
        "max_retries": selected_retries,
    }
    if not _uses_fixed_sampling_and_disallows_prefill(selected_model):
        init_kwargs["temperature"] = selected_temperature

    return ChatGoogleGenerativeAI(**init_kwargs)


def is_transient_llm_error(exc: Exception) -> bool:
    """Return True if an exception indicates a temporary network, timeout, or rate-limit issue."""
    return isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            GoogleTimeoutError,
            GoogleConnectionError,
            GoogleRateLimitError,
        ),
    )


def describe_llm_error(exc: Exception) -> str:
    """Return a safe, credential-free error category description for logging or tests."""
    if isinstance(exc, LLMConfigurationError):
        return f"Configuration error: {exc}"
    if isinstance(exc, (GoogleAuthenticationError, GooglePermissionDeniedError)):
        return "Authentication or permission error while calling Gemini API."
    if isinstance(exc, GoogleModelNotFoundError):
        return "Invalid or unavailable Gemini model configuration."
    if isinstance(exc, GoogleRateLimitError):
        return "Gemini API rate limit or quota exhausted."
    if isinstance(exc, (GoogleTimeoutError, TimeoutError)):
        return "Gemini API request timed out."
    if isinstance(exc, (GoogleConnectionError, ConnectionError)):
        return "Network connection error while reaching Gemini API."
    if isinstance(exc, GoogleAPIError):
        return "Gemini API returned an unexpected error."
    return f"Unexpected LLM error ({type(exc).__name__})."
