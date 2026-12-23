"""Shared OpenAI / Gemini chat and vision client resolution."""
from __future__ import annotations

import os
from typing import Any

DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_IMAGE_MODEL = "gemini-nano-banana-3"
DEFAULT_GEMINI_TEXT_MODEL = "gemini-3.5-flash-lite"


def gemini_verifier_model() -> str:
    for name in ("GEMINI_VERIFY_MODEL", "GEMINI_TEXT_MODEL"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return DEFAULT_GEMINI_TEXT_MODEL


def openai_api_key() -> str:
    return (os.environ.get("OPENAI_API_KEY") or "").strip()


def gemini_api_key() -> str:
    return (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip()


def resolve_llm_provider() -> str:
    """Resolve chat/vision provider from PREPRO_LLM_PROVIDER and configured keys."""
    preferred = (os.environ.get("PREPRO_LLM_PROVIDER") or "auto").strip().lower()
    if preferred == "gemini":
        return "gemini" if gemini_api_key() else "unavailable"
    if preferred == "openai":
        return "openai" if openai_api_key() else "unavailable"
    if openai_api_key():
        return "openai"
    if gemini_api_key():
        return "gemini"
    return "unavailable"


def gemini_openai_base_url() -> str:
    return (
        os.environ.get("GEMINI_OPENAI_BASE_URL") or DEFAULT_GEMINI_OPENAI_BASE_URL
    ).strip() or DEFAULT_GEMINI_OPENAI_BASE_URL


def build_chat_client(provider: str) -> Any:
    """Build an OpenAI SDK client targeting OpenAI or Gemini's OpenAI-compat endpoint."""
    from openai import OpenAI

    prov = (provider or "").strip().lower()
    if prov == "openai":
        key = openai_api_key()
        if not key:
            raise ValueError("OPENAI_API_KEY is not configured")
        return OpenAI(api_key=key)
    if prov == "gemini":
        key = gemini_api_key()
        if not key:
            raise ValueError("GEMINI_API_KEY is not configured")
        return OpenAI(api_key=key, base_url=gemini_openai_base_url())
    raise ValueError(f"Unsupported LLM provider: {provider!r}")


def is_schema_bad_request(exc: Exception) -> bool:
    """True when an OpenAI-compatible endpoint rejects a request with HTTP 400."""
    return getattr(exc, "status_code", None) == 400
