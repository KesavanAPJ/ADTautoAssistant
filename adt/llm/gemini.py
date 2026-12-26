"""Thin, failure-tolerant wrapper around the Gemini API.

This is the only module that talks to Google. Every caller treats ``generate``
as best-effort: it returns ``None`` instead of raising, so the rest of the
automation can fall back to deterministic offline behaviour.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_TIMEOUT_MS = 25000
OFFLINE_LABEL = "offline (templates + rules)"

_PLACEHOLDER_KEYS = {
    "",
    "your-gemini-api-key-here",
    "your-api-key",
    "your_api_key",
    "replace-me",
    "replace_me",
    "changeme",
    "placeholder",
    "api-key",
    "none",
    "null",
}
_PLACEHOLDER_FRAGMENTS = ("your-", "your_", "placeholder", "changeme", "example", "replace-me", "replace_me")
_TRUTHY = {"1", "true", "yes", "on"}


def _looks_like_real_key(key: str) -> bool:
    """Reject empty strings and obvious template/placeholder values."""
    value = key.strip()
    if not value:
        return False
    low = value.lower()
    if low in _PLACEHOLDER_KEYS:
        return False
    if low.startswith("<") and low.endswith(">"):
        return False
    if any(fragment in low for fragment in _PLACEHOLDER_FRAGMENTS):
        return False
    return True


@dataclass
class LlmConfig:
    """Settings for the Gemini wrapper, usually built from environment variables."""

    api_key: str = ""
    model: str = DEFAULT_MODEL
    timeout_ms: int = DEFAULT_TIMEOUT_MS
    offline: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LlmConfig":
        source = os.environ if env is None else env
        api_key = str(source.get("GEMINI_API_KEY") or "").strip()
        model = str(source.get("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL
        raw_timeout = str(source.get("LLM_TIMEOUT_MS") or "").strip()
        try:
            timeout_ms = int(raw_timeout)
        except ValueError:
            timeout_ms = DEFAULT_TIMEOUT_MS
        if timeout_ms <= 0:
            timeout_ms = DEFAULT_TIMEOUT_MS
        offline_raw = str(source.get("LLM_OFFLINE") or "").strip().lower()
        return cls(
            api_key=api_key,
            model=model,
            timeout_ms=timeout_ms,
            offline=offline_raw in _TRUTHY,
        )

    @property
    def has_key(self) -> bool:
        return _looks_like_real_key(self.api_key)

    @property
    def enabled(self) -> bool:
        """True only when offline mode is off and a non-placeholder key is present."""
        return not self.offline and self.has_key

    @property
    def label(self) -> str:
        return f"gemini:{self.model}" if self.enabled else OFFLINE_LABEL


class GeminiClient:
    """Best-effort Gemini text generation.

    ``available`` tells callers whether an API call may be attempted. When it is
    False they must use their deterministic fallback. ``generate`` never raises:
    missing SDK, bad key, timeout, quota errors and empty replies all yield None.
    """

    def __init__(self, config: LlmConfig | None = None) -> None:
        self.config = config or LlmConfig.from_env()
        self._sdk_client: Any = None
        self.last_error: str | None = None

    @property
    def available(self) -> bool:
        return self.config.enabled

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def label(self) -> str:
        return self.config.label

    def _get_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        from google import genai
        from google.genai import types

        self._sdk_client = genai.Client(
            api_key=self.config.api_key,
            http_options=types.HttpOptions(timeout=self.config.timeout_ms),
        )
        return self._sdk_client

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        max_output_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str | None:
        """Return generated text, or None when unavailable or on any failure."""
        if not self.available or not isinstance(prompt, str) or not prompt.strip():
            return None
        self.last_error = None
        try:
            from google.genai import types

            client = self._get_client()
            config = types.GenerateContentConfig(
                max_output_tokens=max_output_tokens,
                temperature=temperature,
            )
            if system_instruction:
                config.system_instruction = system_instruction
            response = client.models.generate_content(
                model=self.config.model,
                contents=prompt,
                config=config,
            )
            text = response.text
            if text is None:
                self.last_error = "empty response"
                return None
            cleaned = str(text).strip()
            if not cleaned:
                self.last_error = "empty response"
                return None
            return cleaned
        except Exception as exc:  # pragma: no cover - depends on network/SDK state
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.debug("Gemini request failed: %s", self.last_error)
            return None
