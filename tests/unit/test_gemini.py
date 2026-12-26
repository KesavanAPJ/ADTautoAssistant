"""Tests for the thin Gemini wrapper: env config, key filtering, failure tolerance."""
from __future__ import annotations

from typing import Any

import pytest

from adt.llm.gemini import (
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_MS,
    OFFLINE_LABEL,
    GeminiClient,
    LlmConfig,
)

# ------------------------------------------------------------------ LlmConfig


def test_from_env_defaults_when_empty():
    config = LlmConfig.from_env({})
    assert config.api_key == ""
    assert config.model == DEFAULT_MODEL
    assert config.timeout_ms == DEFAULT_TIMEOUT_MS
    assert config.offline is False
    assert config.has_key is False
    assert config.enabled is False
    assert config.label == OFFLINE_LABEL


def test_from_env_reads_all_values():
    config = LlmConfig.from_env(
        {
            "GEMINI_API_KEY": "AIzaSyA1b2C3d4E5f6G7h8I9j0",
            "GEMINI_MODEL": "gemini-custom-model",
            "LLM_TIMEOUT_MS": "12345",
            "LLM_OFFLINE": "0",
        }
    )
    assert config.api_key == "AIzaSyA1b2C3d4E5f6G7h8I9j0"
    assert config.model == "gemini-custom-model"
    assert config.timeout_ms == 12345
    assert config.offline is False
    assert config.has_key is True
    assert config.enabled is True
    assert config.label == "gemini:gemini-custom-model"


def test_blank_model_falls_back_to_default():
    assert LlmConfig.from_env({"GEMINI_MODEL": "   "}).model == DEFAULT_MODEL


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", " On "])
def test_offline_flag_truthy_values(raw):
    assert LlmConfig.from_env({"LLM_OFFLINE": raw}).offline is True


@pytest.mark.parametrize("raw", ["0", "false", "", "no", "off", "nope"])
def test_offline_flag_falsy_values(raw):
    assert LlmConfig.from_env({"LLM_OFFLINE": raw}).offline is False


@pytest.mark.parametrize("raw", ["abc", "", "0", "-5", "12.5"])
def test_invalid_or_nonpositive_timeout_uses_default(raw):
    assert LlmConfig.from_env({"LLM_TIMEOUT_MS": raw}).timeout_ms == DEFAULT_TIMEOUT_MS


@pytest.mark.parametrize(
    "key",
    [
        "",
        "   ",
        "your-gemini-api-key-here",
        "YOUR-GEMINI-API-KEY-HERE",
        "your-api-key",
        "your_key_here",
        "replace-me",
        "changeme",
        "placeholder",
        "some-EXAMPLE-key",
        "api-key",
        "none",
        "null",
        "<your-key>",
    ],
)
def test_placeholder_keys_are_rejected(key):
    config = LlmConfig.from_env({"GEMINI_API_KEY": key})
    assert config.has_key is False
    assert config.enabled is False
    assert config.label == OFFLINE_LABEL


def test_real_looking_key_enables_client_unless_offline():
    env = {"GEMINI_API_KEY": "AIzaSyA1b2C3d4E5f6G7h8I9j0"}
    enabled = LlmConfig.from_env(env)
    assert enabled.has_key is True
    assert enabled.enabled is True
    assert enabled.label == f"gemini:{DEFAULT_MODEL}"

    offline = LlmConfig.from_env({**env, "LLM_OFFLINE": "1"})
    assert offline.has_key is True
    assert offline.enabled is False
    assert offline.label == OFFLINE_LABEL


# --------------------------------------------------------------- GeminiClient


def test_client_properties_delegate_to_config():
    client = GeminiClient(LlmConfig(api_key="", model="gemini-x", offline=True))
    assert client.available is False
    assert client.model == "gemini-x"
    assert client.label == OFFLINE_LABEL
    assert client.last_error is None


def test_generate_returns_none_when_unavailable_without_calling_sdk(monkeypatch):
    client = GeminiClient(LlmConfig(api_key="", offline=False))
    called = False

    def fail_get_client() -> Any:
        nonlocal called
        called = True
        raise AssertionError("_get_client must not be called while unavailable")

    monkeypatch.setattr(client, "_get_client", fail_get_client)
    assert client.available is False
    assert client.generate("hello") is None
    assert called is False


@pytest.mark.parametrize("prompt", ["", "   ", None, 123])
def test_generate_returns_none_for_blank_or_non_string_prompt(prompt):
    config = LlmConfig(api_key="AIzaSyA1b2C3d4E5f6G7h8I9j0")
    client = GeminiClient(config)
    assert client.available is True
    assert client.generate(prompt) is None  # type: ignore[arg-type]


class _FakeResponse:
    def __init__(self, text: Any) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, response: Any = None, exc: BaseException | None = None) -> None:
        self.response = response
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return self.response


class _FakeSdk:
    def __init__(self, models: _FakeModels) -> None:
        self.models = models


def _available_client(sdk: _FakeSdk) -> GeminiClient:
    client = GeminiClient(
        LlmConfig(api_key="AIzaSyA1b2C3d4E5f6G7h8I9j0", model="gemini-test", timeout_ms=4321)
    )
    client._get_client = lambda: sdk  # type: ignore[method-assign]
    return client


def test_generate_success_strips_text_and_passes_options():
    models = _FakeModels(_FakeResponse("  Drafted text.  \n"))
    client = _available_client(_FakeSdk(models))

    text = client.generate(
        "Write something",
        system_instruction="Only use facts",
        max_output_tokens=321,
        temperature=0.1,
    )

    assert text == "Drafted text."
    assert client.last_error is None
    assert len(models.calls) == 1
    call = models.calls[0]
    assert call["model"] == "gemini-test"
    assert call["contents"] == "Write something"
    config = call["config"]
    assert config.max_output_tokens == 321
    assert config.temperature == 0.1
    assert config.system_instruction == "Only use facts"


def test_generate_without_system_instruction_leaves_it_unset():
    models = _FakeModels(_FakeResponse("ok"))
    client = _available_client(_FakeSdk(models))
    assert client.generate("hello") == "ok"
    assert getattr(models.calls[0]["config"], "system_instruction", None) in (None, "")


@pytest.mark.parametrize("text", [None, "", "   \n  "])
def test_generate_empty_response_returns_none_and_sets_error(text):
    models = _FakeModels(_FakeResponse(text))
    client = _available_client(_FakeSdk(models))
    assert client.generate("hello") is None
    assert client.last_error == "empty response"


def test_generate_swallows_sdk_exceptions():
    models = _FakeModels(exc=TimeoutError("request timed out"))
    client = _available_client(_FakeSdk(models))
    assert client.generate("hello") is None
    assert client.last_error is not None
    assert "TimeoutError" in client.last_error
    assert "request timed out" in client.last_error


def test_generate_resets_last_error_after_a_later_success():
    models = _FakeModels(exc=RuntimeError("boom"))
    client = _available_client(_FakeSdk(models))
    assert client.generate("hello") is None
    assert client.last_error is not None

    models.exc = None
    models.response = _FakeResponse("recovered")
    assert client.generate("hello") == "recovered"
    assert client.last_error is None
