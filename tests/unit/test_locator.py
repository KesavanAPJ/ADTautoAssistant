"""Tests for AI selector healing: pick one live candidate index, strictly validated."""
from __future__ import annotations

import json

import pytest

from adt.llm.locator import heal_selector
from tests.support import FakeLLM

CANDIDATES = [
    {
        "selector": "#first_name",
        "tag": "input",
        "type": "text",
        "id": "first_name",
        "name": "first_name",
        "placeholder": "e.g. John",
    },
    {
        "selector": '[data-testid="submit-admission"]',
        "tag": "button",
        "type": "submit",
        "testid": "submit-admission",
        "text": "Admit patient",
    },
]

SYSTEM_HINT = '{"index": <integer>}'


def test_mapping_candidate_selected_by_index_and_prompt_contains_hints():
    fake = FakeLLM(reply='{"index": 1}')
    description = '[data-testid="submit-admission-V2"] | Admit patient submit button on the admission form'

    selector = heal_selector(description, CANDIDATES, fake)

    assert selector == '[data-testid="submit-admission"]'
    assert len(fake.calls) == 1
    call = fake.calls[0]
    prompt = call["prompt"]
    assert prompt.startswith(
        'Description of the element that failed: [data-testid="submit-admission-V2"] | Admit patient submit button on the admission form'
    )
    assert 'Failed selector: [data-testid="submit-admission-V2"]' in prompt
    assert "Purpose: Admit patient submit button on the admission form" in prompt
    assert "Candidates (0-based):" in prompt
    lines = prompt.splitlines()
    first = next(line for line in lines if line.startswith("0: {"))
    second = next(line for line in lines if line.startswith("1: {"))
    assert first == (
        '0: {"selector": "#first_name", "tag": "input", "type": "text", '
        '"id": "first_name", "name": "first_name", "placeholder": "e.g. John"}'
    )
    assert second == (
        '1: {"selector": "[data-testid=\\"submit-admission\\"]", "tag": "button", '
        '"type": "submit", "testid": "submit-admission", "text": "Admit patient"}'
    )
    assert "Choose the candidate that best matches: Admit patient submit button on the admission form" in prompt
    assert 'Return ONLY JSON like {"index": 0}.' in prompt
    assert call["max_output_tokens"] == 60
    assert call["temperature"] == 0.0
    assert SYSTEM_HINT in call["system_instruction"]
    assert "0-based" in call["system_instruction"]
    assert "Never explain" in call["system_instruction"]


def test_description_without_pipe_is_used_as_the_finder():
    fake = FakeLLM(reply='{"index": 0}')
    selector = heal_selector("Find the first name input", CANDIDATES, fake)
    assert selector == "#first_name"
    prompt = fake.calls[0]["prompt"]
    assert "Failed selector:" not in prompt
    assert "Purpose:" not in prompt
    assert "Choose the candidate that best matches: Find the first name input" in prompt
    # Blank hints are omitted from candidate JSON.
    assert '"placeholder": ""' not in prompt


def test_string_candidates_return_the_exact_string():
    candidates = ["#alpha", "#beta"]
    assert heal_selector("pick beta", candidates, FakeLLM(reply='{"index": 1}')) == "#beta"
    fake = FakeLLM(reply='  {"index": 0}\n')
    assert heal_selector("pick alpha", candidates, fake) == "#alpha"
    prompt = fake.calls[0]["prompt"]
    assert '0: {"selector": "#alpha"}' in prompt
    assert '1: {"selector": "#beta"}' in prompt


def test_cjs_candidate_key_and_whitespace_are_stripped():
    candidates = [{"css": "  #from-css  ", "tag": "input"}]
    fake = FakeLLM(reply='{"index": 0}')
    assert heal_selector("pick the input", candidates, fake) == "#from-css"
    assert '"tag": "input"' in fake.calls[0]["prompt"]


def test_candidate_mapping_without_selector_returns_none():
    assert heal_selector("x", [{"tag": "input"}], FakeLLM(reply='{"index": 0}')) is None
    assert heal_selector("x", [{"selector": "   "}], FakeLLM(reply='{"index": 0}')) is None


def test_long_candidate_hints_are_truncated():
    candidate = {"selector": "#x", "text": "T" * 300}
    fake = FakeLLM(reply='{"index": 0}')
    heal_selector("x", [candidate], fake)
    prompt = fake.calls[0]["prompt"]
    assert "T" * 160 in prompt
    assert "T" * 161 not in prompt


def test_offline_or_missing_llm_never_calls_anything():
    assert heal_selector("find submit", CANDIDATES, None) is None
    fake = FakeLLM(reply='{"index": 0}', available=False)
    assert heal_selector("find submit", CANDIDATES, fake) is None
    assert fake.calls == []


def test_no_candidates_or_bad_description_returns_none_without_llm_call():
    fake = FakeLLM(reply='{"index": 0}')
    assert heal_selector("find submit", [], fake) is None
    assert heal_selector("find submit", None, fake) is None  # type: ignore[arg-type]
    assert heal_selector(None, CANDIDATES, fake) is None  # type: ignore[arg-type]
    assert heal_selector(123, CANDIDATES, fake) is None  # type: ignore[arg-type]
    assert fake.calls == []


@pytest.mark.parametrize(
    "reply",
    [
        None,
        "",
        "   ",
        "not json",
        "[]",
        '"just a string"',
        "0",
        '{"index": true}',
        '{"index": false}',
        '{"index": 0.0}',
        '{"index": "0"}',
        '{"index": null}',
        '{"index": [0]}',
        '{"index": {"value": 0}}',
        '{"index": -1}',
        '{"index": 2}',
        '{"index": 99}',
        '{"index": 0, "extra": 1}',
        '{"idx": 0}',
        '{"index": 0} trailing text',
        '```json\n{"index": 0}\n```',
        '```\n{"index": 0}\n```',
    ],
)
def test_invalid_replies_are_rejected(reply):
    fake = FakeLLM(reply=reply)
    assert heal_selector("find submit", CANDIDATES, fake) is None
    assert len(fake.calls) == 1


def test_generate_exception_returns_none():
    fake = FakeLLM(exc=TimeoutError("network down"))
    assert heal_selector("find submit", CANDIDATES, fake) is None
    assert len(fake.calls) == 1


def test_valid_index_at_last_position_with_surrounding_whitespace():
    candidates = ["#a", "#b", "#c"]
    fake = FakeLLM(reply='\n  {"index": 2}  \n')
    assert heal_selector("pick the third", candidates, fake) == "#c"


def test_prompt_renders_candidates_as_json_lines_with_indices():
    candidates = [{"selector": "#a"}, {"selector": "#b"}]
    fake = FakeLLM(reply='{"index": 1}')
    assert heal_selector("pick b", candidates, fake) == "#b"
    lines = fake.calls[0]["prompt"].splitlines()
    numbered = [line for line in lines if line[:1].isdigit() and ": {" in line]
    assert numbered == ['0: {"selector": "#a"}', '1: {"selector": "#b"}']
    for line in numbered:
        index = int(line.split(":", 1)[0])
        json.loads(line.split(": ", 1)[1])
        assert 0 <= index < len(candidates)
