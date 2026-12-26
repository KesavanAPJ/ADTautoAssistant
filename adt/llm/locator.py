"""AI-assisted selector healing: choose one live DOM candidate, nothing else.

When a known selector stops matching, the driver collects candidate elements
from the current page and asks Gemini to pick one by index. Gemini sees the
human description and a numbered list of candidates and must reply with only
``{"index": n}``. We validate that the index is a real integer in range and map
it back to the candidate's selector. Offline mode never calls the LLM.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from adt.llm.gemini import GeminiClient

_CANDIDATE_HINT_KEYS = (
    "selector",
    "tag",
    "role",
    "type",
    "testid",
    "id",
    "name",
    "text",
    "aria_label",
    "placeholder",
    "href",
)

_SYSTEM = (
    "You map a failed UI element description to the single best matching candidate element. "
    "You are given a numbered list of live DOM candidates (0-based). "
    'Reply with ONLY a JSON object of the form {"index": <integer>} and nothing else. '
    "The index must refer to one of the listed candidates. Never explain your choice."
)


def _describe_candidate(candidate: Any) -> dict[str, Any]:
    if isinstance(candidate, Mapping):
        info: dict[str, Any] = {}
        for key in _CANDIDATE_HINT_KEYS:
            value = candidate.get(key)
            if value is None or value == "":
                continue
            text = str(value)
            info[key] = text[:160]
        return info
    return {"selector": str(candidate)[:200]}


def _selector_of(candidate: Any) -> str | None:
    if isinstance(candidate, Mapping):
        for key in ("selector", "css"):
            value = candidate.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None
    if isinstance(candidate, str) and candidate.strip():
        return candidate.strip()
    return None


def _parse_index(raw: str, count: int) -> int | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or set(payload) != {"index"}:
        return None
    index = payload.get("index")
    # bool is a subclass of int in Python; reject it explicitly.
    if type(index) is not int:
        return None
    if not (0 <= index < count):
        return None
    return index


def heal_selector(
    description: str,
    candidates: Sequence[Any],
    llm: GeminiClient | None = None,
) -> str | None:
    """Ask Gemini to pick a candidate; return its real selector or None.

    ``candidates`` is a sequence of selector strings or mappings containing a
    ``selector`` key plus optional descriptive hints (tag, role, text, id...).
    Returns None offline, when there are no candidates, or when the reply is
    invalid. Never raises.
    """
    if llm is None or not getattr(llm, "available", False):
        return None
    if not candidates or not isinstance(description, str):
        return None

    lines = [f"Description of the element that failed: {description}"]
    finder = description
    # If the description follows "selector | purpose", include both parts.
    if "|" in description:
        left, right = description.split("|", 1)
        lines.append(f"Failed selector: {left.strip()}")
        lines.append(f"Purpose: {right.strip()}")
        finder = right.strip() or description
    lines.append("")
    lines.append("Candidates (0-based):")
    for idx, candidate in enumerate(candidates):
        lines.append(f"{idx}: {json.dumps(_describe_candidate(candidate), ensure_ascii=False)}")
    lines.append("")
    lines.append(f"Choose the candidate that best matches: {finder}")
    lines.append('Return ONLY JSON like {"index": 0}.')
    prompt = "\n".join(lines)

    try:
        raw = llm.generate(
            prompt,
            system_instruction=_SYSTEM,
            max_output_tokens=60,
            temperature=0.0,
        )
    except Exception:
        return None
    index = _parse_index(raw, len(candidates))
    if index is None:
        return None
    return _selector_of(candidates[index])
