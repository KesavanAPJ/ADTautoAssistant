"""Natural-language command -> validated Plan.

Gemini may propose a plan when available, but every field is re-validated here.
When Gemini is unavailable, invalid, or returns nonsense, a deterministic
keyword + ``key=value`` parser builds the plan instead. The planner only maps
words to allowed actions and scenario override fields -- it never decides
clinical rules; the Flask store remains the source of truth for those.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from adt.models import (
    OVERRIDE_FIELDS,
    WORKFLOW_SECTIONS,
    WORKFLOWS,
    Scenario,
)
from adt.llm.gemini import GeminiClient

_BOOL_FIELDS = {"consent", "clinically_ready", "billing_cleared"}
_INT_FIELDS = {"heart_rate", "respiratory_rate", "bp_systolic", "bp_diastolic", "spo2"}
_FLOAT_FIELDS = {"temperature_c"}
_TRUE_WORDS = {"true", "yes", "y", "on", "1"}
_FALSE_WORDS = {"false", "no", "n", "off", "0"}

# Field name -> section, since every override field is unique across sections.
_FIELD_SECTION: dict[str, str] = {
    name: section for section, names in OVERRIDE_FIELDS.items() for name in names
}


@dataclass
class Plan:
    """A validated roadmap for one automation run."""

    workflow: str
    scenario: str = ""
    patient_ref: str = ""
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    source: str = "offline"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ coercion
def _coerce_value(section: str, key: str, value: Any) -> tuple[bool, Any]:
    """Validate/convert one override value. Returns (ok, converted)."""
    if key in _BOOL_FIELDS:
        if isinstance(value, bool):
            return True, value
        if isinstance(value, (int, float)) and value in (0, 1):
            return True, bool(value)
        if isinstance(value, str):
            low = value.strip().lower()
            if low in _TRUE_WORDS:
                return True, True
            if low in _FALSE_WORDS:
                return True, False
        return False, None

    if key in _INT_FIELDS or key in _FLOAT_FIELDS:
        if isinstance(value, bool):
            return False, None
        if not isinstance(value, (int, float, str)):
            return False, None
        text = str(value).strip()
        if not text:
            return False, None
        try:
            number = float(text)
        except ValueError:
            return False, None
        if key in _INT_FIELDS:
            if abs(number - round(number)) > 1e-9:
                return False, None
            return True, int(round(number))
        return True, float(number)

    if value is None or isinstance(value, (bool, dict, list, tuple, set)):
        return False, None
    text = str(value).strip()
    if len(text) > 4000:
        return False, None
    return True, text


def _add_override(
    overrides: dict[str, dict[str, Any]],
    workflow: str,
    section: str,
    key: str,
    raw_value: Any,
) -> str | None:
    """Add a validated override in-place. Returns a note string when skipped."""
    if section not in WORKFLOW_SECTIONS.get(workflow, ()):
        return f"skipped {section}.{key} (not allowed for workflow '{workflow}')"
    if key not in OVERRIDE_FIELDS.get(section, ()):
        return f"skipped unknown field {section}.{key}"
    ok, converted = _coerce_value(section, key, raw_value)
    if not ok:
        return f"skipped {section}.{key} (value {raw_value!r} is not valid)"
    overrides.setdefault(section, {})[key] = converted
    return None


# ------------------------------------------------------------ Gemini validation
def _resolve_scenario_name(raw: Any, scenarios: Mapping[str, Scenario]) -> tuple[bool, str]:
    """Return (valid, key). Blank is valid and resolves to ''."""
    if raw is None:
        return True, ""
    if not isinstance(raw, str):
        return False, ""
    text = raw.strip()
    if not text:
        return True, ""
    if text in scenarios:
        return True, text
    low = text.lower()
    for key, scenario in scenarios.items():
        aliases = {
            key.lower(),
            key.replace("-", " ").replace("_", " ").lower(),
            f"{scenario.patient.get('first_name', '')} {scenario.patient.get('last_name', '')}".strip().lower(),
        }
        if low in aliases:
            return True, key
    return False, ""


def _validate_llm_plan(data: Any, scenarios: Mapping[str, Scenario]) -> Plan | None:
    """Strictly re-validate a Gemini-supplied plan object. None means reject."""
    if not isinstance(data, dict):
        return None

    workflow_raw = data.get("workflow")
    if not isinstance(workflow_raw, str):
        return None
    workflow = workflow_raw.strip().lower().replace("-", "_").replace(" ", "_")
    if workflow not in WORKFLOWS:
        return None

    valid_scenario, scenario = _resolve_scenario_name(data.get("scenario"), scenarios)
    if not valid_scenario:
        return None

    raw_ref = data.get("patient_ref")
    if raw_ref is None:
        patient_ref = ""
    elif isinstance(raw_ref, str):
        patient_ref = raw_ref.strip()
    else:
        return None
    if patient_ref and not _PATIENT_REF_RE.fullmatch(patient_ref):
        return None
    patient_ref = patient_ref.upper()

    raw_overrides = data.get("overrides")
    if raw_overrides is None:
        raw_overrides = {}
    if not isinstance(raw_overrides, dict):
        return None

    allowed_sections = set(WORKFLOW_SECTIONS[workflow])
    overrides: dict[str, dict[str, Any]] = {}
    for section, values in raw_overrides.items():
        if not isinstance(section, str) or section not in allowed_sections:
            return None
        if section not in OVERRIDE_FIELDS or not isinstance(values, dict):
            return None
        allowed_fields = set(OVERRIDE_FIELDS[section])
        for key, value in values.items():
            if not isinstance(key, str) or key not in allowed_fields:
                return None
            ok, converted = _coerce_value(section, key, value)
            if not ok:
                return None
            overrides.setdefault(section, {})[key] = converted

    note_raw = data.get("note")
    if note_raw is None:
        note = ""
    elif isinstance(note_raw, str):
        note = note_raw.strip()[:500]
    else:
        return None

    return Plan(
        workflow=workflow,
        scenario=scenario,
        patient_ref=patient_ref,
        overrides=overrides,
        source="gemini",
        note=note,
    )


# ----------------------------------------------------------------- offline parse
_PATIENT_REF_RE = re.compile(r"^(?:REG|MRN)-[A-Za-z0-9-]+$")

_OVERRIDE_RE = re.compile(
    r"""(?<![\w.])(?P<key>[A-Za-z][A-Za-z0-9_.-]*)\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<bare>[^\s,;]+))"""
)

_FULL_CYCLE_PATTERNS = (
    re.compile(r"\bfull[\s\-_]*cycle\b", re.I),
    re.compile(r"\b(?:complete|whole|entire)\s+(?:cycle|journey)\b", re.I),
    re.compile(r"\bend[\s\-_]*to[\s\-_]*end\b", re.I),
    re.compile(r"\ball\s+stages\b", re.I),
    re.compile(r"\bfrom\s+admission\s+to\s+discharge\b", re.I),
    re.compile(r"\beverything\b", re.I),
)

_WORKFLOW_PATTERNS: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    (
        "admit",
        (
            re.compile(r"\badmi(?:t|ts|tted|ssion|ssions)\b", re.I),
            re.compile(r"\bregister(?:ing)?\b", re.I),
            re.compile(r"\bnew\s+patient\b", re.I),
        ),
    ),
    (
        "assess",
        (
            re.compile(r"\bassess(?:ment|ments|ed)?\b", re.I),
            re.compile(r"\binitial\s+assessment\b", re.I),
        ),
    ),
    (
        "care",
        (
            re.compile(r"\bcare\s+rounds?\b", re.I),
            re.compile(r"\brounds?\b", re.I),
            re.compile(r"\bcare\b", re.I),
        ),
    ),
    (
        "transfer",
        (
            re.compile(r"\btransfer(?:s|red|ring)?\b", re.I),
            re.compile(r"\bmove\b", re.I),
        ),
    ),
    (
        "discharge",
        (
            re.compile(r"\bdischarge(?:s|d)?\b", re.I),
            re.compile(r"\bsend\b(?:\s+\w+){0,3}\s+home\b", re.I),
            re.compile(r"\bsending\s+home\b", re.I),
            re.compile(r"\bgoing\s+home\b", re.I),
        ),
    ),
)

_REF_RE = re.compile(r"\b(?:REG-\d{4}-\d{4}|MRN-[A-Za-z0-9]+)\b", re.I)


def _detect_workflow(command: str) -> tuple[str, str]:
    """Return (workflow, note)."""
    for pattern in _FULL_CYCLE_PATTERNS:
        if pattern.search(command):
            return "full_cycle", ""

    best: tuple[int, str] | None = None
    for workflow, patterns in _WORKFLOW_PATTERNS:
        for pattern in patterns:
            match = pattern.search(command)
            if match and (best is None or match.start() < best[0]):
                best = (match.start(), workflow)
    if best is not None:
        return best[1], ""
    return "full_cycle", "No workflow keyword found; defaulted to full_cycle"


def _detect_scenario(command: str, scenarios: Mapping[str, Scenario]) -> str:
    """Match a scenario by key, full name, or a unique first name."""
    if not scenarios:
        return ""
    # Full key / full name matches first.
    for key in sorted(scenarios):
        scenario = scenarios[key]
        aliases = [key.replace("-", " ").replace("_", " ")]
        first = str(scenario.patient.get("first_name") or "").strip()
        last = str(scenario.patient.get("last_name") or "").strip()
        full = f"{first} {last}".strip()
        if full:
            aliases.append(full)
        for alias in aliases:
            if not alias:
                continue
            pattern = r"(?<![A-Za-z0-9])" + r"[\s\-_]+".join(
                re.escape(part) for part in alias.split()
            ) + r"(?![A-Za-z0-9])"
            if re.search(pattern, command, re.I):
                return key

    # Then unique first names.
    first_counts: dict[str, list[str]] = {}
    for key, scenario in scenarios.items():
        first = str(scenario.patient.get("first_name") or "").strip().lower()
        if first:
            first_counts.setdefault(first, []).append(key)
    for key in sorted(scenarios):
        first = str(scenarios[key].patient.get("first_name") or "").strip().lower()
        if first and len(first_counts.get(first, [])) == 1:
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(first) + r"(?![A-Za-z0-9])", command, re.I):
                return key
    return ""


def _offline_plan(command: str, scenarios: Mapping[str, Scenario]) -> Plan:
    notes: list[str] = []
    overrides: dict[str, dict[str, Any]] = {}

    # Extract key=value pairs and blank them out so their values cannot be
    # mistaken for workflow keywords or scenario names.
    spans: list[tuple[int, int]] = []
    raw_pairs: list[tuple[str, str]] = []
    for match in _OVERRIDE_RE.finditer(command):
        spans.append(match.span())
        value = (
            match.group("dq")
            if match.group("dq") is not None
            else match.group("sq")
            if match.group("sq") is not None
            else match.group("bare")
        )
        raw_pairs.append((match.group("key"), value))
    clean_parts: list[str] = []
    cursor = 0
    for start, end in spans:
        clean_parts.append(command[cursor:start])
        clean_parts.append(" ")
        cursor = end
    clean_parts.append(command[cursor:])
    clean_command = "".join(clean_parts)

    workflow, workflow_note = _detect_workflow(clean_command)
    if workflow_note:
        notes.append(workflow_note)

    scenario_key = _detect_scenario(clean_command, scenarios)
    ref_match = _REF_RE.search(clean_command)
    patient_ref = ref_match.group(0).upper() if ref_match else ""

    for raw_key, raw_value in raw_pairs:
        key = raw_key.lower().replace("-", "_")
        section: str | None = None
        field_name = key
        if "." in key:
            head, tail = key.split(".", 1)
            if head in OVERRIDE_FIELDS:
                section = head
                field_name = tail
            else:
                notes.append(f"skipped unknown section in '{raw_key}'")
                continue
        elif "_" in key and key.split("_", 1)[0] in OVERRIDE_FIELDS:
            # Also accept section_field, e.g. discharge_follow_up=...
            head, tail = key.split("_", 1)
            if tail in OVERRIDE_FIELDS.get(head, ()):
                section = head
                field_name = tail
        if section is None:
            section = _FIELD_SECTION.get(field_name)
            if section is None:
                notes.append(f"skipped unknown field '{raw_key}'")
                continue
        problem = _add_override(overrides, workflow, section, field_name, raw_value)
        if problem:
            notes.append(problem)

    return Plan(
        workflow=workflow,
        scenario=scenario_key,
        patient_ref=patient_ref,
        overrides=overrides,
        source="offline",
        note="; ".join(notes),
    )


# --------------------------------------------------------------- Gemini prompt
_PLANNER_SYSTEM = (
    "You convert a hospital ADT automation command into a single JSON object. "
    "You never make clinical decisions and never invent patients, beds, or fields. "
    "Return ONLY a JSON object with exactly these keys: "
    '"workflow" (one of the allowed workflows), '
    '"scenario" (one of the allowed scenario keys, or "" if the command does not name one), '
    '"patient_ref" (a REG-... or MRN-... reference found in the command, or ""), '
    '"overrides" (an object mapping allowed section names to objects of allowed field values), '
    '"note" (a short string, or ""). '
    "Use only workflows, scenarios, sections, and fields listed in the request. "
    "Fields must belong to sections allowed for the chosen workflow. "
    "Boolean fields accept true/false. No markdown fences, no commentary."
)


def _build_plan_prompt(command: str, scenarios: Mapping[str, Scenario]) -> str:
    scenario_lines = []
    for key in sorted(scenarios):
        sc = scenarios[key]
        full = f"{sc.patient.get('first_name', '')} {sc.patient.get('last_name', '')}".strip()
        scenario_lines.append(
            json.dumps(
                {"key": key, "patient": full, "title": sc.title},
                ensure_ascii=False,
            )
        )
    schema = {
        "workflows": list(WORKFLOWS),
        "scenario_keys": sorted(scenarios),
        "allowed_override_fields_by_section": {
            section: list(fields) for section, fields in OVERRIDE_FIELDS.items()
        },
        "workflow_sections": {
            workflow: list(sections) for workflow, sections in WORKFLOW_SECTIONS.items()
        },
    }
    return (
        f"COMMAND:\n{command}\n\n"
        f"SCENARIOS:\n" + ("\n".join(scenario_lines) if scenario_lines else "(none)") + "\n\n"
        f"SCHEMA:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Return only the JSON object now."
    )


def _parse_llm_json(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            cleaned = "\n".join(lines[1:])
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
        cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except (ValueError, TypeError):
        return None


# --------------------------------------------------------------------- public
def plan_command(
    command: str,
    scenarios: Mapping[str, Scenario],
    llm: GeminiClient | None = None,
) -> Plan:
    """Turn a natural-language command into a validated Plan."""
    text = (command or "").strip()
    if not text:
        plan = _offline_plan("", scenarios)
        plan.note = "; ".join(n for n in (plan.note, "Empty command; defaulted to full_cycle") if n)
        return plan

    fallback_reason: str | None = None
    if llm is not None and getattr(llm, "available", False):
        try:
            raw = llm.generate(
                _build_plan_prompt(text, scenarios),
                system_instruction=_PLANNER_SYSTEM,
                max_output_tokens=500,
                temperature=0.0,
            )
        except Exception:
            raw = None
        if raw:
            plan = _validate_llm_plan(_parse_llm_json(raw), scenarios)
            if plan is not None:
                return plan
            fallback_reason = "Gemini plan was invalid; used offline parser"
        else:
            fallback_reason = "Gemini returned no plan; used offline parser"

    plan = _offline_plan(text, scenarios)
    if fallback_reason:
        plan.note = "; ".join(n for n in (fallback_reason, plan.note) if n)
    return plan
