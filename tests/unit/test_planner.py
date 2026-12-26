"""Tests for the natural-language planner (offline parser + Gemini validation)."""
from __future__ import annotations

import json

import pytest

from adt.llm import planner as planner_mod
from adt.llm.gemini import GeminiClient, LlmConfig
from adt.llm.planner import Plan, plan_command
from adt.models import Scenario, WORKFLOWS
from tests.support import FakeLLM

# ------------------------------------------------------------- offline parsing


def test_empty_command_defaults_to_full_cycle(scenarios):
    plan = plan_command("   ", scenarios, llm=None)
    assert plan.workflow == "full_cycle"
    assert plan.scenario == ""
    assert plan.patient_ref == ""
    assert plan.overrides == {}
    assert plan.source == "offline"
    assert "Empty command" in plan.note
    assert "defaulted to full_cycle" in plan.note


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("admit John Doe", "admit"),
        ("register Priya Sharma", "admit"),
        ("new patient Priya Sharma", "admit"),
        ("assess John Doe", "assess"),
        ("initial assessment for John Doe", "assess"),
        ("record a care round for John Doe", "care"),
        ("rounds for John Doe", "care"),
        ("transfer John Doe to ICU", "transfer"),
        ("move John Doe to ICU", "transfer"),
        ("discharge John Doe", "discharge"),
        ("send John home", "discharge"),
        ("going home for John Doe", "discharge"),
        ("run full cycle for John Doe", "full_cycle"),
        ("complete journey for John Doe", "full_cycle"),
        ("end-to-end for John Doe", "full_cycle"),
        ("from admission to discharge for John Doe", "full_cycle"),
        ("everything for John Doe", "full_cycle"),
    ],
)
def test_workflow_keywords(command, expected, scenarios):
    assert plan_command(command, scenarios).workflow == expected


def test_earliest_workflow_keyword_wins(scenarios):
    assert plan_command("transfer John Doe after care round", scenarios).workflow == "transfer"
    assert plan_command("care round before transfer for John Doe", scenarios).workflow == "care"


def test_no_workflow_keyword_defaults_with_note(scenarios):
    plan = plan_command("write up Priya for home", scenarios)
    assert plan.workflow == "full_cycle"
    assert plan.scenario == "priya-sharma"
    assert "No workflow keyword found" in plan.note


def test_workflow_keyword_inside_override_value_is_ignored(scenarios):
    command = 'John Doe admission_reason="transfer to ICU later" bed=GW-3'
    plan = plan_command(command, scenarios)
    assert plan.workflow == "full_cycle"
    assert "No workflow keyword found" in plan.note
    assert plan.overrides == {
        "admission": {"admission_reason": "transfer to ICU later", "bed": "GW-3"}
    }


@pytest.mark.parametrize(
    ("command", "expected_scenario"),
    [
        ("admit john-doe", "john-doe"),
        ("admit John Doe", "john-doe"),
        ("admit john doe", "john-doe"),
        ("admit Jane Roe", ""),
        ("assess Priya Sharma", "priya-sharma"),
        ("assess priya sharma", "priya-sharma"),
        ("assess priya-sharma", "priya-sharma"),
        ("assess Priya", "priya-sharma"),
        ("assess Priyaa", ""),
        ("assess nobody", ""),
    ],
)
def test_scenario_detection(command, expected_scenario, scenarios):
    assert plan_command(command, scenarios).scenario == expected_scenario


def test_scenario_detection_with_no_scenarios():
    plan = plan_command("admit John Doe bed=GW-2", {})
    assert plan.workflow == "admit"
    assert plan.scenario == ""
    assert plan.overrides == {"admission": {"bed": "GW-2"}}


def test_ambiguous_first_name_is_not_used_but_full_name_is():
    scenarios = {
        "alex-smith": Scenario(name="alex-smith", patient={"first_name": "Alex", "last_name": "Smith"}),
        "alex-jones": Scenario(name="alex-jones", patient={"first_name": "Alex", "last_name": "Jones"}),
    }
    assert plan_command("admit Alex", scenarios).scenario == ""
    assert plan_command("admit Alex Smith", scenarios).scenario == "alex-smith"
    assert plan_command("admit alex-jones", scenarios).scenario == "alex-jones"


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("discharge REG-2026-0001", "REG-2026-0001"),
        ("assess reg-2026-0001", "REG-2026-0001"),
        ("discharge MRN-100871", "MRN-100871"),
        ("discharge mrn-abc123", "MRN-ABC123"),
        ("discharge John Doe", ""),
    ],
)
def test_patient_reference_detection(command, expected, scenarios):
    assert plan_command(command, scenarios).patient_ref == expected


def test_offline_overrides_all_sections_and_types(scenarios):
    command = (
        "run full cycle for John Doe "
        "bed=GW-3 spo2=97 temperature_c=38.5 heart_rate=88 "
        'admission_reason="Pneumonia with SpO2=88% on air" '
        'care_note="Stable overnight" '
        'transfer_reason="Needs closer monitoring" '
        'discharge_follow_up="Respiratory clinic in 1 week" '
        "billing_cleared=no clinically_ready=yes consent=off"
    )
    plan = plan_command(command, scenarios)
    assert plan.workflow == "full_cycle"
    assert plan.scenario == "john-doe"
    assert plan.source == "offline"
    assert plan.overrides == {
        "patient": {"consent": False},
        "admission": {
            "bed": "GW-3",
            "admission_reason": "Pneumonia with SpO2=88% on air",
        },
        "assessment": {
            "spo2": 97,
            "temperature_c": 38.5,
            "heart_rate": 88,
        },
        "care": {"note": "Stable overnight"},
        "transfer": {"reason": "Needs closer monitoring"},
        "discharge": {
            "follow_up": "Respiratory clinic in 1 week",
            "billing_cleared": False,
            "clinically_ready": True,
        },
    }
    # Types are coerced, not left as strings.
    assert isinstance(plan.overrides["assessment"]["spo2"], int)
    assert isinstance(plan.overrides["assessment"]["temperature_c"], float)
    assert plan.overrides["discharge"]["billing_cleared"] is False
    assert plan.note == ""


def test_offline_dotted_section_field_and_quoted_override(scenarios):
    plan = plan_command(
        'transfer Priya Sharma transfer.reason="Ward observation after surgery" transfer.to_bed=GW-6',
        scenarios,
    )
    assert plan.workflow == "transfer"
    assert plan.scenario == "priya-sharma"
    assert plan.overrides == {
        "transfer": {"reason": "Ward observation after surgery", "to_bed": "GW-6"}
    }


def test_offline_bare_value_stops_at_whitespace(scenarios):
    plan = plan_command("admit John Doe bed=ED-1 consent=true", scenarios)
    assert plan.overrides == {"admission": {"bed": "ED-1"}, "patient": {"consent": True}}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("yes", True),
        ("true", True),
        ("on", True),
        ("1", True),
        ("no", False),
        ("false", False),
        ("off", False),
        ("0", False),
        ("YES", True),
        ("Off", False),
    ],
)
def test_offline_boolean_coercion(raw, expected, scenarios):
    plan = plan_command(f"discharge John Doe clinically_ready={raw}", scenarios)
    assert plan.overrides == {"discharge": {"clinically_ready": expected}}


def test_offline_unknown_field_is_skipped_with_note(scenarios):
    plan = plan_command("admit John Doe bed=ED-1 nonsense=1", scenarios)
    assert plan.overrides == {"admission": {"bed": "ED-1"}}
    assert "skipped unknown field 'nonsense'" in plan.note


def test_offline_unknown_section_is_skipped_with_note(scenarios):
    plan = plan_command("admit John Doe bogus.x=1", scenarios)
    assert plan.overrides == {}
    assert "skipped unknown section in 'bogus.x'" in plan.note


@pytest.mark.parametrize(
    ("assignment", "workflow", "expected_note_fragment"),
    [
        ("spo2=97", "admit", "skipped assessment.spo2 (not allowed for workflow 'admit')"),
        ("care_note=x", "admit", "skipped care.note (not allowed for workflow 'admit')"),
        ("bed=ED-1", "care", "skipped admission.bed (not allowed for workflow 'care')"),
        ("follow_up=x", "assess", "skipped discharge.follow_up (not allowed for workflow 'assess')"),
        ("reason=x", "discharge", "skipped transfer.reason (not allowed for workflow 'discharge')"),
    ],
)
def test_offline_disallowed_section_for_workflow(
    assignment, workflow, expected_note_fragment, scenarios
):
    plan = plan_command(f"{workflow} Priya Sharma {assignment}", scenarios)
    assert plan.workflow == workflow
    assert plan.overrides == {}
    assert expected_note_fragment in plan.note


@pytest.mark.parametrize(
    ("assignment", "expected_note_fragment"),
    [
        ("spo2=abc", "skipped assessment.spo2 (value 'abc' is not valid)"),
        ("spo2=true", "skipped assessment.spo2 (value 'true' is not valid)"),
        ("heart_rate=72.5", "skipped assessment.heart_rate (value '72.5' is not valid)"),
        ("temperature_c=warm", "skipped assessment.temperature_c (value 'warm' is not valid)"),
        ("consent=maybe", "skipped patient.consent (value 'maybe' is not valid)"),
        ("billing_cleared=perhaps", "skipped discharge.billing_cleared (value 'perhaps' is not valid)"),
    ],
)
def test_offline_invalid_values_are_skipped_with_note(assignment, expected_note_fragment, scenarios):
    plan = plan_command(f"run full cycle for John Doe {assignment}", scenarios)
    assert plan.overrides == {}
    assert expected_note_fragment in plan.note


def test_offline_non_whole_number_for_integer_field_is_rejected(scenarios):
    plan = plan_command("assess John Doe heart_rate=72.25 spo2=96", scenarios)
    assert plan.overrides == {"assessment": {"spo2": 96}}
    assert "skipped assessment.heart_rate" in plan.note


def test_offline_accepts_getter_values_with_equals_inside_quotes(scenarios):
    plan = plan_command('admit John Doe admission_reason="SpO2=88% on room air"', scenarios)
    assert plan.overrides["admission"]["admission_reason"] == "SpO2=88% on room air"


def test_plan_to_dict():
    plan = Plan(
        workflow="admit",
        scenario="john-doe",
        patient_ref="",
        overrides={"admission": {"bed": "GW-3"}},
        source="offline",
        note="hello",
    )
    assert plan.to_dict() == {
        "workflow": "admit",
        "scenario": "john-doe",
        "patient_ref": "",
        "overrides": {"admission": {"bed": "GW-3"}},
        "source": "offline",
        "note": "hello",
    }


# ----------------------------------------------------------------- Gemini path

VALID_GEMINI_PAYLOAD = {
    "workflow": "Full-Cycle",
    "scenario": "Priya Sharma",
    "patient_ref": "REG-2026-0001",
    "overrides": {
        "admission": {"bed": "ED-1"},
        "assessment": {"spo2": "97", "temperature_c": 38.5},
        "discharge": {"billing_cleared": "no", "clinically_ready": True},
    },
    "note": "  arranged by Gemini  ",
}


def test_gemini_plan_is_validated_and_normalized(scenarios):
    fake = FakeLLM(reply=json.dumps(VALID_GEMINI_PAYLOAD))
    plan = plan_command("care for Priya Sharma", scenarios, fake)

    assert plan.source == "gemini"
    assert plan.workflow == "full_cycle"
    assert plan.scenario == "priya-sharma"
    assert plan.patient_ref == "REG-2026-0001"
    assert plan.overrides == {
        "admission": {"bed": "ED-1"},
        "assessment": {"spo2": 97, "temperature_c": 38.5},
        "discharge": {"billing_cleared": False, "clinically_ready": True},
    }
    assert isinstance(plan.overrides["assessment"]["spo2"], int)
    assert plan.note == "arranged by Gemini"

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["max_output_tokens"] == 500
    assert call["temperature"] == 0.0
    assert "JSON" in call["system_instruction"]
    assert "COMMAND:\ncare for Priya Sharma" in call["prompt"]
    assert '"priya-sharma"' in call["prompt"] and '"john-doe"' in call["prompt"]
    assert "workflow_sections" in call["prompt"]
    assert "allowed_override_fields_by_section" in call["prompt"]


def test_gemini_plan_accepts_fenced_json(scenarios):
    raw = "```json\n" + json.dumps({"workflow": "admit", "scenario": "john-doe"}) + "\n```"
    plan = plan_command("admit John Doe", scenarios, FakeLLM(reply=raw))
    assert plan.source == "gemini"
    assert plan.workflow == "admit"
    assert plan.scenario == "john-doe"
    assert plan.patient_ref == ""
    assert plan.overrides == {}
    assert plan.note == ""


def test_gemini_plan_minimal_object_uses_defaults(scenarios):
    plan = plan_command("x", scenarios, FakeLLM(reply='{"workflow": "discharge"}'))
    assert plan.source == "gemini"
    assert plan == Plan(
        workflow="discharge", scenario="", patient_ref="", overrides={}, source="gemini", note=""
    )


def test_gemini_plan_normalizes_dashed_workflow_and_note_truncation(scenarios):
    payload = {"workflow": "full-cycle", "scenario": "", "note": "n" * 600}
    plan = plan_command("x", scenarios, FakeLLM(reply=json.dumps(payload)))
    assert plan.source == "gemini"
    assert plan.workflow == "full_cycle"
    assert len(plan.note) == 500


def test_gemini_plan_override_text_value_must_be_under_limit(scenarios):
    payload = {
        "workflow": "discharge",
        "overrides": {"discharge": {"follow_up": "x" * 4000}},
    }
    plan = plan_command("x", scenarios, FakeLLM(reply=json.dumps(payload)))
    assert plan.source == "gemini"
    assert len(plan.overrides["discharge"]["follow_up"]) == 4000


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        "[]",
        '"just a string"',
        "null",
        "123",
        "```json\nnot json\n```",
        "   ",
        "{}",
        '{"workflow": 123}',
        '{"workflow": "unknown_workflow"}',
        '{"workflow": "admit", "scenario": "nobody"}',
        '{"workflow": "admit", "scenario": 5}',
        '{"workflow": "admit", "patient_ref": "X-123"}',
        '{"workflow": "admit", "patient_ref": 42}',
        '{"workflow": "admit", "patient_ref": "REG-1 extra"}',
        '{"workflow": "admit", "patient_ref": ["REG-1"]}',
        '{"workflow": "admit", "overrides": []}',
        '{"workflow": "admit", "overrides": {"assessment": {"spo2": 97}}}',
        '{"workflow": "admit", "overrides": {"admission": {"spo2": 97}}}',
        '{"workflow": "admit", "overrides": {"admission": "GW-2"}}',
        '{"workflow": "admit", "overrides": {"admission": {"bed": ["GW-2"]}}}',
        '{"workflow": "admit", "overrides": {"patient": {"consent": "maybe"}}}',
        '{"workflow": "assess", "overrides": {"assessment": {"spo2": "abc"}}}',
        '{"workflow": "assess", "overrides": {"assessment": {"heart_rate": 72.5}}}',
        '{"workflow": "assess", "overrides": {"assessment": {"spo2": true}}}',
        '{"workflow": "discharge", "overrides": {"discharge": {"follow_up": "' + "x" * 4001 + '"}}}',
        '{"workflow": "discharge", "note": 123}',
        '{"workflow": "discharge", "note": ["hi"]}',
    ],
)
def test_invalid_gemini_plan_falls_back_to_offline_parser(raw, scenarios):
    fake = FakeLLM(reply=raw)
    plan = plan_command("admit Priya Sharma bed=ED-1", scenarios, fake)
    assert len(fake.calls) == 1
    assert plan.source == "offline"
    assert plan.workflow == "admit"
    assert plan.scenario == "priya-sharma"
    assert plan.overrides == {"admission": {"bed": "ED-1"}}
    assert plan.note == "Gemini plan was invalid; used offline parser"


@pytest.mark.parametrize("raw", [None, ""])
def test_empty_gemini_reply_falls_back_to_offline_parser(raw, scenarios):
    fake = FakeLLM(reply=raw)
    plan = plan_command("admit Priya Sharma bed=ED-1", scenarios, fake)
    assert len(fake.calls) == 1
    assert plan.source == "offline"
    assert plan.workflow == "admit"
    assert plan.overrides == {"admission": {"bed": "ED-1"}}
    assert plan.note == "Gemini returned no plan; used offline parser"


def test_gemini_exception_falls_back_to_offline_parser(scenarios):
    fake = FakeLLM(exc=TimeoutError("network down"))
    plan = plan_command("admit Priya Sharma bed=ED-1", scenarios, fake)
    assert len(fake.calls) == 1
    assert plan.source == "offline"
    assert plan.workflow == "admit"
    assert plan.note == "Gemini returned no plan; used offline parser"


def test_unavailable_gemini_is_never_called(scenarios):
    fake = FakeLLM(reply=json.dumps({"workflow": "discharge"}), available=False)
    plan = plan_command("admit Priya Sharma bed=ED-1", scenarios, fake)
    assert fake.calls == []
    assert plan.source == "offline"
    assert plan.workflow == "admit"


def test_offline_gemini_client_never_calls_api(scenarios):
    client = GeminiClient(LlmConfig(api_key="", offline=True))
    assert client.available is False
    plan = plan_command("admit Priya Sharma bed=ED-1", scenarios, client)
    assert plan.source == "offline"
    assert plan.workflow == "admit"


def test_gemini_fallback_keeps_offline_notes(scenarios):
    fake = FakeLLM(reply="nonsense")
    plan = plan_command("John Doe bed=ED-1 nonsense=1", scenarios, fake)
    assert plan.source == "offline"
    assert plan.workflow == "full_cycle"
    assert plan.note.startswith("Gemini plan was invalid; used offline parser; ")
    assert "skipped unknown field 'nonsense'" in plan.note


def test_planner_module_exposes_all_workflows():
    assert set(WORKFLOWS) == {"full_cycle", "admit", "assess", "care", "transfer", "discharge"}
    assert planner_mod._PATIENT_REF_RE.fullmatch("REG-2026-0001")
    assert planner_mod._PATIENT_REF_RE.fullmatch("MRN-100234")
    assert not planner_mod._PATIENT_REF_RE.fullmatch("reg-2026-0001")
