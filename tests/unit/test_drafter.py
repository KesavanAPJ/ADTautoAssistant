"""Tests for the drafter: fact-only templates, bounds, and Gemini validation."""
from __future__ import annotations

import json
from typing import Any, Callable

import pytest

from adt.llm.drafter import (
    EDUCATION_RANGE,
    HANDOFF_RANGE,
    SUMMARY_RANGE,
    Draft,
    draft_discharge_summary,
    draft_handoff_note,
    draft_patient_education,
)
from adt.models import Scenario
from tests.support import FakeLLM, admission_form, assessment_form

# --------------------------------------------------------------- chart helpers


def scenario_chart(
    scenario: Scenario,
    *,
    include_assessment: bool = True,
    include_care: bool = True,
    include_transfer: bool = True,
) -> dict[str, Any]:
    patient = scenario.patient
    full_name = f"{patient.get('first_name', '')} {patient.get('last_name', '')}".strip()
    chart: dict[str, Any] = {
        "registration_number": "REG-2026-0001",
        "full_name": full_name,
        "mrn": patient.get("mrn"),
        "admitted_at": "2026-01-15T09:30:00+00:00",
        "department": scenario.admission.get("department"),
        "bed": scenario.admission.get("bed"),
        "admitting_physician": scenario.admission.get("admitting_physician"),
        "admission_reason": scenario.admission.get("admission_reason"),
        "assessment": dict(scenario.assessment) if include_assessment else None,
        "care_rounds": [dict(entry) for entry in scenario.care] if include_care else [],
        "transfers": [],
    }
    if include_transfer and scenario.transfer:
        chart["transfers"].append(
            {
                "from_bed": scenario.admission.get("bed"),
                "from_department": scenario.admission.get("department"),
                "to_bed": scenario.transfer.get("to_bed"),
                "to_department": scenario.transfer.get("to_department"),
                "reason": scenario.transfer.get("reason"),
                "handoff_note": scenario.transfer.get("handoff_note") or "",
            }
        )
    return chart


def discharge_context(scenario: Scenario) -> dict[str, Any]:
    return dict(scenario.discharge)


def handoff_context(scenario: Scenario) -> dict[str, Any]:
    return dict(scenario.transfer or {})


def summary(chart: dict[str, Any], ctx: dict[str, Any] | None = None, llm: Any = None) -> Draft:
    return draft_discharge_summary(chart, ctx, llm=llm)


def education(chart: dict[str, Any], ctx: dict[str, Any] | None = None, llm: Any = None) -> Draft:
    return draft_patient_education(chart, ctx, llm=llm)


def handoff(chart: dict[str, Any], ctx: dict[str, Any] | None = None, llm: Any = None) -> Draft:
    return draft_handoff_note(chart, ctx, llm=llm)


def facts_from_prompt(prompt: str) -> dict[str, Any]:
    marker = "\n\nWrite the document now."
    assert "FACTS:\n" in prompt and marker in prompt
    payload = prompt.split("FACTS:\n", 1)[1].split(marker, 1)[0]
    return json.loads(payload)


def call_by_key(key: str, chart: dict[str, Any], ctx: Any = None, llm: Any = None) -> Draft:
    if key == "summary":
        return summary(chart, ctx, llm)
    if key == "education":
        return education(chart, ctx, llm)
    return handoff(chart, ctx, llm)


DOCS: list[tuple[str, int, int, int, str]] = [
    # key, min_len, max_len, token cap, document type sent to Gemini
    ("summary", SUMMARY_RANGE[0], SUMMARY_RANGE[1], 800, "discharge summary"),
    ("education", EDUCATION_RANGE[0], EDUCATION_RANGE[1], 450, "patient education note"),
    ("handoff", HANDOFF_RANGE[0], HANDOFF_RANGE[1], 600, "transfer handoff note"),
]
DOC_IDS = [doc[0] for doc in DOCS]

# ----------------------------------------------------------- template behaviour


@pytest.mark.parametrize("scenario_key", ["john-doe", "priya-sharma"])
def test_summary_template_is_fact_only_and_complete(scenario_key, scenarios):
    scenario = scenarios[scenario_key]
    ctx = discharge_context(scenario)
    chart = scenario_chart(scenario)
    draft = summary(chart, ctx, llm=None)

    text = draft.text
    assert draft.source == "template"
    assert SUMMARY_RANGE[0] <= len(text) <= SUMMARY_RANGE[1]
    assert "  " not in text and "\n" not in text
    assert text.startswith(f"Discharge summary for {chart['full_name']} ")
    assert f"(MRN {chart['mrn']}; registration REG-2026-0001)" in text
    assert chart["admission_reason"] in text
    assert f"Admission: admitted {chart['admitted_at']}" in text
    assert f"under {chart['admitting_physician']}" in text
    assert (
        "Baseline vital signs: "
        f"temperature {scenario.assessment['temperature_c']} C, "
        f"heart rate {scenario.assessment['heart_rate']} bpm, "
        f"respiratory rate {scenario.assessment['respiratory_rate']}/min, "
        f"blood pressure {scenario.assessment['bp_systolic']}/{scenario.assessment['bp_diastolic']} mmHg, "
        f"SpO2 {scenario.assessment['spo2']}%."
    ) in text
    assert f"Medical history: {scenario.assessment['history']}" in text
    assert f"Physical examination: {scenario.assessment['exam']}" in text
    assert f"Home medications: {scenario.assessment['home_medications']}" in text
    assert "Care round 1:" in text
    assert f"Diagnostics: {scenario.care[0]['diagnostics']}" in text
    transfer = scenario.transfer
    assert (
        f"Transfer 1: from {scenario.admission['department']} {scenario.admission['bed']} "
        f"to {transfer['to_department']} {transfer['to_bed']}."
    ) in text
    assert f"Reason: {transfer['reason']}" in text
    assert "Disposition: clinically ready for discharge; billing and insurance cleared." in text
    assert f"Follow-up plan: {scenario.discharge['follow_up']}" in text
    assert f"Patient education topics: {scenario.discharge['education_topics']}" in text
    assert text.endswith(".")


@pytest.mark.parametrize("scenario_key", ["john-doe", "priya-sharma"])
def test_education_template_is_plain_language_and_complete(scenario_key, scenarios):
    scenario = scenarios[scenario_key]
    ctx = discharge_context(scenario)
    chart = scenario_chart(scenario)
    draft = education(chart, ctx, llm=None)

    text = draft.text
    assert draft.source == "template"
    assert EDUCATION_RANGE[0] <= len(text) <= EDUCATION_RANGE[1]
    assert "  " not in text and "\n" not in text
    assert text.startswith(f"Going home: instructions for {chart['full_name']}.")
    assert f"Key points to remember: {scenario.discharge['education_topics']}." in text
    assert f"Follow-up: {scenario.discharge['follow_up']}." in text
    assert "Take medicines exactly as your care team prescribed" in text
    assert "contact your care team or emergency services if your symptoms worsen." in text


@pytest.mark.parametrize("scenario_key", ["john-doe", "priya-sharma"])
def test_handoff_template_has_sbar_and_uses_chart_facts(scenario_key, scenarios):
    scenario = scenarios[scenario_key]
    ctx = handoff_context(scenario)
    chart = scenario_chart(scenario, include_transfer=False)
    draft = handoff(chart, ctx, llm=None)

    text = draft.text
    assert draft.source == "template"
    assert HANDOFF_RANGE[0] <= len(text) <= HANDOFF_RANGE[1]
    assert "  " not in text and "\n" not in text
    assert text.startswith(f"SITUATION: {chart['full_name']} (registration REG-2026-0001, MRN {chart['mrn']})")
    assert f"currently in {scenario.admission['department']} bed {scenario.admission['bed']}" in text
    assert f"admitted with {scenario.admission['admission_reason']}" in text
    assert f"Planned transfer to {scenario.transfer['to_department']} bed {scenario.transfer['to_bed']}" in text
    assert f"for {scenario.transfer['reason']}." in text
    assert "BACKGROUND: Baseline vital signs:" in text
    assert f"SpO2 {scenario.assessment['spo2']}%." in text
    assert f"Medical history: {scenario.assessment['history']}" in text
    assert f"Physical examination: {scenario.assessment['exam']}" in text
    assert f"Home medications: {scenario.assessment['home_medications']}" in text
    assert f"ASSESSMENT: Latest care round: {scenario.care[0]['note']}" in text
    assert f"Diagnostics: {scenario.care[0]['diagnostics']}" in text
    assert f"RECOMMENDATION: Continue documented treatment orders: {scenario.care[0]['orders']}" in text
    assert f"Documented medications administered: {scenario.care[0]['medications_administered']}" in text
    assert (
        f"hand over care to the {scenario.transfer['to_department']} bed "
        f"{scenario.transfer['to_bed']} team."
    ) in text


def test_handoff_uses_only_the_latest_care_round_while_summary_uses_all(scenarios):
    chart = scenario_chart(scenarios["john-doe"], include_transfer=False)
    chart["care_rounds"] = [
        {
            "note": "FIRST round note unique",
            "orders": "FIRST orders unique",
            "medications_administered": "FIRST meds unique",
            "diagnostics": "FIRST diagnostics unique",
        },
        {
            "note": "SECOND round note unique",
            "orders": "SECOND orders unique",
            "medications_administered": "SECOND meds unique",
            "diagnostics": "SECOND diagnostics unique",
        },
    ]
    ctx = handoff_context(scenarios["john-doe"])

    note = handoff(chart, ctx).text
    assert "SECOND round note unique" in note
    assert "SECOND diagnostics unique" in note
    assert "SECOND orders unique" in note
    assert "SECOND meds unique" in note
    for marker in ("FIRST round note", "FIRST diagnostics", "FIRST orders", "FIRST meds"):
        assert marker not in note

    discharge_summary = summary(chart, discharge_context(scenarios["john-doe"])).text
    assert "Care round 1:" in discharge_summary and "FIRST round note unique" in discharge_summary
    assert "Care round 2:" in discharge_summary and "SECOND round note unique" in discharge_summary


def test_handoff_omits_missing_chart_details_and_pads_to_minimum():
    chart = {
        "full_name": "Test Patient",
        "assessment": {
            "temperature_c": 36.8,
            "heart_rate": 72,
        },
    }
    draft = handoff(chart, {"to_bed": "GW-1"})
    assert draft.source == "template"
    assert HANDOFF_RANGE[0] <= len(draft.text) <= HANDOFF_RANGE[1]
    assert "Baseline vital signs: temperature 36.8 C, heart rate 72 bpm." in draft.text
    assert "No care round is recorded in the chart." in draft.text
    assert "Continue the documented monitoring and care plan hand over care to the bed GW-1 team." in draft.text
    assert "blood pressure" not in draft.text and "SpO2" not in draft.text
    assert "Planned transfer to bed GW-1." in draft.text


@pytest.mark.parametrize("doc_key", DOC_IDS)
def test_sparse_chart_still_produces_valid_template(doc_key):
    draft = call_by_key(doc_key, {}, None, None)
    assert draft.source == "template"
    if doc_key == "summary":
        assert SUMMARY_RANGE[0] <= len(draft.text) <= SUMMARY_RANGE[1]
        assert "Discharge summary for the patient (MRN not recorded; registration not recorded)." in draft.text
        assert "No baseline assessment is recorded in the chart." in draft.text
    elif doc_key == "education":
        assert EDUCATION_RANGE[0] <= len(draft.text) <= EDUCATION_RANGE[1]
        assert draft.text.startswith("Going home: instructions for the patient.")
    else:
        assert HANDOFF_RANGE[0] <= len(draft.text) <= HANDOFF_RANGE[1]
        assert draft.text.startswith("SITUATION: the patient (registration not recorded, MRN not recorded)")
        assert "Planned transfer to the receiving unit." in draft.text
        assert "No baseline assessment is recorded in the chart." in draft.text
        assert "No care round is recorded in the chart." in draft.text


def test_name_falls_back_to_first_and_last_name():
    chart = {"first_name": "Ada", "last_name": "Lovelace", "mrn": "MRN-1", "registration_number": "REG-1"}
    assert education(chart).text.startswith("Going home: instructions for Ada Lovelace.")
    assert summary(chart).text.startswith("Discharge summary for Ada Lovelace (MRN MRN-1; registration REG-1).")


def test_summary_handles_assessment_without_vitals():
    chart = {"full_name": "Pat Zero", "assessment": {"history": "None."}}
    text = summary(chart).text
    assert "No vital signs are recorded." in text
    assert "Medical history: None." in text


@pytest.mark.parametrize("doc_key", DOC_IDS)
def test_template_truncates_oversized_input_to_max_length(doc_key):
    huge = "word " * 4000
    chart = {
        "full_name": "Long Chart",
        "registration_number": "REG-2026-0001",
        "mrn": "MRN-1",
        "admitted_at": "2026-01-15T09:30:00+00:00",
        "department": "ICU",
        "bed": "ICU-1",
        "admitting_physician": "Dr. Long",
        "admission_reason": huge,
        "assessment": {
            "temperature_c": 38.2,
            "heart_rate": 100,
            "respiratory_rate": 20,
            "bp_systolic": 120,
            "bp_diastolic": 80,
            "spo2": 96,
            "history": huge,
            "exam": huge,
            "home_medications": huge,
        },
        "care_rounds": [
            {
                "note": huge,
                "orders": huge,
                "medications_administered": huge,
                "diagnostics": huge,
            }
        ],
        "transfers": [
            {
                "from_department": "ICU",
                "from_bed": "ICU-1",
                "to_department": "General Ward",
                "to_bed": "GW-1",
                "reason": huge,
                "handoff_note": huge,
            }
        ],
    }
    ctx = {"follow_up": huge, "education_topics": huge, "reason": huge, "to_bed": "GW-1"}
    draft = call_by_key(doc_key, chart, ctx)
    max_len = {"summary": SUMMARY_RANGE[1], "education": EDUCATION_RANGE[1], "handoff": HANDOFF_RANGE[1]}[doc_key]
    assert draft.source == "template"
    assert len(draft.text) <= max_len
    assert draft.text.endswith((".", "!", "?"))
    assert "\n" not in draft.text and "  " not in draft.text


def test_templates_accept_patient_record_and_mapping_equivalently(store):
    reg = store.admit(admission_form()).registration_number
    record = store.record_assessment(reg, assessment_form())
    mapping = record.to_dict()
    for fn in (summary, education, handoff):
        from_record = fn(record)
        from_mapping = fn(mapping)
        assert from_record.source == from_mapping.source == "template"
        assert from_record.text == from_mapping.text
    assert "John Doe" in summary(record).text


def test_invalid_patient_object_raises_type_error():
    with pytest.raises(TypeError):
        draft_discharge_summary(123)  # type: ignore[arg-type]


# ------------------------------------------------------------------ Gemini path


@pytest.mark.parametrize("doc_key,min_len,max_len,tokens,doc_type", DOCS, ids=DOC_IDS)
def test_gemini_draft_accepted_and_sent_only_chart_facts(
    doc_key, min_len, max_len, tokens, doc_type, scenarios
):
    scenario = scenarios["john-doe"]
    chart = scenario_chart(scenario, include_transfer=False)
    ctx = handoff_context(scenario) if doc_key == "handoff" else discharge_context(scenario)
    reply = "A" * ((min_len + max_len) // 2)
    fake = FakeLLM(reply=f"  {reply}  \n")

    draft = call_by_key(doc_key, chart, ctx, fake)

    assert draft == Draft(text=reply, source="gemini")
    assert len(fake.calls) == 1
    call = fake.calls[0]
    prompt = call["prompt"]
    assert prompt.startswith(f"Document type: {doc_type}\n")
    assert call["max_output_tokens"] == tokens
    assert call["temperature"] == 0.2
    assert "Do not invent" in call["system_instruction"]
    assert f"between {min_len} and {max_len} characters" in call["system_instruction"]
    assert "no markdown" in call["system_instruction"].lower() or "Return plain text only" in call["system_instruction"]

    facts = facts_from_prompt(prompt)
    assert set(facts) == {
        "patient",
        "admission",
        "assessment",
        "care_rounds",
        "transfers",
        "planned_details",
    }
    assert facts["patient"]["full_name"] == "John Doe"
    assert facts["patient"]["mrn"] == "MRN-100234"
    assert facts["admission"]["bed"] == "GW-2"
    assert facts["admission"]["admission_reason"] == scenario.admission["admission_reason"]
    assert facts["assessment"]["spo2"] == 94
    assert facts["care_rounds"][0]["diagnostics"].startswith("Chest X-ray")
    assert facts["transfers"] == []
    assert facts["planned_details"] == ctx


def test_gemini_draft_without_context_omits_planned_details(scenarios):
    fake = FakeLLM(reply="B" * 100)
    draft = summary(scenario_chart(scenarios["john-doe"]), None, fake)
    assert draft.source == "gemini"
    facts = facts_from_prompt(fake.calls[0]["prompt"])
    assert "planned_details" not in facts


@pytest.mark.parametrize("doc_key,min_len,max_len,tokens,doc_type", DOCS, ids=DOC_IDS)
def test_gemini_draft_accepts_exact_length_boundaries(
    doc_key, min_len, max_len, tokens, doc_type, scenarios
):
    chart = scenario_chart(scenarios["priya-sharma"])
    assert call_by_key(doc_key, chart, None, FakeLLM(reply="X" * min_len)).source == "gemini"
    assert call_by_key(doc_key, chart, None, FakeLLM(reply="X" * max_len)).source == "gemini"


@pytest.mark.parametrize("doc_key,min_len,max_len,tokens,doc_type", DOCS, ids=DOC_IDS)
def test_gemini_draft_rejects_out_of_range_lengths(
    doc_key, min_len, max_len, tokens, doc_type, scenarios
):
    chart = scenario_chart(scenarios["priya-sharma"])
    expected_template = call_by_key(doc_key, chart, None, None).text

    too_short = call_by_key(doc_key, chart, None, FakeLLM(reply="X" * (min_len - 1)))
    too_long = call_by_key(doc_key, chart, None, FakeLLM(reply="X" * (max_len + 1)))

    assert too_short.source == "template" and too_short.text == expected_template
    assert too_long.source == "template" and too_long.text == expected_template


@pytest.mark.parametrize("doc_key,min_len,max_len,tokens,doc_type", DOCS, ids=DOC_IDS)
@pytest.mark.parametrize(
    "reply",
    [
        None,
        "",
        "   \n  ",
        123,
        ["a", "b"],
        "```\n" + "A" * 120 + "\n```",
        "A" * 60 + "```" + "A" * 60,
    ],
    ids=["none", "empty", "whitespace", "non-string", "list", "fenced", "contains-fence"],
)
def test_gemini_draft_invalid_reply_falls_back_to_template(
    doc_key, min_len, max_len, tokens, doc_type, reply, scenarios
):
    chart = scenario_chart(scenarios["john-doe"])
    fake = FakeLLM(reply=reply)
    draft = call_by_key(doc_key, chart, None, fake)
    expected_template = call_by_key(doc_key, chart, None, None).text

    assert len(fake.calls) == 1
    assert draft.source == "template"
    assert draft.text == expected_template


@pytest.mark.parametrize("doc_key", DOC_IDS)
def test_gemini_draft_exception_falls_back_to_template(doc_key, scenarios):
    chart = scenario_chart(scenarios["john-doe"])
    fake = FakeLLM(exc=TimeoutError("Gemini timed out"))
    draft = call_by_key(doc_key, chart, None, fake)
    assert len(fake.calls) == 1
    assert draft.source == "template"


@pytest.mark.parametrize("doc_key", DOC_IDS)
def test_unavailable_llm_is_never_called_and_template_is_used(doc_key, scenarios):
    chart = scenario_chart(scenarios["john-doe"])
    fake = FakeLLM(reply="A" * 200, available=False)
    draft = call_by_key(doc_key, chart, None, fake)
    assert fake.calls == []
    assert draft.source == "template"


@pytest.mark.parametrize("doc_key", DOC_IDS)
def test_offline_client_uses_templates(doc_key, scenarios, offline_client):
    chart = scenario_chart(scenarios["john-doe"])
    assert offline_client.available is False
    draft = call_by_key(doc_key, chart, None, offline_client)
    assert draft.source == "template"


@pytest.mark.parametrize(
    "doc_key", DOC_IDS
)
def test_gemini_draft_strips_whitespace_before_length_check(doc_key, scenarios):
    min_len = {"summary": SUMMARY_RANGE[0], "education": EDUCATION_RANGE[0], "handoff": HANDOFF_RANGE[0]}[doc_key]
    fake = FakeLLM(reply="   " + "Z" * min_len + "   \n")
    draft = call_by_key(doc_key, scenario_chart(scenarios["john-doe"]), None, fake)
    assert draft == Draft(text="Z" * min_len, source="gemini")
