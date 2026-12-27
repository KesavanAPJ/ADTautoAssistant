"""End-to-end browser tests: the demo hospital + Playwright automation.

Every test drives real headless Chromium against a fresh live Flask server.
Gemini is never contacted: offline mode uses deterministic templates/rules and
the Gemini paths are exercised with in-process fake LLM objects.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date

import pytest

from adt.automation import AdtRunner, DriverError, ResilientDriver, RunnerError, Target
from adt.automation import selectors as sel
from adt.llm.gemini import GeminiClient, LlmConfig
from adt.llm.planner import plan_command
from adt.models import Scenario
from tests.support import FakeLLM, ReviewResponder, api_json

# --------------------------------------------------------------- document fakes

HANDOFF_TEXT = (
    "SITUATION: John Doe in GW-2 needs ICU transfer for closer monitoring. "
    "BACKGROUND: Pneumonia with rising oxygen needs. "
    "ASSESSMENT: Right lower lobe consolidation on chest X-ray. "
    "RECOMMENDATION: Continue antibiotics and monitor SpO2 hourly."
)
SUMMARY_TEXT = (
    "Discharge summary: John Doe was admitted with community-acquired pneumonia and improved "
    "after intravenous antibiotics and ICU monitoring. Follow-up is arranged in the respiratory clinic."
)
EDUCATION_TEXT = (
    "Finish all your antibiotics, use your incentive spirometer, and return if you become breathless."
)


def doc_reply(prompt: str, _kwargs: dict) -> str | None:
    if prompt.startswith("Document type: transfer handoff note\n"):
        return HANDOFF_TEXT
    if prompt.startswith("Document type: discharge summary\n"):
        return SUMMARY_TEXT
    if prompt.startswith("Document type: patient education note\n"):
        return EDUCATION_TEXT
    return None


def locator_reply_for(target: str, *, bad_index: int | None = None):
    """Build a FakeLLM reply callback that picks the candidate matching ``target``."""

    def reply(prompt: str, _kwargs: dict) -> str:
        if bad_index is not None:
            return json.dumps({"index": bad_index})
        assert "Candidates (0-based):" in prompt
        for line in prompt.splitlines():
            match = re.match(r"^(\d+): (\{.*\})$", line.strip())
            if not match:
                continue
            info = json.loads(match.group(2))
            if target in {info.get("testid"), info.get("id"), info.get("name")}:
                return json.dumps({"index": int(match.group(1))})
        return json.dumps({"index": -1})

    return reply


def walk_stages(result) -> list[str]:
    return [step["stage"] for step in result.steps]


def audit_actions(record: dict) -> list[str]:
    return [event["action"] for event in record["audit"]]


# ================================================================ full journey


def test_offline_full_cycle_john_doe(live_server, scenarios, page, offline_client):
    scenario = scenarios["john-doe"]
    year = date.today().year
    runner = AdtRunner(page, live_server.base_url, offline_client, timeout_ms=6000)

    result = runner.run_scenario(scenario)

    assert result.registration_number == f"REG-{year}-0001"
    assert result.patient_name == "John Doe"
    assert result.workflow == "full_cycle"
    assert walk_stages(result) == ["admit", "assess", "care", "transfer", "discharge"]
    assert [step["action"] for step in result.steps] == [
        "Completed the admission form",
        "Completed the initial assessment form",
        "Completed the care round form",
        "Completed the transfer form",
        "Completed the discharge form",
    ]
    assert result.steps[0]["detail"] == (
        f"Admitted John Doe as {result.registration_number} to General Ward bed GW-2."
    )
    assert result.steps[1]["detail"] == (
        f"Recorded baseline assessment for {result.registration_number}: "
        "T 38.2 C, HR 104 bpm, BP 118/76 mmHg, SpO2 94%."
    )
    assert result.steps[2]["detail"] == f"Recorded care round 1 for {result.registration_number}."
    assert result.steps[3]["detail"] == (
        f"Transferred {result.registration_number} from General Ward bed GW-2 "
        "to ICU bed ICU-1; handoff note template."
    )
    assert result.steps[4]["detail"] == (
        f"Discharged {result.registration_number} from ICU bed ICU-1; bed released; "
        "documentation source manual (summary: template, education: template)."
    )
    assert result.heals == []
    assert runner.driver.heals == []

    # Drafts: three deterministic, fact-only templates.
    assert [draft["name"] for draft in result.drafts] == ["handoff_note", "summary", "education_note"]
    assert all(draft["source"] == "template" for draft in result.drafts)
    handoff_text, summary_text, education_text = [draft["text"] for draft in result.drafts]

    rec = result.record
    assert rec["status"] == "discharged"
    assert rec["full_name"] == "John Doe"
    assert rec["mrn"] == "MRN-100234"
    assert rec["department"] == "ICU" and rec["bed"] == "ICU-1"
    assert rec["consent"] is True

    # Baseline assessment stored from the scenario.
    stored_assessment = rec["assessment"]
    assert stored_assessment["temperature_c"] == 38.2
    assert stored_assessment["heart_rate"] == 104
    assert stored_assessment["respiratory_rate"] == 22
    assert stored_assessment["bp_systolic"] == 118 and stored_assessment["bp_diastolic"] == 76
    assert stored_assessment["spo2"] == 94
    assert stored_assessment["history"] == scenario.assessment["history"]
    assert stored_assessment["exam"] == scenario.assessment["exam"]
    assert stored_assessment["home_medications"] == scenario.assessment["home_medications"]

    # Care round with diagnostics stored on the round (not the assessment).
    assert len(rec["care_rounds"]) == 1
    care = rec["care_rounds"][0]
    for field in ("note", "orders", "medications_administered", "diagnostics"):
        assert care[field] == scenario.care[0][field]
    assert "assessment" not in care
    assert "diagnostics" not in stored_assessment

    # Transfer with drafted handoff note.
    assert len(rec["transfers"]) == 1
    transfer = rec["transfers"][0]
    assert transfer["from_department"] == "General Ward" and transfer["from_bed"] == "GW-2"
    assert transfer["to_department"] == "ICU" and transfer["to_bed"] == "ICU-1"
    assert transfer["reason"] == scenario.transfer["reason"]
    assert transfer["handoff_note"] == handoff_text
    assert transfer["handoff_note"].startswith(
        f"SITUATION: John Doe (registration {result.registration_number}, MRN MRN-100234), "
        "currently in General Ward bed GW-2, admitted with Community-acquired pneumonia with fever and hypoxia."
    )
    assert "Planned transfer to ICU bed ICU-1 for Rising oxygen requirement and sepsis risk" in handoff_text
    assert "BACKGROUND: Baseline vital signs: temperature 38.2 C, heart rate 104 bpm, respiratory rate 22/min, blood pressure 118/76 mmHg, SpO2 94%." in handoff_text
    assert f"Medical history: {scenario.assessment['history']}" in handoff_text
    assert f"Physical examination: {scenario.assessment['exam']}" in handoff_text
    assert f"Home medications: {scenario.assessment['home_medications']}" in handoff_text
    assert f"ASSESSMENT: Latest care round: {scenario.care[0]['note']}" in handoff_text
    assert f"Diagnostics: {scenario.care[0]['diagnostics']}" in handoff_text
    assert f"Continue documented treatment orders: {scenario.care[0]['orders']}" in handoff_text
    assert f"Documented medications administered: {scenario.care[0]['medications_administered']}" in handoff_text
    assert handoff_text.endswith("hand over care to the ICU bed ICU-1 team.")
    assert 60 <= len(handoff_text) <= 3000

    # Discharge documentation.
    discharge = rec["discharge"]
    assert discharge["summary"] == summary_text
    assert discharge["education_note"] == education_text
    assert discharge["follow_up"] == scenario.discharge["follow_up"]
    assert discharge["clinically_ready"] is True and discharge["billing_cleared"] is True
    assert discharge["documentation_source"] == "manual"
    assert summary_text.startswith(
        f"Discharge summary for John Doe (MRN MRN-100234; registration {result.registration_number})."
    )
    # The chart passed to the drafter is read at discharge time, after the ICU transfer.
    assert "Admission: admitted " in summary_text and "to ICU bed ICU-1 under Dr. Anita Rao." in summary_text
    assert "Reason for admission: Community-acquired pneumonia with fever and hypoxia." in summary_text
    assert "Baseline vital signs: temperature 38.2 C, heart rate 104 bpm, respiratory rate 22/min, blood pressure 118/76 mmHg, SpO2 94%." in summary_text
    assert f"Medical history: {scenario.assessment['history']}" in summary_text
    assert f"Physical examination: {scenario.assessment['exam']}" in summary_text
    assert f"Home medications: {scenario.assessment['home_medications']}" in summary_text
    assert "Care round 1:" in summary_text
    assert f"Diagnostics: {scenario.care[0]['diagnostics']}" in summary_text
    assert f"Transfer 1: from General Ward GW-2 to ICU ICU-1." in summary_text
    assert f"Reason: {scenario.transfer['reason']}" in summary_text
    assert "Handoff note: SITUATION: John Doe" in summary_text
    assert "Disposition: clinically ready for discharge; billing and insurance cleared." in summary_text
    assert f"Follow-up plan: {scenario.discharge['follow_up']}" in summary_text
    assert f"Patient education topics: {scenario.discharge['education_topics']}" in summary_text
    assert 80 <= len(summary_text) <= 4000

    assert education_text.startswith("Going home: instructions for John Doe.")
    assert f"Key points to remember: {scenario.discharge['education_topics']}" in education_text
    assert f"Follow-up: {scenario.discharge['follow_up']}" in education_text
    assert "Take medicines exactly as your care team prescribed" in education_text
    assert "contact your care team or emergency services if your symptoms worsen." in education_text
    assert 40 <= len(education_text) <= 2000

    assert audit_actions(rec) == [
        "admitted",
        "assessment_recorded",
        "care_round_recorded",
        "transferred",
        "discharged",
    ]

    # Server-side truth: bed released, stats consistent, chart complete.
    assert live_server.store.stats() == {
        "total": 12,
        "available": 12,
        "occupied": 0,
        "inpatients": 0,
        "discharged": 1,
    }
    beds = {bed["id"]: bed for bed in live_server.store.list_beds()}
    assert beds["GW-2"]["status"] == "available" and beds["GW-2"]["patient_reg"] is None
    assert beds["ICU-1"]["status"] == "available" and beds["ICU-1"]["patient_reg"] is None
    assert f"/patients/{result.registration_number}" in page.url

    pill = page.locator(sel.STATUS_PILL.selector)
    assert pill.inner_text().strip() == "Discharged"
    assert pill.get_attribute("data-status") == "discharged"
    assert runner.driver.text_if_visible(sel.NOTICE_BANNER) == "Patient discharged. Bed released."
    chart_text = page.locator("main").inner_text()
    assert summary_text in chart_text
    assert education_text in chart_text
    assert "Documentation: Manual entry" in chart_text
    assert "This patient has been discharged." in chart_text
    assert "General Ward GW-2" in chart_text and "ICU ICU-1" in chart_text

    page.goto(f"{live_server.base_url}/dashboard", wait_until="domcontentloaded")
    assert page.locator(sel.STAT_AVAILABLE.selector).inner_text().strip() == "12"
    assert page.locator(sel.STAT_OCCUPIED.selector).inner_text().strip() == "0"
    assert page.locator(sel.patient_row(result.registration_number).selector).count() == 1

    # The result is JSON-serialisable via to_dict().
    payload = result.to_dict()
    assert payload["registration_number"] == result.registration_number
    assert payload["record"]["status"] == "discharged"
    json.dumps(payload)


def test_partial_run_through_assess_priya(live_server, scenarios, page, offline_client):
    scenario = scenarios["priya-sharma"]
    year = date.today().year
    runner = AdtRunner(page, live_server.base_url, offline_client, timeout_ms=6000)

    result = runner.run_scenario(scenario, through="assess")

    assert result.registration_number == f"REG-{year}-0001"
    assert result.patient_name == "Priya Sharma"
    assert result.workflow == "full_cycle"
    assert walk_stages(result) == ["admit", "assess"]
    assert result.drafts == []
    assert result.heals == []
    rec = result.record
    assert rec["status"] == "assessed"
    assert rec["department"] == "Emergency" and rec["bed"] == "ED-2"
    assert rec["assessment"]["spo2"] == 99 and rec["assessment"]["temperature_c"] == 37.8
    assert rec["care_rounds"] == []
    assert rec["transfers"] == []
    assert rec["discharge"] is None
    assert audit_actions(rec) == ["admitted", "assessment_recorded"]
    assert live_server.store.stats()["occupied"] == 1
    assert live_server.store.stats()["inpatients"] == 1
    assert live_server.store.stats()["available"] == 11

    assert page.locator(sel.STATUS_PILL.selector).inner_text().strip() == "Assessed"
    assert runner.driver.text_if_visible(sel.NOTICE_BANNER) == "Clinical assessment recorded."
    assert page.locator(sel.ACTION_CARE.selector).count() == 1
    assert page.locator(sel.ACTION_DISCHARGE.selector).count() == 1


# ================================================== staged workflows on a chart


def test_staged_plans_on_existing_patient(live_server, scenarios, page, offline_client):
    year = date.today().year
    runner = AdtRunner(page, live_server.base_url, offline_client, timeout_ms=6000)

    # 1) Admit with a bed override.
    plan = plan_command("admit Priya Sharma bed=ED-3", scenarios)
    assert plan.workflow == "admit" and plan.scenario == "priya-sharma" and plan.source == "offline"
    assert plan.overrides == {"admission": {"bed": "ED-3"}}
    result = runner.run_plan(plan, scenarios)
    reg = f"REG-{year}-0001"
    assert result.registration_number == reg
    assert result.workflow == "admit"
    assert walk_stages(result) == ["admit"]
    assert result.drafts == [] and result.heals == []
    assert result.record["status"] == "admitted"
    assert result.record["bed"] == "ED-3" and result.record["department"] == "Emergency"
    assert result.record["mrn"] == "MRN-100871"
    assert audit_actions(result.record) == ["admitted"]
    assert live_server.store.stats()["occupied"] == 1

    # 2) Assessment on the existing patient, resolved through the scenario MRN.
    plan = plan_command("assess Priya Sharma spo2=97 temperature_c=37.2", scenarios)
    assert plan.workflow == "assess" and plan.scenario == "priya-sharma"
    assert plan.overrides == {"assessment": {"spo2": 97, "temperature_c": 37.2}}
    result = runner.run_plan(plan, scenarios)
    assert result.workflow == "assess" and result.registration_number == reg
    assert walk_stages(result) == ["assess"]
    assert result.drafts == []
    assert result.record["status"] == "assessed"
    assert result.record["assessment"]["spo2"] == 97
    assert result.record["assessment"]["temperature_c"] == 37.2
    assert result.record["assessment"]["heart_rate"] == 96  # untouched scenario value
    assert result.record["bed"] == "ED-3"
    assert audit_actions(result.record) == ["admitted", "assessment_recorded"]
    assert runner.driver.text_if_visible(sel.NOTICE_BANNER) == "Clinical assessment recorded."

    # 3) Care round with overridden orders and diagnostics.
    plan = plan_command(
        'care round for Priya Sharma orders="IV antibiotics and pain relief" diagnostics="Repeat CBC normal."',
        scenarios,
    )
    assert plan.workflow == "care" and plan.scenario == "priya-sharma"
    assert plan.overrides == {
        "care": {"orders": "IV antibiotics and pain relief", "diagnostics": "Repeat CBC normal."}
    }
    result = runner.run_plan(plan, scenarios)
    assert result.workflow == "care" and result.registration_number == reg
    assert walk_stages(result) == ["care"]
    assert result.drafts == []
    assert result.record["status"] == "in_care"
    assert len(result.record["care_rounds"]) == 1
    stored_care = result.record["care_rounds"][0]
    assert stored_care["orders"] == "IV antibiotics and pain relief"
    assert stored_care["diagnostics"] == "Repeat CBC normal."
    assert stored_care["note"] == scenarios["priya-sharma"].care[0]["note"]
    assert stored_care["medications_administered"] == scenarios["priya-sharma"].care[0]["medications_administered"]
    assert audit_actions(result.record) == ["admitted", "assessment_recorded", "care_round_recorded"]
    assert runner.driver.text_if_visible(sel.NOTICE_BANNER) == "Inpatient care round recorded."

    # 4) Transfer with reason override; handoff drafted by template.
    plan = plan_command('transfer Priya Sharma transfer.reason="Ward observation after surgery"', scenarios)
    assert plan.workflow == "transfer" and plan.scenario == "priya-sharma"
    assert plan.overrides == {"transfer": {"reason": "Ward observation after surgery"}}
    result = runner.run_plan(plan, scenarios)
    assert result.workflow == "transfer" and result.registration_number == reg
    assert walk_stages(result) == ["transfer"]
    assert [draft["name"] for draft in result.drafts] == ["handoff_note"]
    assert result.drafts[0]["source"] == "template"
    assert result.record["status"] == "in_care"
    assert result.record["bed"] == "GW-4" and result.record["department"] == "General Ward"
    assert len(result.record["transfers"]) == 1
    transfer = result.record["transfers"][0]
    assert transfer["from_department"] == "Emergency" and transfer["from_bed"] == "ED-3"
    assert transfer["to_department"] == "General Ward" and transfer["to_bed"] == "GW-4"
    assert transfer["reason"] == "Ward observation after surgery"
    handoff = transfer["handoff_note"]
    assert handoff == result.drafts[0]["text"]
    assert handoff.startswith(
        f"SITUATION: Priya Sharma (registration {reg}, MRN MRN-100871), currently in Emergency bed ED-3"
    )
    assert "Planned transfer to General Ward bed GW-4 for Ward observation after surgery." in handoff
    assert "hand over care to the General Ward bed GW-4 team." in handoff
    assert audit_actions(result.record) == [
        "admitted",
        "assessment_recorded",
        "care_round_recorded",
        "transferred",
    ]
    beds = {bed["id"]: bed for bed in live_server.store.list_beds()}
    assert beds["ED-3"]["status"] == "available"
    assert beds["GW-4"]["status"] == "occupied" and beds["GW-4"]["patient_reg"] == reg
    assert runner.driver.text_if_visible(sel.NOTICE_BANNER) == "Patient transferred and handoff recorded."

    # 5) Discharge with follow-up override; summary + education drafted by template.
    plan = plan_command('discharge Priya Sharma follow_up="Surgical clinic in 2 weeks"', scenarios)
    assert plan.workflow == "discharge" and plan.scenario == "priya-sharma"
    assert plan.overrides == {"discharge": {"follow_up": "Surgical clinic in 2 weeks"}}
    result = runner.run_plan(plan, scenarios)
    assert result.workflow == "discharge" and result.registration_number == reg
    assert walk_stages(result) == ["discharge"]
    assert [draft["name"] for draft in result.drafts] == ["summary", "education_note"]
    assert all(draft["source"] == "template" for draft in result.drafts)
    assert result.record["status"] == "discharged"
    discharge = result.record["discharge"]
    assert discharge["follow_up"] == "Surgical clinic in 2 weeks"
    assert discharge["summary"] == result.drafts[0]["text"]
    assert discharge["education_note"] == result.drafts[1]["text"]
    assert discharge["summary"].startswith("Discharge summary for Priya Sharma (MRN MRN-100871; registration " + reg)
    assert "Transfer 1: from Emergency ED-3 to General Ward GW-4." in discharge["summary"]
    assert "Reason: Ward observation after surgery Handoff note:" in discharge["summary"]
    assert "Follow-up plan: Surgical clinic in 2 weeks" in discharge["summary"]
    assert discharge["education_note"].startswith("Going home: instructions for Priya Sharma.")
    assert "Follow-up: Surgical clinic in 2 weeks." in discharge["education_note"]
    assert discharge["clinically_ready"] is True and discharge["billing_cleared"] is True
    assert discharge["documentation_source"] == "manual"
    assert audit_actions(result.record) == [
        "admitted",
        "assessment_recorded",
        "care_round_recorded",
        "transferred",
        "discharged",
    ]
    assert live_server.store.stats()["occupied"] == 0
    assert live_server.store.stats()["available"] == 12
    assert page.locator(sel.STATUS_PILL.selector).inner_text().strip() == "Discharged"


# ============================================== server rules reached via runner


@pytest.mark.parametrize(
    ("override", "expected_overrides", "expected_warning"),
    [
        (
            "billing_cleared=no",
            {"discharge": {"billing_cleared": False}},
            "Confirm billing and insurance clearance before discharge.",
        ),
        (
            "clinically_ready=no",
            {"discharge": {"clinically_ready": False}},
            "Confirm the patient is clinically ready for discharge.",
        ),
    ],
    ids=["billing-not-cleared", "not-clinically-ready"],
)
def test_full_cycle_override_rejected_by_server_rule(
    live_server, scenarios, page, offline_client, override, expected_overrides, expected_warning
):
    plan = plan_command(f"run full cycle for John Doe {override}", scenarios)
    assert plan.workflow == "full_cycle"
    assert plan.scenario == "john-doe"
    assert plan.overrides == expected_overrides
    runner = AdtRunner(page, live_server.base_url, offline_client, timeout_ms=6000)

    with pytest.raises(RunnerError) as excinfo:
        runner.run_plan(plan, scenarios)

    assert str(excinfo.value) == f"Discharge rejected: {expected_warning}"
    assert runner.driver.text_if_visible(sel.ERROR_BANNER) == expected_warning
    assert f"/patients/REG-{date.today().year}-0001/discharge" in page.url

    # Earlier stages persisted; discharge was not stored.
    rec = live_server.store.patients[f"REG-{date.today().year}-0001"]
    assert rec.status == "in_care"
    assert rec.department == "ICU" and rec.bed == "ICU-1"
    assert len(rec.care_rounds) == 1 and len(rec.transfers) == 1
    assert rec.discharge is None
    assert [event["action"] for event in rec.audit] == [
        "admitted",
        "assessment_recorded",
        "care_round_recorded",
        "transferred",
    ]
    beds = {bed["id"]: bed for bed in live_server.store.list_beds()}
    assert beds["GW-2"]["status"] == "available"
    assert beds["ICU-1"]["status"] == "occupied" and beds["ICU-1"]["patient_reg"] == rec.registration_number
    # All three drafts were prepared in memory before the rejected submit, never stored.
    assert [draft["name"] for draft in runner.drafts] == ["handoff_note", "summary", "education_note"]


def test_admission_consent_rule_rejected_by_server(live_server, scenarios, page, offline_client):
    plan = plan_command("admit John Doe consent=off", scenarios)
    assert plan.workflow == "admit" and plan.overrides == {"patient": {"consent": False}}
    runner = AdtRunner(page, live_server.base_url, offline_client, timeout_ms=6000)

    with pytest.raises(RunnerError) as excinfo:
        runner.run_plan(plan, scenarios)

    assert str(excinfo.value) == "Admission rejected: Patient consent must be obtained before admission."
    assert runner.driver.text_if_visible(sel.ERROR_BANNER) == (
        "Patient consent must be obtained before admission."
    )
    assert live_server.store.patients == {}
    assert live_server.store.stats()["occupied"] == 0
    assert all(bed["status"] == "available" for bed in live_server.store.list_beds())
    assert page.url.rstrip("/").endswith("/patients/new")


def test_discharge_blocked_when_assessment_missing(live_server, scenarios, page, offline_client):
    runner = AdtRunner(page, live_server.base_url, offline_client, timeout_ms=6000)
    admitted = runner.run_scenario(scenarios["priya-sharma"], through="admit")
    reg = admitted.registration_number
    assert walk_stages(admitted) == ["admit"]
    assert admitted.drafts == []

    plan = plan_command("discharge Priya Sharma", scenarios)
    with pytest.raises(RunnerError) as excinfo:
        runner.run_plan(plan, scenarios)

    warning = "The initial clinical assessment is still pending; discharge will be rejected until it is recorded."
    assert str(excinfo.value) == f"Discharge blocked: {warning}"
    assert runner.driver.text_if_visible(sel.WARNING_BANNER) == warning
    assert f"/patients/{reg}/discharge" in page.url

    rec = live_server.store.get_patient(reg)
    assert rec.status == "admitted"
    assert rec.assessment is None and rec.discharge is None
    assert [event["action"] for event in rec.audit] == ["admitted"]
    assert live_server.store.stats()["occupied"] == 1


def test_existing_patient_reference_errors(live_server, scenarios, page, offline_client):
    runner = AdtRunner(page, live_server.base_url, offline_client, timeout_ms=6000)

    plan = plan_command("discharge Priya Sharma", scenarios)
    assert plan.workflow == "discharge" and plan.patient_ref == ""
    with pytest.raises(RunnerError) as excinfo:
        runner.run_plan(plan, scenarios)
    assert str(excinfo.value) == (
        "No patient found with MRN MRN-100871. Admit the patient first or use an existing registration number."
    )

    plan = plan_command("discharge reg-2026-9999", scenarios)
    assert plan.workflow == "discharge" and plan.patient_ref == "REG-2026-9999"
    with pytest.raises(RunnerError) as excinfo:
        runner.run_plan(plan, scenarios)
    assert str(excinfo.value) == "Patient REG-2026-9999 was not found on the server."

    assert live_server.store.patients == {}
    assert page.url == "about:blank"
    assert runner.driver.heals == []


# ============================================================== fake Gemini paths


def test_gemini_docs_drive_ai_assisted_discharge(live_server, scenarios, page):
    fake = FakeLLM(reply=doc_reply)
    runner = AdtRunner(page, live_server.base_url, fake, timeout_ms=6000)

    result = runner.run_scenario(scenarios["john-doe"])

    assert [draft["name"] for draft in result.drafts] == ["handoff_note", "summary", "education_note"]
    assert all(draft["source"] == "gemini" for draft in result.drafts)
    assert [draft["text"] for draft in result.drafts] == [HANDOFF_TEXT, SUMMARY_TEXT, EDUCATION_TEXT]
    rec = result.record
    assert rec["status"] == "discharged"
    assert rec["transfers"][-1]["handoff_note"] == HANDOFF_TEXT
    assert rec["discharge"]["summary"] == SUMMARY_TEXT
    assert rec["discharge"]["education_note"] == EDUCATION_TEXT
    assert rec["discharge"]["documentation_source"] == "ai_assisted"
    assert rec["discharge"]["clinically_ready"] is True and rec["discharge"]["billing_cleared"] is True

    assert len(fake.calls) == 3
    calls = fake.calls
    assert calls[0]["prompt"].startswith("Document type: transfer handoff note\n")
    assert calls[1]["prompt"].startswith("Document type: discharge summary\n")
    assert calls[2]["prompt"].startswith("Document type: patient education note\n")
    for call in calls:
        assert "FACTS:" in call["prompt"]
        assert "Community-acquired pneumonia" in call["prompt"]
        assert call["temperature"] == 0.2
        assert "Do not invent" in call["system_instruction"]
    # The facts payload includes chart facts and planned details, not secrets.
    handoff_facts = json.loads(calls[0]["prompt"].split("FACTS:\n", 1)[1].split("\n\nWrite the document now.", 1)[0])
    assert handoff_facts["patient"]["full_name"] == "John Doe"
    assert handoff_facts["admission"]["bed"] == "GW-2"
    assert handoff_facts["planned_details"]["to_bed"] == "ICU-1"
    assert handoff_facts["planned_details"]["to_department"] == "ICU"
    summary_facts = json.loads(calls[1]["prompt"].split("FACTS:\n", 1)[1].split("\n\nWrite the document now.", 1)[0])
    assert summary_facts["planned_details"]["follow_up"] == scenarios["john-doe"].discharge["follow_up"]
    assert summary_facts["transfers"][0]["to_bed"] == "ICU-1"

    assert runner.driver.text_if_visible(sel.NOTICE_BANNER) == "Patient discharged. Bed released."
    assert "Documentation: AI-assisted draft, reviewed" in page.locator("main").inner_text()


MULTILINE_HANDOFF_TEXT = (
    "SITUATION: John Doe in GW-2 needs ICU transfer for closer monitoring.\n"
    "BACKGROUND: Pneumonia with rising oxygen needs.\n"
    "ASSESSMENT: Right lower lobe consolidation on chest X-ray.\n"
    "RECOMMENDATION: Continue antibiotics and monitor SpO2 hourly."
)
MULTILINE_SUMMARY_TEXT = (
    "Discharge summary: John Doe was admitted with community-acquired pneumonia.\n"
    "Hospital course: intravenous antibiotics and ICU monitoring with steady improvement.\n"
    "Disposition: discharged home in stable condition.\n"
    "Follow-up: respiratory clinic in one week."
)
MULTILINE_EDUCATION_TEXT = (
    "Finish all your antibiotics.\n"
    "Use your incentive spirometer as instructed.\n"
    "Return if you become breathless or your fever returns."
)


def multiline_doc_reply(prompt: str, _kwargs: dict) -> str | None:
    if prompt.startswith("Document type: transfer handoff note\n"):
        return MULTILINE_HANDOFF_TEXT
    if prompt.startswith("Document type: discharge summary\n"):
        return MULTILINE_SUMMARY_TEXT
    if prompt.startswith("Document type: patient education note\n"):
        return MULTILINE_EDUCATION_TEXT
    return None


def test_gemini_multiline_drafts_discharge_ai_assisted(live_server, scenarios, page):
    fake = FakeLLM(reply=multiline_doc_reply)
    runner = AdtRunner(page, live_server.base_url, fake, timeout_ms=6000)

    result = runner.run_scenario(scenarios["john-doe"])

    assert len(fake.calls) == 3
    assert [draft["name"] for draft in result.drafts] == ["handoff_note", "summary", "education_note"]
    assert all(draft["source"] == "gemini" for draft in result.drafts)
    assert [draft["text"] for draft in result.drafts] == [
        MULTILINE_HANDOFF_TEXT,
        MULTILINE_SUMMARY_TEXT,
        MULTILINE_EDUCATION_TEXT,
    ]
    rec = result.record
    assert rec["status"] == "discharged"
    assert rec["transfers"][-1]["handoff_note"] == MULTILINE_HANDOFF_TEXT
    assert rec["discharge"]["summary"] == MULTILINE_SUMMARY_TEXT
    assert rec["discharge"]["education_note"] == MULTILINE_EDUCATION_TEXT
    stored_text = (
        rec["transfers"][-1]["handoff_note"]
        + rec["discharge"]["summary"]
        + rec["discharge"]["education_note"]
    )
    assert "\r" not in stored_text
    assert rec["discharge"]["documentation_source"] == "ai_assisted"
    assert "Documentation: AI-assisted draft, reviewed" in page.locator("main").inner_text()


def test_invalid_gemini_docs_fall_back_to_templates(live_server, scenarios, page):
    fake = FakeLLM(reply="too short")
    runner = AdtRunner(page, live_server.base_url, fake, timeout_ms=6000)

    result = runner.run_scenario(scenarios["john-doe"])

    assert len(fake.calls) == 3
    assert [draft["name"] for draft in result.drafts] == ["handoff_note", "summary", "education_note"]
    assert all(draft["source"] == "template" for draft in result.drafts)
    rec = result.record
    assert rec["transfers"][-1]["handoff_note"].startswith("SITUATION: John Doe")
    assert rec["discharge"]["summary"].startswith("Discharge summary for John Doe")
    assert rec["discharge"]["education_note"].startswith("Going home: instructions for John Doe.")
    assert len(rec["discharge"]["summary"]) >= 80
    assert len(rec["discharge"]["education_note"]) >= 40
    assert rec["discharge"]["documentation_source"] == "manual"
    assert "Documentation: Manual entry" in page.locator("main").inner_text()


def test_gemini_planner_plan_drives_runner(live_server, scenarios, page):
    plan_payload = {
        "workflow": "full_cycle",
        "scenario": "priya-sharma",
        "patient_ref": "",
        "overrides": {"admission": {"bed": "ED-1"}},
        "note": "gemini plan",
    }

    def reply(prompt: str, kwargs: dict) -> str | None:
        if prompt.startswith("COMMAND:"):
            return json.dumps(plan_payload)
        return doc_reply(prompt, kwargs)

    fake = FakeLLM(reply=reply)
    plan = plan_command("get Priya seen through the whole pathway", scenarios, fake)
    assert plan.source == "gemini"
    assert plan.workflow == "full_cycle"
    assert plan.scenario == "priya-sharma"
    assert plan.overrides == {"admission": {"bed": "ED-1"}}
    assert plan.note == "gemini plan"

    runner = AdtRunner(page, live_server.base_url, fake, timeout_ms=6000)
    result = runner.run_plan(plan, scenarios)

    assert len(fake.calls) == 4  # 1 plan + 3 drafts
    assert fake.calls[0]["prompt"].startswith("COMMAND:\nget Priya seen through the whole pathway")
    assert result.workflow == "full_cycle"
    assert result.patient_name == "Priya Sharma"
    assert walk_stages(result) == ["admit", "assess", "care", "transfer", "discharge"]
    rec = result.record
    assert rec["status"] == "discharged"
    assert rec["bed"] == "GW-4" and rec["department"] == "General Ward"
    assert rec["transfers"][0]["from_bed"] == "ED-1"
    assert rec["assessment"]["spo2"] == 99
    assert rec["discharge"]["documentation_source"] == "ai_assisted"
    assert all(draft["source"] == "gemini" for draft in result.drafts)


# ============================================================ selector healing


def test_driver_heals_click_fill_select_and_check(live_server, page):
    page.goto(f"{live_server.base_url}/patients/new", wait_until="domcontentloaded")

    # Click: wrong submit selector heals to the real button and submits the form.
    click_llm = FakeLLM(reply=locator_reply_for("submit-admission"))
    click_driver = ResilientDriver(page, click_llm, timeout_ms=800)
    wrong_click = Target(
        '[data-testid="submit-admission-V2"]',
        "Admit patient submit button on the admission form",
    )
    used = click_driver.click(wrong_click)
    assert used == '[data-testid="submit-admission"]'
    assert click_driver.heals == [
        {
            "action": "click",
            "description": "Admit patient submit button on the admission form",
            "original": wrong_click.selector,
            "healed": '[data-testid="submit-admission"]',
        }
    ]
    assert click_driver.text_if_visible(sel.ERROR_BANNER) == "First name is required."
    assert len(click_llm.calls) == 1
    call = click_llm.calls[0]
    assert call["max_output_tokens"] == 60 and call["temperature"] == 0.0
    assert 'Description of the element that failed: [data-testid="submit-admission-V2"] | Admit patient submit button on the admission form' in call["prompt"]
    assert "Candidates (0-based):" in call["prompt"]
    assert '"testid": "submit-admission"' in call["prompt"]

    # Fill: wrong first-name selector heals and writes into the live input.
    fill_llm = FakeLLM(reply=locator_reply_for("first_name"))
    fill_driver = ResilientDriver(page, fill_llm, timeout_ms=800)
    wrong_fill = Target("#first_name-OLD", "First name input on the admission form")
    used_fill = fill_driver.fill(wrong_fill, "Healed Tester")
    assert used_fill == "#first_name"
    assert page.locator("#first_name").input_value() == "Healed Tester"
    assert fill_driver.heals == [
        {
            "action": "fill",
            "description": "First name input on the admission form",
            "original": "#first_name-OLD",
            "healed": "#first_name",
        }
    ]

    # Select: wrong bed selector heals and chooses the requested option.
    select_llm = FakeLLM(reply=locator_reply_for("bed"))
    select_driver = ResilientDriver(page, select_llm, timeout_ms=800)
    wrong_select = Target("#bed-OLD", "Assigned bed dropdown on the admission form")
    used_select = select_driver.select(wrong_select, "GW-3")
    assert used_select == "#bed"
    assert page.locator("#bed").input_value() == "GW-3"
    assert select_driver.heals == [
        {
            "action": "select",
            "description": "Assigned bed dropdown on the admission form",
            "original": "#bed-OLD",
            "healed": "#bed",
        }
    ]

    # Check: wrong consent checkbox selector heals and ticks the real checkbox.
    check_llm = FakeLLM(reply=locator_reply_for("consent"))
    check_driver = ResilientDriver(page, check_llm, timeout_ms=800)
    wrong_check = Target("#consent-OLD", "Signed consent checkbox on the admission form")
    used_check = check_driver.set_checked(wrong_check, True)
    assert used_check == "#consent"
    assert page.locator("#consent").is_checked() is True
    assert check_driver.heals == [
        {
            "action": "check",
            "description": "Signed consent checkbox on the admission form",
            "original": "#consent-OLD",
            "healed": "#consent",
        }
    ]
    assert len(check_llm.calls) == 1

    # reset_heals clears the audit trail for a new run.
    check_driver.reset_heals()
    assert check_driver.heals == []


def test_driver_healing_failure_modes(live_server, page, offline_client):
    page.goto(f"{live_server.base_url}/patients/new", wait_until="domcontentloaded")
    wrong = Target(
        '[data-testid="submit-admission-V2"]',
        "Admit patient submit button on the admission form",
    )

    # Offline / no Gemini key: clear failure, no guessing, nothing clicked.
    offline_driver = ResilientDriver(page, offline_client, timeout_ms=700)
    with pytest.raises(DriverError) as excinfo:
        offline_driver.click(wrong)
    message = str(excinfo.value)
    assert "selector healing is unavailable (offline / no Gemini key)" in message
    assert wrong.selector in message
    assert offline_driver.heals == []
    assert offline_driver.text_if_visible(sel.ERROR_BANNER) == ""

    # Available fake Gemini replying with an out-of-range index: rejected.
    bad_llm = FakeLLM(reply=locator_reply_for("submit-admission", bad_index=99))
    bad_driver = ResilientDriver(page, bad_llm, timeout_ms=700)
    with pytest.raises(DriverError) as excinfo:
        bad_driver.click(wrong)
    message = str(excinfo.value)
    assert re.search(r"could not choose a replacement from \d+ live candidates\.", message)
    assert bad_driver.heals == []
    assert len(bad_llm.calls) == 1
    assert bad_driver.text_if_visible(sel.ERROR_BANNER) == ""

    # Malformed Gemini reply is rejected too.
    garbage_llm = FakeLLM(reply="not json")
    garbage_driver = ResilientDriver(page, garbage_llm, timeout_ms=700)
    with pytest.raises(DriverError) as excinfo:
        garbage_driver.fill(wrong, "x")
    assert "could not choose a replacement from" in str(excinfo.value)
    assert garbage_driver.heals == []

    # No live candidates at all (blank page): fail clearly without calling the LLM.
    page.goto("about:blank")
    blank_llm = FakeLLM(reply='{"index": 0}')
    blank_driver = ResilientDriver(page, blank_llm, timeout_ms=500)
    with pytest.raises(DriverError) as excinfo:
        blank_driver.click(Target("#missing", "Missing button"))
    assert "did not match a visible element and no visible candidates were found on the page to heal from." in str(excinfo.value)
    assert blank_llm.calls == []
    assert blank_driver.heals == []


def test_driver_non_healing_helpers(live_server, page, offline_client):
    page.goto(f"{live_server.base_url}/patients/new", wait_until="domcontentloaded")
    driver = ResilientDriver(page, offline_client, timeout_ms=500)

    assert driver.exists(sel.NAV_NEW_ADMISSION) is True
    assert driver.exists("#no-such-element") is False
    assert driver.text_if_visible(sel.ERROR_BANNER) == ""
    assert driver.text_if_visible(sel.NAV_DASHBOARD) == "Bed board"
    assert driver.current_url() == f"{live_server.base_url}/patients/new"
    assert driver.heals == []


def test_runner_surfaces_healed_selector(live_server, scenarios, page, monkeypatch):
    wrong_submit = Target(
        '[data-testid="submit-admission-V2"]',
        "Admit patient submit button on the admission form",
    )
    monkeypatch.setattr(sel, "SUBMIT_ADMISSION", wrong_submit)

    locator_llm = FakeLLM(reply=locator_reply_for("submit-admission"))
    runner = AdtRunner(page, live_server.base_url, locator_llm, timeout_ms=800)
    result = runner.run_scenario(scenarios["john-doe"], through="admit")

    assert walk_stages(result) == ["admit"]
    assert result.registration_number == f"REG-{date.today().year}-0001"
    assert result.record["status"] == "admitted" and result.record["bed"] == "GW-2"
    expected_heal = {
        "action": "click",
        "description": "Admit patient submit button on the admission form",
        "original": wrong_submit.selector,
        "healed": '[data-testid="submit-admission"]',
    }
    assert result.heals == [expected_heal]
    assert runner.driver.heals == [expected_heal]
    assert len(locator_llm.calls) == 1


def test_runner_offline_healing_fails_cleanly(
    live_server, scenarios, page, offline_client, monkeypatch
):
    wrong_submit = Target(
        '[data-testid="submit-admission-V2"]',
        "Admit patient submit button on the admission form",
    )
    monkeypatch.setattr(sel, "SUBMIT_ADMISSION", wrong_submit)

    runner = AdtRunner(page, live_server.base_url, offline_client, timeout_ms=700)
    with pytest.raises(DriverError) as excinfo:
        runner.run_scenario(scenarios["john-doe"], through="admit")

    assert "selector healing is unavailable (offline / no Gemini key)" in str(excinfo.value)
    assert wrong_submit.selector in str(excinfo.value)
    assert runner.driver.heals == []
    assert live_server.store.patients == {}
    assert runner.driver.text_if_visible(sel.ERROR_BANNER) == ""


def test_driver_delay_paces_actions_only_when_configured(live_server, page, offline_client, monkeypatch):
    import time as time_module

    sleeps: list[float] = []
    monkeypatch.setattr(time_module, "sleep", lambda seconds: sleeps.append(seconds))
    page.goto(f"{live_server.base_url}/patients/new", wait_until="domcontentloaded")

    fast_driver = ResilientDriver(page, offline_client, timeout_ms=800)
    fast_driver.fill(sel.field("first_name"), "Fast")
    fast_driver.select(sel.field("bed"), "GW-1")
    assert sleeps == []
    assert fast_driver.delay_ms == 0

    paced_driver = ResilientDriver(page, offline_client, timeout_ms=800, delay_ms=50)
    paced_driver.fill(sel.field("first_name"), "Slow")
    paced_driver.select(sel.field("bed"), "GW-1")
    assert sleeps == [0.05, 0.05]
    assert page.locator("#first_name").input_value() == "Slow"
    assert page.locator("#bed").input_value() == "GW-1"


# ============================================================ human-in-the-loop

EDITED_HANDOFF_TEXT = (
    "SITUATION: John Doe (GW-2) requires ICU transfer for rising oxygen needs. "
    "ASSESSMENT: Pneumonia with right lower lobe consolidation. "
    "RECOMMENDATION: Continue IV antibiotics and hourly SpO2 monitoring."
)
EDITED_SUMMARY_TEXT = (
    "Discharge summary: John Doe was admitted with community-acquired pneumonia, "
    "improved on intravenous antibiotics and ICU monitoring, and is discharged home "
    "in stable condition with respiratory clinic follow-up in one week."
)


def api_stage_review(base_url: str, **overrides):
    payload = {
        "kind": "stage",
        "stage": "admit",
        "title": "Approve admission",
        "summary": "Submit the admission form for John Doe to bed GW-2.",
        "fields": {"Patient": "John Doe", "Assigned bed": "GW-2"},
    }
    payload.update(overrides)
    status, review = api_json(base_url, "POST", "/api/reviews", payload)
    assert status == 201, review
    return review


def api_draft_review(base_url: str, **overrides):
    payload = {
        "kind": "draft",
        "stage": "discharge",
        "title": "Review drafted discharge summary",
        "summary": "Draft generated from the recorded chart facts.",
        "draft_name": "summary",
        "draft_source": "template",
        "draft_text": "Original drafted discharge summary.",
        "editable": True,
    }
    payload.update(overrides)
    status, review = api_json(base_url, "POST", "/api/reviews", payload)
    assert status == 201, review
    return review


def test_hitl_offline_full_cycle_reviews_stages_and_drafts_with_edits(
    live_server, scenarios, page, offline_client
):
    edits = {"handoff_note": EDITED_HANDOFF_TEXT, "summary": EDITED_SUMMARY_TEXT}

    def decide(review):
        if review["kind"] == "draft":
            payload = {"decision": "approved", "reviewer": "Dr. Rao"}
            name = review["draft_name"]
            if name in edits:
                payload["edited_text"] = edits[name]
                payload["note"] = "Edited for clarity"
            elif name == "education_note":
                payload["note"] = "Readability checked"
            return payload
        return {"decision": "approved", "reviewer": "Dr. Rao", "note": "Chart checked"}

    notified = []
    responder = ReviewResponder(live_server.base_url, decide, interval=0.02)
    with responder:
        runner = AdtRunner(
            page,
            live_server.base_url,
            offline_client,
            timeout_ms=6000,
            hitl=True,
            review_timeout_s=15,
            review_poll_ms=25,
            on_review=notified.append,
        )
        result = runner.run_scenario(scenarios["john-doe"])

    assert responder.errors == []
    all_ids = [f"REV-{index:04d}" for index in range(1, 9)]
    assert [review["id"] for review in responder.seen] == all_ids
    assert [review["id"] for review in notified] == all_ids
    assert [review["status"] for review in responder.decisions] == ["approved"] * 8

    expected = [
        ("stage", "admit", "admit", "Approve admission"),
        ("stage", "assess", "assess", "Approve assessment"),
        ("stage", "care", "care", "Approve care round 1"),
        ("draft", "transfer", "handoff_note", "Review drafted handoff note"),
        ("stage", "transfer", "transfer", "Approve transfer"),
        ("draft", "discharge", "summary", "Review drafted discharge summary"),
        ("draft", "discharge", "education_note", "Review drafted patient education"),
        ("stage", "discharge", "discharge", "Approve discharge"),
    ]
    assert [
        (review["kind"], review["stage"], review["target"], review["title"])
        for review in result.reviews
    ] == expected
    assert [review["id"] for review in result.reviews] == all_ids
    assert [review["decision"] for review in result.reviews] == ["approved"] * 8
    assert [review["reviewer"] for review in result.reviews] == ["Dr. Rao"] * 8
    assert [review["edited"] for review in result.reviews] == [
        False, False, False, True, False, True, False, False
    ]
    assert [review["note"] for review in result.reviews] == [
        "Chart checked",
        "Chart checked",
        "Chart checked",
        "Edited for clarity",
        "Chart checked",
        "Edited for clarity",
        "Readability checked",
        "Chart checked",
    ]
    assert all(review["decided_at"] for review in result.reviews)
    assert result.to_dict()["reviews"] == result.reviews

    # Approved draft edits replace the template text while keeping its source.
    assert [draft["name"] for draft in result.drafts] == ["handoff_note", "summary", "education_note"]
    assert all(draft["source"] == "template" for draft in result.drafts)
    handoff_text, summary_text, education_text = [draft["text"] for draft in result.drafts]
    assert handoff_text == EDITED_HANDOFF_TEXT
    assert summary_text == EDITED_SUMMARY_TEXT
    assert education_text.startswith("Going home: instructions for John Doe.")
    reg = result.registration_number
    assert result.steps[3]["detail"] == (
        f"Transferred {reg} from General Ward bed GW-2 to ICU bed ICU-1; handoff note template."
    )
    assert result.steps[4]["detail"] == (
        f"Discharged {reg} from ICU bed ICU-1; bed released; "
        "documentation source manual (summary: template, education: template)."
    )

    rec = result.record
    assert rec["status"] == "discharged" and rec["bed"] == "ICU-1" and rec["department"] == "ICU"
    assert rec["transfers"][0]["handoff_note"] == EDITED_HANDOFF_TEXT
    assert rec["transfers"][0]["handoff_note"] == handoff_text
    assert rec["discharge"]["summary"] == EDITED_SUMMARY_TEXT
    assert rec["discharge"]["education_note"] == education_text
    assert rec["discharge"]["documentation_source"] == "manual"

    # The browser shows the edited documents that were actually submitted.
    chart_text = page.locator("main").inner_text()
    assert EDITED_SUMMARY_TEXT in chart_text
    assert education_text in chart_text
    assert "Documentation: Manual entry" in chart_text

    # Server-side review history holds the originals next to the approved text.
    store = live_server.store
    assert store.pending_reviews() == []
    handoff_review = store.get_review("REV-0004")
    assert handoff_review["kind"] == "draft" and handoff_review["draft_name"] == "handoff_note"
    assert handoff_review["status"] == "approved" and handoff_review["edited"] is True
    assert handoff_review["draft_text"] != EDITED_HANDOFF_TEXT
    assert handoff_review["draft_text"].startswith("SITUATION: John Doe")
    assert handoff_review["final_text"] == EDITED_HANDOFF_TEXT
    assert handoff_review["reviewer"] == "Dr. Rao" and handoff_review["note"] == "Edited for clarity"
    summary_review = store.get_review("REV-0006")
    assert summary_review["edited"] is True and summary_review["final_text"] == EDITED_SUMMARY_TEXT
    education_review = store.get_review("REV-0007")
    assert education_review["edited"] is False
    assert education_review["final_text"] == education_text == education_review["draft_text"]
    stage_review = store.get_review("REV-0001")
    assert stage_review["kind"] == "stage" and stage_review["final_text"] == ""
    assert "Patient" in {field["label"] for field in stage_review["fields"]}


def test_hitl_review_page_ui_approves_edits_and_rejects_requests(live_server, page):
    base_url = live_server.base_url
    store = live_server.store

    # 1) Approve a stage request on the web review page.
    stage = api_stage_review(base_url)
    page.goto(f"{base_url}/review?reviewer=Dr.%20Rao", wait_until="domcontentloaded")
    card = page.locator(f'[data-testid="review-card-{stage["id"]}"]')
    assert card.count() == 1 and card.is_visible()
    assert page.locator('[data-testid="nav-review-count"]').inner_text().strip() == "1"
    fields_text = page.locator(f'[data-testid="review-fields-{stage["id"]}"]').inner_text()
    assert "Patient" in fields_text and "John Doe" in fields_text
    assert "Assigned bed" in fields_text and "GW-2" in fields_text
    reviewer_input = page.locator(f'[data-testid="review-reviewer-{stage["id"]}"]')
    assert reviewer_input.input_value() == "Dr. Rao"
    assert page.locator(f'[data-testid="review-text-{stage["id"]}"]').count() == 0
    page.locator(f'[data-testid="review-note-{stage["id"]}"]').fill("Verified against chart")
    page.locator(f'[data-testid="review-approve-{stage["id"]}"]').click()

    notice = page.locator('[data-testid="notice-banner"]')
    notice.wait_for(state="visible")
    assert notice.inner_text().strip() == (
        f"Review {stage['id']} approved. The automation will continue."
    )
    stored = store.get_review(stage["id"])
    assert stored["status"] == "approved" and stored["reviewer"] == "Dr. Rao"
    assert stored["note"] == "Verified against chart" and stored["edited"] is False
    decided_row = page.locator(f'[data-testid="review-decided-{stage["id"]}"]')
    assert decided_row.count() == 1
    row_text = decided_row.inner_text()
    assert "Approved" in row_text and "Dr. Rao" in row_text and "Verified against chart" in row_text
    assert page.locator('[data-testid="review-empty"]').count() == 1
    assert page.locator('[data-testid="nav-review-count"]').count() == 0

    # 2) Edit a drafted document in the textarea and approve the edits.
    draft = api_draft_review(base_url)
    page.goto(f"{base_url}/review?reviewer=Dr.%20Rao", wait_until="domcontentloaded")
    textarea = page.locator(f'[data-testid="review-text-{draft["id"]}"]')
    assert textarea.input_value() == "Original drafted discharge summary."
    assert page.locator(f'[data-testid="review-reviewer-{draft["id"]}"]').input_value() == "Dr. Rao"
    assert "Draft source: template" in page.locator(f'[data-testid="review-card-{draft["id"]}"]').inner_text()
    textarea.fill("Edited discharge summary approved in the browser.")
    page.locator(f'[data-testid="review-note-{draft["id"]}"]').fill("Clarified follow-up wording")
    page.locator(f'[data-testid="review-approve-{draft["id"]}"]').click()

    notice = page.locator('[data-testid="notice-banner"]')
    notice.wait_for(state="visible")
    assert notice.inner_text().strip() == (
        f"Review {draft['id']} approved with your edits. The automation will continue."
    )
    stored = store.get_review(draft["id"])
    assert stored["status"] == "approved" and stored["edited"] is True
    assert stored["final_text"] == "Edited discharge summary approved in the browser."
    assert stored["draft_text"] == "Original drafted discharge summary."
    assert stored["reviewer"] == "Dr. Rao" and stored["note"] == "Clarified follow-up wording"
    draft_row = page.locator(f'[data-testid="review-decided-{draft["id"]}"]')
    draft_row_text = draft_row.inner_text()
    assert "Approved (edited)" in draft_row_text
    assert "Clarified follow-up wording" in draft_row_text
    assert "Original drafted discharge summary." not in draft_row_text
    # Recent decisions keep the earlier approval below the newest one.
    assert page.locator('[data-testid="review-decided-REV-0001"]').count() == 1

    # 3) Reject a request; any text typed in its draft is discarded.
    rejected = api_draft_review(
        base_url,
        stage="transfer",
        title="Review drafted handoff note",
        draft_name="handoff_note",
        draft_text="Original handoff draft for rejection.",
    )
    page.goto(f"{base_url}/review?reviewer=Dr.%20Rao", wait_until="domcontentloaded")
    page.locator(f'[data-testid="review-text-{rejected["id"]}"]').fill("Unsubmitted text change")
    page.locator(f'[data-testid="review-note-{rejected["id"]}"]').fill("Needs attending review")
    page.locator(f'[data-testid="review-reject-{rejected["id"]}"]').click()

    notice = page.locator('[data-testid="notice-banner"]')
    notice.wait_for(state="visible")
    assert notice.inner_text().strip() == (
        f"Review {rejected['id']} rejected. The automation will stop before this step is submitted."
    )
    stored = store.get_review(rejected["id"])
    assert stored["status"] == "rejected" and stored["reviewer"] == "Dr. Rao"
    assert stored["note"] == "Needs attending review"
    assert stored["final_text"] == "" and stored["edited"] is False
    assert stored["draft_text"] == "Original handoff draft for rejection."
    rejected_row = page.locator(f'[data-testid="review-decided-{rejected["id"]}"]')
    assert "Rejected" in rejected_row.inner_text()
    assert "Needs attending review" in rejected_row.inner_text()
    assert store.pending_reviews() == []
    assert page.locator('[data-testid="review-empty"]').count() == 1


def test_hitl_review_page_polls_for_new_requests(live_server, page):
    page.goto(f"{live_server.base_url}/review", wait_until="domcontentloaded")
    assert page.locator('[data-testid="review-empty"]').count() == 1

    created = api_draft_review(live_server.base_url)
    card = page.locator(f'[data-testid="review-card-{created["id"]}"]')
    card.wait_for(state="visible", timeout=8000)
    card_text = card.inner_text()
    assert "Review drafted discharge summary" in card_text
    assert created["id"] in card_text and "Draft" in card_text
    assert "Draft source: template" in card_text
    textarea = page.locator(f'[data-testid="review-text-{created["id"]}"]')
    assert textarea.input_value() == "Original drafted discharge summary."
    assert page.locator('[data-testid="review-empty"]').count() == 0


def test_hitl_stage_rejection_stops_before_submit(live_server, scenarios, page, offline_client):
    responder = ReviewResponder(
        live_server.base_url,
        lambda review: {
            "decision": "rejected",
            "reviewer": "Dr. Rao",
            "note": "Consent not verified",
        },
    )
    with responder:
        runner = AdtRunner(
            page,
            live_server.base_url,
            offline_client,
            timeout_ms=6000,
            hitl=True,
            review_timeout_s=15,
            review_poll_ms=25,
        )
        with pytest.raises(RunnerError) as excinfo:
            runner.run_scenario(scenarios["john-doe"], through="admit")

    assert str(excinfo.value) == (
        "Human review rejected at Approve admission (admit) (REV-0001): Consent not verified"
    )
    assert [error for error in responder.errors if not error.startswith("poll:")] == []

    # Nothing was submitted: no patient record, bed GW-2 still free.
    store = live_server.store
    assert store.patients == {}
    stats = store.stats()
    assert stats["occupied"] == 0 and stats["available"] == 12 and stats["inpatients"] == 0
    beds = {bed["id"]: bed for bed in store.list_beds()}
    assert beds["GW-2"]["status"] == "available" and beds["GW-2"]["patient_reg"] is None

    stored = store.get_review("REV-0001")
    assert stored["status"] == "rejected" and stored["reviewer"] == "Dr. Rao"
    assert stored["note"] == "Consent not verified" and stored["final_text"] == ""
    assert [review["id"] for review in store.list_reviews()] == ["REV-0001"]
    assert runner.reviews == [
        {
            "id": "REV-0001",
            "kind": "stage",
            "stage": "admit",
            "target": "admit",
            "title": "Approve admission",
            "decision": "rejected",
            "reviewer": "Dr. Rao",
            "note": "Consent not verified",
            "edited": False,
            "decided_at": stored["decided_at"],
        }
    ]

    # The browser is still on the filled admission form; the submit button was never clicked.
    assert page.url == f"{live_server.base_url}/patients/new"
    assert runner.driver.text_if_visible(sel.ERROR_BANNER) == ""
    assert page.locator(sel.field("first_name").selector).input_value() == "John"
    assert page.locator(sel.field("bed").selector).input_value() == "GW-2"


def test_hitl_draft_rejection_stops_before_transfer_is_submitted(
    live_server, scenarios, page, offline_client
):
    def decide(review):
        if review["kind"] == "draft" and review["draft_name"] == "handoff_note":
            return {"decision": "rejected", "reviewer": "Dr. Rao", "note": "Add latest labs first"}
        return {"decision": "approved", "reviewer": "Dr. Rao"}

    responder = ReviewResponder(live_server.base_url, decide, interval=0.02)
    with responder:
        runner = AdtRunner(
            page,
            live_server.base_url,
            offline_client,
            timeout_ms=6000,
            hitl=True,
            review_timeout_s=15,
            review_poll_ms=25,
        )
        with pytest.raises(RunnerError) as excinfo:
            runner.run_scenario(scenarios["john-doe"])

    assert str(excinfo.value) == (
        "Human review rejected at Review drafted handoff note (transfer) (REV-0004): "
        "Add latest labs first"
    )
    assert [error for error in responder.errors if not error.startswith("poll:")] == []

    store = live_server.store
    assert [review["id"] for review in store.list_reviews()] == [
        "REV-0001", "REV-0002", "REV-0003", "REV-0004"
    ]
    assert store.pending_reviews() == []
    patient = next(iter(store.patients.values())).to_dict()
    reg = patient["registration_number"]
    assert patient["status"] == "in_care" and patient["bed"] == "GW-2"
    assert patient["department"] == "General Ward"
    assert patient["transfers"] == [] and patient["discharge"] is None
    assert len(patient["care_rounds"]) == 1
    assert audit_actions(patient) == ["admitted", "assessment_recorded", "care_round_recorded"]
    beds = {bed["id"]: bed for bed in store.list_beds()}
    assert beds["GW-2"]["status"] == "occupied" and beds["GW-2"]["patient_reg"] == reg
    assert beds["ICU-1"]["status"] == "available"
    assert store.stats()["occupied"] == 1 and store.stats()["inpatients"] == 1

    rejected = store.get_review("REV-0004")
    assert rejected["status"] == "rejected" and rejected["reviewer"] == "Dr. Rao"
    assert rejected["note"] == "Add latest labs first"
    assert rejected["draft_name"] == "handoff_note" and rejected["edited"] is False
    assert rejected["final_text"] == ""
    assert rejected["draft_text"].startswith("SITUATION: John Doe")

    assert [review["decision"] for review in runner.reviews] == [
        "approved", "approved", "approved", "rejected"
    ]
    assert runner.reviews[-1]["id"] == "REV-0004"
    assert runner.reviews[-1]["kind"] == "draft"
    assert runner.reviews[-1]["stage"] == "transfer"
    assert runner.reviews[-1]["target"] == "handoff_note"

    # The transfer form was never opened or submitted; the chart shows the care round.
    assert page.url.split("?")[0] == f"{live_server.base_url}/patients/{reg}"
    assert "notice=Inpatient+care+round+recorded." in page.url
    assert page.locator(sel.field("handoff_note").selector).count() == 0
    assert runner.driver.text_if_visible(sel.ERROR_BANNER) == ""
    assert page.locator(sel.ACTION_TRANSFER.selector).count() == 1


def test_hitl_review_timeout_stops_without_submitting(live_server, scenarios, page, offline_client):
    runner = AdtRunner(
        page,
        live_server.base_url,
        offline_client,
        timeout_ms=6000,
        hitl=True,
        review_timeout_s=0.35,
        review_poll_ms=20,
    )
    started = time.monotonic()
    with pytest.raises(RunnerError) as excinfo:
        runner.run_scenario(scenarios["john-doe"], through="admit")
    elapsed = time.monotonic() - started

    assert str(excinfo.value) == (
        "Human review REV-0001 (Approve admission) was not decided within 0.35s. "
        f"Open {live_server.base_url}/review to approve or reject it, "
        "or set the review timeout to 0 to wait indefinitely."
    )
    assert elapsed >= 0.3

    store = live_server.store
    assert store.patients == {}
    stats = store.stats()
    assert stats["occupied"] == 0 and stats["available"] == 12
    pending = store.pending_reviews()
    assert [review["id"] for review in pending] == ["REV-0001"]
    stored = pending[0]
    assert stored["status"] == "pending" and stored["decided_at"] is None
    assert stored["reviewer"] == "" and stored["title"] == "Approve admission"
    assert "Patient" in {field["label"] for field in stored["fields"]}
    assert runner.reviews == []
    assert runner.driver.text_if_visible(sel.ERROR_BANNER) == ""
    assert page.url == f"{live_server.base_url}/patients/new"

    # The timed-out request stays on the review queue for a human to decide later.
    page.goto(f"{live_server.base_url}/review", wait_until="domcontentloaded")
    card = page.locator('[data-testid="review-card-REV-0001"]')
    assert card.count() == 1
    assert "Approve admission" in card.inner_text()
    assert page.locator('[data-testid="review-approve-REV-0001"]').count() == 1
