"""Unit tests for AdtRunner/CycleResult validation paths that need no browser."""
from __future__ import annotations

import pytest

from adt.automation import AdtRunner, CycleResult, RunnerError
from adt.llm.planner import Plan
from adt.models import Scenario


def runner_without_page() -> AdtRunner:
    return AdtRunner(None, "http://127.0.0.1:9")  # type: ignore[arg-type]


def test_cycle_result_to_dict_serialises_all_fields():
    result = CycleResult(
        registration_number="REG-2026-0001",
        patient_name="John Doe",
        workflow="admit",
        steps=[{"stage": "admit", "action": "a", "detail": "d"}],
        drafts=[{"name": "summary", "source": "template", "text": "t"}],
        heals=[{"action": "click", "description": "x", "original": "#a", "healed": "#b"}],
        record={"status": "admitted"},
    )
    data = result.to_dict()
    assert data == {
        "registration_number": "REG-2026-0001",
        "patient_name": "John Doe",
        "workflow": "admit",
        "steps": [{"stage": "admit", "action": "a", "detail": "d"}],
        "drafts": [{"name": "summary", "source": "template", "text": "t"}],
        "heals": [{"action": "click", "description": "x", "original": "#a", "healed": "#b"}],
        "record": {"status": "admitted"},
    }


def test_cycle_result_defaults_are_independent():
    first = CycleResult(registration_number="REG-1", patient_name="A", workflow="admit")
    second = CycleResult(registration_number="REG-2", patient_name="B", workflow="care")
    first.steps.append({"stage": "admit"})
    first.drafts.append({"name": "draft"})
    assert second.steps == [] and second.drafts == [] and second.heals == []
    assert second.record is None


def test_run_scenario_rejects_unknown_through():
    scenario = Scenario(name="test")
    with pytest.raises(RunnerError) as excinfo:
        runner_without_page().run_scenario(scenario, through="bogus")
    assert str(excinfo.value) == (
        "Unknown stage 'bogus'. Choose one of: admit, assess, care, transfer, discharge."
    )


def test_run_plan_rejects_unknown_workflow():
    with pytest.raises(RunnerError) as excinfo:
        runner_without_page().run_plan(Plan(workflow="bogus"), {})
    assert str(excinfo.value) == "Unknown workflow 'bogus'."


def test_run_plan_rejects_unknown_scenario(scenarios):
    with pytest.raises(RunnerError) as excinfo:
        runner_without_page().run_plan(Plan(workflow="admit", scenario="nobody"), scenarios)
    assert str(excinfo.value) == (
        "Unknown scenario 'nobody'. Available: john-doe, priya-sharma."
    )


def test_run_plan_unknown_scenario_with_no_scenarios():
    with pytest.raises(RunnerError) as excinfo:
        runner_without_page().run_plan(Plan(workflow="admit", scenario="nobody"), {})
    assert str(excinfo.value) == "Unknown scenario 'nobody'. Available: (none)."


def test_run_plan_full_cycle_requires_scenarios_for_fresh_admission():
    with pytest.raises(RunnerError) as excinfo:
        runner_without_page().run_plan(Plan(workflow="admit"), {})
    assert str(excinfo.value) == "No scenario files are available; cannot run a fresh admission."


@pytest.mark.parametrize("workflow", ["assess", "care", "transfer", "discharge"])
def test_run_plan_single_stage_requires_patient_reference(workflow):
    with pytest.raises(RunnerError) as excinfo:
        runner_without_page().run_plan(Plan(workflow=workflow), {})
    message = str(excinfo.value)
    assert f"Workflow '{workflow}' needs an existing patient." in message
    assert "Pass a REG-... or MRN-... reference" in message
    assert "discharge REG-2026-0001" in message


def test_run_plan_full_cycle_rejects_unknown_through_before_browser_use(scenarios):
    with pytest.raises(RunnerError) as excinfo:
        runner_without_page().run_plan(Plan(workflow="full_cycle"), scenarios, through="bogus")
    assert str(excinfo.value) == (
        "Unknown stage 'bogus'. Choose one of: admit, assess, care, transfer, discharge."
    )
