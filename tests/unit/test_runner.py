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
        reviews=[{"id": "REV-0001", "kind": "stage", "decision": "approved"}],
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
        "reviews": [{"id": "REV-0001", "kind": "stage", "decision": "approved"}],
        "record": {"status": "admitted"},
    }


def test_cycle_result_defaults_are_independent():
    first = CycleResult(registration_number="REG-1", patient_name="A", workflow="admit")
    second = CycleResult(registration_number="REG-2", patient_name="B", workflow="care")
    first.steps.append({"stage": "admit"})
    first.drafts.append({"name": "draft"})
    first.reviews.append({"id": "REV-0001"})
    assert second.steps == [] and second.drafts == [] and second.heals == []
    assert second.reviews == []
    assert second.record is None


def test_runner_hitl_defaults_and_zero_timeout_allowed():
    runner = runner_without_page()
    assert runner.hitl is False
    assert runner.review_timeout_s == 900.0
    assert runner.review_poll_ms == 250
    assert runner.on_review is None
    assert runner.reviews == []

    indefinite = AdtRunner(
        None, "http://127.0.0.1:9", hitl=True, review_timeout_s=0, review_poll_ms=0  # type: ignore[arg-type]
    )
    assert indefinite.hitl is True
    assert indefinite.review_timeout_s == 0.0
    assert indefinite.review_poll_ms == 1  # clamped to at least 1 ms


@pytest.mark.parametrize("bad", [-0.1, -1, float("nan"), float("inf"), float("-inf")])
def test_runner_rejects_invalid_review_timeout(bad):
    with pytest.raises(RunnerError) as excinfo:
        AdtRunner(None, "http://127.0.0.1:9", review_timeout_s=bad)  # type: ignore[arg-type]
    assert str(excinfo.value) == "review_timeout_s must be zero or a positive number of seconds."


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


def test_runner_and_driver_pacing_defaults_and_propagation(monkeypatch):
    import time as time_module

    from adt.automation import ResilientDriver

    default_runner = runner_without_page()
    assert default_runner.delay_ms == 0
    assert default_runner.driver.delay_ms == 0

    paced = AdtRunner(None, "http://127.0.0.1:9", delay_ms=120)  # type: ignore[arg-type]
    assert paced.delay_ms == 120
    assert paced.driver.delay_ms == 120

    assert ResilientDriver(None, delay_ms=-5).delay_ms == 0  # type: ignore[arg-type]
    assert AdtRunner(None, "http://127.0.0.1:9", delay_ms=-5).delay_ms == 0  # type: ignore[arg-type]

    calls: list[float] = []
    monkeypatch.setattr(time_module, "sleep", lambda seconds: calls.append(seconds))
    default_runner._stage_pause()
    default_runner.driver._pause()
    assert calls == []

    paced.driver._pause()
    paced._stage_pause()
    assert calls == [0.12, 0.12]
