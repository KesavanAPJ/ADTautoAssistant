"""AdtRunner: fixed, verifiable browser workflow for the hospital ADT journey.

The runner knows the procedure (admission -> assessment -> care -> transfer ->
discharge), drives the demo app through ``ResilientDriver``, drafts documents
when scenario text is blank, and verifies every submission against the app's
JSON API. It never decides clinical rules: the Flask store is the source of truth.
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page

from adt.automation import selectors as sel
from adt.automation.driver import ResilientDriver
from adt.llm.drafter import (
    Draft,
    draft_discharge_summary,
    draft_handoff_note,
    draft_patient_education,
)
from adt.llm.gemini import GeminiClient
from adt.llm.planner import Plan
from adt.models import STAGES, WORKFLOWS, Scenario

ADMISSION_TEXT_FIELDS = (
    "first_name",
    "last_name",
    "dob",
    "mrn",
    "phone",
    "address",
    "insurance_provider",
    "policy_number",
    "admitting_physician",
    "admission_reason",
)
ASSESSMENT_NUMERIC_FIELDS = (
    "temperature_c",
    "heart_rate",
    "respiratory_rate",
    "bp_systolic",
    "bp_diastolic",
    "spo2",
)
ASSESSMENT_TEXT_FIELDS = ("history", "exam", "home_medications")
ASSESSMENT_FIELDS = ASSESSMENT_NUMERIC_FIELDS + ASSESSMENT_TEXT_FIELDS
CARE_FIELDS = ("note", "orders", "medications_administered", "diagnostics")


class RunnerError(RuntimeError):
    """Raised when a workflow step is rejected or fails verification."""


@dataclass
class CycleResult:
    """Outcome of one browser run."""

    registration_number: str
    patient_name: str
    workflow: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    drafts: list[dict[str, str]] = field(default_factory=list)
    heals: list[dict[str, Any]] = field(default_factory=list)
    reviews: list[dict[str, Any]] = field(default_factory=list)
    record: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _preview(value: Any) -> Any:
    """Readable review-preview value (booleans as Yes/No; None as blank)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:g}"
    return value


def _normalize_newlines(value: Any) -> str:
    """Treat browser CRLF/LF variants as the same line breaks during checks."""
    return ("" if value is None else str(value)).replace("\r\n", "\n").replace("\r", "\n")


def _same_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return abs(float(actual) - float(expected)) < 1e-9
        except (TypeError, ValueError):
            return False
    left = _normalize_newlines(actual).strip()
    right = _normalize_newlines(expected).strip()
    return left == right


class AdtRunner:
    """Executes the fixed hospital ADT procedure in a real browser."""

    def __init__(
        self,
        page: Page,
        base_url: str,
        llm: GeminiClient | None = None,
        *,
        timeout_ms: int = 8000,
        delay_ms: int = 0,
        hitl: bool = False,
        review_timeout_s: float = 900.0,
        review_poll_ms: int = 250,
        on_review: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.page = page
        self.base_url = base_url.rstrip("/")
        self.llm = llm
        self.delay_ms = max(0, int(delay_ms))
        if not math.isfinite(review_timeout_s) or review_timeout_s < 0:
            raise RunnerError("review_timeout_s must be zero or a positive number of seconds.")
        self.hitl = bool(hitl)
        self.review_timeout_s = float(review_timeout_s)
        self.review_poll_ms = max(1, int(review_poll_ms))
        self.on_review = on_review
        self.driver = ResilientDriver(page, llm=llm, timeout_ms=timeout_ms, delay_ms=self.delay_ms)
        self.timeout_ms = timeout_ms
        self.steps: list[dict[str, Any]] = []
        self.drafts: list[dict[str, str]] = []
        self.reviews: list[dict[str, Any]] = []

    # ------------------------------------------------------------- bookkeeping
    def _begin(self, workflow: str) -> None:
        self.workflow = workflow
        self.steps = []
        self.drafts = []
        self.reviews = []
        self.driver.reset_heals()

    def _add_step(self, stage: str, action: str, detail: str) -> None:
        self.steps.append({"stage": stage, "action": action, "detail": detail})

    def _add_draft(self, name: str, draft: Draft) -> None:
        self.drafts.append({"name": name, "source": draft.source, "text": draft.text})

    def _finish(self, reg: str, workflow: str) -> CycleResult:
        record = self._get_patient(reg)
        return CycleResult(
            registration_number=reg,
            patient_name=str(record.get("full_name") or ""),
            workflow=workflow,
            steps=[dict(step) for step in self.steps],
            drafts=[dict(draft) for draft in self.drafts],
            heals=[dict(heal) for heal in self.driver.heals],
            reviews=[dict(review) for review in self.reviews],
            record=record,
        )

    # ----------------------------------------------------------------- API reads
    def _api_get(self, path: str) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self.page.context.request.get(url)
        except PlaywrightError as exc:
            raise RunnerError(f"Could not reach the demo app API at {url}: {exc}") from exc
        try:
            data = response.json()
        except Exception:
            data = None
        return response.status, data

    def _get_patient(self, reg: str) -> dict[str, Any]:
        status, data = self._api_get(f"/api/patients/{reg}")
        if status == 404:
            raise RunnerError(f"Patient {reg} was not found on the server.")
        if status != 200 or not isinstance(data, dict):
            raise RunnerError(f"Could not load patient {reg} from the server (HTTP {status}).")
        return data

    def _get_beds(self) -> dict[str, dict[str, Any]]:
        status, data = self._api_get("/api/beds")
        if status != 200 or not isinstance(data, dict) or not isinstance(data.get("beds"), list):
            raise RunnerError(f"Could not load beds from the server (HTTP {status}).")
        return {
            str(bed["id"]): bed
            for bed in data["beds"]
            if isinstance(bed, dict) and bed.get("id") is not None
        }

    def _resolve_reg(self, ref: str) -> str:
        """Resolve a REG-... directly or an MRN-... via the server state API."""
        text = str(ref or "").strip()
        if not text:
            raise RunnerError("No patient reference was supplied (expected REG-... or MRN-...).")
        upper = text.upper()
        if upper.startswith("REG-"):
            self._get_patient(upper)
            return upper
        if upper.startswith("MRN-"):
            status, state = self._api_get("/api/state")
            if status != 200 or not isinstance(state, dict):
                raise RunnerError(f"Could not load hospital state from the server (HTTP {status}).")
            for patient in state.get("patients") or []:
                if not isinstance(patient, dict):
                    continue
                if str(patient.get("mrn") or "").upper() == upper:
                    return str(patient["registration_number"])
            raise RunnerError(
                f"No patient found with MRN {upper}. Admit the patient first or use an existing registration number."
            )
        raise RunnerError(f"Unrecognised patient reference {text!r}; use REG-... or MRN-....")

    # -------------------------------------------------------------- page helpers
    def _goto(self, path: str) -> None:
        try:
            self.page.goto(f"{self.base_url}{path}", wait_until="domcontentloaded", timeout=self.timeout_ms)
        except Exception as exc:
            raise RunnerError(f"Could not open {path}: {exc}") from exc

    def _wait_after_submit(self) -> None:
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=self.timeout_ms)
        except PlaywrightError:
            pass

    def _reject_if_error_banner(self, stage_label: str) -> None:
        error_text = self.driver.text_if_visible(sel.ERROR_BANNER)
        if error_text:
            raise RunnerError(f"{stage_label} rejected: {error_text}")

    def _reg_from_url(self) -> str:
        match = re.search(r"/patients/([^/?#]+)", self.page.url)
        if not match:
            raise RunnerError(
                f"Admission did not navigate to a patient chart (ended at {self.page.url})."
            )
        return match.group(1)

    # ------------------------------------------------------------ human review
    def _post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self.page.context.request.post(
                url,
                data=json.dumps(payload),
                headers={"Content-Type": "application/json"},
                timeout=self.timeout_ms,
            )
        except PlaywrightError as exc:
            raise RunnerError(f"Could not reach the demo app API at {url}: {exc}") from exc
        try:
            data = response.json()
        except Exception:
            data = None
        return response.status, data

    def _create_review(self, payload: dict[str, Any]) -> dict[str, Any]:
        status, data = self._post_json("/api/reviews", payload)
        if status not in (200, 201) or not isinstance(data, dict) or not data.get("id"):
            message = data.get("error") if isinstance(data, dict) else f"HTTP {status}"
            raise RunnerError(f"Could not create a human review request: {message}")
        return data

    def _fetch_review(self, review_id: str) -> dict[str, Any]:
        status, data = self._api_get(f"/api/reviews/{review_id}")
        if status != 200 or not isinstance(data, dict):
            message = data.get("error") if isinstance(data, dict) else f"HTTP {status}"
            raise RunnerError(f"Could not read human review {review_id}: {message}")
        return data

    def _record_review(self, review: Mapping[str, Any]) -> None:
        self.reviews.append(
            {
                "id": str(review.get("id") or ""),
                "kind": str(review.get("kind") or ""),
                "stage": str(review.get("stage") or ""),
                "target": str(review.get("draft_name") or review.get("stage") or ""),
                "title": str(review.get("title") or ""),
                "decision": str(review.get("status") or ""),
                "reviewer": str(review.get("reviewer") or ""),
                "note": str(review.get("note") or ""),
                "edited": bool(review.get("edited")),
                "decided_at": review.get("decided_at"),
            }
        )

    def _await_review(self, review: dict[str, Any], label: str) -> dict[str, Any]:
        """Poll the server until the reviewer approves or rejects; return the final review."""
        review_id = str(review["id"])
        title = str(review.get("title") or label)
        deadline = (
            time.monotonic() + self.review_timeout_s if self.review_timeout_s > 0 else None
        )
        while True:
            current = self._fetch_review(review_id)
            status = current.get("status")
            if status == "approved":
                self._record_review(current)
                return current
            if status == "rejected":
                self._record_review(current)
                note = str(current.get("note") or "").strip()
                raise RunnerError(
                    f"Human review rejected at {label} ({review_id})" + (f": {note}" if note else ".")
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise RunnerError(
                    f"Human review {review_id} ({title}) was not decided within "
                    f"{self.review_timeout_s:g}s. Open {self.base_url}/review to approve or "
                    "reject it, or set the review timeout to 0 to wait indefinitely."
                )
            time.sleep(self.review_poll_ms / 1000.0)

    def _gate_stage(
        self,
        stage: str,
        title: str,
        summary: str,
        fields: dict[str, Any],
    ) -> None:
        """Pause before a submit and wait for a human decision on the web review page."""
        if not self.hitl:
            return
        review = self._create_review(
            {
                "kind": "stage",
                "stage": stage,
                "title": title,
                "summary": summary,
                "fields": fields,
            }
        )
        if self.on_review is not None:
            self.on_review(review)
        self._await_review(review, f"{title} ({stage})")

    def _gate_draft(
        self,
        stage: str,
        name: str,
        title: str,
        summary: str,
        draft: Draft,
    ) -> Draft:
        """Pause before using a drafted document; approved edits replace the text."""
        if not self.hitl:
            return draft
        review = self._create_review(
            {
                "kind": "draft",
                "stage": stage,
                "title": title,
                "summary": summary,
                "draft_name": name,
                "draft_source": draft.source,
                "draft_text": draft.text,
                "editable": True,
            }
        )
        if self.on_review is not None:
            self.on_review(review)
        decided = self._await_review(review, f"{title} ({stage})")
        final_text = str(decided.get("final_text") or "").strip() or draft.text
        return Draft(text=final_text, source=draft.source)

    # --------------------------------------------------------------------- stages
    def admit(self, scenario: Scenario) -> dict[str, Any]:
        """Fill and submit the admission form for a scenario's patient."""
        data = {**scenario.patient, **scenario.admission}
        self._goto("/patients/new")

        for name in ADMISSION_TEXT_FIELDS:
            self.driver.fill(sel.field(name), _format_value(data.get(name)))

        sex = str(data.get("sex") or "").strip()
        if sex:
            self.driver.select(sel.field("sex"), sex)
        consent = bool(data.get("consent"))
        self.driver.set_checked(sel.field("consent"), consent)
        bed = str(data.get("bed") or "").strip()
        self.driver.select(sel.field("bed"), bed)

        expected_name = (
            f"{str(data.get('first_name') or '').strip()} {str(data.get('last_name') or '').strip()}".strip()
        )
        self._gate_stage(
            "admit",
            "Approve admission",
            f"Submit the admission form for {expected_name or 'this patient'} to bed {bed or '(none)'}.",
            {
                "Patient": expected_name,
                "Date of birth": _preview(data.get("dob")),
                "Sex": sex,
                "MRN": _preview(data.get("mrn")),
                "Phone": _preview(data.get("phone")),
                "Address": _preview(data.get("address")),
                "Insurance provider": _preview(data.get("insurance_provider")),
                "Policy number": _preview(data.get("policy_number")),
                "Assigned bed": bed,
                "Consent obtained": "Yes" if consent else "No",
                "Admitting physician": _preview(data.get("admitting_physician")),
                "Reason for admission": _preview(data.get("admission_reason")),
            },
        )

        self.driver.click(sel.SUBMIT_ADMISSION)
        self._wait_after_submit()
        self._reject_if_error_banner("Admission")

        reg = self._reg_from_url()
        record = self._get_patient(reg)

        expected_bed = bed
        if record.get("status") != "admitted":
            raise RunnerError(f"Verification failed after admission: status is {record.get('status')!r}, expected 'admitted'.")
        if str(record.get("full_name") or "") != expected_name:
            raise RunnerError(
                f"Verification failed after admission: chart name is {record.get('full_name')!r}, expected {expected_name!r}."
            )
        if str(record.get("bed") or "") != expected_bed:
            raise RunnerError(
                f"Verification failed after admission: bed is {record.get('bed')!r}, expected {expected_bed!r}."
            )
        expected_mrn = str(data.get("mrn") or "").strip()
        if expected_mrn and str(record.get("mrn") or "") != expected_mrn:
            raise RunnerError(
                f"Verification failed after admission: MRN is {record.get('mrn')!r}, expected {expected_mrn!r}."
            )
        if record.get("consent") is not True:
            raise RunnerError("Verification failed after admission: consent is not recorded.")
        bed_info = self._get_beds().get(expected_bed)
        if not bed_info or bed_info.get("status") != "occupied" or bed_info.get("patient_reg") != reg:
            raise RunnerError(f"Verification failed after admission: bed {expected_bed} is not occupied by {reg}.")

        self._add_step(
            "admit",
            "Completed the admission form",
            f"Admitted {expected_name} as {reg} to {record.get('department')} bed {record.get('bed')}.",
        )
        return record

    def record_assessment(self, reg: str, assessment: Mapping[str, Any]) -> dict[str, Any]:
        """Fill and submit the initial clinical assessment form."""
        data = dict(assessment or {})
        self._goto(f"/patients/{reg}/assessment")

        for name in ASSESSMENT_NUMERIC_FIELDS:
            self.driver.fill(sel.field(name), _format_value(data.get(name)))
        for name in ASSESSMENT_TEXT_FIELDS:
            self.driver.fill(sel.field(name), _format_value(data.get(name)))

        self._gate_stage(
            "assess",
            "Approve assessment",
            f"Submit the clinical assessment form for {reg}.",
            {
                "Patient registration": reg,
                "Temperature (C)": _preview(data.get("temperature_c")),
                "Heart rate": _preview(data.get("heart_rate")),
                "Respiratory rate": _preview(data.get("respiratory_rate")),
                "Systolic blood pressure": _preview(data.get("bp_systolic")),
                "Diastolic blood pressure": _preview(data.get("bp_diastolic")),
                "SpO2 (%)": _preview(data.get("spo2")),
                "Medical history": _preview(data.get("history")),
                "Physical examination": _preview(data.get("exam")),
                "Home medications": _preview(data.get("home_medications")),
            },
        )

        self.driver.click(sel.SUBMIT_ASSESSMENT)
        self._wait_after_submit()
        self._reject_if_error_banner("Assessment")

        record = self._get_patient(reg)
        stored = record.get("assessment")
        if not isinstance(stored, dict):
            raise RunnerError("Verification failed after assessment: no assessment is stored on the chart.")
        if record.get("status") not in ("assessed", "in_care"):
            raise RunnerError(
                f"Verification failed after assessment: status is {record.get('status')!r}, expected 'assessed' or 'in_care'."
            )
        for name in ASSESSMENT_FIELDS:
            expected = data.get(name)
            if not _same_value(stored.get(name), expected):
                raise RunnerError(
                    f"Verification failed after assessment: {name} is {stored.get(name)!r}, expected {expected!r}."
                )

        temp = stored.get("temperature_c")
        hr = stored.get("heart_rate")
        systolic = stored.get("bp_systolic")
        diastolic = stored.get("bp_diastolic")
        spo2 = stored.get("spo2")
        self._add_step(
            "assess",
            "Completed the initial assessment form",
            f"Recorded baseline assessment for {reg}: T {temp} C, HR {hr} bpm, BP {systolic}/{diastolic} mmHg, SpO2 {spo2}%.",
        )
        return record

    def record_care(self, reg: str, care: Mapping[str, Any]) -> dict[str, Any]:
        """Fill and submit one inpatient care-round form."""
        data = dict(care or {})
        before = self._get_patient(reg)
        rounds_before = before.get("care_rounds") or []
        count_before = len(rounds_before) if isinstance(rounds_before, list) else 0

        self._goto(f"/patients/{reg}/care")
        for name in CARE_FIELDS:
            self.driver.fill(sel.field(name), _format_value(data.get(name)))

        self._gate_stage(
            "care",
            f"Approve care round {count_before + 1}",
            f"Submit care round {count_before + 1} for {reg}.",
            {
                "Patient registration": reg,
                "Round note": _preview(data.get("note")),
                "Treatment orders": _preview(data.get("orders")),
                "Medications administered": _preview(data.get("medications_administered")),
                "Diagnostics": _preview(data.get("diagnostics")),
            },
        )

        self.driver.click(sel.SUBMIT_CARE)
        self._wait_after_submit()
        self._reject_if_error_banner("Care round")

        record = self._get_patient(reg)
        rounds_after = record.get("care_rounds") or []
        if not isinstance(rounds_after, list) or len(rounds_after) != count_before + 1:
            raise RunnerError(
                f"Verification failed after care round: expected {count_before + 1} care rounds, "
                f"found {len(rounds_after) if isinstance(rounds_after, list) else 'none'}."
            )
        if record.get("status") != "in_care":
            raise RunnerError(
                f"Verification failed after care round: status is {record.get('status')!r}, expected 'in_care'."
            )
        stored = rounds_after[-1] if isinstance(rounds_after[-1], dict) else {}
        for name in CARE_FIELDS:
            if not _same_value(stored.get(name), data.get(name)):
                raise RunnerError(
                    f"Verification failed after care round: {name} is {stored.get(name)!r}, expected {data.get(name)!r}."
                )

        self._add_step(
            "care",
            "Completed the care round form",
            f"Recorded care round {len(rounds_after)} for {reg}.",
        )
        return record

    def transfer(self, reg: str, transfer: Mapping[str, Any]) -> dict[str, Any]:
        """Fill and submit the transfer form, drafting the handoff note if blank."""
        context = dict(transfer or {})
        before = self._get_patient(reg)
        old_bed = str(before.get("bed") or "")
        old_department = str(before.get("department") or "")
        to_bed = str(context.get("to_bed") or "").strip()
        reason = str(context.get("reason") or "").strip()

        # Use the live bed board as the source of truth for the destination unit.
        beds_before = self._get_beds()
        destination = beds_before.get(to_bed)
        if destination:
            context["to_department"] = destination.get("department") or ""
        elif not context.get("to_department"):
            context["to_department"] = ""

        handoff = str(context.get("handoff_note") or "").strip()
        if handoff:
            handoff_source = "provided"
        else:
            draft = draft_handoff_note(before, context, llm=self.llm)
            draft = self._gate_draft(
                "transfer",
                "handoff_note",
                "Review drafted handoff note",
                "Draft of the transfer handoff note generated from the recorded chart facts.",
                draft,
            )
            handoff = draft.text
            handoff_source = draft.source
            self._add_draft("handoff_note", draft)

        self._goto(f"/patients/{reg}/transfer")
        self.driver.select(sel.field("to_bed"), to_bed)
        self.driver.fill(sel.field("reason"), reason)
        self.driver.fill(sel.field("handoff_note"), handoff)

        destination_dept = str(context.get("to_department") or "").strip()
        destination_label = (
            f"{destination_dept} bed {to_bed}" if destination_dept else f"bed {to_bed}"
        )
        self._gate_stage(
            "transfer",
            "Approve transfer",
            f"Transfer {reg} from {old_department} bed {old_bed} to {destination_label}.",
            {
                "Patient registration": reg,
                "From": f"{old_department} bed {old_bed}",
                "To": destination_label,
                "Transfer reason": reason,
                "Handoff note": handoff,
            },
        )

        self.driver.click(sel.SUBMIT_TRANSFER)
        self._wait_after_submit()
        self._reject_if_error_banner("Transfer")

        record = self._get_patient(reg)
        transfers = record.get("transfers") or []
        if record.get("bed") != to_bed:
            raise RunnerError(
                f"Verification failed after transfer: patient bed is {record.get('bed')!r}, expected {to_bed!r}."
            )
        if not isinstance(transfers, list) or len(transfers) < 1 or not isinstance(transfers[-1], dict):
            raise RunnerError("Verification failed after transfer: no transfer record was stored.")
        stored = transfers[-1]
        if stored.get("from_bed") != old_bed or stored.get("to_bed") != to_bed:
            raise RunnerError(
                f"Verification failed after transfer: record shows {stored.get('from_bed')!r} -> {stored.get('to_bed')!r}, "
                f"expected {old_bed!r} -> {to_bed!r}."
            )
        if not _same_value(stored.get("reason"), reason):
            raise RunnerError(
                f"Verification failed after transfer: reason is {stored.get('reason')!r}, expected {reason!r}."
            )
        if not _same_value(stored.get("handoff_note"), handoff):
            raise RunnerError("Verification failed after transfer: stored handoff note does not match what was submitted.")

        beds_after = self._get_beds()
        old_info = beds_after.get(old_bed)
        new_info = beds_after.get(to_bed)
        if not old_info or old_info.get("status") != "available":
            raise RunnerError(f"Verification failed after transfer: old bed {old_bed} was not released.")
        if not new_info or new_info.get("status") != "occupied" or new_info.get("patient_reg") != reg:
            raise RunnerError(f"Verification failed after transfer: destination bed {to_bed} is not occupied by {reg}.")

        self._add_step(
            "transfer",
            "Completed the transfer form",
            f"Transferred {reg} from {old_department} bed {old_bed} to "
            f"{stored.get('to_department')} bed {to_bed}; handoff note {handoff_source}.",
        )
        return record

    def discharge(self, reg: str, discharge: Mapping[str, Any]) -> dict[str, Any]:
        """Fill and submit the discharge form, drafting summary/education if blank."""
        context = dict(discharge or {})
        before = self._get_patient(reg)
        if before.get("status") == "discharged":
            raise RunnerError(f"Patient {reg} is already discharged.")
        old_bed = str(before.get("bed") or "")
        old_department = str(before.get("department") or "")

        summary = str(context.get("summary") or "").strip()
        summary_source: str | None = None
        if not summary:
            draft = draft_discharge_summary(before, context, llm=self.llm)
            draft = self._gate_draft(
                "discharge",
                "summary",
                "Review drafted discharge summary",
                "Draft of the discharge summary generated from the recorded chart facts.",
                draft,
            )
            summary = draft.text
            summary_source = draft.source
            self._add_draft("summary", draft)

        education = str(context.get("education_note") or "").strip()
        education_source: str | None = None
        if not education:
            draft = draft_patient_education(before, context, llm=self.llm)
            draft = self._gate_draft(
                "discharge",
                "education_note",
                "Review drafted patient education",
                "Draft of the patient education note generated from the recorded chart facts.",
                draft,
            )
            education = draft.text
            education_source = draft.source
            self._add_draft("education_note", draft)

        follow_up = str(context.get("follow_up") or "").strip()
        documentation_source = (
            "ai_assisted" if any(d.get("source") == "gemini" for d in self.drafts) else "manual"
        )
        clinically_ready = bool(context.get("clinically_ready"))
        billing_cleared = bool(context.get("billing_cleared"))

        self._goto(f"/patients/{reg}/discharge")
        warning = self.driver.text_if_visible(sel.WARNING_BANNER)
        if warning:
            raise RunnerError(f"Discharge blocked: {warning}")

        self.driver.set_checked(sel.field("clinically_ready"), clinically_ready)
        self.driver.set_checked(sel.field("billing_cleared"), billing_cleared)
        self.driver.fill(sel.field("summary"), summary)
        self.driver.fill(sel.field("follow_up"), follow_up)
        self.driver.fill(sel.field("education_note"), education)
        self.driver.select(sel.field("documentation_source"), documentation_source)

        self._gate_stage(
            "discharge",
            "Approve discharge",
            f"Discharge {reg} from {old_department} bed {old_bed} "
            f"(documentation source: {documentation_source}).",
            {
                "Patient registration": reg,
                "Discharge summary": summary,
                "Follow-up plan": follow_up,
                "Patient education note": education,
                "Documentation source": documentation_source,
                "Clinically ready": "Yes" if clinically_ready else "No",
                "Billing cleared": "Yes" if billing_cleared else "No",
            },
        )

        self.driver.click(sel.SUBMIT_DISCHARGE)
        self._wait_after_submit()
        self._reject_if_error_banner("Discharge")

        record = self._get_patient(reg)
        if record.get("status") != "discharged":
            raise RunnerError(
                f"Verification failed after discharge: status is {record.get('status')!r}, expected 'discharged'."
            )
        stored = record.get("discharge")
        if not isinstance(stored, dict):
            raise RunnerError("Verification failed after discharge: no discharge record was stored.")
        if not _same_value(stored.get("summary"), summary):
            raise RunnerError("Verification failed after discharge: stored summary does not match what was submitted.")
        if not _same_value(stored.get("follow_up"), follow_up):
            raise RunnerError("Verification failed after discharge: stored follow-up plan does not match what was submitted.")
        if not _same_value(stored.get("education_note"), education):
            raise RunnerError("Verification failed after discharge: stored patient education does not match what was submitted.")
        if stored.get("documentation_source") != documentation_source:
            raise RunnerError(
                f"Verification failed after discharge: documentation source is {stored.get('documentation_source')!r}, "
                f"expected {documentation_source!r}."
            )
        if stored.get("clinically_ready") is not True or stored.get("billing_cleared") is not True:
            raise RunnerError("Verification failed after discharge: readiness/billing flags are not both cleared.")
        bed_info = self._get_beds().get(old_bed)
        if bed_info and bed_info.get("status") != "available":
            raise RunnerError(f"Verification failed after discharge: bed {old_bed} was not released.")

        self._add_step(
            "discharge",
            "Completed the discharge form",
            f"Discharged {reg} from {old_department} bed {old_bed}; bed released; "
            f"documentation source {documentation_source}"
            + (
                f" (summary: {summary_source}, education: {education_source})."
                if summary_source or education_source
                else "."
            ),
        )
        return record

    # ------------------------------------------------------------- orchestration
    def _stage_pause(self) -> None:
        """Optional pause before the next stage (0 by default; used for headed demos)."""
        if self.delay_ms > 0:
            time.sleep(self.delay_ms / 1000.0)

    def _run_full_cycle(self, scenario: Scenario, through: str) -> str:
        limit = STAGES.index(through)
        record = self.admit(scenario)
        reg = str(record["registration_number"])
        if limit >= STAGES.index("assess"):
            self._stage_pause()
            self.record_assessment(reg, scenario.assessment or {})
        if limit >= STAGES.index("care"):
            self._stage_pause()
            for care_round in scenario.care or []:
                self.record_care(reg, care_round)
        if limit >= STAGES.index("transfer"):
            self._stage_pause()
            if scenario.transfer:
                self.transfer(reg, scenario.transfer)
        if limit >= STAGES.index("discharge"):
            self._stage_pause()
            self.discharge(reg, scenario.discharge or {})
        return reg

    def run_scenario(self, scenario: Scenario, through: str = "discharge") -> CycleResult:
        """Run a fresh scenario from admission through the named stage."""
        if through not in STAGES:
            raise RunnerError(f"Unknown stage {through!r}. Choose one of: {', '.join(STAGES)}.")
        self._begin("full_cycle")
        reg = self._run_full_cycle(scenario, through)
        return self._finish(reg, "full_cycle")

    def run_plan(
        self,
        plan: Plan,
        scenarios: Mapping[str, Scenario],
        through: str | None = None,
    ) -> CycleResult:
        """Execute a validated Plan produced by the planner."""
        workflow = plan.workflow
        if workflow not in WORKFLOWS:
            raise RunnerError(f"Unknown workflow {workflow!r}.")

        base: Scenario | None = None
        if plan.scenario:
            if plan.scenario not in scenarios:
                raise RunnerError(
                    f"Unknown scenario {plan.scenario!r}. Available: {', '.join(sorted(scenarios)) or '(none)'}."
                )
            base = scenarios[plan.scenario]

        if workflow in ("full_cycle", "admit"):
            if base is None:
                if not scenarios:
                    raise RunnerError("No scenario files are available; cannot run a fresh admission.")
                base = scenarios[sorted(scenarios)[0]]
            merged = base.with_overrides(plan.overrides)
            self._begin(workflow)
            if workflow == "admit":
                record = self.admit(merged)
                return self._finish(str(record["registration_number"]), workflow)
            limit = through or "discharge"
            if limit not in STAGES:
                raise RunnerError(f"Unknown stage {limit!r}. Choose one of: {', '.join(STAGES)}.")
            reg = self._run_full_cycle(merged, limit)
            return self._finish(reg, workflow)

        # Single-stage workflows operate on an existing chart.
        base = base or Scenario(name="")
        merged = base.with_overrides(plan.overrides)
        self._begin(workflow)
        ref = (plan.patient_ref or "").strip() or str(merged.patient.get("mrn") or "").strip()
        if not ref:
            raise RunnerError(
                f"Workflow '{workflow}' needs an existing patient. Pass a REG-... or MRN-... reference "
                "(e.g. 'discharge REG-2026-0001') or name a scenario whose patient was already admitted."
            )
        reg = self._resolve_reg(ref)

        if workflow == "assess":
            self.record_assessment(reg, merged.assessment or {})
        elif workflow == "care":
            for care_round in merged.care or [{}]:
                self.record_care(reg, care_round)
        elif workflow == "transfer":
            self.transfer(reg, merged.transfer or {})
        elif workflow == "discharge":
            self.discharge(reg, merged.discharge or {})
        return self._finish(reg, workflow)
