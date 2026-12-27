"""In-memory hospital state with deterministic ADT validation rules."""
from __future__ import annotations

import copy
import threading
from datetime import date, datetime
from typing import Any, Mapping

from adt.models import AdtError, PatientRecord, SEX_OPTIONS, now_iso

DEFAULT_BED_LAYOUT: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Emergency", ("ED-1", "ED-2", "ED-3")),
    ("General Ward", ("GW-1", "GW-2", "GW-3", "GW-4", "GW-5", "GW-6")),
    ("ICU", ("ICU-1", "ICU-2", "ICU-3")),
)

# key -> (label, (low, high), whole_number)
VITAL_RULES: dict[str, tuple[str, tuple[float, float], bool]] = {
    "temperature_c": ("Temperature (C)", (30.0, 45.0), False),
    "heart_rate": ("Heart rate", (20, 250), True),
    "respiratory_rate": ("Respiratory rate", (4, 60), True),
    "bp_systolic": ("Systolic blood pressure", (50, 260), True),
    "bp_diastolic": ("Diastolic blood pressure", (20, 160), True),
    "spo2": ("SpO2", (50, 100), True),
}


def _normalize_newlines(value: str) -> str:
    """Canonicalise browser/Windows line endings so stored text uses \\n."""
    return value.replace("\r\n", "\n").replace("\r", "\n")


def _text(
    data: dict[str, Any],
    key: str,
    label: str,
    *,
    min_len: int = 1,
    max_len: int = 4000,
) -> str:
    raw = data.get(key)
    value = _normalize_newlines("" if raw is None else str(raw)).strip()
    if len(value) < min_len:
        if min_len <= 1:
            raise AdtError(f"{label} is required.")
        raise AdtError(f"{label} must be at least {min_len} characters.")
    if len(value) > max_len:
        raise AdtError(f"{label} is too long (max {max_len} characters).")
    return value


def _number(
    data: dict[str, Any],
    key: str,
    label: str,
    bounds: tuple[float, float],
    *,
    whole: bool,
) -> float | int:
    raw = data.get(key)
    text = "" if raw is None else str(raw).strip()
    if not text:
        raise AdtError(f"{label} is required.")
    try:
        value = float(text)
    except ValueError:
        raise AdtError(f"{label} must be a number.") from None
    if whole:
        if abs(value - round(value)) > 1e-9:
            raise AdtError(f"{label} must be a whole number.")
        value = int(round(value))
    low, high = bounds
    if not (low <= value <= high):
        raise AdtError(f"{label} must be between {low:g} and {high:g}.")
    return value


class Store:
    """Single-hospital ADT store. No persistence: every process starts fresh."""

    def __init__(self) -> None:
        self.beds: dict[str, dict[str, Any]] = {}
        for department, bed_ids in DEFAULT_BED_LAYOUT:
            for bed_id in bed_ids:
                self.beds[bed_id] = {
                    "id": bed_id,
                    "department": department,
                    "patient_reg": None,
                }
        self.patients: dict[str, PatientRecord] = {}
        self._by_mrn: dict[str, str] = {}
        self._seq = 0
        self.reviews: dict[str, dict[str, Any]] = {}
        self._review_seq = 0
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ reads
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def list_beds(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for bed in self.beds.values():
            reg = bed["patient_reg"]
            patient = self.patients.get(reg) if reg else None
            out.append(
                {
                    "id": bed["id"],
                    "department": bed["department"],
                    "status": "occupied" if reg else "available",
                    "patient_reg": reg,
                    "patient_name": patient.full_name if patient else None,
                }
            )
        return out

    def available_beds(self) -> list[dict[str, Any]]:
        return [bed for bed in self.list_beds() if bed["status"] == "available"]

    def get_patient(self, reg: str) -> PatientRecord:
        patient = self.patients.get(reg)
        if patient is None:
            raise AdtError(f"Patient {reg} was not found.", 404)
        return patient

    def stats(self) -> dict[str, int]:
        beds = self.list_beds()
        occupied = sum(1 for bed in beds if bed["status"] == "occupied")
        patients = list(self.patients.values())
        return {
            "total": len(beds),
            "available": len(beds) - occupied,
            "occupied": occupied,
            "inpatients": sum(1 for p in patients if p.status != "discharged"),
            "discharged": sum(1 for p in patients if p.status == "discharged"),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "beds": self.list_beds(),
            "patients": [p.to_dict() for p in self.patients.values()],
        }

    # ------------------------------------------------------------- transitions
    def _audit(self, patient: PatientRecord, action: str, detail: str) -> None:
        patient.audit.append({"at": now_iso(), "action": action, "detail": detail})

    def admit(self, data: dict[str, Any]) -> PatientRecord:
        first_name = _text(data, "first_name", "First name", max_len=80)
        last_name = _text(data, "last_name", "Last name", max_len=80)

        dob_raw = _text(data, "dob", "Date of birth")
        try:
            dob = datetime.strptime(dob_raw, "%Y-%m-%d").date()
        except ValueError:
            raise AdtError("Date of birth must be a valid date (YYYY-MM-DD).") from None
        if dob > date.today():
            raise AdtError("Date of birth cannot be in the future.")
        if dob.year < 1900:
            raise AdtError("Date of birth is out of range.")

        sex = _text(data, "sex", "Sex")
        if sex not in SEX_OPTIONS:
            raise AdtError("Sex must be one of: Male, Female, Other.")

        phone = _text(data, "phone", "Phone", max_len=40)
        address = _text(data, "address", "Address", max_len=240)
        insurance_provider = _text(data, "insurance_provider", "Insurance provider", max_len=120)
        policy_number = _text(data, "policy_number", "Policy number", max_len=80)

        if not bool(data.get("consent")):
            raise AdtError("Patient consent must be obtained before admission.")

        bed_id = _text(data, "bed", "Assigned bed")
        bed = self.beds.get(bed_id)
        if bed is None:
            raise AdtError("Selected bed does not exist.")
        if bed["patient_reg"]:
            raise AdtError(f"Bed {bed_id} is no longer available.")

        physician = _text(data, "admitting_physician", "Admitting physician", max_len=120)
        reason = _text(data, "admission_reason", "Reason for admission", max_len=500)

        mrn_raw = str(data.get("mrn") or "").strip()
        if mrn_raw and len(mrn_raw) > 40:
            raise AdtError("MRN is too long (max 40 characters).")
        if mrn_raw and mrn_raw in self._by_mrn:
            raise AdtError(f"MRN {mrn_raw} is already registered.")

        seq = self._next_seq()
        if mrn_raw:
            mrn = mrn_raw
        else:
            while f"MRN-9{seq:05d}" in self._by_mrn:
                seq = self._next_seq()
            mrn = f"MRN-9{seq:05d}"

        reg = f"REG-{datetime.now().year}-{seq:04d}"
        while reg in self.patients:
            seq = self._next_seq()
            reg = f"REG-{datetime.now().year}-{seq:04d}"

        patient = PatientRecord(
            registration_number=reg,
            mrn=mrn,
            first_name=first_name,
            last_name=last_name,
            dob=dob_raw,
            sex=sex,
            phone=phone,
            address=address,
            insurance_provider=insurance_provider,
            policy_number=policy_number,
            consent=True,
            status="admitted",
            department=bed["department"],
            bed=bed_id,
            admitting_physician=physician,
            admission_reason=reason,
            admitted_at=now_iso(),
        )
        self.patients[reg] = patient
        self._by_mrn[mrn] = reg
        bed["patient_reg"] = reg
        self._audit(
            patient,
            "admitted",
            f"Admitted to {bed['department']} bed {bed_id} under {physician}. Reason: {reason}",
        )
        return patient

    def record_assessment(self, reg: str, data: dict[str, Any]) -> PatientRecord:
        patient = self.get_patient(reg)
        if patient.status == "discharged":
            raise AdtError("Cannot record an assessment for a discharged patient.")

        vitals: dict[str, float | int] = {}
        for key, (label, bounds, whole) in VITAL_RULES.items():
            vitals[key] = _number(data, key, label, bounds, whole=whole)
        if vitals["bp_diastolic"] >= vitals["bp_systolic"]:  # type: ignore[operator]
            raise AdtError("Diastolic blood pressure must be lower than systolic blood pressure.")

        history = _text(data, "history", "Medical history", max_len=4000)
        exam = _text(data, "exam", "Physical examination", max_len=4000)
        home_medications = _text(data, "home_medications", "Home medications", max_len=2000)

        patient.assessment = {
            **vitals,
            "history": history,
            "exam": exam,
            "home_medications": home_medications,
            "recorded_at": now_iso(),
        }
        if patient.status == "admitted":
            patient.status = "assessed"
        self._audit(
            patient,
            "assessment_recorded",
            (
                f"Vitals: T {vitals['temperature_c']} C, HR {vitals['heart_rate']} bpm, "
                f"RR {vitals['respiratory_rate']}/min, BP {vitals['bp_systolic']}/"
                f"{vitals['bp_diastolic']} mmHg, SpO2 {vitals['spo2']}%"
            ),
        )
        return patient

    def record_care(self, reg: str, data: dict[str, Any]) -> PatientRecord:
        patient = self.get_patient(reg)
        if patient.status == "discharged":
            raise AdtError("Cannot record a care round for a discharged patient.")
        if patient.assessment is None:
            raise AdtError("Record the initial clinical assessment before the first care round.")

        care_round = {
            "note": _text(data, "note", "Round note", max_len=4000),
            "orders": _text(data, "orders", "Treatment orders", max_len=4000),
            "medications_administered": _text(
                data, "medications_administered", "Medications administered", max_len=4000
            ),
            "diagnostics": _text(data, "diagnostics", "Diagnostics", max_len=4000),
            "recorded_at": now_iso(),
        }
        patient.care_rounds.append(care_round)
        patient.status = "in_care"
        self._audit(patient, "care_round_recorded", f"Care round {len(patient.care_rounds)} recorded")
        return patient

    def transfer(self, reg: str, data: dict[str, Any]) -> PatientRecord:
        patient = self.get_patient(reg)
        if patient.status == "discharged":
            raise AdtError("Cannot transfer a discharged patient.")

        to_bed_id = _text(data, "to_bed", "Destination bed")
        if to_bed_id == patient.bed:
            raise AdtError("Select a different bed for the transfer.")
        to_bed = self.beds.get(to_bed_id)
        if to_bed is None:
            raise AdtError(f"Destination bed {to_bed_id} does not exist.")
        if to_bed["patient_reg"]:
            raise AdtError(f"Destination bed {to_bed_id} is not available.")

        reason = _text(data, "reason", "Transfer reason", max_len=500)
        handoff = _text(data, "handoff_note", "Handoff note", min_len=20, max_len=4000)

        old_bed = self.beds[patient.bed]
        old_department = patient.department
        old_bed["patient_reg"] = None
        to_bed["patient_reg"] = patient.registration_number
        patient.bed = to_bed_id
        patient.department = to_bed["department"]

        record = {
            "from_bed": old_bed["id"],
            "from_department": old_department,
            "to_bed": to_bed_id,
            "to_department": to_bed["department"],
            "reason": reason,
            "handoff_note": handoff,
            "transferred_at": now_iso(),
        }
        patient.transfers.append(record)
        self._audit(
            patient,
            "transferred",
            f"{old_department} {old_bed['id']} -> {to_bed['department']} {to_bed_id}. Reason: {reason}",
        )
        return patient

    def discharge(self, reg: str, data: dict[str, Any]) -> PatientRecord:
        patient = self.get_patient(reg)
        if patient.status == "discharged":
            raise AdtError("Patient is already discharged.")
        if patient.assessment is None or patient.status not in ("assessed", "in_care"):
            raise AdtError("Complete the initial clinical assessment before discharge.")
        if not bool(data.get("clinically_ready")):
            raise AdtError("Confirm the patient is clinically ready for discharge.")
        if not bool(data.get("billing_cleared")):
            raise AdtError("Confirm billing and insurance clearance before discharge.")

        summary = _text(data, "summary", "Discharge summary", min_len=40, max_len=8000)
        follow_up = _text(data, "follow_up", "Follow-up plan", max_len=1000)
        education = _text(data, "education_note", "Patient education note", min_len=20, max_len=4000)

        source = str(data.get("documentation_source") or "manual").strip()
        if source not in ("manual", "ai_assisted"):
            source = "manual"

        record = {
            "summary": summary,
            "follow_up": follow_up,
            "education_note": education,
            "billing_cleared": True,
            "clinically_ready": True,
            "documentation_source": source,
            "discharged_at": now_iso(),
        }
        patient.discharge = record
        old_bed = self.beds.get(patient.bed)
        if old_bed and old_bed["patient_reg"] == patient.registration_number:
            old_bed["patient_reg"] = None
        patient.status = "discharged"
        self._audit(
            patient,
            "discharged",
            f"Discharged from {patient.department} bed {patient.bed}; bed released",
        )
        return patient

    # ------------------------------------------------------------- human review
    def _review_copy(self, review: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(review)

    def request_review(
        self,
        *,
        kind: str,
        stage: str = "",
        title: str = "",
        summary: str = "",
        fields: Any = None,
        draft_name: str = "",
        draft_source: str = "",
        draft_text: str = "",
        editable: bool = False,
    ) -> dict[str, Any]:
        """Queue a pending human review (stage submission or drafted document)."""
        kind_text = str(kind or "").strip().lower()
        if kind_text not in ("stage", "draft"):
            raise AdtError("Review kind must be 'stage' or 'draft'.", 400)
        stage_text = str(stage or "").strip()
        if not stage_text:
            raise AdtError("Review stage is required.", 400)
        if len(stage_text) > 40:
            raise AdtError("Review stage is too long (max 40 characters).", 400)
        title_text = str(title or "").strip()
        if not title_text:
            raise AdtError("Review title is required.", 400)
        if len(title_text) > 200:
            raise AdtError("Review title is too long (max 200 characters).", 400)
        summary_text = str(summary or "").strip()
        if len(summary_text) > 500:
            raise AdtError("Review summary is too long (max 500 characters).", 400)
        draft_name_text = str(draft_name or "").strip()
        if len(draft_name_text) > 80:
            raise AdtError("Review draft name is too long (max 80 characters).", 400)
        draft_source_text = str(draft_source or "").strip()
        if len(draft_source_text) > 40:
            raise AdtError("Review draft source is too long (max 40 characters).", 400)
        draft_text_value = _normalize_newlines("" if draft_text is None else str(draft_text))
        if kind_text == "draft" and not draft_text_value.strip():
            raise AdtError("Review draft text is required for draft reviews.", 400)
        if len(draft_text_value) > 12000:
            raise AdtError("Review draft text is too long (max 12000 characters).", 400)

        preview: list[dict[str, str]] = []
        if fields is not None:
            if isinstance(fields, Mapping):
                raw_items: list[Any] = [{"label": key, "value": value} for key, value in fields.items()]
            elif isinstance(fields, list):
                raw_items = fields
            else:
                raise AdtError(
                    "Review fields must be a mapping or a list of {label, value} objects.", 400
                )
            for item in raw_items:
                if not isinstance(item, Mapping) or "label" not in item:
                    raise AdtError(
                        "Review fields must be a mapping or a list of {label, value} objects.", 400
                    )
                label = str(item.get("label") or "").strip()
                value = _normalize_newlines("" if item.get("value") is None else str(item.get("value")))
                if not label:
                    raise AdtError("Review field labels cannot be blank.", 400)
                if len(label) > 120:
                    raise AdtError("Review field label is too long (max 120 characters).", 400)
                if len(value) > 8000:
                    raise AdtError("Review field value is too long (max 8000 characters).", 400)
                preview.append({"label": label, "value": value})

        with self._lock:
            self._review_seq += 1
            review_id = f"REV-{self._review_seq:04d}"
            review: dict[str, Any] = {
                "id": review_id,
                "kind": kind_text,
                "stage": stage_text,
                "title": title_text,
                "summary": summary_text,
                "fields": preview,
                "draft_name": draft_name_text,
                "draft_source": draft_source_text,
                "draft_text": draft_text_value if kind_text == "draft" else "",
                "editable": bool(editable) if kind_text == "draft" else False,
                "status": "pending",
                "reviewer": "",
                "note": "",
                "edited": False,
                "final_text": "",
                "created_at": now_iso(),
                "decided_at": None,
            }
            self.reviews[review_id] = review
            return self._review_copy(review)

    def get_review(self, review_id: str) -> dict[str, Any]:
        key = str(review_id or "").strip().upper()
        with self._lock:
            review = self.reviews.get(key)
            if review is None:
                raise AdtError(f"Review {key or review_id} was not found.", 404)
            return self._review_copy(review)

    def list_reviews(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if status is None:
                reviews = list(self.reviews.values())
            else:
                wanted = str(status).strip().lower()
                if wanted not in ("pending", "approved", "rejected"):
                    raise AdtError("Review status must be 'pending', 'approved', or 'rejected'.", 400)
                reviews = [review for review in self.reviews.values() if review["status"] == wanted]
            return [self._review_copy(review) for review in reviews]

    def pending_reviews(self) -> list[dict[str, Any]]:
        return self.list_reviews("pending")

    def decide_review(
        self,
        review_id: str,
        *,
        decision: str,
        reviewer: str = "",
        note: str = "",
        edited_text: str | None = None,
    ) -> dict[str, Any]:
        """Approve or reject a pending review; drafts may carry edited text."""
        key = str(review_id or "").strip().upper()
        verdict = str(decision or "").strip().lower()
        if verdict not in ("approved", "rejected"):
            raise AdtError("Decision must be 'approved' or 'rejected'.", 400)
        reviewer_text = str(reviewer or "").strip()
        if len(reviewer_text) > 80:
            raise AdtError("Reviewer name is too long (max 80 characters).", 400)
        if not reviewer_text:
            reviewer_text = "Reviewer"
        note_text = str(note or "").strip()
        if len(note_text) > 500:
            raise AdtError("Review note is too long (max 500 characters).", 400)
        if edited_text is not None and not isinstance(edited_text, str):
            raise AdtError("edited_text must be a string.", 400)

        with self._lock:
            review = self.reviews.get(key)
            if review is None:
                raise AdtError(f"Review {key or review_id} was not found.", 404)
            if review["status"] != "pending":
                raise AdtError(f"Review {key} has already been decided.", 409)

            final_text = ""
            edited = False
            if verdict == "approved" and review["kind"] == "draft":
                if edited_text is not None:
                    candidate = _normalize_newlines(edited_text).strip()
                    if not candidate:
                        raise AdtError("Approved draft text cannot be empty.", 400)
                    final_text = candidate
                    edited = candidate != review["draft_text"].strip()
                else:
                    final_text = review["draft_text"].strip()

            review.update(
                {
                    "status": verdict,
                    "reviewer": reviewer_text,
                    "note": note_text,
                    "edited": edited,
                    "final_text": final_text,
                    "decided_at": now_iso(),
                }
            )
            return self._review_copy(review)
