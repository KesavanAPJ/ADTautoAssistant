"""Shared domain vocabulary and data shapes for the ADT automation.

Everything that both the Flask demo app and the Playwright automation need to
agree on lives here exactly once: statuses, workflows, stage order, the field
names of scenario overrides, the patient record, and the scenario loader.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------- fixed lists
DEPARTMENTS: tuple[str, ...] = ("Emergency", "General Ward", "ICU")
SEX_OPTIONS: tuple[str, ...] = ("Male", "Female", "Other")

STATUSES: tuple[str, ...] = ("admitted", "assessed", "in_care", "discharged")
STATUS_LABELS: dict[str, str] = {
    "admitted": "Admitted",
    "assessed": "Assessed",
    "in_care": "In care",
    "discharged": "Discharged",
}
STATUS_HINTS: dict[str, str] = {
    "admitted": "Record the initial clinical assessment next.",
    "assessed": "Record a care round, transfer the patient, or prepare discharge.",
    "in_care": "Continue care rounds, transfer, or complete discharge when ready.",
    "discharged": "Episode closed. The bed has been released.",
}

# Ordered stages of a full ADT journey; --through stops after the named stage.
STAGES: tuple[str, ...] = ("admit", "assess", "care", "transfer", "discharge")

# What a natural-language command may ask for.
WORKFLOWS: tuple[str, ...] = (
    "full_cycle",
    "admit",
    "assess",
    "care",
    "transfer",
    "discharge",
)

# Fields a planner override may change, per scenario section.
OVERRIDE_FIELDS: dict[str, tuple[str, ...]] = {
    "patient": (
        "first_name",
        "last_name",
        "dob",
        "sex",
        "mrn",
        "phone",
        "address",
        "insurance_provider",
        "policy_number",
        "consent",
    ),
    "admission": ("bed", "admitting_physician", "admission_reason"),
    "assessment": (
        "temperature_c",
        "heart_rate",
        "respiratory_rate",
        "bp_systolic",
        "bp_diastolic",
        "spo2",
        "history",
        "exam",
        "home_medications",
    ),
    "care": ("note", "orders", "medications_administered", "diagnostics"),
    "transfer": ("to_bed", "reason", "handoff_note"),
    "discharge": (
        "clinically_ready",
        "billing_cleared",
        "follow_up",
        "education_topics",
        "summary",
        "education_note",
    ),
}

# Which sections each workflow is allowed to override.
WORKFLOW_SECTIONS: dict[str, tuple[str, ...]] = {
    "full_cycle": ("patient", "admission", "assessment", "care", "transfer", "discharge"),
    "admit": ("patient", "admission"),
    "assess": ("assessment",),
    "care": ("care",),
    "transfer": ("transfer",),
    "discharge": ("discharge",),
}


def now_iso() -> str:
    """Current local time as an ISO-8601 string with seconds precision."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


class AdtError(Exception):
    """A validation or lookup failure; carries the HTTP status the app should use."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


# --------------------------------------------------------------------- patient chart
@dataclass
class PatientRecord:
    """One patient's chart. Stored in memory by the Flask app."""

    registration_number: str
    mrn: str
    first_name: str
    last_name: str
    dob: str
    sex: str
    phone: str
    address: str
    insurance_provider: str
    policy_number: str
    consent: bool
    status: str
    department: str
    bed: str
    admitting_physician: str
    admission_reason: str
    admitted_at: str
    assessment: dict[str, Any] | None = None
    care_rounds: list[dict[str, Any]] = field(default_factory=list)
    transfers: list[dict[str, Any]] = field(default_factory=list)
    discharge: dict[str, Any] | None = None
    audit: list[dict[str, Any]] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly view (also used by the API and automation checks)."""
        data = asdict(self)
        data["full_name"] = self.full_name
        return data


# --------------------------------------------------------------------- scenarios
@dataclass
class Scenario:
    """A synthetic patient journey loaded from a scenario JSON file."""

    name: str
    title: str = ""
    patient: dict[str, Any] = field(default_factory=dict)
    admission: dict[str, Any] = field(default_factory=dict)
    assessment: dict[str, Any] = field(default_factory=dict)
    care: list[dict[str, Any]] = field(default_factory=list)
    transfer: dict[str, Any] | None = None
    discharge: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scenario":
        if not isinstance(data, dict):
            raise ValueError("Scenario must be a JSON object.")
        raw_care = data.get("care") or []
        if not isinstance(raw_care, list) or not all(isinstance(c, dict) for c in raw_care):
            raise ValueError("Scenario 'care' must be a list of objects.")
        raw_transfer = data.get("transfer")
        transfer = dict(raw_transfer) if isinstance(raw_transfer, dict) and raw_transfer else None
        return cls(
            name=str(data.get("name") or "").strip(),
            title=str(data.get("title") or "").strip(),
            patient=dict(data.get("patient") or {}),
            admission=dict(data.get("admission") or {}),
            assessment=dict(data.get("assessment") or {}),
            care=[dict(entry) for entry in raw_care],
            transfer=transfer,
            discharge=dict(data.get("discharge") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "patient": dict(self.patient),
            "admission": dict(self.admission),
            "assessment": dict(self.assessment),
            "care": [dict(entry) for entry in self.care],
            "transfer": dict(self.transfer) if self.transfer is not None else None,
            "discharge": dict(self.discharge),
        }

    def with_overrides(self, overrides: dict[str, dict[str, Any]]) -> "Scenario":
        """Return a copy with validated planner overrides merged in (originals untouched)."""
        data = self.to_dict()
        for section, values in (overrides or {}).items():
            allowed = set(OVERRIDE_FIELDS.get(section, ()))
            if not allowed or not isinstance(values, dict):
                continue
            clean = {k: v for k, v in values.items() if k in allowed}
            if not clean:
                continue
            if section == "patient":
                data["patient"].update(clean)
            elif section == "admission":
                data["admission"].update(clean)
            elif section == "assessment":
                data["assessment"].update(clean)
            elif section == "care":
                if not data["care"]:
                    data["care"] = [dict(clean)]
                else:
                    data["care"][0].update(clean)
            elif section == "transfer":
                data["transfer"] = {**(data.get("transfer") or {}), **clean}
            elif section == "discharge":
                data["discharge"] = {**(data.get("discharge") or {}), **clean}
        return Scenario.from_dict(data)


def load_scenarios(directory: str | Path) -> dict[str, Scenario]:
    """Load every ``*.json`` scenario in a folder, keyed by its ``name``."""
    root = Path(directory)
    scenarios: dict[str, Scenario] = {}
    if not root.is_dir():
        return scenarios
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read scenario {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Scenario {path} must be a JSON object.")
        data.setdefault("name", path.stem)
        scenario = Scenario.from_dict(data)
        if not scenario.name:
            raise ValueError(f"Scenario {path} has no name.")
        scenarios[scenario.name] = scenario
    return scenarios


def load_scenario_file(path: str | Path) -> Scenario:
    """Load one scenario JSON file."""
    file_path = Path(path)
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Could not read scenario file {file_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Scenario file {file_path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Scenario file {file_path} must contain a JSON object.")
    data.setdefault("name", file_path.stem)
    scenario = Scenario.from_dict(data)
    if not scenario.name:
        raise ValueError(f"Scenario file {file_path} has no name.")
    return scenario
