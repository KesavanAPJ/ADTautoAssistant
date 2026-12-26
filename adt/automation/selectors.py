"""Selector registry for the WardFlow ADT demo app.

Every element the automation touches is named here once. Each ``Target`` keeps
both the CSS selector and a plain-English description; the description is what
selector healing shows Gemini when a selector no longer matches.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    selector: str
    description: str = ""


def tid(value: str, description: str = "") -> Target:
    """Target an element by its ``data-testid`` attribute."""
    return Target(f'[data-testid="{value}"]', description or f'element with test id "{value}"')


def css(selector: str, description: str = "") -> Target:
    """Target an element with a raw CSS selector."""
    return Target(selector, description or f"element matching {selector}")


FIELD_DESCRIPTIONS: dict[str, str] = {
    # admission form
    "first_name": "First name input on the admission form",
    "last_name": "Last name input on the admission form",
    "dob": "Date of birth input on the admission form",
    "sex": "Sex dropdown on the admission form",
    "mrn": "Medical record number input on the admission form",
    "phone": "Phone input on the admission form",
    "address": "Address input on the admission form",
    "insurance_provider": "Insurance provider input on the admission form",
    "policy_number": "Policy number input on the admission form",
    "consent": "Signed consent checkbox on the admission form",
    "bed": "Assigned bed dropdown on the admission form",
    "admitting_physician": "Admitting physician input on the admission form",
    "admission_reason": "Reason for admission textarea on the admission form",
    # assessment form
    "temperature_c": "Temperature in Celsius input on the initial assessment form",
    "heart_rate": "Heart rate input on the initial assessment form",
    "respiratory_rate": "Respiratory rate input on the initial assessment form",
    "bp_systolic": "Systolic blood pressure input on the initial assessment form",
    "bp_diastolic": "Diastolic blood pressure input on the initial assessment form",
    "spo2": "SpO2 input on the initial assessment form",
    "history": "Medical history textarea on the initial assessment form",
    "exam": "Physical examination textarea on the initial assessment form",
    "home_medications": "Home medications textarea on the initial assessment form",
    # care round form
    "note": "Round note textarea on the care round form",
    "orders": "Treatment orders textarea on the care round form",
    "medications_administered": "Medications administered textarea on the care round form",
    "diagnostics": "Diagnostics textarea on the care round form",
    # transfer form
    "to_bed": "Destination bed dropdown on the transfer form",
    "reason": "Reason for transfer textarea on the transfer form",
    "handoff_note": "Handoff note textarea on the transfer form",
    # discharge form
    "clinically_ready": "Clinically ready for discharge checkbox on the discharge form",
    "billing_cleared": "Billing and insurance cleared checkbox on the discharge form",
    "summary": "Discharge summary textarea on the discharge form",
    "follow_up": "Follow-up plan textarea on the discharge form",
    "education_note": "Patient education note textarea on the discharge form",
    "documentation_source": "Documentation source dropdown on the discharge form",
}


def field(name: str, description: str = "") -> Target:
    """Target a form control by its element id (same as its field name)."""
    return Target(f"#{name}", description or FIELD_DESCRIPTIONS.get(name, f'form field "{name}"'))


def bed(bed_id: str) -> Target:
    """Target one bed card on the bed board."""
    return tid(f"bed-{bed_id}", f"Bed card for bed {bed_id} on the bed board")


def patient_row(reg: str) -> Target:
    """Target one patient row in the bed board's patients table."""
    return tid(f"patient-row-{reg}", f"Patient row for registration {reg} on the bed board")


# ------------------------------------------------------------------ navigation
NAV_DASHBOARD = tid("nav-dashboard", "Bed board link in the top navigation")
NAV_NEW_ADMISSION = tid("nav-new-admission", "New admission button in the top navigation")

# ---------------------------------------------------------------- global banners
NOTICE_BANNER = tid("notice-banner", "Green success notice banner at the top of the page")
ERROR_BANNER = tid("error-banner", "Red error banner shown when the server rejects a form")
WARNING_BANNER = tid("warning-banner", "Amber warning banner on the discharge page")

# -------------------------------------------------------------------- bed board
STAT_AVAILABLE = tid("stat-available", "Available beds count on the bed board")
STAT_OCCUPIED = tid("stat-occupied", "Occupied beds count on the bed board")
PATIENTS_TABLE = tid("patients-table", "Patients table on the bed board")

# ------------------------------------------------------------------ patient chart
REG_NUMBER = tid("reg-number", "Registration number on the patient chart")
STATUS_PILL = tid("status-pill", "Patient status pill on the patient chart")
ACTION_ASSESSMENT = tid("action-assessment", "Initial assessment action link on the patient chart")
ACTION_CARE = tid("action-care", "Record care round action link on the patient chart")
ACTION_TRANSFER = tid("action-transfer", "Transfer patient action link on the patient chart")
ACTION_DISCHARGE = tid("action-discharge", "Prepare discharge action link on the patient chart")
ASSESSMENT_SECTION = tid("assessment-section", "Initial clinical assessment section on the chart")
CARE_SECTION = tid("care-section", "Inpatient care and monitoring section on the chart")
TRANSFERS_SECTION = tid("transfers-section", "Transfers and handoffs section on the chart")
DISCHARGE_SECTION = tid("discharge-section", "Discharge section on the chart")

# ------------------------------------------------------------------ submit buttons
SUBMIT_ADMISSION = tid("submit-admission", "Admit patient submit button on the admission form")
SUBMIT_ASSESSMENT = tid("submit-assessment", "Save assessment submit button on the assessment form")
SUBMIT_CARE = tid("submit-care", "Save care round submit button on the care round form")
SUBMIT_TRANSFER = tid("submit-transfer", "Transfer patient submit button on the transfer form")
SUBMIT_DISCHARGE = tid("submit-discharge", "Complete discharge submit button on the discharge form")
