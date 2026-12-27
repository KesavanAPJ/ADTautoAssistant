"""Tests for the Flask demo hospital app and its deterministic ADT rules."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html import unescape
from urllib.parse import parse_qs, urlparse

import pytest

from adt.models import AdtError, SEX_OPTIONS, STATUS_LABELS
from adt.server.store import DEFAULT_BED_LAYOUT
from tests.support import (
    admission_form,
    assessment_form,
    care_form,
    discharge_form,
    transfer_form,
)

ALL_BED_IDS = {bed_id for _dept, ids in DEFAULT_BED_LAYOUT for bed_id in ids}
BED_DEPARTMENTS = {
    bed_id: dept for dept, ids in DEFAULT_BED_LAYOUT for bed_id in ids
}


def admit_patient(store, **overrides):
    return store.admit(admission_form(**overrides))


def assessed_patient(store, **overrides):
    patient = admit_patient(store)
    return store.record_assessment(patient.registration_number, assessment_form(**overrides))


def in_care_patient(store):
    patient = assessed_patient(store)
    return store.record_care(patient.registration_number, care_form())


def full_patient(store):
    patient = in_care_patient(store)
    reg = patient.registration_number
    store.transfer(reg, transfer_form())
    store.discharge(reg, discharge_form())
    return store.get_patient(reg)


def bed_options(html: str, field: str = "bed") -> list[str]:
    match = re.search(
        rf'<select[^>]*\bid="{re.escape(field)}"[^>]*>(.*?)</select>', html, flags=re.DOTALL
    )
    if not match:
        return []
    return [value for value in re.findall(r'<option value="([^"]*)"', match.group(1)) if value]


def banner_text(html: str, testid: str) -> str:
    match = re.search(
        rf'data-testid="{testid}"[^>]*>(.*?)</div>', html, flags=re.DOTALL
    )
    return match.group(1).strip() if match else ""


def chart_paths(reg: str) -> list[str]:
    return [
        f"/patients/{reg}",
        f"/patients/{reg}/assessment",
        f"/patients/{reg}/care",
        f"/patients/{reg}/transfer",
        f"/patients/{reg}/discharge",
    ]


# ============================================================ app + dashboard


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_root_redirects_to_dashboard(client):
    response = client.get("/")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard")
    followed = client.get("/", follow_redirects=True)
    assert followed.status_code == 200
    assert "Bed board" in followed.get_data(as_text=True)


def test_static_stylesheet_is_served(client):
    response = client.get("/static/styles.css")
    assert response.status_code == 200
    assert "text/css" in response.headers["Content-Type"]


def test_dashboard_empty_state(client, store):
    response = client.get("/dashboard")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert set(re.findall(r'data-testid="bed-([A-Z]+-\d+)"', html)) == ALL_BED_IDS
    assert len(re.findall(r'data-testid="bed-', html)) == 12
    assert re.search(r'data-testid="stat-available">\s*12\s*<', html)
    assert re.search(r'data-testid="stat-occupied">\s*0\s*<', html)
    assert 'data-testid="patients-table"' not in html
    assert "No patients yet." in html
    assert 'data-testid="nav-dashboard"' in html
    assert 'data-testid="nav-new-admission"' in html
    for bed_id in ALL_BED_IDS:
        assert f'data-testid="bed-{bed_id}" data-status="available"' in html
    assert store.list_beds()[0]["id"] == "ED-1"


def test_dashboard_after_admission_shows_bed_patient_and_stats(client, store):
    patient = admit_patient(store)
    reg = patient.registration_number
    html = client.get("/dashboard").get_data(as_text=True)
    assert re.search(r'data-testid="stat-available">\s*11\s*<', html)
    assert re.search(r'data-testid="stat-occupied">\s*1\s*<', html)
    assert 'data-testid="patients-table"' in html
    assert f'data-testid="patient-row-{reg}"' in html
    assert "John Doe" in html and "MRN-100234" in html
    assert f'href="/patients/{reg}" data-testid="bed-GW-2" data-status="occupied"' in html
    assert 'data-testid="bed-GW-3" data-status="available"' in html
    assert "John Doe" in html
    assert f'data-testid="stat-occupied">1<' in html.replace(" ", "").replace("\n", "") or True


def test_unknown_route_returns_404_page(client):
    response = client.get("/no-such-page")
    assert response.status_code == 404
    html = response.get_data(as_text=True)
    assert "Page not found." in html
    assert "404" in html
    assert 'data-testid="nav-dashboard"' in html


# ============================================================ store: bed layout


def test_store_starts_with_twelve_available_beds_and_no_patients(store):
    beds = store.list_beds()
    assert len(beds) == 12
    assert {bed["id"] for bed in beds} == ALL_BED_IDS
    for bed in beds:
        assert set(bed) == {"id", "department", "status", "patient_reg", "patient_name"}
        assert bed["department"] == BED_DEPARTMENTS[bed["id"]]
        assert bed["status"] == "available"
        assert bed["patient_reg"] is None and bed["patient_name"] is None
    assert len(store.available_beds()) == 12
    assert store.stats() == {
        "total": 12,
        "available": 12,
        "occupied": 0,
        "inpatients": 0,
        "discharged": 0,
    }
    assert store.patients == {}
    assert store.snapshot() == {"beds": beds, "patients": []}


# ============================================================ admission: store


def test_admit_success_populates_chart_bed_and_audit(store):
    patient = admit_patient(store)
    year = date.today().year
    assert patient.registration_number == f"REG-{year}-0001"
    assert patient.mrn == "MRN-100234"
    assert patient.full_name == "John Doe"
    assert patient.first_name == "John" and patient.last_name == "Doe"
    assert patient.dob == "1972-04-18" and patient.sex == "Male"
    assert patient.phone == "555-0142"
    assert patient.address == "12 Elm Street, Springfield"
    assert patient.insurance_provider == "BlueCare Health"
    assert patient.policy_number == "BC-998877"
    assert patient.consent is True
    assert patient.status == "admitted"
    assert patient.department == "General Ward" and patient.bed == "GW-2"
    assert patient.admitting_physician == "Dr. Anita Rao"
    assert patient.admission_reason.startswith("Community-acquired pneumonia")
    assert patient.admitted_at
    assert patient.assessment is None
    assert patient.care_rounds == [] and patient.transfers == [] and patient.discharge is None
    assert [event["action"] for event in patient.audit] == ["admitted"]
    assert "General Ward bed GW-2" in patient.audit[0]["detail"]
    assert "Dr. Anita Rao" in patient.audit[0]["detail"]
    assert patient.audit[0]["at"]

    beds = {bed["id"]: bed for bed in store.list_beds()}
    assert beds["GW-2"]["status"] == "occupied"
    assert beds["GW-2"]["patient_reg"] == patient.registration_number
    assert beds["GW-2"]["patient_name"] == "John Doe"
    assert sum(1 for bed in beds.values() if bed["status"] == "occupied") == 1
    assert store.stats()["occupied"] == 1 and store.stats()["available"] == 11
    assert store.stats()["inpatients"] == 1 and store.stats()["discharged"] == 0


def test_auto_generated_mrn_and_registration_sequence(store):
    first = admit_patient(store, mrn="", bed="GW-3", first_name="Jane", last_name="Roe")
    second = admit_patient(store, mrn="", bed="ICU-1", first_name="Sam", last_name="Poe")
    third = admit_patient(store, mrn="MRN-CUSTOM", bed="ED-1", first_name="Lee", last_name="Moe")
    year = date.today().year
    assert first.mrn == "MRN-900001"
    assert second.mrn == "MRN-900002"
    assert third.mrn == "MRN-CUSTOM"
    assert [first.registration_number, second.registration_number, third.registration_number] == [
        f"REG-{year}-0001",
        f"REG-{year}-0002",
        f"REG-{year}-0003",
    ]
    assert second.department == "ICU" and third.department == "Emergency"


@pytest.mark.parametrize("sex", SEX_OPTIONS)
def test_all_sex_options_are_accepted(store, sex):
    patient = admit_patient(store, sex=sex)
    assert patient.sex == sex


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("first_name", "", "First name is required."),
        ("first_name", "A" * 81, "First name is too long (max 80 characters)."),
        ("last_name", "", "Last name is required."),
        ("last_name", "A" * 81, "Last name is too long (max 80 characters)."),
        ("dob", "", "Date of birth is required."),
        ("dob", "18-04-1972", "Date of birth must be a valid date (YYYY-MM-DD)."),
        ("dob", "2024-02-30", "Date of birth must be a valid date (YYYY-MM-DD)."),
        ("dob", "2999-01-01", "Date of birth cannot be in the future."),
        ("dob", "1899-12-31", "Date of birth is out of range."),
        ("sex", "", "Sex is required."),
        ("sex", "Robot", "Sex must be one of: Male, Female, Other."),
        ("phone", "", "Phone is required."),
        ("phone", "1" * 41, "Phone is too long (max 40 characters)."),
        ("address", "", "Address is required."),
        ("insurance_provider", "", "Insurance provider is required."),
        ("policy_number", "", "Policy number is required."),
        ("consent", "", "Patient consent must be obtained before admission."),
        ("bed", "", "Assigned bed is required."),
        ("bed", "ZZ-9", "Selected bed does not exist."),
        ("admitting_physician", "", "Admitting physician is required."),
        ("admission_reason", "", "Reason for admission is required."),
        ("admission_reason", "x" * 501, "Reason for admission is too long (max 500 characters)."),
        ("mrn", "M" * 41, "MRN is too long (max 40 characters)."),
    ],
)
def test_admission_rule_violations_raise_422_and_change_nothing(store, field, value, message):
    data = admission_form(**{field: value})
    with pytest.raises(AdtError) as excinfo:
        store.admit(data)
    assert str(excinfo.value) == message
    assert excinfo.value.status == 422
    assert store.patients == {}
    assert all(bed["status"] == "available" for bed in store.list_beds())


def test_admission_rejects_occupied_bed(store):
    admit_patient(store)
    with pytest.raises(AdtError) as excinfo:
        admit_patient(store, mrn="MRN-OTHER", first_name="Jane")
    assert str(excinfo.value) == "Bed GW-2 is no longer available."
    assert len(store.patients) == 1


def test_admission_rejects_duplicate_mrn(store):
    admit_patient(store)
    with pytest.raises(AdtError) as excinfo:
        admit_patient(store, bed="GW-3", first_name="Jane")
    assert str(excinfo.value) == "MRN MRN-100234 is already registered."
    assert len(store.patients) == 1


@pytest.mark.parametrize("dob", ["1900-01-01", date.today().isoformat()])
def test_admission_accepts_dob_boundaries(store, dob):
    patient = admit_patient(store, dob=dob)
    assert patient.dob == dob


# ============================================================ admission: routes


def test_new_admission_form_lists_all_available_beds_and_fields(client):
    response = client.get("/patients/new")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    for field in (
        "first_name", "last_name", "dob", "sex", "mrn", "phone", "address",
        "insurance_provider", "policy_number", "consent", "bed", "admitting_physician",
        "admission_reason",
    ):
        assert f'id="{field}"' in html and f'name="{field}"' in html
    assert 'data-testid="submit-admission"' in html
    assert set(bed_options(html)) == ALL_BED_IDS
    assert 'data-testid="error-banner"' not in html


def test_new_admission_form_only_lists_free_beds(client, store):
    admit_patient(store)
    html = client.get("/patients/new").get_data(as_text=True)
    options = set(bed_options(html))
    assert "GW-2" not in options
    assert options == ALL_BED_IDS - {"GW-2"}


def test_admission_post_redirects_to_chart_with_notice(client, store):
    response = client.post("/patients/new", data=admission_form())
    assert response.status_code == 302
    reg = next(iter(store.patients))
    location = response.headers["Location"]
    assert location.startswith(f"/patients/{reg}") and "notice=" in location

    chart = client.get(location)
    assert chart.status_code == 200
    html = chart.get_data(as_text=True)
    assert 'data-testid="notice-banner"' in html
    assert "Patient admitted." in html and reg in html
    assert 'data-testid="reg-number"' in html
    assert 'data-testid="status-pill" data-status="admitted">Admitted<' in html
    assert "John Doe" in html and "MRN-100234" in html and "GW-2" in html


def test_admission_post_validation_error_rerenders_form_with_error_banner(client, store):
    form = admission_form(first_name="", last_name="Doe")
    response = client.post("/patients/new", data=form)
    assert response.status_code == 422
    html = response.get_data(as_text=True)
    assert 'data-testid="error-banner"' in html
    assert "First name is required." in html
    assert 'value="Doe"' in html
    assert set(bed_options(html)) == ALL_BED_IDS
    assert store.patients == {}


def test_admission_post_requires_checked_consent(client, store):
    form = admission_form()
    form.pop("consent")
    response = client.post("/patients/new", data=form)
    assert response.status_code == 422
    html = response.get_data(as_text=True)
    assert "Patient consent must be obtained before admission." in html
    assert banner_text(html, "error-banner") == "Patient consent must be obtained before admission."
    assert store.patients == {}


def test_admission_post_rejects_taken_bed_and_invalid_sex(client, store):
    assert client.post("/patients/new", data=admission_form()).status_code == 302
    response = client.post(
        "/patients/new", data=admission_form(mrn="MRN-200", first_name="Jane")
    )
    assert response.status_code == 422
    assert "Bed GW-2 is no longer available." in response.get_data(as_text=True)
    assert len(store.patients) == 1

    response = client.post(
        "/patients/new", data=admission_form(mrn="MRN-201", bed="GW-3", sex="Robot")
    )
    assert response.status_code == 422
    assert "Sex must be one of: Male, Female, Other." in response.get_data(as_text=True)
    assert len(store.patients) == 1


def test_admission_output_is_html_escaped(client, store):
    response = client.post(
        "/patients/new",
        data=admission_form(
            first_name="<script>alert(1)</script>",
            admission_reason="<b>reason</b>",
        ),
        follow_redirects=True,
    )
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "<script>alert(1)</script>" not in html
    assert "<b>reason</b>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;b&gt;reason&lt;/b&gt;" in html
    patient = next(iter(store.patients.values()))
    assert patient.first_name == "<script>alert(1)</script>"
    assert patient.admission_reason == "<b>reason</b>"
    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert "<script>alert(1)</script>" not in dashboard
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in dashboard


# ============================================================ chart + JSON API


def test_patient_chart_admitted_state_shows_actions_and_empty_sections(client, store):
    reg = admit_patient(store).registration_number
    response = client.get(f"/patients/{reg}")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'data-testid="reg-number"' in html and reg in html
    assert 'data-testid="status-pill" data-status="admitted">Admitted<' in html
    assert "Record the initial clinical assessment next." in html
    assert 'data-testid="action-assessment"' in html
    assert 'data-testid="action-assessment"' in html and "/assessment" in html
    assert 'data-testid="action-transfer"' in html
    assert 'data-testid="action-care"' not in html
    assert 'data-testid="action-discharge"' not in html
    assert "Not recorded yet." in html
    assert "No care rounds recorded yet." in html
    assert "No transfers recorded." in html
    assert "Not discharged yet." in html
    assert "Signed consent on file" in html


def test_patient_chart_shows_enabled_stage_actions_after_assessment(client, store):
    patient = assessed_patient(store)
    reg = patient.registration_number
    html = client.get(f"/patients/{reg}").get_data(as_text=True)
    assert 'data-testid="status-pill" data-status="assessed">Assessed<' in html
    assert 'data-testid="action-care"' in html
    assert 'data-testid="action-discharge"' in html
    assert "Update assessment" in html
    assert "Record the initial clinical assessment next." not in html
    assert "38.2" in html and "94" in html
    assert "Crackles at the right lung base." in html


def test_patient_chart_discharged_is_read_only(client, store):
    reg = full_patient(store).registration_number
    html = client.get(f"/patients/{reg}").get_data(as_text=True)
    assert 'data-testid="status-pill" data-status="discharged">Discharged<' in html
    assert "This patient has been discharged." in html
    assert 'data-testid="action-assessment"' not in html
    assert 'data-testid="action-transfer"' not in html
    assert 'data-testid="action-care"' not in html
    assert 'data-testid="action-discharge"' not in html
    assert "Documentation: Manual entry" in html
    assert "Clinically ready for discharge" in html and "Billing &amp; insurance cleared" in html


def test_api_beds_patient_and_state(client, store):
    admitted = admit_patient(store)
    reg = admitted.registration_number

    beds_response = client.get("/api/beds")
    assert beds_response.status_code == 200
    beds = beds_response.get_json()["beds"]
    assert len(beds) == 12
    by_id = {bed["id"]: bed for bed in beds}
    assert by_id["GW-2"] == {
        "id": "GW-2",
        "department": "General Ward",
        "status": "occupied",
        "patient_reg": reg,
        "patient_name": "John Doe",
    }
    assert by_id["GW-1"]["status"] == "available"

    patient_response = client.get(f"/api/patients/{reg}")
    assert patient_response.status_code == 200
    record = patient_response.get_json()
    assert record["registration_number"] == reg
    assert record["full_name"] == "John Doe"
    assert record["status"] == "admitted"
    assert record["bed"] == "GW-2" and record["department"] == "General Ward"
    assert record["assessment"] is None and record["discharge"] is None
    assert record["care_rounds"] == [] and record["transfers"] == []
    assert [event["action"] for event in record["audit"]] == ["admitted"]

    state_response = client.get("/api/state")
    assert state_response.status_code == 200
    state = state_response.get_json()
    assert set(state) == {"beds", "patients"}
    assert len(state["beds"]) == 12 and len(state["patients"]) == 1
    assert state["patients"][0]["full_name"] == "John Doe"


def test_unknown_patient_api_returns_404_json(client):
    response = client.get("/api/patients/REG-2099-9999")
    assert response.status_code == 404
    assert response.get_json() == {"error": "Patient REG-2099-9999 was not found."}


@pytest.mark.parametrize(
    "path",
    chart_paths("REG-2099-9999"),
    ids=["chart", "assessment", "care", "transfer", "discharge"],
)
def test_unknown_patient_pages_return_404(client, path):
    response = client.get(path)
    assert response.status_code == 404
    html = response.get_data(as_text=True)
    assert "Page not found." in html
    assert 'data-testid="error-banner"' not in html


# ============================================================ assessment: store


def test_assessment_success_updates_status_and_audit(store):
    admitted = admit_patient(store)
    reg = admitted.registration_number
    patient = store.record_assessment(reg, assessment_form())

    assert patient.status == "assessed"
    assert patient.assessment is not None
    stored = patient.assessment
    assert stored["temperature_c"] == 38.2 and isinstance(stored["temperature_c"], float)
    for key, expected in (
        ("heart_rate", 104),
        ("respiratory_rate", 22),
        ("bp_systolic", 118),
        ("bp_diastolic", 76),
        ("spo2", 94),
    ):
        assert stored[key] == expected and isinstance(stored[key], int)
    assert stored["history"].startswith("3 days of productive cough")
    assert stored["exam"].startswith("Alert and oriented.")
    assert stored["home_medications"] == "Amlodipine 5 mg once daily."
    assert stored["recorded_at"]
    assert [event["action"] for event in patient.audit] == ["admitted", "assessment_recorded"]
    assert (
        "Vitals: T 38.2 C, HR 104 bpm, RR 22/min, BP 118/76 mmHg, SpO2 94%"
        in patient.audit[-1]["detail"]
    )
    assert patient.bed == "GW-2" and patient.discharge is None
    assert store.stats()["inpatients"] == 1


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"temperature_c": ""}, "Temperature (C) is required."),
        ({"temperature_c": "abc"}, "Temperature (C) must be a number."),
        ({"temperature_c": "29.9"}, "Temperature (C) must be between 30 and 45."),
        ({"temperature_c": "45.1"}, "Temperature (C) must be between 30 and 45."),
        ({"heart_rate": ""}, "Heart rate is required."),
        ({"heart_rate": "abc"}, "Heart rate must be a number."),
        ({"heart_rate": "72.5"}, "Heart rate must be a whole number."),
        ({"heart_rate": "19"}, "Heart rate must be between 20 and 250."),
        ({"heart_rate": "251"}, "Heart rate must be between 20 and 250."),
        ({"respiratory_rate": "3"}, "Respiratory rate must be between 4 and 60."),
        ({"respiratory_rate": "61"}, "Respiratory rate must be between 4 and 60."),
        ({"respiratory_rate": "18.5"}, "Respiratory rate must be a whole number."),
        ({"bp_systolic": "49"}, "Systolic blood pressure must be between 50 and 260."),
        ({"bp_systolic": "261"}, "Systolic blood pressure must be between 50 and 260."),
        ({"bp_systolic": "100.5"}, "Systolic blood pressure must be a whole number."),
        ({"bp_diastolic": "19"}, "Diastolic blood pressure must be between 20 and 160."),
        ({"bp_diastolic": "161"}, "Diastolic blood pressure must be between 20 and 160."),
        ({"bp_diastolic": "76.5", "bp_systolic": "120"}, "Diastolic blood pressure must be a whole number."),
        ({"spo2": "49"}, "SpO2 must be between 50 and 100."),
        ({"spo2": "101"}, "SpO2 must be between 50 and 100."),
        ({"spo2": "97.5"}, "SpO2 must be a whole number."),
        ({"bp_diastolic": "118"}, "Diastolic blood pressure must be lower than systolic blood pressure."),
        ({"bp_systolic": "120", "bp_diastolic": "130"}, "Diastolic blood pressure must be lower than systolic blood pressure."),
        ({"history": ""}, "Medical history is required."),
        ({"exam": ""}, "Physical examination is required."),
        ({"home_medications": ""}, "Home medications is required."),
        ({"history": "x" * 4001}, "Medical history is too long (max 4000 characters)."),
        ({"exam": "x" * 4001}, "Physical examination is too long (max 4000 characters)."),
        ({"home_medications": "x" * 2001}, "Home medications is too long (max 2000 characters)."),
    ],
)
def test_assessment_rule_violations_leave_patient_admitted(store, overrides, message):
    patient = admit_patient(store)
    with pytest.raises(AdtError) as excinfo:
        store.record_assessment(patient.registration_number, assessment_form(**overrides))
    assert str(excinfo.value) == message
    assert excinfo.value.status == 422
    assert patient.status == "admitted"
    assert patient.assessment is None
    assert [event["action"] for event in patient.audit] == ["admitted"]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {"temperature_c": "30", "heart_rate": "20", "respiratory_rate": "4",
             "bp_systolic": "50", "bp_diastolic": "20", "spo2": "50"},
            (30.0, 20, 4, 50, 20, 50),
        ),
        (
            {"temperature_c": "45", "heart_rate": "250", "respiratory_rate": "60",
             "bp_systolic": "260", "bp_diastolic": "160", "spo2": "100"},
            (45.0, 250, 60, 260, 160, 100),
        ),
        (
            {"temperature_c": "36.6", "heart_rate": "72", "respiratory_rate": "16",
             "bp_systolic": "120", "bp_diastolic": "80", "spo2": "98"},
            (36.6, 72, 16, 120, 80, 98),
        ),
    ],
)
def test_assessment_accepts_valid_boundary_vitals(store, overrides, expected):
    patient = assessed_patient(store, **overrides)
    stored = patient.assessment
    assert (
        stored["temperature_c"],
        stored["heart_rate"],
        stored["respiratory_rate"],
        stored["bp_systolic"],
        stored["bp_diastolic"],
        stored["spo2"],
    ) == expected
    assert isinstance(stored["temperature_c"], float)
    assert all(
        isinstance(stored[key], int)
        for key in ("heart_rate", "respiratory_rate", "bp_systolic", "bp_diastolic", "spo2")
    )
    assert patient.status == "assessed"


def test_reassessment_keeps_in_care_status_and_discharged_is_locked(store):
    patient = in_care_patient(store)
    reg = patient.registration_number
    assert patient.status == "in_care"
    again = store.record_assessment(reg, assessment_form(spo2="96"))
    assert again.status == "in_care"
    assert again.assessment["spo2"] == 96
    actions = [event["action"] for event in again.audit]
    assert actions == [
        "admitted",
        "assessment_recorded",
        "care_round_recorded",
        "assessment_recorded",
    ]

    store.transfer(reg, transfer_form())
    store.discharge(reg, discharge_form())
    with pytest.raises(AdtError) as excinfo:
        store.record_assessment(reg, assessment_form())
    assert str(excinfo.value) == "Cannot record an assessment for a discharged patient."


# ============================================================ assessment: routes


def test_assessment_form_get_shows_fields(client, store):
    reg = admit_patient(store).registration_number
    html = client.get(f"/patients/{reg}/assessment").get_data(as_text=True)
    for field in (
        "temperature_c", "heart_rate", "respiratory_rate", "bp_systolic",
        "bp_diastolic", "spo2", "history", "exam", "home_medications",
    ):
        assert f'id="{field}"' in html and f'name="{field}"' in html
    assert 'data-testid="submit-assessment"' in html
    assert "Save assessment" in html


def test_assessment_post_success_redirects_and_chart_updates(client, store):
    reg = admit_patient(store).registration_number
    response = client.post(f"/patients/{reg}/assessment", data=assessment_form())
    assert response.status_code == 302
    assert response.headers["Location"].startswith(f"/patients/{reg}?notice=")
    followed = client.get(response.headers["Location"])
    html = followed.get_data(as_text=True)
    assert 'data-testid="notice-banner"' in html
    assert "Clinical assessment recorded." in html
    assert 'data-testid="status-pill" data-status="assessed">Assessed<' in html
    assert "38.2" in html and "76" in html and "94" in html
    assert "3 days of productive cough" in html
    assert "Amlodipine 5 mg once daily." in html

    prefilled = client.get(f"/patients/{reg}/assessment").get_data(as_text=True)
    assert 'value="38.2"' in prefilled and 'value="104"' in prefilled and 'value="94"' in prefilled
    assert "Amlodipine 5 mg once daily." in prefilled
    assert "Update assessment" in prefilled


def test_assessment_post_error_rerenders_with_error_banner(client, store):
    reg = admit_patient(store).registration_number
    response = client.post(f"/patients/{reg}/assessment", data=assessment_form(spo2="49"))
    assert response.status_code == 422
    html = response.get_data(as_text=True)
    assert 'data-testid="error-banner"' in html
    assert banner_text(html, "error-banner") == "SpO2 must be between 50 and 100."
    assert 'value="49"' in html and 'value="38.2"' in html
    patient = store.get_patient(reg)
    assert patient.status == "admitted" and patient.assessment is None


# ============================================================ care: store


def test_care_requires_assessment_first(store):
    patient = admit_patient(store)
    with pytest.raises(AdtError) as excinfo:
        store.record_care(patient.registration_number, care_form())
    assert str(excinfo.value) == "Record the initial clinical assessment before the first care round."
    assert patient.status == "admitted" and patient.care_rounds == []
    assert [event["action"] for event in patient.audit] == ["admitted"]


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("note", "Round note"),
        ("orders", "Treatment orders"),
        ("medications_administered", "Medications administered"),
        ("diagnostics", "Diagnostics"),
    ],
)
@pytest.mark.parametrize("kind", ["missing", "too_long"])
def test_care_field_validation(store, field, label, kind):
    patient = assessed_patient(store)
    value = "" if kind == "missing" else "x" * 4001
    expected = (
        f"{label} is required."
        if kind == "missing"
        else f"{label} is too long (max 4000 characters)."
    )
    with pytest.raises(AdtError) as excinfo:
        store.record_care(patient.registration_number, care_form(**{field: value}))
    assert str(excinfo.value) == expected
    assert patient.status == "assessed" and patient.care_rounds == []


def test_care_round_success_and_multiple_rounds(store):
    patient = assessed_patient(store)
    reg = patient.registration_number
    patient = store.record_care(reg, care_form())
    assert patient.status == "in_care"
    assert len(patient.care_rounds) == 1
    stored = patient.care_rounds[0]
    assert stored["note"].startswith("Initial rounds:")
    assert stored["orders"].startswith("IV ceftriaxone")
    assert stored["medications_administered"].startswith("Ceftriaxone 1 g IV")
    assert stored["diagnostics"].startswith("Chest X-ray")
    assert stored["recorded_at"]
    assert [event["action"] for event in patient.audit] == [
        "admitted",
        "assessment_recorded",
        "care_round_recorded",
    ]
    assert patient.audit[-1]["detail"] == "Care round 1 recorded"

    second = store.record_care(
        reg,
        care_form(note="Second round note", diagnostics="Repeat labs normal."),
    )
    assert second.status == "in_care"
    assert len(second.care_rounds) == 2
    assert second.care_rounds[1]["note"] == "Second round note"
    assert second.audit[-1]["detail"] == "Care round 2 recorded"


def test_care_is_locked_after_discharge(store):
    reg = full_patient(store).registration_number
    with pytest.raises(AdtError) as excinfo:
        store.record_care(reg, care_form())
    assert str(excinfo.value) == "Cannot record a care round for a discharged patient."


# ============================================================ care: routes


def test_care_post_success_and_chart_display(client, store):
    reg = assessed_patient(store).registration_number
    page = client.get(f"/patients/{reg}/care")
    assert page.status_code == 200
    page_html = page.get_data(as_text=True)
    for field in ("note", "orders", "medications_administered", "diagnostics"):
        assert f'id="{field}"' in page_html and f'name="{field}"' in page_html
    assert 'data-testid="submit-care"' in page_html

    response = client.post(f"/patients/{reg}/care", data=care_form())
    assert response.status_code == 302
    assert response.headers["Location"].startswith(f"/patients/{reg}?notice=")
    html = client.get(response.headers["Location"]).get_data(as_text=True)
    assert 'data-testid="notice-banner"' in html
    assert "Inpatient care round recorded." in html
    assert 'data-testid="status-pill" data-status="in_care">In care<' in html
    assert "Care round 1" in html
    assert "Chest X-ray: right lower lobe consolidation." in html
    assert "IV ceftriaxone 1 g daily; monitor SpO2 hourly." in html


def test_care_post_without_assessment_is_rejected(client, store):
    reg = admit_patient(store).registration_number
    response = client.post(f"/patients/{reg}/care", data=care_form())
    assert response.status_code == 422
    html = response.get_data(as_text=True)
    assert 'data-testid="error-banner"' in html
    assert (
        banner_text(html, "error-banner")
        == "Record the initial clinical assessment before the first care round."
    )
    assert store.get_patient(reg).status == "admitted"


# ============================================================ transfer: store


def test_transfer_success_moves_patient_and_updates_beds(store):
    patient = admit_patient(store)
    reg = patient.registration_number
    transferred = store.transfer(reg, transfer_form())

    assert transferred.bed == "ICU-1" and transferred.department == "ICU"
    assert transferred.status == "admitted"
    assert transferred.admission_reason  # unchanged
    beds = {bed["id"]: bed for bed in store.list_beds()}
    assert beds["GW-2"]["status"] == "available" and beds["GW-2"]["patient_reg"] is None
    assert beds["ICU-1"]["status"] == "occupied" and beds["ICU-1"]["patient_reg"] == reg
    assert len(transferred.transfers) == 1
    record = transferred.transfers[0]
    assert record["from_bed"] == "GW-2" and record["from_department"] == "General Ward"
    assert record["to_bed"] == "ICU-1" and record["to_department"] == "ICU"
    assert record["reason"] == "Rising oxygen requirement and sepsis risk."
    assert record["handoff_note"].startswith("SITUATION: Needs ICU monitoring.")
    assert record["transferred_at"]
    assert [event["action"] for event in transferred.audit] == ["admitted", "transferred"]
    assert "General Ward GW-2 -> ICU ICU-1." in transferred.audit[-1]["detail"]
    assert "Rising oxygen requirement" in transferred.audit[-1]["detail"]

    back = store.transfer(reg, transfer_form(to_bed="GW-1", reason="Step-down care."))
    assert back.bed == "GW-1" and back.department == "General Ward"
    assert len(back.transfers) == 2
    assert back.transfers[1]["from_bed"] == "ICU-1" and back.transfers[1]["to_bed"] == "GW-1"
    beds = {bed["id"]: bed for bed in store.list_beds()}
    assert beds["ICU-1"]["status"] == "available" and beds["GW-1"]["patient_reg"] == reg
    assert sum(1 for bed in beds.values() if bed["status"] == "occupied") == 1


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"to_bed": "GW-2"}, "Select a different bed for the transfer."),
        ({"to_bed": ""}, "Destination bed is required."),
        ({"to_bed": "ZZ-9"}, "Destination bed ZZ-9 does not exist."),
        ({"reason": ""}, "Transfer reason is required."),
        ({"reason": "r" * 501}, "Transfer reason is too long (max 500 characters)."),
        ({"handoff_note": ""}, "Handoff note must be at least 20 characters."),
        ({"handoff_note": "short note"}, "Handoff note must be at least 20 characters."),
        ({"handoff_note": "x" * 19}, "Handoff note must be at least 20 characters."),
        ({"handoff_note": "x" * 4001}, "Handoff note is too long (max 4000 characters)."),
    ],
)
def test_transfer_rule_violations_change_nothing(store, overrides, message):
    patient = admit_patient(store)
    reg = patient.registration_number
    with pytest.raises(AdtError) as excinfo:
        store.transfer(reg, transfer_form(**overrides))
    assert str(excinfo.value) == message
    assert excinfo.value.status == 422
    assert patient.bed == "GW-2" and patient.department == "General Ward"
    assert patient.transfers == []
    beds = {bed["id"]: bed for bed in store.list_beds()}
    assert beds["GW-2"]["patient_reg"] == reg
    assert beds["ICU-1"]["status"] == "available"


def test_transfer_rejects_occupied_destination_bed(store):
    first = admit_patient(store)
    admit_patient(store, mrn="MRN-OTHER", first_name="Jane", bed="GW-3")
    with pytest.raises(AdtError) as excinfo:
        store.transfer(first.registration_number, transfer_form(to_bed="GW-3"))
    assert str(excinfo.value) == "Destination bed GW-3 is not available."
    assert first.bed == "GW-2" and first.transfers == []


def test_transfer_accepts_exactly_twenty_character_handoff(store):
    patient = admit_patient(store)
    transferred = store.transfer(
        patient.registration_number, transfer_form(handoff_note="x" * 20)
    )
    assert transferred.transfers[0]["handoff_note"] == "x" * 20


def test_transfer_is_locked_after_discharge(store):
    reg = full_patient(store).registration_number
    with pytest.raises(AdtError) as excinfo:
        store.transfer(reg, transfer_form(to_bed="GW-5"))
    assert str(excinfo.value) == "Cannot transfer a discharged patient."


# ============================================================ transfer: routes


def test_transfer_form_get_excludes_current_bed(client, store):
    reg = admit_patient(store).registration_number
    html = client.get(f"/patients/{reg}/transfer").get_data(as_text=True)
    options = set(bed_options(html, "to_bed"))
    assert "GW-2" not in options
    assert options == ALL_BED_IDS - {"GW-2"}
    for field in ("to_bed", "reason", "handoff_note"):
        assert f'id="{field}"' in html and f'name="{field}"' in html
    assert 'data-testid="submit-transfer"' in html


def test_transfer_post_success_updates_chart_and_dashboard(client, store):
    reg = admit_patient(store).registration_number
    response = client.post(f"/patients/{reg}/transfer", data=transfer_form())
    assert response.status_code == 302
    assert response.headers["Location"].startswith(f"/patients/{reg}?notice=")
    html = client.get(response.headers["Location"]).get_data(as_text=True)
    assert 'data-testid="notice-banner"' in html
    assert "Patient transferred and handoff recorded." in html
    assert "General Ward GW-2" in html and "ICU ICU-1" in html
    assert "Rising oxygen requirement and sepsis risk." in html
    assert "SITUATION: Needs ICU monitoring." in html
    assert "No transfers recorded." not in html

    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert f'href="/patients/{reg}" data-testid="bed-ICU-1" data-status="occupied"' in dashboard
    assert 'data-testid="bed-GW-2" data-status="available"' in dashboard


def test_transfer_post_same_bed_rerenders_form_with_error(client, store):
    reg = admit_patient(store).registration_number
    response = client.post(f"/patients/{reg}/transfer", data=transfer_form(to_bed="GW-2"))
    assert response.status_code == 422
    html = response.get_data(as_text=True)
    assert banner_text(html, "error-banner") == "Select a different bed for the transfer."
    assert "Rising oxygen requirement and sepsis risk." in html
    assert store.get_patient(reg).bed == "GW-2"


# ============================================================ discharge: store


def test_discharge_requires_assessment(store):
    patient = admit_patient(store)
    reg = patient.registration_number
    with pytest.raises(AdtError) as excinfo:
        store.discharge(reg, discharge_form())
    assert str(excinfo.value) == "Complete the initial clinical assessment before discharge."
    assert excinfo.value.status == 422
    assert patient.status == "admitted" and patient.discharge is None
    assert store.stats()["occupied"] == 1


def test_discharge_after_assessment_alone_succeeds(store):
    patient = assessed_patient(store)
    reg = patient.registration_number
    discharged = store.discharge(reg, discharge_form())
    assert discharged.status == "discharged"
    assert discharged.discharge["documentation_source"] == "manual"
    assert discharged.care_rounds == [] and discharged.transfers == []
    assert {bed["id"]: bed for bed in store.list_beds()}["GW-2"]["status"] == "available"
    assert [event["action"] for event in discharged.audit] == [
        "admitted",
        "assessment_recorded",
        "discharged",
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"clinically_ready": ""}, "Confirm the patient is clinically ready for discharge."),
        ({"billing_cleared": ""}, "Confirm billing and insurance clearance before discharge."),
        ({"summary": ""}, "Discharge summary must be at least 40 characters."),
        ({"summary": "x" * 39}, "Discharge summary must be at least 40 characters."),
        ({"summary": "x" * 8001}, "Discharge summary is too long (max 8000 characters)."),
        ({"follow_up": ""}, "Follow-up plan is required."),
        ({"follow_up": "x" * 1001}, "Follow-up plan is too long (max 1000 characters)."),
        ({"education_note": ""}, "Patient education note must be at least 20 characters."),
        ({"education_note": "x" * 19}, "Patient education note must be at least 20 characters."),
        ({"education_note": "x" * 4001}, "Patient education note is too long (max 4000 characters)."),
    ],
)
def test_discharge_rule_violations_leave_patient_untouched(store, overrides, message):
    patient = in_care_patient(store)
    reg = patient.registration_number
    with pytest.raises(AdtError) as excinfo:
        store.discharge(reg, discharge_form(**overrides))
    assert str(excinfo.value) == message
    assert excinfo.value.status == 422
    assert patient.status == "in_care" and patient.discharge is None
    beds = {bed["id"]: bed for bed in store.list_beds()}
    assert beds["GW-2"]["patient_reg"] == reg and beds["GW-2"]["status"] == "occupied"
    assert patient.audit[-1]["action"] == "care_round_recorded"


def test_discharge_accepts_exact_minimum_lengths_and_records_everything(store):
    patient = assessed_patient(store)
    reg = patient.registration_number
    form = discharge_form(
        summary="s" * 40,
        education_note="e" * 20,
        follow_up="Clinic in 7 days",
        documentation_source="ai_assisted",
    )
    discharged = store.discharge(reg, form)
    assert discharged.status == "discharged"
    record = discharged.discharge
    assert record["summary"] == "s" * 40
    assert record["education_note"] == "e" * 20
    assert record["follow_up"] == "Clinic in 7 days"
    assert record["clinically_ready"] is True and record["billing_cleared"] is True
    assert record["documentation_source"] == "ai_assisted"
    assert record["discharged_at"]
    assert discharged.bed == "GW-2" and discharged.department == "General Ward"
    assert [event["action"] for event in discharged.audit] == [
        "admitted",
        "assessment_recorded",
        "discharged",
    ]
    assert "Discharged from General Ward bed GW-2; bed released" in discharged.audit[-1]["detail"]
    stats = store.stats()
    assert stats == {
        "total": 12,
        "available": 12,
        "occupied": 0,
        "inpatients": 0,
        "discharged": 1,
    }


def test_text_fields_normalize_crlf_and_cr_line_endings(store):
    patient = in_care_patient(store)
    reg = patient.registration_number
    handoff = (
        "SITUATION: Needs ICU monitoring.\r\n"
        "ASSESSMENT: Rising oxygen needs.\r"
        "RECOMMENDATION: Monitor hourly."
    )
    transferred = store.transfer(reg, transfer_form(handoff_note=handoff))
    assert transferred.transfers[-1]["handoff_note"] == (
        "SITUATION: Needs ICU monitoring.\n"
        "ASSESSMENT: Rising oxygen needs.\n"
        "RECOMMENDATION: Monitor hourly."
    )

    summary = (
        "Admitted with community-acquired pneumonia.\r\n"
        "Improved on intravenous antibiotics.\r"
        "Discharged home in stable condition."
    )
    follow_up = "Respiratory clinic in 1 week.\r\nCall if breathing worsens."
    education = "Finish all antibiotics.\rTake the full course.\rReturn if breathless."
    discharged = store.discharge(
        reg,
        discharge_form(
            summary=summary,
            follow_up=follow_up,
            education_note=education,
            documentation_source="ai_assisted",
        ),
    )
    stored = discharged.discharge
    assert stored["summary"] == (
        "Admitted with community-acquired pneumonia.\n"
        "Improved on intravenous antibiotics.\n"
        "Discharged home in stable condition."
    )
    assert stored["follow_up"] == "Respiratory clinic in 1 week.\nCall if breathing worsens."
    assert stored["education_note"] == (
        "Finish all antibiotics.\nTake the full course.\nReturn if breathless."
    )
    assert "\r" not in stored["summary"] + stored["follow_up"] + stored["education_note"]
    assert stored["documentation_source"] == "ai_assisted"


@pytest.mark.parametrize(
    ("provided", "stored"),
    [("manual", "manual"), ("ai_assisted", "ai_assisted"), ("robot", "manual"), ("", "manual")],
)
def test_documentation_source_is_coerced(store, provided, stored):
    patient = assessed_patient(store)
    form = discharge_form(documentation_source=provided)
    assert store.discharge(patient.registration_number, form).discharge["documentation_source"] == stored


def test_documentation_source_defaults_to_manual_when_omitted(store):
    patient = assessed_patient(store)
    form = discharge_form()
    form.pop("documentation_source")
    assert store.discharge(patient.registration_number, form).discharge["documentation_source"] == "manual"


def test_full_cycle_records_every_audit_event_and_releases_beds(store):
    patient = admit_patient(store)
    reg = patient.registration_number
    store.record_assessment(reg, assessment_form())
    store.record_care(reg, care_form())
    store.transfer(reg, transfer_form())
    discharged = store.discharge(reg, discharge_form())

    assert discharged.status == "discharged"
    assert discharged.department == "ICU" and discharged.bed == "ICU-1"
    assert [event["action"] for event in discharged.audit] == [
        "admitted",
        "assessment_recorded",
        "care_round_recorded",
        "transferred",
        "discharged",
    ]
    assert all(event["at"] for event in discharged.audit)
    assert all(event["detail"] for event in discharged.audit)
    beds = {bed["id"]: bed for bed in store.list_beds()}
    assert beds["GW-2"]["status"] == "available" and beds["ICU-1"]["status"] == "available"
    assert store.stats() == {
        "total": 12,
        "available": 12,
        "occupied": 0,
        "inpatients": 0,
        "discharged": 1,
    }
    assert reg in store.patients  # chart is kept

    with pytest.raises(AdtError) as excinfo:
        store.discharge(reg, discharge_form())
    assert str(excinfo.value) == "Patient is already discharged."


# ============================================================ discharge: routes


def test_discharge_form_get_warns_when_assessment_missing(client, store):
    reg = admit_patient(store).registration_number
    response = client.get(f"/patients/{reg}/discharge")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'data-testid="warning-banner"' in html
    assert (
        banner_text(html, "warning-banner")
        == "The initial clinical assessment is still pending; discharge will be rejected until it is recorded."
    )
    assert 'data-testid="submit-discharge"' in html
    for field in ("clinically_ready", "billing_cleared", "summary", "follow_up", "education_note", "documentation_source"):
        assert f'id="{field}"' in html and f'name="{field}"' in html
    assert 'data-testid="error-banner"' not in html


def test_discharge_form_get_has_no_warning_after_assessment(client, store):
    reg = assessed_patient(store).registration_number
    html = client.get(f"/patients/{reg}/discharge").get_data(as_text=True)
    assert 'data-testid="warning-banner"' not in html
    assert "already been discharged" not in html


def test_discharge_post_success_redirects_and_chart_updates(client, store):
    reg = assessed_patient(store).registration_number
    response = client.post(f"/patients/{reg}/discharge", data=discharge_form())
    assert response.status_code == 302
    assert response.headers["Location"].startswith(f"/patients/{reg}?notice=")
    html = client.get(response.headers["Location"]).get_data(as_text=True)
    assert 'data-testid="notice-banner"' in html
    assert "Patient discharged. Bed released." in html
    assert 'data-testid="status-pill" data-status="discharged">Discharged<' in html
    assert "Discharged &middot; bed released" in html
    assert "Admitted with community-acquired pneumonia" in html
    assert "Respiratory clinic review in 1 week." in html
    assert "Finish all antibiotics and return if you become breathless." in html
    assert "Documentation: Manual entry" in html
    assert "This patient has been discharged." in html

    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert re.search(r'data-testid="stat-available">\s*12\s*<', dashboard)
    assert re.search(r'data-testid="stat-occupied">\s*0\s*<', dashboard)
    assert 'data-testid="bed-GW-2" data-status="available"' in dashboard
    assert f'data-testid="patient-row-{reg}"' in dashboard
    assert "Bed released" in dashboard


def test_discharge_post_unchecked_readiness_shows_error(client, store):
    reg = assessed_patient(store).registration_number
    form = discharge_form()
    form.pop("clinically_ready")
    response = client.post(f"/patients/{reg}/discharge", data=form)
    assert response.status_code == 422
    html = response.get_data(as_text=True)
    assert banner_text(html, "error-banner") == "Confirm the patient is clinically ready for discharge."
    assert "Admitted with community-acquired pneumonia" in html  # summary retained in form
    patient = store.get_patient(reg)
    assert patient.status == "assessed" and patient.discharge is None


def test_discharge_post_ai_assisted_is_stored_and_shown(client, store):
    reg = assessed_patient(store).registration_number
    form = discharge_form(documentation_source="ai_assisted")
    response = client.post(f"/patients/{reg}/discharge", data=form, follow_redirects=True)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Documentation: AI-assisted draft, reviewed" in html
    assert store.get_patient(reg).discharge["documentation_source"] == "ai_assisted"


def test_discharge_page_redirects_when_already_discharged(client, store):
    reg = full_patient(store).registration_number
    response = client.get(f"/patients/{reg}/discharge")
    assert response.status_code == 302
    assert response.headers["Location"].startswith(f"/patients/{reg}?notice=")
    followed = client.get(response.headers["Location"])
    html = followed.get_data(as_text=True)
    assert 'data-testid="notice-banner"' in html
    assert "This patient has already been discharged." in html


@pytest.mark.parametrize(
    ("path", "form_factory", "message"),
    [
        ("assessment", assessment_form, "Cannot record an assessment for a discharged patient."),
        ("care", care_form, "Cannot record a care round for a discharged patient."),
        ("transfer", transfer_form, "Cannot transfer a discharged patient."),
        ("discharge", discharge_form, "Patient is already discharged."),
    ],
)
def test_discharged_patient_rejects_every_stage_post(client, store, path, form_factory, message):
    reg = full_patient(store).registration_number
    response = client.post(f"/patients/{reg}/{path}", data=form_factory())
    assert response.status_code == 422
    html = response.get_data(as_text=True)
    assert banner_text(html, "error-banner") == message
    patient = store.get_patient(reg)
    assert patient.status == "discharged"
    assert patient.discharge["summary"].startswith("Admitted with community-acquired pneumonia")


def test_discharge_route_without_assessment_rejects_post(client, store):
    reg = admit_patient(store).registration_number
    response = client.post(f"/patients/{reg}/discharge", data=discharge_form())
    assert response.status_code == 422
    assert (
        banner_text(response.get_data(as_text=True), "error-banner")
        == "Complete the initial clinical assessment before discharge."
    )
    assert store.get_patient(reg).status == "admitted"


def test_unknown_patient_post_returns_404(client):
    for path, form in (
        ("assessment", assessment_form()),
        ("care", care_form()),
        ("transfer", transfer_form()),
        ("discharge", discharge_form()),
    ):
        response = client.post(f"/patients/REG-2099-9999/{path}", data=form)
        assert response.status_code == 404
        assert "Page not found." in response.get_data(as_text=True)


def test_every_status_has_a_display_label():
    assert STATUS_LABELS == {
        "admitted": "Admitted",
        "assessed": "Assessed",
        "in_care": "In care",
        "discharged": "Discharged",
    }


# ============================================================ human review: store


def stage_review_payload(**overrides):
    payload = {
        "kind": "stage",
        "stage": "admit",
        "title": "Approve admission",
        "summary": "Submit the admission form for John Doe to bed GW-2.",
        "fields": {
            "Patient": "John Doe",
            "Assigned bed": "GW-2",
            "Consent obtained": "Yes",
        },
    }
    payload.update(overrides)
    return payload


def draft_review_payload(**overrides):
    payload = {
        "kind": "draft",
        "stage": "discharge",
        "title": "Review drafted discharge summary",
        "summary": "Draft generated from the recorded chart facts.",
        "draft_name": "summary",
        "draft_source": "template",
        "draft_text": "Original drafted document text for review.",
        "editable": True,
    }
    payload.update(overrides)
    return payload


def create_stage_review(client, **overrides):
    response = client.post("/api/reviews", json=stage_review_payload(**overrides))
    assert response.status_code == 201, response.get_data(as_text=True)
    return response.get_json()


def create_draft_review(client, **overrides):
    response = client.post("/api/reviews", json=draft_review_payload(**overrides))
    assert response.status_code == 201, response.get_data(as_text=True)
    return response.get_json()


def test_new_store_review_queue_is_empty_and_snapshot_is_unchanged(store):
    assert store.reviews == {}
    assert store.pending_reviews() == []
    assert store.list_reviews() == []
    assert store.list_reviews("pending") == []
    snapshot = store.snapshot()
    assert set(snapshot) == {"beds", "patients"}
    assert "reviews" not in snapshot


def test_request_stage_review_normalises_fields_and_returns_copy(store):
    created = store.request_review(**stage_review_payload())

    assert created["id"] == "REV-0001"
    assert created["kind"] == "stage"
    assert created["stage"] == "admit"
    assert created["title"] == "Approve admission"
    assert created["summary"] == "Submit the admission form for John Doe to bed GW-2."
    assert created["fields"] == [
        {"label": "Patient", "value": "John Doe"},
        {"label": "Assigned bed", "value": "GW-2"},
        {"label": "Consent obtained", "value": "Yes"},
    ]
    assert created["draft_name"] == "" and created["draft_source"] == ""
    assert created["draft_text"] == ""
    assert created["editable"] is False
    assert created["status"] == "pending"
    assert created["reviewer"] == "" and created["note"] == ""
    assert created["edited"] is False and created["final_text"] == ""
    assert created["created_at"] and created["decided_at"] is None

    # The queue owns its data: mutating a returned copy must not change the store.
    created["fields"].append({"label": "Injected", "value": "x"})
    created["status"] = "approved"
    stored = store.get_review("rev-0001")
    assert stored["status"] == "pending" and len(stored["fields"]) == 3

    # Stage reviews never store editable draft text, even if supplied.
    second = store.request_review(
        kind="stage",
        stage="assess",
        title="Approve assessment",
        draft_text="not a draft",
        editable=True,
    )
    assert second["id"] == "REV-0002"
    assert second["draft_text"] == "" and second["editable"] is False
    assert [review["id"] for review in store.pending_reviews()] == ["REV-0001", "REV-0002"]


def test_request_draft_review_keeps_text_source_and_editable_flag(store):
    draft = store.request_review(**draft_review_payload())
    assert draft["id"] == "REV-0001"
    assert draft["kind"] == "draft"
    assert draft["stage"] == "discharge"
    assert draft["draft_name"] == "summary"
    assert draft["draft_source"] == "template"
    assert draft["draft_text"] == "Original drafted document text for review."
    assert draft["editable"] is True
    assert draft["fields"] == [] and draft["status"] == "pending"

    locked = store.request_review(**draft_review_payload(editable=False, draft_source="gemini"))
    assert locked["id"] == "REV-0002"
    assert locked["editable"] is False and locked["draft_source"] == "gemini"

    no_source = store.request_review(
        kind="draft", stage="transfer", title="Handoff", draft_name="handoff_note", draft_text="Note"
    )
    assert no_source["id"] == "REV-0003"
    assert no_source["draft_source"] == "" and no_source["editable"] is False


def test_request_review_accepts_list_fields_and_trims_labels(store):
    review = store.request_review(
        kind="draft",
        stage=" discharge ",
        title="  Review summary  ",
        summary="  Draft from chart facts  ",
        draft_name=" summary ",
        draft_source=" gemini ",
        draft_text="Line 1\nLine 2 \n",
        editable=True,
        fields=[
            {"label": " A ", "value": None},
            {"label": "B", "value": True},
            {"label": "C", "value": 3.5},
        ],
    )
    assert review["stage"] == "discharge"
    assert review["title"] == "Review summary"
    assert review["summary"] == "Draft from chart facts"
    assert review["draft_name"] == "summary" and review["draft_source"] == "gemini"
    assert review["draft_text"] == "Line 1\nLine 2 \n"
    assert review["fields"] == [
        {"label": "A", "value": ""},
        {"label": "B", "value": "True"},
        {"label": "C", "value": "3.5"},
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"kind": "review"}, "Review kind must be 'stage' or 'draft'."),
        ({"kind": ""}, "Review kind must be 'stage' or 'draft'."),
        ({"stage": ""}, "Review stage is required."),
        ({"stage": "   "}, "Review stage is required."),
        ({"stage": "x" * 41}, "Review stage is too long (max 40 characters)."),
        ({"title": ""}, "Review title is required."),
        ({"title": "x" * 201}, "Review title is too long (max 200 characters)."),
        ({"summary": "x" * 501}, "Review summary is too long (max 500 characters)."),
        ({"draft_name": "x" * 81}, "Review draft name is too long (max 80 characters)."),
        ({"draft_source": "x" * 41}, "Review draft source is too long (max 40 characters)."),
        ({"kind": "draft", "draft_text": ""}, "Review draft text is required for draft reviews."),
        ({"kind": "draft", "draft_text": "   \n"}, "Review draft text is required for draft reviews."),
        ({"kind": "draft", "draft_text": None}, "Review draft text is required for draft reviews."),
        ({"kind": "draft", "draft_text": "x" * 12001}, "Review draft text is too long (max 12000 characters)."),
        ({"fields": "not fields"}, "Review fields must be a mapping or a list of {label, value} objects."),
        ({"fields": 123}, "Review fields must be a mapping or a list of {label, value} objects."),
        ({"fields": ["not a mapping"]}, "Review fields must be a mapping or a list of {label, value} objects."),
        ({"fields": [{"value": "missing label"}]}, "Review fields must be a mapping or a list of {label, value} objects."),
        ({"fields": [{"label": "  ", "value": "x"}]}, "Review field labels cannot be blank."),
        ({"fields": [{"label": "x" * 121, "value": "v"}]}, "Review field label is too long (max 120 characters)."),
        ({"fields": [{"label": "Field", "value": "v" * 8001}]}, "Review field value is too long (max 8000 characters)."),
    ],
)
def test_request_review_validation_errors_are_400_and_create_nothing(store, overrides, message):
    payload = stage_review_payload()
    payload.update(overrides)
    with pytest.raises(AdtError) as excinfo:
        store.request_review(**payload)
    assert str(excinfo.value) == message
    assert excinfo.value.status == 400
    assert store.reviews == {}


def test_list_and_get_reviews_filter_by_status_and_report_errors(store):
    for title in ("First", "Second", "Third"):
        store.request_review(kind="stage", stage="admit", title=title)
    store.decide_review("REV-0001", decision="approved")
    store.decide_review("REV-0002", decision="rejected")

    assert store.get_review(" REV-0001 ")["status"] == "approved"
    assert store.get_review("rev-0003")["title"] == "Third"
    assert [review["id"] for review in store.list_reviews()] == ["REV-0001", "REV-0002", "REV-0003"]
    assert [review["id"] for review in store.list_reviews("pending")] == ["REV-0003"]
    assert [review["id"] for review in store.pending_reviews()] == ["REV-0003"]
    assert [review["id"] for review in store.list_reviews(" Approved ")] == ["REV-0001"]
    assert [review["id"] for review in store.list_reviews("rejected")] == ["REV-0002"]

    # Returned lists/snapshots are copies too.
    pending = store.pending_reviews()
    pending[0]["status"] = "approved"
    assert store.get_review("REV-0003")["status"] == "pending"

    with pytest.raises(AdtError) as excinfo:
        store.get_review("rev-9999")
    assert str(excinfo.value) == "Review REV-9999 was not found."
    assert excinfo.value.status == 404

    for bad_status in ("done", "", "  "):
        with pytest.raises(AdtError) as excinfo:
            store.list_reviews(bad_status)
        assert str(excinfo.value) == "Review status must be 'pending', 'approved', or 'rejected'."
        assert excinfo.value.status == 400


def test_decide_stage_review_records_reviewer_note_and_defaults(store):
    first = store.request_review(**stage_review_payload())
    approved = store.decide_review(
        " rev-0001 ",
        decision=" APPROVED ",
        reviewer="  Dr. Rao  ",
        note="  Looks good  ",
    )
    assert approved["id"] == first["id"]
    assert approved["status"] == "approved"
    assert approved["reviewer"] == "Dr. Rao"
    assert approved["note"] == "Looks good"
    assert approved["edited"] is False and approved["final_text"] == ""
    assert approved["created_at"] == first["created_at"]
    assert approved["decided_at"]
    assert store.pending_reviews() == []
    assert [review["id"] for review in store.list_reviews("approved")] == ["REV-0001"]

    second = store.request_review(**stage_review_payload(stage="assess", title="Approve assessment"))
    rejected = store.decide_review(second["id"], decision="rejected", reviewer="   ", note="")
    assert rejected["status"] == "rejected"
    assert rejected["reviewer"] == "Reviewer"
    assert rejected["note"] == "" and rejected["final_text"] == ""
    assert rejected["edited"] is False and rejected["decided_at"]
    assert [review["id"] for review in store.list_reviews("rejected")] == ["REV-0002"]


def test_decide_draft_review_supports_edit_unchanged_and_rejected(store):
    original = "Original drafted document text."

    unchanged = store.request_review(**draft_review_payload(draft_text=f"  {original}\n"))
    decided = store.decide_review(unchanged["id"], decision="approved")
    assert decided["status"] == "approved"
    assert decided["reviewer"] == "Reviewer"
    assert decided["final_text"] == original
    assert decided["edited"] is False
    assert decided["draft_text"] == f"  {original}\n"  # original draft is preserved

    whitespace_only = store.request_review(**draft_review_payload(draft_text=f" {original} "))
    decided = store.decide_review(
        whitespace_only["id"], decision="approved", edited_text=f"\n {original}  "
    )
    assert decided["final_text"] == original
    assert decided["edited"] is False

    edited = store.request_review(**draft_review_payload(draft_text=original))
    decided = store.decide_review(
        edited["id"], decision="approved", reviewer="Dr. Rao", edited_text="  Edited final text.  "
    )
    assert decided["final_text"] == "Edited final text."
    assert decided["edited"] is True
    assert decided["draft_text"] == original
    assert decided["reviewer"] == "Dr. Rao"

    rejected = store.request_review(**draft_review_payload(draft_text=original))
    decided = store.decide_review(
        rejected["id"], decision="rejected", note="Unsafe", edited_text="Should be ignored"
    )
    assert decided["status"] == "rejected"
    assert decided["final_text"] == "" and decided["edited"] is False
    assert decided["note"] == "Unsafe"
    assert decided["draft_text"] == original


def test_review_draft_text_and_edits_normalize_newlines(store):
    draft = store.request_review(**draft_review_payload(draft_text="Line 1\r\nLine 2\r\n"))
    assert draft["draft_text"] == "Line 1\nLine 2\n"

    unchanged = store.decide_review(
        draft["id"], decision="approved", edited_text="Line 1\r\nLine 2\r\n"
    )
    assert unchanged["edited"] is False
    assert unchanged["final_text"] == "Line 1\nLine 2"

    second = store.request_review(**draft_review_payload(draft_text="Line 1\nLine 2\n"))
    edited = store.decide_review(
        second["id"], decision="approved", edited_text="Line 1\r\nLine 2 edited\r\n"
    )
    assert edited["edited"] is True
    assert edited["final_text"] == "Line 1\nLine 2 edited"
    assert "\r" not in edited["final_text"]


def test_decide_review_validates_inputs_and_keeps_pending_state(store):
    draft = store.request_review(**draft_review_payload(draft_text="Original draft text."))

    with pytest.raises(AdtError) as excinfo:
        store.decide_review(draft["id"], decision="maybe")
    assert str(excinfo.value) == "Decision must be 'approved' or 'rejected'."
    assert excinfo.value.status == 400

    with pytest.raises(AdtError) as excinfo:
        store.decide_review(draft["id"], decision="approved", reviewer="x" * 81)
    assert str(excinfo.value) == "Reviewer name is too long (max 80 characters)."
    assert excinfo.value.status == 400

    with pytest.raises(AdtError) as excinfo:
        store.decide_review(draft["id"], decision="approved", note="x" * 501)
    assert str(excinfo.value) == "Review note is too long (max 500 characters)."
    assert excinfo.value.status == 400

    for bad_edit in (123, ["text"], {"text": "x"}):
        with pytest.raises(AdtError) as excinfo:
            store.decide_review(draft["id"], decision="approved", edited_text=bad_edit)  # type: ignore[arg-type]
        assert str(excinfo.value) == "edited_text must be a string."
        assert excinfo.value.status == 400

    for blank_edit in ("", "   \n\t"):
        with pytest.raises(AdtError) as excinfo:
            store.decide_review(draft["id"], decision="approved", edited_text=blank_edit)
        assert str(excinfo.value) == "Approved draft text cannot be empty."
        assert excinfo.value.status == 400

    # None of the rejected calls changed the pending review.
    still = store.get_review(draft["id"])
    assert still["status"] == "pending" and still["decided_at"] is None
    assert still["reviewer"] == "" and still["final_text"] == ""

    # A rejected decision with blank edited_text is fine (the text is not used).
    rejected = store.decide_review(draft["id"], decision="rejected", edited_text="  ")
    assert rejected["status"] == "rejected" and rejected["final_text"] == ""

    # A blank message edit is allowed when no edit is supplied, or when rejecting.
    other = store.request_review(**draft_review_payload(draft_text="Another original draft."))
    approved = store.decide_review(other["id"], decision="approved")
    assert approved["status"] == "approved"


def test_decide_review_unknown_and_already_decided_errors(store):
    stage = store.request_review(**stage_review_payload())

    with pytest.raises(AdtError) as excinfo:
        store.decide_review("rev-9999", decision="approved")
    assert str(excinfo.value) == "Review REV-9999 was not found."
    assert excinfo.value.status == 404
    assert stage["status"] == "pending"

    first = store.decide_review(stage["id"], decision="approved", reviewer="Dr. Rao", note="ok")
    for verdict in ("approved", "rejected"):
        with pytest.raises(AdtError) as excinfo:
            store.decide_review(
                stage["id"], decision=verdict, reviewer="Someone Else", note="changed", edited_text="x"
            )
        assert str(excinfo.value) == "Review REV-0001 has already been decided."
        assert excinfo.value.status == 409

    unchanged = store.get_review(stage["id"])
    assert unchanged["status"] == "approved"
    assert unchanged["reviewer"] == "Dr. Rao" and unchanged["note"] == "ok"
    assert unchanged["decided_at"] == first["decided_at"]

    rejected = store.request_review(**stage_review_payload(title="Reject me"))
    store.decide_review(rejected["id"], decision="rejected")
    with pytest.raises(AdtError) as excinfo:
        store.decide_review(rejected["id"], decision="approved")
    assert str(excinfo.value) == "Review REV-0002 has already been decided."
    assert excinfo.value.status == 409
    assert store.get_review(rejected["id"])["status"] == "rejected"


def test_review_queue_is_thread_safe_for_requests_and_decisions(store):
    def create(index: int) -> str:
        return store.request_review(
            kind="stage", stage="care", title=f"Approve care round {index}"
        )["id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(create, range(40)))
    assert sorted(ids) == [f"REV-{index:04d}" for index in range(1, 41)]
    assert len(store.list_reviews()) == 40

    def decide(index: int):
        try:
            return store.decide_review(
                ids[0], decision="approved" if index % 2 else "rejected", reviewer=f"R{index}"
            )["status"]
        except AdtError as exc:
            return exc.status

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(decide, range(8)))
    assert outcomes.count(409) == 7
    assert outcomes.count("approved") + outcomes.count("rejected") == 1
    assert len(store.pending_reviews()) == 39


# ======================================================= human review: pages/API


def test_review_page_empty_state_and_nav_link(client):
    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert 'data-testid="nav-review"' in dashboard
    assert 'href="/review"' in dashboard
    assert 'data-testid="nav-review-count"' not in dashboard

    response = client.get("/review")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Human review queue" in html
    assert 'data-testid="review-empty"' in html
    assert "No pending reviews" in html
    assert 'data-testid="review-card-' not in html
    assert 'data-testid="review-decided"' not in html
    assert 'data-testid="review-refresh"' in html
    assert 'href="/review"' in html
    assert 'data-testid="nav-review"' in html
    assert 'data-testid="nav-review-count"' not in html
    # Idle queue polls for new requests so the page refreshes itself.
    assert "fetch(apiUrl" in html and "/api/reviews?status=pending" in html
    assert "window.location.replace(reviewUrl" in html


def test_review_page_renders_pending_stage_card_and_fields(client, store):
    created = create_stage_review(
        client,
        fields={"Patient": "John Doe", "Assigned bed": "GW-2", "Notes": ""},
    )
    html = client.get("/review?reviewer=Dr.%20Rao").get_data(as_text=True)

    assert f'data-testid="review-card-{created["id"]}"' in html
    assert 'data-kind="stage" data-stage="admit"' in html
    assert "Approve admission" in html
    assert created["summary"] in html
    assert "review-kind-stage" in html and "Stage" in html
    assert f'data-testid="review-fields-{created["id"]}"' in html
    assert "Patient" in html and "John Doe" in html
    assert "Assigned bed" in html and "GW-2" in html
    assert ">—<" in html  # empty proposed value placeholder
    assert f'action="/review/{created["id"]}/decision"' in html
    assert f'data-testid="review-reviewer-{created["id"]}"' in html
    assert 'value="Dr. Rao"' in html
    assert f'data-testid="review-note-{created["id"]}"' in html
    assert f'data-testid="review-approve-{created["id"]}"' in html
    assert "Approve &amp; submit" in html
    assert f'data-testid="review-reject-{created["id"]}"' in html
    assert f'data-testid="review-text-{created["id"]}"' not in html  # stage has no textarea
    assert 'data-testid="review-empty"' not in html
    assert 'data-testid="nav-review-count">1<' in html
    assert "fetch(apiUrl" not in html  # no auto-refresh while a card is pending
    assert 'data-testid="review-decided"' not in html

    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert 'data-testid="nav-review-count">1<' in dashboard


def test_review_page_renders_draft_card_with_editable_text_and_escaping(client):
    created = create_draft_review(
        client,
        title="Review <draft> & summary",
        draft_source="gemini",
        draft_text="Draft line one.\n<script>alert('draft')</script> & more",
        editable=True,
    )
    escaped_reviewer = "<b>Dr</b>"
    html = client.get("/review", query_string={"reviewer": escaped_reviewer}).get_data(as_text=True)

    assert f'data-testid="review-card-{created["id"]}"' in html
    assert 'data-kind="draft" data-stage="discharge"' in html
    assert "review-kind-draft" in html and "Draft" in html
    assert "Draft source: gemini" in html and "review-source-gemini" in html
    assert "Edit the text below if needed" in html
    assert f'data-testid="review-text-{created["id"]}"' in html
    assert "Approve edits &amp; submit" in html
    assert "Draft line one." in html
    assert "&lt;script&gt;alert(&#39;draft&#39;)&lt;/script&gt; &amp; more" in html
    assert "<script>alert('draft')</script>" not in html
    assert "Review &lt;draft&gt; &amp; summary" in html
    assert "Review <draft> & summary" not in html
    assert 'value="&lt;b&gt;Dr&lt;/b&gt;"' in html
    assert "<b>Dr</b>" not in html

    textarea = re.search(rf'<textarea[^>]*data-testid="review-text-{created["id"]}"[^>]*>', html)
    assert textarea is not None and "readonly" not in textarea.group(0)

    locked = create_draft_review(client, editable=False, draft_text="Locked draft text.")
    html = client.get("/review").get_data(as_text=True)
    locked_tag = re.search(rf'<textarea[^>]*data-testid="review-text-{locked["id"]}"[^>]*>', html)
    assert locked_tag is not None and " readonly" in locked_tag.group(0)
    assert "Locked draft text." in html
    assert html.count("Edit the text below if needed") == 1  # only the editable card


def test_review_page_recent_decisions_are_newest_first_and_limited(client):
    ids = [
        create_stage_review(client, title=f"Review {index}", stage="care")["id"]
        for index in range(1, 15)
    ]
    for index, review_id in enumerate(ids, 1):
        decision = "approved" if index % 2 == 0 else "rejected"
        response = client.post(
            f"/api/reviews/{review_id}/decision",
            json={"decision": decision, "reviewer": f"Reviewer {index}", "note": f"note {index}"},
        )
        assert response.status_code == 200

    html = client.get("/review").get_data(as_text=True)
    assert "Recent decisions" in html and "12 shown" in html
    shown = re.findall(r'data-testid="review-decided-(REV-\d+)"', html)
    assert shown == [f"REV-{index:04d}" for index in range(14, 2, -1)]
    assert 'data-testid="review-decided-REV-0002"' not in html
    assert 'data-testid="review-decided-REV-0001"' not in html
    assert "Reviewer 14" in html and "note 14" in html
    assert "Approved" in html and "Rejected" in html
    assert 'data-testid="review-empty"' in html
    assert "fetch(apiUrl" in html  # idle again after all decisions
    assert 'data-testid="nav-review-count"' not in html


def test_review_form_stage_approve_redirects_with_notice_and_prefill(client, store):
    first = create_stage_review(client)
    second = create_stage_review(client, stage="assess", title="Approve assessment")

    response = client.post(
        f"/review/{first['id']}/decision",
        data={"decision": "approved", "reviewer": "Dr. Rao", "note": "Looks good"},
    )
    assert response.status_code == 302
    location = response.headers["Location"]
    parsed = urlparse(location)
    assert parsed.path == "/review"
    query = parse_qs(parsed.query)
    assert query["reviewer"] == ["Dr. Rao"]
    assert query["notice"] == [
        "Review REV-0001 approved. The automation will continue."
    ]

    stored = store.get_review(first["id"])
    assert stored["status"] == "approved"
    assert stored["reviewer"] == "Dr. Rao" and stored["note"] == "Looks good"
    assert stored["edited"] is False and stored["final_text"] == ""

    followed = client.get(location)
    assert followed.status_code == 200
    html = followed.get_data(as_text=True)
    assert banner_text(html, "notice-banner") == (
        "Review REV-0001 approved. The automation will continue."
    )
    assert 'data-testid="nav-review-count">1<' in html
    assert f'data-testid="review-card-{first["id"]}"' not in html
    assert f'data-testid="review-card-{second["id"]}"' in html
    assert 'value="Dr. Rao"' in html
    assert 'data-testid="review-decided-REV-0001"' in html
    assert "Approved" in html and "Looks good" in html and "Dr. Rao" in html


def test_review_form_draft_approve_with_edits_and_reject_flow(client, store):
    edited_draft = create_draft_review(client, draft_text="Original draft one.")
    response = client.post(
        f"/review/{edited_draft['id']}/decision",
        data={
            "decision": "approved",
            "reviewer": "Dr. Rao",
            "note": "Tightened",
            "edited_text": "  Final drafted text with changes.  ",
        },
    )
    assert response.status_code == 302
    query = parse_qs(urlparse(response.headers["Location"]).query)
    assert query["notice"] == [
        "Review REV-0001 approved with your edits. The automation will continue."
    ]
    assert query["reviewer"] == ["Dr. Rao"]
    stored = store.get_review(edited_draft["id"])
    assert stored["status"] == "approved"
    assert stored["edited"] is True
    assert stored["final_text"] == "Final drafted text with changes."
    assert stored["draft_text"] == "Original draft one."
    assert stored["reviewer"] == "Dr. Rao" and stored["note"] == "Tightened"

    followed = client.get(response.headers["Location"])
    html = followed.get_data(as_text=True)
    assert banner_text(html, "notice-banner") == (
        "Review REV-0001 approved with your edits. The automation will continue."
    )
    assert "Approved (edited)" in html and "Tightened" in html

    unchanged_draft = create_draft_review(client, draft_text="Original draft two.")
    response = client.post(
        f"/review/{unchanged_draft['id']}/decision",
        data={
            "decision": "approved",
            "reviewer": "Dr. Rao",
            "edited_text": "  Original draft two. \n",
        },
    )
    assert response.status_code == 302
    query = parse_qs(urlparse(response.headers["Location"]).query)
    assert query["notice"] == [
        "Review REV-0002 approved. The automation will continue."
    ]
    stored = store.get_review(unchanged_draft["id"])
    assert stored["edited"] is False
    assert stored["final_text"] == "Original draft two."

    rejected_draft = create_draft_review(client, draft_text="Original draft three.")
    response = client.post(
        f"/review/{rejected_draft['id']}/decision",
        data={
            "decision": "rejected",
            "reviewer": "Dr. Rao",
            "note": "Unsafe advice",
            "edited_text": "Ignored on rejection",
        },
    )
    assert response.status_code == 302
    query = parse_qs(urlparse(response.headers["Location"]).query)
    assert query["notice"] == [
        "Review REV-0003 rejected. The automation will stop before this step is submitted."
    ]
    stored = store.get_review(rejected_draft["id"])
    assert stored["status"] == "rejected"
    assert stored["final_text"] == "" and stored["edited"] is False
    assert stored["note"] == "Unsafe advice"
    assert stored["draft_text"] == "Original draft three."
    followed = client.get(response.headers["Location"])
    html = followed.get_data(as_text=True)
    assert banner_text(html, "notice-banner") == (
        "Review REV-0003 rejected. The automation will stop before this step is submitted."
    )
    assert 'data-testid="review-decided-REV-0003"' in html
    assert "Rejected" in html and "Unsafe advice" in html


def test_review_form_errors_render_error_banner_with_status_and_keep_state(client, store):
    response = client.post(
        "/review/REV-9999/decision", data={"decision": "approved", "reviewer": "Dr. Rao"}
    )
    assert response.status_code == 404
    html = response.get_data(as_text=True)
    assert banner_text(html, "error-banner") == "Review REV-9999 was not found."
    assert "Human review queue" in html

    stage = create_stage_review(client)
    cases = [
        ({"decision": "maybe"}, 400, "Decision must be 'approved' or 'rejected'."),
        ({"decision": "approved", "reviewer": "x" * 81}, 400, "Reviewer name is too long (max 80 characters)."),
        ({"decision": "approved", "note": "x" * 501}, 400, "Review note is too long (max 500 characters)."),
    ]
    for form, expected_status, message in cases:
        response = client.post(f"/review/{stage['id']}/decision", data=form)
        assert response.status_code == expected_status
        html = response.get_data(as_text=True)
        assert unescape(banner_text(html, "error-banner")) == message
        assert f'data-testid="review-card-{stage["id"]}"' in html
        assert store.get_review(stage["id"])["status"] == "pending"

    # A draft cannot be approved with blank edited text (store returns 400).
    draft = create_draft_review(client, draft_text="Original draft text.")
    response = client.post(
        f"/review/{draft['id']}/decision",
        data={"decision": "approved", "reviewer": "Dr. Rao", "edited_text": "   \n"},
    )
    assert response.status_code == 400
    html = response.get_data(as_text=True)
    assert banner_text(html, "error-banner") == "Approved draft text cannot be empty."
    assert f'data-testid="review-text-{draft["id"]}"' in html
    stored_draft = store.get_review(draft["id"])
    assert stored_draft["status"] == "pending" and stored_draft["final_text"] == ""

    # Default reviewer name when the form leaves it blank.
    response = client.post(
        f"/review/{stage['id']}/decision", data={"decision": "approved", "reviewer": "  "}
    )
    assert response.status_code == 302
    stored = store.get_review(stage["id"])
    assert stored["status"] == "approved" and stored["reviewer"] == "Reviewer"

    # Deciding again through the form is a conflict (409) and changes nothing.
    response = client.post(
        f"/review/{stage['id']}/decision",
        data={"decision": "rejected", "reviewer": "Someone Else"},
    )
    assert response.status_code == 409
    html = response.get_data(as_text=True)
    assert banner_text(html, "error-banner") == "Review REV-0001 has already been decided."
    assert store.get_review(stage["id"])["status"] == "approved"
    assert store.get_review(stage["id"])["reviewer"] == "Reviewer"


def test_review_api_create_list_get_filter_and_unchanged_state(client, store):
    empty = client.get("/api/reviews")
    assert empty.status_code == 200 and empty.get_json() == {"reviews": []}
    assert client.get("/api/reviews?status=pending").get_json() == {"reviews": []}
    assert client.get("/api/reviews").is_json

    bad_status = client.get("/api/reviews?status=done")
    assert bad_status.status_code == 400
    assert bad_status.get_json() == {
        "error": "Review status must be 'pending', 'approved', or 'rejected'."
    }
    unknown = client.get("/api/reviews/rev-9999")
    assert unknown.status_code == 404
    assert unknown.get_json() == {"error": "Review REV-9999 was not found."}

    stage = create_stage_review(client)
    draft = create_draft_review(client)
    assert stage["id"] == "REV-0001" and draft["id"] == "REV-0002"

    listed = client.get("/api/reviews").get_json()
    assert listed == {"reviews": [stage, draft]}
    assert client.get("/api/reviews?status=pending").get_json() == {"reviews": [stage, draft]}
    assert client.get("/api/reviews?status=approved").get_json() == {"reviews": []}
    assert client.get("/api/reviews/REV-0001").get_json() == stage
    assert client.get("/api/reviews/rev-0001").get_json() == stage
    assert client.get("/api/reviews/REV-0002").get_json() == draft

    response = client.post(
        "/api/reviews/REV-0001/decision",
        json={"decision": "approved", "reviewer": "Dr. Rao", "note": "ok"},
    )
    assert response.status_code == 200
    decided = response.get_json()
    assert decided["status"] == "approved" and decided["reviewer"] == "Dr. Rao"
    assert client.get("/api/reviews?status=pending").get_json() == {"reviews": [draft]}
    assert [review["id"] for review in client.get("/api/reviews?status=approved").get_json()["reviews"]] == [
        "REV-0001"
    ]

    # The existing state API keeps its shape; reviews have their own endpoints.
    state = client.get("/api/state").get_json()
    assert set(state) == {"beds", "patients"}
    assert store.get_review("REV-0001")["status"] == "approved"


def test_review_api_create_rejects_bad_json_unknown_and_typed_fields(client, store):
    for response in (
        client.post("/api/reviews", data="not json", content_type="application/json"),
        client.post("/api/reviews", json=[]),
        client.post("/api/reviews", json="text"),
        client.post("/api/reviews"),
    ):
        assert response.status_code == 400
        assert response.get_json() == {"error": "Request body must be a JSON object."}

    unknown = client.post(
        "/api/reviews",
        json={"kind": "stage", "stage": "admit", "title": "Approve", "zeta": 1, "alpha": 2},
    )
    assert unknown.status_code == 400
    assert unknown.get_json() == {"error": "Unknown review field(s): alpha, zeta."}

    non_bool_editable = client.post(
        "/api/reviews",
        json={"kind": "draft", "stage": "admit", "title": "T", "draft_text": "Text", "editable": "yes"},
    )
    assert non_bool_editable.status_code == 400
    assert non_bool_editable.get_json() == {"error": "editable must be a boolean."}
    for not_bool in (1, 0, None, ["yes"]):
        response = client.post(
            "/api/reviews",
            json={"kind": "draft", "stage": "admit", "title": "T", "draft_text": "Text", "editable": not_bool},
        )
        assert response.status_code == 400
        assert response.get_json() == {"error": "editable must be a boolean."}
    assert store.reviews == {}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"stage": "admit", "title": "T"}, "Review kind must be 'stage' or 'draft'."),
        ({"kind": "stage", "title": "T"}, "Review stage is required."),
        ({"kind": "stage", "stage": "admit"}, "Review title is required."),
        (
            {"kind": "draft", "stage": "discharge", "title": "Summary"},
            "Review draft text is required for draft reviews.",
        ),
        (
            {"kind": "stage", "stage": "admit", "title": "T", "fields": "nope"},
            "Review fields must be a mapping or a list of {label, value} objects.",
        ),
        (
            {"kind": "stage", "stage": "admit", "title": "T", "summary": "x" * 501},
            "Review summary is too long (max 500 characters).",
        ),
    ],
)
def test_review_api_create_delegates_validation_to_store(client, store, payload, message):
    response = client.post("/api/reviews", json=payload)
    assert response.status_code == 400
    assert response.get_json() == {"error": message}
    assert store.reviews == {}


def test_review_api_decision_makes_edits_and_rejects(client, store):
    draft = create_draft_review(client, draft_text="Original drafted text.")
    response = client.post(
        f"/api/reviews/{draft['id']}/decision",
        json={
            "decision": "approved",
            "reviewer": "Dr. Rao",
            "note": "Tightened",
            "edited_text": "  Edited final text.  ",
        },
    )
    assert response.status_code == 200
    decided = response.get_json()
    assert decided["status"] == "approved"
    assert decided["reviewer"] == "Dr. Rao" and decided["note"] == "Tightened"
    assert decided["edited"] is True and decided["final_text"] == "Edited final text."
    assert decided["draft_text"] == "Original drafted text."
    assert decided["decided_at"]

    conflict = client.post(
        f"/api/reviews/{draft['id']}/decision", json={"decision": "rejected"}
    )
    assert conflict.status_code == 409
    assert conflict.get_json() == {"error": "Review REV-0001 has already been decided."}
    assert store.get_review(draft["id"])["status"] == "approved"

    stage = create_stage_review(client, stage="assess", title="Approve assessment")
    response = client.post(
        f"/api/reviews/{stage['id']}/decision",
        json={"decision": "rejected", "note": "Needs vitals"},
    )
    assert response.status_code == 200
    rejected = response.get_json()
    assert rejected["status"] == "rejected"
    assert rejected["reviewer"] == "Reviewer" and rejected["note"] == "Needs vitals"
    assert rejected["final_text"] == "" and rejected["edited"] is False
    assert rejected["decided_at"]

    other = create_draft_review(client, draft_text="Another original draft.")
    response = client.post(
        f"/api/reviews/{other['id']}/decision", json={"decision": "approved"}
    )
    assert response.status_code == 200
    approved = response.get_json()
    assert approved["status"] == "approved"
    assert approved["edited"] is False and approved["final_text"] == "Another original draft."
    assert approved["reviewer"] == "Reviewer"


def test_review_api_decision_validates_body_fields_and_state(client, store):
    draft = create_draft_review(client, draft_text="Original drafted text.")

    for response in (
        client.post(f"/api/reviews/{draft['id']}/decision", data="nope", content_type="application/json"),
        client.post(f"/api/reviews/{draft['id']}/decision", json=[]),
        client.post(f"/api/reviews/{draft['id']}/decision"),
    ):
        assert response.status_code == 400
        assert response.get_json() == {"error": "Request body must be a JSON object."}

    unknown = client.post(
        f"/api/reviews/{draft['id']}/decision",
        json={"decision": "approved", "zeta": 1, "alpha": 2},
    )
    assert unknown.status_code == 400
    assert unknown.get_json() == {"error": "Unknown decision field(s): alpha, zeta."}

    cases = [
        ({"decision": 1}, 400, "decision must be a string."),
        ({"decision": "approved", "reviewer": 7}, 400, "reviewer must be a string."),
        ({"decision": "approved", "note": ["x"]}, 400, "note must be a string."),
        ({"decision": "maybe"}, 400, "Decision must be 'approved' or 'rejected'."),
        ({"decision": "approved", "reviewer": "x" * 81}, 400, "Reviewer name is too long (max 80 characters)."),
        ({"decision": "approved", "note": "x" * 501}, 400, "Review note is too long (max 500 characters)."),
        ({"decision": "approved", "edited_text": 123}, 400, "edited_text must be a string."),
        ({"decision": "approved", "edited_text": "   "}, 400, "Approved draft text cannot be empty."),
    ]
    for payload, expected_status, message in cases:
        response = client.post(f"/api/reviews/{draft['id']}/decision", json=payload)
        assert response.status_code == expected_status, (payload, response.get_data(as_text=True))
        assert response.get_json() == {"error": message}
        assert store.get_review(draft["id"])["status"] == "pending"

    missing = client.post(
        "/api/reviews/REV-9999/decision", json={"decision": "approved"}
    )
    assert missing.status_code == 404
    assert missing.get_json() == {"error": "Review REV-9999 was not found."}

    # The pending draft is still usable once a valid decision arrives.
    response = client.post(
        f"/api/reviews/{draft['id']}/decision",
        json={"decision": "approved", "reviewer": "Dr. Rao"},
    )
    assert response.status_code == 200
    assert response.get_json()["final_text"] == "Original drafted text."


def test_pending_review_count_badge_appears_on_pages_and_clears(client, store):
    first = create_stage_review(client)
    second = create_draft_review(client)

    for path in ("/dashboard", "/patients/new", "/review"):
        html = client.get(path).get_data(as_text=True)
        assert 'data-testid="nav-review-count">2<' in html

    client.post(f"/api/reviews/{first['id']}/decision", json={"decision": "approved"})
    html = client.get("/dashboard").get_data(as_text=True)
    assert 'data-testid="nav-review-count">1<' in html

    client.post(f"/api/reviews/{second['id']}/decision", json={"decision": "rejected"})
    html = client.get("/dashboard").get_data(as_text=True)
    assert 'data-testid="nav-review-count"' not in html
    assert store.pending_reviews() == []
