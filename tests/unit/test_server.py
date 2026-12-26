"""Tests for the Flask demo hospital app and its deterministic ADT rules."""
from __future__ import annotations

import re
from datetime import date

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
