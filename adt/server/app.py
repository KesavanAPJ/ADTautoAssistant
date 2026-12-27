"""Flask demo ADT web app — the Playwright automation target."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

from adt.models import (
    DEPARTMENTS,
    SEX_OPTIONS,
    STATUS_HINTS,
    STATUS_LABELS,
    AdtError,
)
from adt.server.store import Store

ASSESSMENT_FIELDS = (
    "temperature_c", "heart_rate", "respiratory_rate", "bp_systolic",
    "bp_diastolic", "spo2", "history", "exam", "home_medications",
)
CARE_FIELDS = ("note", "orders", "medications_administered", "diagnostics")
TRANSFER_FIELDS = ("to_bed", "reason", "handoff_note")
DISCHARGE_FIELDS = ("summary", "follow_up", "education_note", "documentation_source")


def create_app(store: Store | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.json.sort_keys = False
    store = store or Store()
    app.extensions["adt_store"] = store

    @app.context_processor
    def inject_helpers() -> dict[str, Any]:
        def fmt_time(value: str | None) -> str:
            if not value:
                return ""
            try:
                return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M")
            except ValueError:
                return value

        return {
            "status_label": STATUS_LABELS,
            "status_hint": STATUS_HINTS,
            "sex_options": SEX_OPTIONS,
            "fmt_time": fmt_time,
            "pending_review_count": len(store.pending_reviews()),
        }

    def _get_or_404(reg: str):
        try:
            return store.get_patient(reg)
        except AdtError as exc:
            abort(exc.status)

    # ------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return redirect(url_for("dashboard"))

    @app.get("/dashboard")
    def dashboard():
        return render_template(
            "dashboard.html",
            beds=store.list_beds(),
            departments=DEPARTMENTS,
            stats=store.stats(),
            patients=list(store.patients.values()),
            notice=request.args.get("notice", ""),
        )

    @app.route("/patients/new", methods=["GET", "POST"])
    def new_patient():
        form: dict[str, Any] = {"sex": "Male"}
        if request.method == "POST":
            fields = (
                "first_name", "last_name", "dob", "sex", "mrn", "phone", "address",
                "insurance_provider", "policy_number", "bed", "admitting_physician",
                "admission_reason",
            )
            form = {key: request.form.get(key, "") for key in fields}
            form["consent"] = request.form.get("consent") == "on"
            try:
                patient = store.admit(form)
            except AdtError as exc:
                return (
                    render_template(
                        "admission.html",
                        form=form,
                        available_beds=store.available_beds(),
                        error=str(exc),
                        notice="",
                    ),
                    exc.status,
                )
            return redirect(
                url_for(
                    "patient_chart",
                    reg=patient.registration_number,
                    notice=f"Patient admitted. Registration number {patient.registration_number}.",
                )
            )
        return render_template(
            "admission.html",
            form=form,
            available_beds=store.available_beds(),
            error=None,
            notice="",
        )

    @app.get("/patients/<reg>")
    def patient_chart(reg: str):
        patient = _get_or_404(reg)
        return render_template(
            "chart.html", p=patient, notice=request.args.get("notice", ""), error=None
        )

    @app.route("/patients/<reg>/assessment", methods=["GET", "POST"])
    def assessment(reg: str):
        patient = _get_or_404(reg)
        if request.method == "POST":
            form = {key: request.form.get(key, "") for key in ASSESSMENT_FIELDS}
            try:
                store.record_assessment(reg, form)
            except AdtError as exc:
                return (
                    render_template("assessment.html", p=patient, form=form, error=str(exc), notice=""),
                    exc.status,
                )
            return redirect(
                url_for("patient_chart", reg=reg, notice="Clinical assessment recorded.")
            )
        form: dict[str, Any] = {}
        if patient.assessment:
            form = {
                key: ("" if patient.assessment.get(key) is None else str(patient.assessment[key]))
                for key in ASSESSMENT_FIELDS
            }
        return render_template("assessment.html", p=patient, form=form, error=None, notice="")

    @app.route("/patients/<reg>/care", methods=["GET", "POST"])
    def care(reg: str):
        patient = _get_or_404(reg)
        if request.method == "POST":
            form = {key: request.form.get(key, "") for key in CARE_FIELDS}
            try:
                store.record_care(reg, form)
            except AdtError as exc:
                return (
                    render_template("care.html", p=patient, form=form, error=str(exc), notice=""),
                    exc.status,
                )
            return redirect(
                url_for("patient_chart", reg=reg, notice="Inpatient care round recorded.")
            )
        return render_template("care.html", p=patient, form={}, error=None, notice="")

    @app.route("/patients/<reg>/transfer", methods=["GET", "POST"])
    def transfer(reg: str):
        patient = _get_or_404(reg)
        if request.method == "POST":
            form = {key: request.form.get(key, "") for key in TRANSFER_FIELDS}
            try:
                store.transfer(reg, form)
            except AdtError as exc:
                return (
                    render_template(
                        "transfer.html",
                        p=patient,
                        form=form,
                        available_beds=store.available_beds(),
                        error=str(exc),
                        notice="",
                    ),
                    exc.status,
                )
            return redirect(
                url_for("patient_chart", reg=reg, notice="Patient transferred and handoff recorded.")
            )
        return render_template(
            "transfer.html",
            p=patient,
            form={},
            available_beds=store.available_beds(),
            error=None,
            notice="",
        )

    @app.route("/patients/<reg>/discharge", methods=["GET", "POST"])
    def discharge(reg: str):
        patient = _get_or_404(reg)
        if request.method == "POST":
            form = {key: request.form.get(key, "") for key in DISCHARGE_FIELDS}
            form["clinically_ready"] = request.form.get("clinically_ready") == "on"
            form["billing_cleared"] = request.form.get("billing_cleared") == "on"
            try:
                store.discharge(reg, form)
            except AdtError as exc:
                return (
                    render_template("discharge.html", p=patient, form=form, error=str(exc), notice=""),
                    exc.status,
                )
            return redirect(
                url_for("patient_chart", reg=reg, notice="Patient discharged. Bed released.")
            )
        if patient.status == "discharged":
            return redirect(
                url_for("patient_chart", reg=reg, notice="This patient has already been discharged.")
            )
        warning = None
        if patient.assessment is None:
            warning = "The initial clinical assessment is still pending; discharge will be rejected until it is recorded."
        return render_template(
            "discharge.html",
            p=patient,
            form={"documentation_source": "manual"},
            error=None,
            notice="",
            warning=warning,
        )

    # ------------------------------------------------------------ human review
    def _render_review_page(
        *,
        notice: str = "",
        error: str = "",
        reviewer: str = "",
        status: int = 200,
    ):
        reviews = store.list_reviews()
        pending = [review for review in reviews if review["status"] == "pending"]
        decided = [review for review in reversed(reviews) if review["status"] != "pending"][:12]
        return (
            render_template(
                "review.html",
                pending=pending,
                decided=decided,
                notice=notice,
                error=error,
                reviewer=reviewer,
                auto_refresh=not pending,
            ),
            status,
        )

    @app.get("/review")
    def review_queue():
        return _render_review_page(
            notice=(request.args.get("notice") or "").strip(),
            error=(request.args.get("error") or "").strip(),
            reviewer=(request.args.get("reviewer") or "").strip()[:80],
        )

    @app.post("/review/<review_id>/decision")
    def review_decision(review_id: str):
        reviewer_value = (request.form.get("reviewer") or "").strip()
        kwargs: dict[str, Any] = {
            "decision": request.form.get("decision", ""),
            "reviewer": reviewer_value,
            "note": request.form.get("note", ""),
        }
        if "edited_text" in request.form:
            kwargs["edited_text"] = request.form.get("edited_text", "")
        try:
            review = store.decide_review(review_id, **kwargs)
        except AdtError as exc:
            return _render_review_page(
                error=str(exc), reviewer=reviewer_value[:80], status=exc.status
            )
        if review["status"] == "approved":
            notice = (
                f"Review {review['id']} approved"
                + (" with your edits" if review["edited"] else "")
                + ". The automation will continue."
            )
        else:
            notice = (
                f"Review {review['id']} rejected. "
                "The automation will stop before this step is submitted."
            )
        return redirect(url_for("review_queue", notice=notice, reviewer=reviewer_value[:80]))

    # ------------------------------------------------------------ JSON API
    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/api/reviews")
    def api_reviews():
        try:
            reviews = store.list_reviews(request.args.get("status"))
        except AdtError as exc:
            return jsonify({"error": str(exc)}), exc.status
        return jsonify({"reviews": reviews})

    @app.post("/api/reviews")
    def api_create_review():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        allowed = {
            "kind", "stage", "title", "summary", "fields",
            "draft_name", "draft_source", "draft_text", "editable",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            return jsonify({"error": f"Unknown review field(s): {', '.join(unknown)}."}), 400
        if "editable" in payload and not isinstance(payload["editable"], bool):
            return jsonify({"error": "editable must be a boolean."}), 400
        try:
            review = store.request_review(
                kind=payload.get("kind", ""),
                stage=payload.get("stage", ""),
                title=payload.get("title", ""),
                summary=payload.get("summary", ""),
                fields=payload.get("fields"),
                draft_name=payload.get("draft_name", ""),
                draft_source=payload.get("draft_source", ""),
                draft_text=payload.get("draft_text", ""),
                editable=bool(payload.get("editable", False)),
            )
        except AdtError as exc:
            return jsonify({"error": str(exc)}), exc.status
        return jsonify(review), 201

    @app.get("/api/reviews/<review_id>")
    def api_review(review_id: str):
        try:
            review = store.get_review(review_id)
        except AdtError as exc:
            return jsonify({"error": str(exc)}), exc.status
        return jsonify(review)

    @app.post("/api/reviews/<review_id>/decision")
    def api_decide_review(review_id: str):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        allowed = {"decision", "reviewer", "note", "edited_text"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            return jsonify({"error": f"Unknown decision field(s): {', '.join(unknown)}."}), 400
        for key in ("decision", "reviewer", "note"):
            if key in payload and payload[key] is not None and not isinstance(payload[key], str):
                return jsonify({"error": f"{key} must be a string."}), 400
        try:
            review = store.decide_review(
                review_id,
                decision=payload.get("decision", ""),
                reviewer=payload.get("reviewer") or "",
                note=payload.get("note") or "",
                edited_text=payload.get("edited_text") if "edited_text" in payload else None,
            )
        except AdtError as exc:
            return jsonify({"error": str(exc)}), exc.status
        return jsonify(review)

    @app.get("/api/beds")
    def api_beds():
        return jsonify({"beds": store.list_beds()})

    @app.get("/api/patients/<reg>")
    def api_patient(reg: str):
        try:
            patient = store.get_patient(reg)
        except AdtError as exc:
            return jsonify({"error": str(exc)}), exc.status
        return jsonify(patient.to_dict())

    @app.get("/api/state")
    def api_state():
        return jsonify(store.snapshot())

    @app.errorhandler(404)
    def not_found(_error):
        return (
            render_template(
                "error.html", code=404, message="Page not found.", notice="", error=None
            ),
            404,
        )

    return app


def main() -> None:
    import os

    port = int(os.environ.get("ADT_DEMO_PORT", "4310"))
    create_app().run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
