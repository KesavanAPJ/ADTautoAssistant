"""Draft clinical documents strictly from recorded chart facts.

Gemini may phrase the documents when available, but it receives only the facts
already recorded in the chart (plus planned transfer/discharge details from the
scenario) and its output is rejected if it looks fenced or violates the length
bounds. Every function has a deterministic fact-only template fallback.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from adt.llm.gemini import GeminiClient

SUMMARY_RANGE = (80, 4000)
EDUCATION_RANGE = (40, 2000)
HANDOFF_RANGE = (60, 3000)

_SUMMARY_TOKENS = 800
_EDUCATION_TOKENS = 450
_HANDOFF_TOKENS = 600


@dataclass
class Draft:
    """A generated document and where its wording came from."""

    text: str
    source: str  # "gemini" or "template"


def _as_chart(patient: Any) -> dict[str, Any]:
    if isinstance(patient, Mapping):
        return dict(patient)
    to_dict = getattr(patient, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, dict):
            return result
    if hasattr(patient, "__dict__"):
        return dict(vars(patient))
    raise TypeError("patient must be a PatientRecord or a mapping")


def _s(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _full_name(chart: Mapping[str, Any]) -> str:
    name = _s(chart.get("full_name"))
    if name:
        return name
    first = _s(chart.get("first_name"))
    last = _s(chart.get("last_name"))
    return f"{first} {last}".strip() or "the patient"


def _vitals_sentence(assessment: Mapping[str, Any] | None) -> str:
    if not isinstance(assessment, Mapping) or not assessment:
        return "No baseline assessment is recorded in the chart."
    bits = []
    if assessment.get("temperature_c") is not None:
        bits.append(f"temperature {assessment.get('temperature_c')} C")
    if assessment.get("heart_rate") is not None:
        bits.append(f"heart rate {assessment.get('heart_rate')} bpm")
    if assessment.get("respiratory_rate") is not None:
        bits.append(f"respiratory rate {assessment.get('respiratory_rate')}/min")
    if assessment.get("bp_systolic") is not None and assessment.get("bp_diastolic") is not None:
        bits.append(
            f"blood pressure {assessment.get('bp_systolic')}/{assessment.get('bp_diastolic')} mmHg"
        )
    if assessment.get("spo2") is not None:
        bits.append(f"SpO2 {assessment.get('spo2')}%")
    return "Baseline vital signs: " + ", ".join(bits) + "." if bits else "No vital signs are recorded."


def _care_round_text(rounds: Any, index: int) -> str:
    if not isinstance(rounds, Mapping):
        return ""
    parts = [f"Care round {index}:"]
    for label, key in (
        ("Note", "note"),
        ("Orders", "orders"),
        ("Medications administered", "medications_administered"),
        ("Diagnostics", "diagnostics"),
    ):
        value = _s(rounds.get(key))
        if value:
            parts.append(f"{label}: {value}")
    return " ".join(parts)


def _transfer_text(transfer: Mapping[str, Any], index: int) -> str:
    from_dept = _s(transfer.get("from_department"))
    from_bed = _s(transfer.get("from_bed"))
    to_dept = _s(transfer.get("to_department"))
    to_bed = _s(transfer.get("to_bed"))
    origin = " ".join(part for part in (from_dept, from_bed) if part) or "previous location"
    destination = " ".join(part for part in (to_dept, to_bed) if part) or "receiving unit"
    parts = [f"Transfer {index}: from {origin} to {destination}."]
    reason = _s(transfer.get("reason"))
    if reason:
        parts.append(f"Reason: {reason}")
    handoff = _s(transfer.get("handoff_note"))
    if handoff:
        parts.append(f"Handoff note: {handoff}")
    return " ".join(parts)


def _fit(text: str, min_len: int, max_len: int, filler: str) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) > max_len:
        cut = cleaned[: max_len - 1].rstrip()
        if cut and cut[-1] not in ".!?":
            cut = cut.rstrip(",;: ") + "."
        cleaned = cut[:max_len]
    while len(cleaned) < min_len:
        addition = f" {filler}" if cleaned else filler
        if len(cleaned) + len(addition) > max_len:
            cleaned = (cleaned + " " + filler)[:max_len].rstrip()
            break
        cleaned += addition
    return cleaned


# ------------------------------------------------------------------- templates
def _summary_template(chart: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    name = _full_name(chart)
    mrn = _s(chart.get("mrn")) or "not recorded"
    reg = _s(chart.get("registration_number")) or "not recorded"
    parts: list[str] = [f"Discharge summary for {name} (MRN {mrn}; registration {reg})."]

    admitted_at = _s(chart.get("admitted_at"))
    department = _s(chart.get("department"))
    bed = _s(chart.get("bed"))
    physician = _s(chart.get("admitting_physician"))
    reason = _s(chart.get("admission_reason"))
    admission_bits = []
    if admitted_at:
        admission_bits.append(f"admitted {admitted_at}")
    if department or bed:
        admission_bits.append("to " + " ".join(x for x in (department, f"bed {bed}" if bed else "") if x))
    if physician:
        admission_bits.append(f"under {physician}")
    first = "Admission: " + " ".join(admission_bits) + "." if admission_bits else ""
    if reason:
        first = (first + f" Reason for admission: {reason}.").strip()
    if first:
        parts.append(first)

    assessment = chart.get("assessment")
    parts.append(_vitals_sentence(assessment if isinstance(assessment, Mapping) else None))
    if isinstance(assessment, Mapping):
        for label, key in (
            ("Medical history", "history"),
            ("Physical examination", "exam"),
            ("Home medications", "home_medications"),
        ):
            value = _s(assessment.get(key))
            if value:
                parts.append(f"{label}: {value}")

    rounds = chart.get("care_rounds") or []
    if isinstance(rounds, list):
        for i, item in enumerate(rounds, 1):
            if isinstance(item, Mapping):
                text = _care_round_text(item, i)
                if text:
                    parts.append(text)

    transfers = chart.get("transfers") or []
    if isinstance(transfers, list):
        for i, item in enumerate(transfers, 1):
            if isinstance(item, Mapping):
                parts.append(_transfer_text(item, i))

    parts.append("Disposition: clinically ready for discharge; billing and insurance cleared.")
    follow_up = _s(context.get("follow_up"))
    if follow_up:
        parts.append(f"Follow-up plan: {follow_up}")
    topics = _s(context.get("education_topics"))
    if topics:
        parts.append(f"Patient education topics: {topics}")
    return _fit(
        " ".join(parts),
        SUMMARY_RANGE[0],
        SUMMARY_RANGE[1],
        "All details are recorded in the inpatient chart.",
    )


def _education_template(chart: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    name = _full_name(chart)
    topics = _s(context.get("education_topics"))
    follow_up = _s(context.get("follow_up"))
    parts = [f"Going home: instructions for {name}."]
    if topics:
        parts.append(f"Key points to remember: {topics}.")
    if follow_up:
        parts.append(f"Follow-up: {follow_up}.")
    parts.append(
        "Take medicines exactly as your care team prescribed, keep all follow-up appointments, "
        "and contact your care team or emergency services if your symptoms worsen."
    )
    return _fit(
        " ".join(parts),
        EDUCATION_RANGE[0],
        EDUCATION_RANGE[1],
        "Bring this note to your follow-up visit.",
    )


def _handoff_template(chart: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    name = _full_name(chart)
    mrn = _s(chart.get("mrn")) or "not recorded"
    reg = _s(chart.get("registration_number")) or "not recorded"
    department = _s(chart.get("department"))
    bed = _s(chart.get("bed"))
    current = " ".join(x for x in (department, f"bed {bed}" if bed else "") if x) or "the current unit"
    to_department = _s(context.get("to_department"))
    to_bed = _s(context.get("to_bed"))
    destination = " ".join(
        x for x in (to_department, f"bed {to_bed}" if to_bed else ("" if to_department else to_bed)) if x
    ) or "the receiving unit"
    transfer_reason = _s(context.get("reason"))
    admission_reason = _s(chart.get("admission_reason"))

    situation = f"SITUATION: {name} (registration {reg}, MRN {mrn}), currently in {current}"
    if admission_reason:
        situation += f", admitted with {admission_reason}"
    situation += f". Planned transfer to {destination}"
    if transfer_reason:
        situation += f" for {transfer_reason}"
    situation += "."

    assessment = chart.get("assessment")
    background_parts = [_vitals_sentence(assessment if isinstance(assessment, Mapping) else None)]
    if isinstance(assessment, Mapping):
        for label, key in (
            ("Medical history", "history"),
            ("Physical examination", "exam"),
            ("Home medications", "home_medications"),
        ):
            value = _s(assessment.get(key))
            if value:
                background_parts.append(f"{label}: {value}")

    rounds = chart.get("care_rounds") or []
    assessment_parts: list[str] = []
    orders = ""
    meds = ""
    if isinstance(rounds, list) and rounds:
        latest = rounds[-1]
        if isinstance(latest, Mapping):
            note = _s(latest.get("note"))
            diagnostics = _s(latest.get("diagnostics"))
            orders = _s(latest.get("orders"))
            meds = _s(latest.get("medications_administered"))
            if note:
                assessment_parts.append(f"Latest care round: {note}")
            if diagnostics:
                assessment_parts.append(f"Diagnostics: {diagnostics}")
    if not assessment_parts:
        assessment_parts.append("No care round is recorded in the chart.")

    recommendation_parts = []
    if orders:
        recommendation_parts.append(f"Continue documented treatment orders: {orders}")
    if meds:
        recommendation_parts.append(f"Documented medications administered: {meds}")
    if not recommendation_parts:
        recommendation_parts.append("Continue the documented monitoring and care plan")
    recommendation_parts.append(f"hand over care to the {destination} team.")

    return _fit(
        f"{situation} BACKGROUND: {' '.join(background_parts)} "
        f"ASSESSMENT: {' '.join(assessment_parts)} "
        f"RECOMMENDATION: {' '.join(recommendation_parts)}",
        HANDOFF_RANGE[0],
        HANDOFF_RANGE[1],
        "Further details are recorded in the patient chart.",
    )


# ------------------------------------------------------------- Gemini drafting
def _facts_payload(chart: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    assessment = chart.get("assessment")
    rounds = chart.get("care_rounds") or []
    transfers = chart.get("transfers") or []
    facts: dict[str, Any] = {
        "patient": {
            "full_name": _full_name(chart),
            "registration_number": chart.get("registration_number"),
            "mrn": chart.get("mrn"),
            "dob": chart.get("dob"),
            "sex": chart.get("sex"),
        },
        "admission": {
            "department": chart.get("department"),
            "bed": chart.get("bed"),
            "admitting_physician": chart.get("admitting_physician"),
            "admission_reason": chart.get("admission_reason"),
            "admitted_at": chart.get("admitted_at"),
        },
        "assessment": assessment if isinstance(assessment, Mapping) else None,
        "care_rounds": [item for item in rounds if isinstance(item, Mapping)]
        if isinstance(rounds, list)
        else [],
        "transfers": [item for item in transfers if isinstance(item, Mapping)]
        if isinstance(transfers, list)
        else [],
    }
    if context:
        facts["planned_details"] = dict(context)
    return facts


def _gemini_draft(
    llm: GeminiClient | None,
    *,
    doc_name: str,
    instructions: str,
    chart: Mapping[str, Any],
    context: Mapping[str, Any],
    length_range: tuple[int, int],
    max_output_tokens: int,
) -> Draft | None:
    if llm is None or not getattr(llm, "available", False):
        return None
    min_len, max_len = length_range
    facts = json.dumps(_facts_payload(chart, context), indent=2, ensure_ascii=False, default=str)
    system = (
        "You are a hospital documentation assistant. Write only from the FACTS JSON provided. "
        "Do not invent or infer diagnoses, medications, results, dates, or advice that are not present. "
        "If a fact is missing, omit it. Return plain text only: no markdown, no bullets, no headings, "
        f"no code fences. The response must be between {min_len} and {max_len} characters."
    )
    prompt = (
        f"Document type: {doc_name}\n"
        f"Instructions: {instructions}\n\n"
        f"FACTS:\n{facts}\n\n"
        "Write the document now."
    )
    try:
        raw = llm.generate(
            prompt,
            system_instruction=system,
            max_output_tokens=max_output_tokens,
            temperature=0.2,
        )
    except Exception:
        return None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or "```" in text:
        return None
    if not (min_len <= len(text) <= max_len):
        return None
    return Draft(text=text, source="gemini")


# ---------------------------------------------------------------------- public
def draft_discharge_summary(
    patient: Any,
    context: Mapping[str, Any] | None = None,
    llm: GeminiClient | None = None,
) -> Draft:
    """Draft a discharge summary from the chart plus planned discharge details."""
    chart = _as_chart(patient)
    ctx = dict(context or {})
    gemini = _gemini_draft(
        llm,
        doc_name="discharge summary",
        instructions=(
            "Summarize the admission reason, baseline assessment, care rounds, transfers, "
            "disposition, follow-up plan and education topics recorded in the facts."
        ),
        chart=chart,
        context=ctx,
        length_range=SUMMARY_RANGE,
        max_output_tokens=_SUMMARY_TOKENS,
    )
    if gemini is not None:
        return gemini
    return Draft(text=_summary_template(chart, ctx), source="template")


def draft_patient_education(
    patient: Any,
    context: Mapping[str, Any] | None = None,
    llm: GeminiClient | None = None,
) -> Draft:
    """Draft plain-language patient education from chart/planned discharge facts."""
    chart = _as_chart(patient)
    ctx = dict(context or {})
    gemini = _gemini_draft(
        llm,
        doc_name="patient education note",
        instructions=(
            "Write plain-language instructions for the patient going home, using only the "
            "education topics and follow-up plan in the facts. Keep it simple and practical."
        ),
        chart=chart,
        context=ctx,
        length_range=EDUCATION_RANGE,
        max_output_tokens=_EDUCATION_TOKENS,
    )
    if gemini is not None:
        return gemini
    return Draft(text=_education_template(chart, ctx), source="template")


def draft_handoff_note(
    patient: Any,
    context: Mapping[str, Any] | None = None,
    llm: GeminiClient | None = None,
) -> Draft:
    """Draft an SBAR handoff note for a planned transfer."""
    chart = _as_chart(patient)
    ctx = dict(context or {})
    gemini = _gemini_draft(
        llm,
        doc_name="transfer handoff note",
        instructions=(
            "Write a concise SBAR handoff note (Situation, Background, Assessment, Recommendation) "
            "for the receiving team, using only the facts and planned transfer details."
        ),
        chart=chart,
        context=ctx,
        length_range=HANDOFF_RANGE,
        max_output_tokens=_HANDOFF_TOKENS,
    )
    if gemini is not None:
        return gemini
    return Draft(text=_handoff_template(chart, ctx), source="template")
