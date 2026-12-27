"""Shared helpers for the test suite: fake LLM, live server, form builders."""
from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
from typing import Any, Callable

from werkzeug.serving import make_server

from adt.llm.gemini import GeminiClient, LlmConfig
from adt.server.app import create_app
from adt.server.store import Store

logging.getLogger("werkzeug").setLevel(logging.ERROR)


def make_offline_client() -> GeminiClient:
    """A Gemini client that is explicitly offline and can never reach the network."""
    return GeminiClient(LlmConfig(api_key="", offline=True))


class FakeLLM:
    """Deterministic stand-in for GeminiClient.

    ``reply`` may be a string/None/non-string value, or a callable
    ``(prompt, kwargs) -> Any``. Set ``exc`` to raise from ``generate``.
    """

    def __init__(
        self,
        reply: Any = None,
        *,
        available: bool = True,
        exc: BaseException | None = None,
    ) -> None:
        self.available = available
        self.reply = reply
        self.exc = exc
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> Any:
        self.calls.append({"prompt": prompt, **kwargs})
        if self.exc is not None:
            raise self.exc
        if callable(self.reply):
            return self.reply(prompt, kwargs)
        return self.reply


class LiveServer:
    """A fresh in-process Flask demo hospital on an ephemeral localhost port."""

    def __init__(self) -> None:
        self.store = Store()
        self.app = create_app(self.store)
        self._server = make_server("127.0.0.1", 0, self.app, threaded=True)
        self.port: int = self._server.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True, name="test-adt-server"
        )
        self._thread.start()

    def close(self) -> None:
        try:
            self._server.shutdown()
        except Exception:
            pass
        try:
            self._server.server_close()
        except Exception:
            pass
        self._thread.join(timeout=3)


def api_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 5.0,
) -> tuple[int, Any]:
    """Call the demo app's JSON API with urllib (no browser involved)."""
    url = base_url.rstrip("/") + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
        return response.status, json.loads(body) if body else None


class ReviewResponder:
    """Background thread that answers pending reviews through the JSON API.

    ``decide(review)`` returns a decision payload for
    ``POST /api/reviews/<id>/decision``, or ``None`` to leave that review pending.
    With no callback, every pending review is approved by "Reviewer".
    """

    def __init__(
        self,
        base_url: str,
        decide: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        *,
        interval: float = 0.03,
        request_timeout: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.decide = decide
        self.interval = max(0.005, float(interval))
        self.request_timeout = float(request_timeout)
        self.seen: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._seen_ids: set[str] = set()
        self._handled: set[str] = set()

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "ReviewResponder":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="test-review-responder"
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=self.request_timeout + 2.0)
        self._thread = None

    def __enter__(self) -> "ReviewResponder":
        return self.start()

    def __exit__(self, *exc_info: object) -> bool:
        self.stop()
        return False

    # --------------------------------------------------------------- worker
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                _status, data = api_json(
                    self.base_url,
                    "GET",
                    "/api/reviews?status=pending",
                    timeout=self.request_timeout,
                )
                pending = data.get("reviews", []) if isinstance(data, dict) else []
            except Exception as exc:  # server may still be starting / shutting down
                with self._lock:
                    self.errors.append(f"poll: {exc}")
                self._stop.wait(self.interval * 2)
                continue

            for review in pending:
                if self._stop.is_set():
                    break
                review_id = str(review.get("id") or "")
                with self._lock:
                    if review_id in self._handled:
                        continue
                    if review_id not in self._seen_ids:
                        self._seen_ids.add(review_id)
                        self.seen.append(review)
                try:
                    if self.decide is None:
                        decision: dict[str, Any] | None = {
                            "decision": "approved",
                            "reviewer": "Reviewer",
                        }
                    else:
                        decision = self.decide(review)
                except Exception as exc:
                    with self._lock:
                        self.errors.append(f"decide {review_id}: {exc}")
                    continue
                if decision is None:
                    continue
                try:
                    _status, decided = api_json(
                        self.base_url,
                        "POST",
                        f"/api/reviews/{review_id}/decision",
                        decision,
                        timeout=self.request_timeout,
                    )
                except urllib.error.HTTPError as exc:
                    with self._lock:
                        self.errors.append(f"post {review_id}: HTTP {exc.code}")
                    exc.close()
                    continue
                except Exception as exc:
                    with self._lock:
                        self.errors.append(f"post {review_id}: {exc}")
                    continue
                with self._lock:
                    self.decisions.append(decided)
                    self._handled.add(review_id)
            self._stop.wait(self.interval)


# ------------------------------------------------------------- form builders
def admission_form(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "first_name": "John",
        "last_name": "Doe",
        "dob": "1972-04-18",
        "sex": "Male",
        "mrn": "MRN-100234",
        "phone": "555-0142",
        "address": "12 Elm Street, Springfield",
        "insurance_provider": "BlueCare Health",
        "policy_number": "BC-998877",
        "consent": "on",
        "bed": "GW-2",
        "admitting_physician": "Dr. Anita Rao",
        "admission_reason": "Community-acquired pneumonia with fever and hypoxia",
    }
    data.update(overrides)
    return data


def assessment_form(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "temperature_c": "38.2",
        "heart_rate": "104",
        "respiratory_rate": "22",
        "bp_systolic": "118",
        "bp_diastolic": "76",
        "spo2": "94",
        "history": "3 days of productive cough and fever. Hypertension on amlodipine.",
        "exam": "Alert and oriented. Crackles at the right lung base.",
        "home_medications": "Amlodipine 5 mg once daily.",
    }
    data.update(overrides)
    return data


def care_form(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "note": "Initial rounds: febrile, oxygen requirement rising. Working diagnosis: pneumonia.",
        "orders": "IV ceftriaxone 1 g daily; monitor SpO2 hourly.",
        "medications_administered": "Ceftriaxone 1 g IV at 09:00; paracetamol 650 mg PO at 10:00.",
        "diagnostics": "Chest X-ray: right lower lobe consolidation. WBC 14.2 x10^9/L.",
    }
    data.update(overrides)
    return data


def transfer_form(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "to_bed": "ICU-1",
        "reason": "Rising oxygen requirement and sepsis risk.",
        "handoff_note": "SITUATION: Needs ICU monitoring. RECOMMENDATION: Continue antibiotics.",
    }
    data.update(overrides)
    return data


def discharge_form(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "clinically_ready": "on",
        "billing_cleared": "on",
        "summary": (
            "Admitted with community-acquired pneumonia, improved on intravenous antibiotics "
            "and was discharged home in stable condition."
        ),
        "follow_up": "Respiratory clinic review in 1 week.",
        "education_note": "Finish all antibiotics and return if you become breathless.",
        "documentation_source": "manual",
    }
    data.update(overrides)
    return data
