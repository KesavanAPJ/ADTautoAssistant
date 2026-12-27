"""End-to-end tests for the command-line launcher as a real subprocess.

Each test invokes ``python -m adt ...`` from the project root. Browser commands
launch their own headless Chromium and run fully offline. No real Gemini API
call is ever made: only ``list`` inspects key configuration, and fake ``--base-url``
failures exit before a browser is opened.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from adt.llm.gemini import DEFAULT_MODEL, DEFAULT_TIMEOUT_MS, OFFLINE_LABEL
from tests.support import ReviewResponder

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
ENV_VARS_TO_CLEAR = (
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "LLM_TIMEOUT_MS",
    "LLM_OFFLINE",
    "ADT_BASE_URL",
    "ADT_SCENARIOS_DIR",
    "ADT_DEMO_PORT",
    "ADT_SLOW_SECONDS",
    "ADT_HITL",
    "ADT_HITL_TIMEOUT_S",
    "ADT_REVIEWER",
    "PYTHON_DOTENV_DISABLED",
)


def clean_env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    for name in ENV_VARS_TO_CLEAR:
        env.pop(name, None)
    env["PYTHONIOENCODING"] = "utf-8"
    # Keep CLI subprocess tests hermetic when a developer has a local .env file.
    env["PYTHON_DOTENV_DISABLED"] = "1"
    env.update(extra)
    return env


def run_cli(*args: str, timeout: int = 120, **env_extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "adt", *args],
        cwd=str(PROJECT_ROOT),
        env=clean_env(**env_extra),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=1.0) as response:
            if response.status != 200:
                return False
            payload = json.loads(response.read().decode("utf-8"))
            return isinstance(payload, dict) and payload.get("status") == "ok"
    except Exception:
        return False


def wait_until(predicate, timeout: float, interval: float = 0.1) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def stop_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_cli_answering_reviews(
    *args: str,
    port: int,
    decide=None,
    timeout: int = 120,
    **env_extra: str,
) -> tuple[subprocess.CompletedProcess[str], ReviewResponder]:
    """Run a browser CLI command that owns its server on ``port``.

    Once the owned demo server is healthy, pending reviews are answered through
    the live JSON API while the subprocess runs.
    """
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "adt", *args, "--port", str(port)],
        cwd=str(PROJECT_ROOT),
        env=clean_env(**env_extra),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    responder = ReviewResponder(base_url, decide, interval=0.02)
    try:
        assert wait_until(lambda: healthy(base_url) or proc.poll() is not None, timeout=20), (
            "CLI did not start its demo server in time"
        )
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=timeout)
        else:
            with responder:
                stdout, stderr = proc.communicate(timeout=timeout)
    except BaseException:
        stop_process(proc)
        raise
    completed = subprocess.CompletedProcess(
        proc.args, proc.returncode, stdout=stdout, stderr=stderr
    )
    return completed, responder


# ================================================================ non-browser


def test_cli_list_offline_and_verbose():
    result = run_cli("list", "--offline")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "Scenarios (2) in" in out
    assert str(PROJECT_ROOT / "scenarios") in out
    assert "john-doe" in out and "John Doe" in out
    assert "priya-sharma" in out and "Priya Sharma" in out
    assert f"AI    : {OFFLINE_LABEL}" in out
    assert "        (offline mode)" in out
    assert "Port  : 4310 (default for demo/run/ask; override with --port)" in out
    assert "patient:" not in out

    verbose = run_cli("list", "--offline", "--verbose")
    assert verbose.returncode == 0, verbose.stderr
    vout = verbose.stdout
    assert "patient: John Doe | admission bed: GW-2" in vout
    assert "patient: Priya Sharma | admission bed: ED-2" in vout


def test_cli_list_reports_key_configuration_without_network():
    placeholder = run_cli("list", GEMINI_API_KEY="your-gemini-api-key-here")
    assert placeholder.returncode == 0, placeholder.stderr
    assert f"AI    : {OFFLINE_LABEL}" in placeholder.stdout
    assert "(no usable GEMINI_API_KEY)" in placeholder.stdout

    configured = run_cli("list", GEMINI_API_KEY="AIzaSyA1b2C3d4E5f6G7h8I9j0")
    assert configured.returncode == 0, configured.stderr
    assert f"AI    : gemini:{DEFAULT_MODEL}" in configured.stdout
    assert f"using {DEFAULT_MODEL} (timeout {DEFAULT_TIMEOUT_MS} ms)" in configured.stdout

    forced = run_cli("list", "--offline", GEMINI_API_KEY="AIzaSyA1b2C3d4E5f6G7h8I9j0")
    assert forced.returncode == 0, forced.stderr
    assert f"AI    : {OFFLINE_LABEL}" in forced.stdout
    assert "(offline mode)" in forced.stdout


def test_cli_usage_errors_and_help():
    no_command = run_cli()
    assert no_command.returncode == 2
    assert "usage: adt" in no_command.stdout
    assert "COMMAND" in no_command.stdout
    assert no_command.stderr == ""

    helped = run_cli("--help")
    assert helped.returncode == 0
    assert "usage: adt" in helped.stdout
    assert "Examples:" in helped.stdout

    unknown = run_cli("bogus")
    assert unknown.returncode == 2
    assert "invalid choice" in unknown.stderr

    bad_through = run_cli("run", "--through", "bogus", "--offline")
    assert bad_through.returncode == 2
    assert "invalid choice" in bad_through.stderr

    missing_text = run_cli("ask", "--offline")
    assert missing_text.returncode == 2
    assert "required" in missing_text.stderr and "TEXT" in missing_text.stderr


def test_cli_early_failures_do_not_launch_browser():
    unknown = run_cli("run", "--scenario", "nobody", "--offline")
    assert unknown.returncode == 1
    assert "Unknown scenario 'nobody'." in unknown.stderr
    assert "Available: john-doe, priya-sharma." in unknown.stderr
    assert "Run 'python -m adt list' to see them." in unknown.stderr
    assert "Demo app" not in unknown.stdout and "Run summary" not in unknown.stdout

    dead = f"http://127.0.0.1:{free_port()}"
    unhealthy = run_cli("demo", "--base-url", dead, "--offline")
    assert unhealthy.returncode == 1
    assert f"No healthy WardFlow demo app was found at {dead} (checked /health)." in unhealthy.stderr
    assert "Demo app" not in unhealthy.stdout and "Run summary" not in unhealthy.stdout

    blank = run_cli("ask", "   ", "--offline")
    assert blank.returncode == 1
    assert "ask needs a command" in blank.stderr
    assert "Demo app" not in blank.stdout


# ============================================================= browser commands


def test_cli_demo_through_assess_with_screenshot():
    before = {p.name for p in SCREENSHOTS_DIR.glob("*.png")} if SCREENSHOTS_DIR.is_dir() else set()
    try:
        result = run_cli(
            "demo", "--scenario", "priya-sharma", "--through", "assess",
            "--offline", "--screenshot", "--port", "0",
        )
        assert result.returncode == 0, result.stderr
        out = result.stdout
        assert "Demo app    : http://127.0.0.1:" in out
        assert "(started in-process)" in out
        assert f"AI          : {OFFLINE_LABEL}" in out
        assert "Browser     : Chromium (headless)" in out
        assert "Scenario    : priya-sharma" in out and "Priya Sharma" in out
        assert "Through     : assess" in out

        match = re.search(r"^Screenshot  : (.+)$", out, flags=re.MULTILINE)
        assert match, out
        shot_path = Path(match.group(1).strip())
        assert shot_path.exists()
        assert shot_path.parent == SCREENSHOTS_DIR
        assert shot_path.name.startswith("success-demo-priya-sharma-")
        assert shot_path.suffix == ".png"
        png = shot_path.read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png) > 1000

        assert "Run summary" in out
        assert "Patient      : Priya Sharma" in out
        reg_match = re.search(r"^Registration : (REG-\d{4}-\d{4})$", out, flags=re.MULTILINE)
        assert reg_match, out
        reg = reg_match.group(1)
        assert "Workflow     : full_cycle" in out
        assert "Final status : Assessed (assessed)" in out
        assert "Steps (2)" in out and "[admit]" in out and "[assess]" in out and "[care]" not in out
        assert "Drafts (0)\n  (none)" in out
        assert "Selector heals: none" in out
        assert f"Done: {reg} | Priya Sharma | full_cycle | 2 steps | 0 drafts | 0 heals" in out
    finally:
        if SCREENSHOTS_DIR.is_dir():
            for path in SCREENSHOTS_DIR.glob("success-demo-priya-sharma-*.png"):
                if path.name not in before:
                    path.unlink(missing_ok=True)


def test_cli_ask_prints_plan_before_running_admit():
    result = run_cli("ask", "admit Priya Sharma bed=ED-3", "--offline", "--port", "0")
    assert result.returncode == 0, result.stderr
    out = result.stdout

    ask_at = out.index("Ask         : admit Priya Sharma bed=ED-3")
    command_at = out.index("Command     : admit")
    source_at = out.index("Plan source : offline")
    scenario_at = out.index("  scenario  : priya-sharma")
    patient_at = out.index("  patient   : (new patient from scenario)")
    overrides_at = out.index('  overrides : {"admission": {"bed": "ED-3"}}')
    demo_at = out.index("Demo app    : http://127.0.0.1:")
    assert ask_at < command_at < source_at < scenario_at < patient_at < overrides_at < demo_at
    assert "(started in-process)" in out[demo_at:]
    assert f"AI          : {OFFLINE_LABEL}" in out
    assert "Browser     : Chromium (headless)" in out

    assert "Run summary" in out
    assert "Patient      : Priya Sharma" in out
    reg_match = re.search(r"^Registration : (REG-\d{4}-\d{4})$", out, flags=re.MULTILINE)
    assert reg_match, out
    reg = reg_match.group(1)
    assert "Workflow     : admit" in out
    assert "Final status : Admitted (admitted)" in out
    assert "Steps (1)" in out
    assert f"  1. [admit] Completed the admission form — Admitted Priya Sharma as {reg} to Emergency bed ED-3." in out
    assert "Drafts (0)\n  (none)" in out
    assert "Selector heals: none" in out
    assert f"Done: {reg} | Priya Sharma | admit | 1 steps | 0 drafts | 0 heals" in out


def test_cli_rejected_discharge_exits_1_and_closes_owned_server():
    result = run_cli(
        "ask", "run full cycle for John Doe billing_cleared=no", "--offline", "--port", "0"
    )
    assert result.returncode == 1
    assert (
        "Error: Discharge rejected: Confirm billing and insurance clearance before discharge."
        in result.stderr
    )
    out = result.stdout
    assert "Command     : full_cycle" in out
    assert '  overrides : {"discharge": {"billing_cleared": false}}' in out
    assert "Demo app    : http://127.0.0.1:" in out
    assert "(started in-process)" in out
    assert "Run summary" not in out
    assert "Done:" not in out
    assert "Traceback" not in result.stderr

    demo_match = re.search(r"^Demo app    : (http://127\.0\.0\.1:\d+)", out, flags=re.MULTILINE)
    assert demo_match, out
    base_url = demo_match.group(1)
    assert wait_until(lambda: not healthy(base_url), timeout=5.0)
    assert "Screenshot" not in out


# ==================================================================== HITL

CLI_EDITED_HANDOFF_TEXT = (
    "SITUATION: John Doe (GW-2) requires ICU transfer for rising oxygen needs. "
    "ASSESSMENT: Pneumonia with right lower lobe consolidation. "
    "RECOMMENDATION: Continue IV antibiotics and hourly SpO2 monitoring."
)
CLI_EDITED_SUMMARY_TEXT = (
    "Discharge summary: John Doe was admitted with community-acquired pneumonia, "
    "improved on intravenous antibiotics and ICU monitoring, and is discharged home "
    "in stable condition with respiratory clinic follow-up in one week."
)
CLI_REVIEW_SEQUENCE = [
    ("stage", "admit", "Approve admission"),
    ("stage", "assess", "Approve assessment"),
    ("stage", "care", "Approve care round 1"),
    ("draft", "transfer", "Review drafted handoff note"),
    ("stage", "transfer", "Approve transfer"),
    ("draft", "discharge", "Review drafted discharge summary"),
    ("draft", "discharge", "Review drafted patient education"),
    ("stage", "discharge", "Approve discharge"),
]


def test_cli_hitl_reviews_all_stages_and_drafts_with_edits():
    edits = {"handoff_note": CLI_EDITED_HANDOFF_TEXT, "summary": CLI_EDITED_SUMMARY_TEXT}

    def decide(review):
        if review["kind"] == "draft":
            payload = {"decision": "approved", "reviewer": "Dr. Rao"}
            name = review["draft_name"]
            if name in edits:
                payload["edited_text"] = edits[name]
                payload["note"] = "Edited for clarity"
            elif name == "education_note":
                payload["note"] = "Readability checked"
            return payload
        return {"decision": "approved", "reviewer": "Dr. Rao", "note": "Chart checked"}

    port = free_port()
    result, responder = run_cli_answering_reviews(
        "demo", "--scenario", "john-doe", "--offline", "--hitl", "--hitl-timeout", "30",
        "--verbose",
        port=port,
        decide=decide,
        ADT_REVIEWER="Dr. Rao",
    )
    base_url = f"http://127.0.0.1:{port}"
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr

    all_ids = [f"REV-{index:04d}" for index in range(1, 9)]
    assert [review["id"] for review in responder.seen] == all_ids
    assert [review["status"] for review in responder.decisions] == ["approved"] * 8
    assert [error for error in responder.errors if not error.startswith("poll:")] == []

    out = result.stdout
    review_url = f"{base_url}/review?reviewer=Dr.+Rao"
    assert f"Demo app    : {base_url} (started in-process)" in out
    assert f"AI          : {OFFLINE_LABEL}" in out
    assert "Browser     : Chromium (headless)" in out
    assert f"Review URL  : {review_url}" in out.splitlines()
    assert "Run summary" in out
    assert "Final status : Discharged (discharged)" in out

    # One progress line per request, in order, all before the final summary.
    needed_lines = [
        f"Review needed: REV-{index:04d} [{kind}: {stage}] {title} — open {review_url}"
        for index, (kind, stage, title) in enumerate(CLI_REVIEW_SEQUENCE, 1)
    ]
    positions = []
    for line in needed_lines:
        assert out.count(line) == 1, out
        positions.append(out.index(line))
    assert positions == sorted(positions)
    assert out.index(f"Review URL  : {review_url}") < positions[0]
    assert positions[-1] < out.index("Run summary")

    # The run summary lists every approved review, including edits and notes.
    assert "Drafts (3)" in out
    assert "Reviews (8)" in out
    assert f"  - handoff_note [template]: {CLI_EDITED_HANDOFF_TEXT}" in out
    assert f"  - summary [template]: {CLI_EDITED_SUMMARY_TEXT}" in out
    expected_review_lines = [
        "  1. [REV-0001] stage:admit — approved by Dr. Rao — Chart checked",
        "  2. [REV-0002] stage:assess — approved by Dr. Rao — Chart checked",
        "  3. [REV-0003] stage:care — approved by Dr. Rao — Chart checked",
        "  4. [REV-0004] draft:handoff_note — approved by Dr. Rao (edited) — Edited for clarity",
        "  5. [REV-0005] stage:transfer — approved by Dr. Rao — Chart checked",
        "  6. [REV-0006] draft:summary — approved by Dr. Rao (edited) — Edited for clarity",
        "  7. [REV-0007] draft:education_note — approved by Dr. Rao — Readability checked",
        "  8. [REV-0008] stage:discharge — approved by Dr. Rao — Chart checked",
    ]
    for line in expected_review_lines:
        assert line in out, out
    assert out.index("Drafts (3)") < out.index("Reviews (8)") < out.index("Selector heals: none")

    # The final chart (printed by --verbose) contains the approved edits.
    marker = "Final patient record:\n"
    assert marker in out
    record, _end = json.JSONDecoder().raw_decode(out[out.index(marker) + len(marker):])
    assert record["status"] == "discharged" and record["bed"] == "ICU-1"
    assert record["transfers"][0]["handoff_note"] == CLI_EDITED_HANDOFF_TEXT
    assert record["discharge"]["summary"] == CLI_EDITED_SUMMARY_TEXT
    education_text = record["discharge"]["education_note"]
    assert education_text.startswith("Going home: instructions for John Doe.")
    assert f"  - education_note [template]: {education_text}" in out
    assert record["discharge"]["documentation_source"] == "manual"

    # The CLI-owned server is gone once the subprocess exits.
    assert wait_until(lambda: not healthy(base_url), timeout=5.0)


def test_cli_hitl_env_enables_reviews_and_rejection_exits_1():
    port = free_port()
    result, responder = run_cli_answering_reviews(
        "demo", "--scenario", "john-doe", "--offline",
        port=port,
        decide=lambda review: {
            "decision": "rejected",
            "reviewer": "Dr. Rao",
            "note": "Consent form missing",
        },
        ADT_HITL="1",
        ADT_HITL_TIMEOUT_S="30",
    )
    base_url = f"http://127.0.0.1:{port}"
    assert result.returncode == 1
    assert (
        "Error: Human review rejected at Approve admission (admit) (REV-0001): "
        "Consent form missing" in result.stderr
    )
    assert "Traceback" not in result.stderr

    out = result.stdout
    assert f"Demo app    : {base_url} (started in-process)" in out
    assert "Review URL  :" in out
    review_url_lines = [line for line in out.splitlines() if line.startswith("Review URL  :")]
    # ADT_REVIEWER is unset in this run, so the link has no reviewer query.
    assert review_url_lines == [f"Review URL  : {base_url}/review"]
    assert out.count("Review needed:") == 1
    assert (
        f"Review needed: REV-0001 [stage: admit] Approve admission — open {base_url}/review"
        in out
    )
    assert "Run summary" not in out and "Done:" not in out and "Reviews (" not in out
    assert [review["id"] for review in responder.seen] == ["REV-0001"]
    assert [error for error in responder.errors if not error.startswith("poll:")] == []
    assert wait_until(lambda: not healthy(base_url), timeout=5.0)


def test_cli_hitl_timeout_exits_1_and_closes_owned_server():
    result = run_cli(
        "run", "--scenario", "john-doe", "--offline",
        "--port", "0", "--hitl", "--hitl-timeout=0.5",
        timeout=60,
    )
    assert result.returncode == 1
    out = result.stdout
    demo_match = re.search(
        r"^Demo app    : (http://127\.0\.0\.1:\d+) \(started in-process\)$", out, flags=re.MULTILINE
    )
    assert demo_match, out
    demo_url = demo_match.group(1)
    review_url = f"{demo_url}/review"
    assert f"Review URL  : {review_url}" in out.splitlines()
    assert (
        f"Review needed: REV-0001 [stage: admit] Approve admission — open {review_url}" in out
    )
    assert "Run summary" not in out and "Done:" not in out
    assert (
        "Error: Human review REV-0001 (Approve admission) was not decided within 0.5s. "
        f"Open {review_url} to approve or reject it, or set the review timeout to 0 to wait indefinitely."
        in result.stderr
    )
    assert "Traceback" not in result.stderr
    assert wait_until(lambda: not healthy(demo_url), timeout=5.0)


def test_cli_invalid_hitl_configuration_fails_early_before_server_or_browser():
    env_cases = [
        (
            {"ADT_HITL": "maybe"},
            "ADT_HITL must be a boolean value (1/0, true/false, yes/no, on/off).",
        ),
        (
            {"ADT_HITL_TIMEOUT_S": "abc"},
            "ADT_HITL_TIMEOUT_S must be a number of seconds, zero or greater.",
        ),
        (
            {"ADT_HITL_TIMEOUT_S": "-2"},
            "ADT_HITL_TIMEOUT_S must be a number of seconds, zero or greater.",
        ),
        (
            {"ADT_REVIEWER": "x" * 81},
            "ADT_REVIEWER is too long (max 80 characters).",
        ),
    ]
    commands = [
        ("demo", "--offline", "--port", "0"),
        ("run", "--scenario", "john-doe", "--offline", "--port", "0"),
        ("ask", "admit Priya Sharma", "--offline", "--port", "0"),
    ]
    for env, message in env_cases:
        for args in commands:
            result = run_cli(*args, **env)
            assert result.returncode == 1, (args, env, result.stdout, result.stderr)
            assert result.stdout == ""
            assert message in result.stderr
            assert "Error: " in result.stderr and "Traceback" not in result.stderr

    for bad in ("-1", "nan", "inf"):
        result = run_cli(
            "demo", "--offline", "--port", "0", "--hitl", f"--hitl-timeout={bad}"
        )
        assert result.returncode == 1
        assert result.stdout == ""
        assert "--hitl-timeout must be a number of seconds, zero or greater." in result.stderr
        assert "Traceback" not in result.stderr


def test_cli_no_hitl_flag_overrides_invalid_adt_hitl_env():
    result = run_cli(
        "run", "--scenario", "priya-sharma", "--through", "admit",
        "--offline", "--port", "0", "--no-hitl",
        timeout=60,
        ADT_HITL="maybe",
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "Review URL" not in out and "Review needed:" not in out
    assert "Reviews (" not in out and "Drafts (0)" in out
    assert "Run summary" in out
    assert "Final status : Admitted (admitted)" in out
    assert "Completed the admission form" in out


# ===================================================== serve + cross-process flow


def test_cli_serve_reuse_and_multi_process_workflow(monkeypatch):
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"

    server_proc = subprocess.Popen(
        [sys.executable, "-m", "adt", "serve", "--port", str(port)],
        cwd=str(PROJECT_ROOT),
        env=clean_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline and not healthy(base_url):
            if server_proc.poll() is not None:
                out, err = server_proc.communicate(timeout=5)
                pytest.fail(f"serve exited early ({server_proc.returncode}): {out}\n{err}")
            time.sleep(0.1)
        assert healthy(base_url), "serve did not become healthy"

        # A second `serve` detects and reuses the running demo hospital.
        second = run_cli("serve", "--port", str(port), timeout=20)
        assert second.returncode == 0, second.stderr
        assert f"Demo hospital already running at {base_url}" in second.stdout
        assert healthy(base_url)

        # 1) Admit John Doe into GW-3 using ADT_BASE_URL from the environment.
        admitted = run_cli(
            "ask", "admit John Doe bed=GW-3", "--offline", ADT_BASE_URL=base_url
        )
        assert admitted.returncode == 0, admitted.stderr
        out = admitted.stdout
        assert f"Demo app    : {base_url} (reused existing)" in out
        assert "Command     : admit" in out
        assert '  overrides : {"admission": {"bed": "GW-3"}}' in out
        assert "Through" not in out  # ask plan without --through prints no Through line
        reg_match = re.search(r"^Registration : (REG-\d{4}-\d{4})$", out, flags=re.MULTILINE)
        assert reg_match, out
        reg = reg_match.group(1)
        assert "Patient      : John Doe" in out
        assert "Final status : Admitted (admitted)" in out
        assert "Workflow     : admit" in out
        assert "Steps (1)" in out
        assert f"Admitted John Doe as {reg} to General Ward bed GW-3." in out
        assert "Drafts (0)\n  (none)" in out
        assert "Selector heals: none" in out
        assert f"Done: {reg} | John Doe | admit | 1 steps | 0 drafts | 0 heals" in out

        # 2) Assess the existing patient in another process, resolving the chart via MRN.
        assessed = run_cli("ask", "assess John Doe", "--offline", "--base-url", base_url)
        assert assessed.returncode == 0, assessed.stderr
        out = assessed.stdout
        assert f"Demo app    : {base_url} (reused existing)" in out
        assert "Command     : assess" in out
        assert "  patient   : (new patient from scenario)" in out
        assert "Final status : Assessed (assessed)" in out
        assert "Workflow     : assess" in out
        assert "Steps (1)" in out
        assert (
            f"Recorded baseline assessment for {reg}: T 38.2 C, HR 104 bpm, BP 118/76 mmHg, SpO2 94%."
            in out
        )
        assert "Drafts (0)" in out
        assert f"Done: {reg} | John Doe | assess | 1 steps | 0 drafts | 0 heals" in out

        # 3) Discharge the existing patient with a follow-up override; two template drafts.
        discharged = run_cli(
            "ask",
            'discharge John Doe follow_up="Surgical clinic in 2 weeks"',
            "--offline",
            "--base-url",
            base_url,
        )
        assert discharged.returncode == 0, discharged.stderr
        out = discharged.stdout
        assert "Command     : discharge" in out
        assert '"follow_up": "Surgical clinic in 2 weeks"' in out
        assert "Final status : Discharged (discharged)" in out
        assert "Workflow     : discharge" in out
        assert "Steps (1)" in out and "[discharge]" in out
        assert "Drafts (2)" in out
        assert "  - summary [template]:" in out
        assert "  - education_note [template]:" in out
        assert "Selector heals: none" in out
        assert f"Done: {reg} | John Doe | discharge | 1 steps | 2 drafts | 0 heals" in out

        # 4) Re-running discharge on the same chart fails cleanly with exit code 1.
        repeat = run_cli("ask", "discharge John Doe", "--offline", "--base-url", base_url)
        assert repeat.returncode == 1
        assert f"Error: Patient {reg} is already discharged." in repeat.stderr
        assert "Demo app    :" in repeat.stdout
        assert "Run summary" not in repeat.stdout and "Done:" not in repeat.stdout

        # 5) `run --port` auto-detects and reuses the healthy local server for a new scenario.
        ran = run_cli(
            "run", "--scenario", "priya-sharma", "--through", "admit",
            "--offline", "--port", str(port),
        )
        assert ran.returncode == 0, ran.stderr
        out = ran.stdout
        assert f"Demo app    : {base_url} (reused existing)" in out
        assert "Scenario    : priya-sharma" in out and "Priya Sharma" in out
        assert "Through     : admit" in out
        assert "Patient      : Priya Sharma" in out
        assert "Workflow     : full_cycle" in out
        assert "Final status : Admitted (admitted)" in out
        assert "Steps (1)" in out and "[admit]" in out
        assert "Drafts (0)" in out
        assert "  1. [admit] Completed the admission form — Admitted Priya Sharma as REG-" in out
        assert "to Emergency bed ED-2." in out
        assert re.search(
            r"Done: REG-\d{4}-\d{4} \| Priya Sharma \| full_cycle \| 1 steps \| 0 drafts \| 0 heals",
            out,
        )

        assert healthy(base_url)
    finally:
        stop_process(server_proc)
    assert wait_until(lambda: not healthy(base_url), timeout=5.0)
