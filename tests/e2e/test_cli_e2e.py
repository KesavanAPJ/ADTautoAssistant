"""End-to-end tests for the command-line launcher as a real subprocess.

Each test invokes ``python -m adt ...`` from the project root. Browser commands
launch their own headless Chromium and run fully offline. No real Gemini API
call is ever made: only ``list`` inspects key configuration, and fake ``--base-url``
failures exit before a browser is opened.
"""
from __future__ import annotations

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
)


def clean_env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    for name in ENV_VARS_TO_CLEAR:
        env.pop(name, None)
    env["PYTHONIOENCODING"] = "utf-8"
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
            import json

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
