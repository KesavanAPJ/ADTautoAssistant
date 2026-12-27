"""Unit tests for the CLI launcher (argument parsing, helpers, exit codes)."""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from adt import cli
from adt.automation.runner import CycleResult
from adt.llm.gemini import DEFAULT_MODEL, OFFLINE_LABEL, GeminiClient, LlmConfig
from adt.llm.planner import Plan
from adt.models import Scenario


def parse(*argv: str):
    return cli.build_parser().parse_args(list(argv))


def dead_url() -> str:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def clean_env(monkeypatch):
    for name in (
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
    ):
        monkeypatch.delenv(name, raising=False)
    # Keep unit tests hermetic when a developer has a local .env file.
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    return monkeypatch


# ====================================================================== parser


def test_parser_demo_defaults():
    args = parse("demo")
    assert args.subcommand == "demo"
    assert args.scenario is None
    assert args.through == "discharge"
    assert args.headed is False
    assert args.screenshot is False
    assert args.keep_open is False
    assert args.base_url is None
    assert args.port is None
    assert args.offline is False
    assert args.verbose is False


def test_parser_run_flags():
    args = parse(
        "run", "--scenario", "priya-sharma", "--through", "care", "--headed",
        "--screenshot", "--keep-open", "--base-url", "http://localhost:4310",
        "--port", "4400", "--offline", "--verbose",
    )
    assert args.subcommand == "run"
    assert args.scenario == "priya-sharma"
    assert args.through == "care"
    assert args.headed is True
    assert args.screenshot is True
    assert args.keep_open is True
    assert args.base_url == "http://localhost:4310"
    assert args.port == 4400
    assert args.offline is True
    assert args.verbose is True


def test_parser_ask_collects_text_tokens():
    args = parse("ask", "admit", "Priya", "Sharma", "bed=ED-3", "--offline")
    assert args.subcommand == "ask"
    assert args.text == ["admit", "Priya", "Sharma", "bed=ED-3"]
    assert args.through is None
    assert args.port is None
    assert args.offline is True


def test_parser_short_flags():
    args = parse("run", "-s", "john-doe", "-v", "--offline")
    assert args.scenario == "john-doe"
    assert args.verbose is True


def test_parser_serve_and_list():
    serve = parse("serve", "--port", "4321", "--verbose")
    assert serve.subcommand == "serve"
    assert serve.port == 4321 and serve.verbose is True

    listing = parse("list", "--offline", "--verbose")
    assert listing.subcommand == "list"
    assert listing.offline is True and listing.verbose is True


def test_parser_rejects_invalid_through_choice():
    with pytest.raises(SystemExit) as excinfo:
        parse("run", "--through", "bogus", "--offline")
    assert excinfo.value.code == 2


# =============================================================== main exit codes


def test_main_without_command_prints_help_and_returns_2(capsys):
    assert cli.main([]) == 2
    captured = capsys.readouterr()
    assert "usage: adt" in captured.out
    assert "COMMAND" in captured.out
    assert "list" in captured.out and "serve" in captured.out
    assert captured.err == ""


def test_main_help_returns_0(capsys):
    assert cli.main(["--help"]) == 0
    captured = capsys.readouterr()
    assert "usage: adt" in captured.out
    assert "Examples:" in captured.out


def test_main_invalid_subcommand_returns_2(capsys):
    assert cli.main(["bogus"]) == 2
    captured = capsys.readouterr()
    assert "invalid choice" in captured.err


def test_main_invalid_through_returns_2(capsys):
    assert cli.main(["run", "--through", "bogus", "--offline"]) == 2
    assert "invalid choice" in capsys.readouterr().err


def test_main_ask_without_text_returns_2(capsys):
    assert cli.main(["ask", "--offline"]) == 2
    assert "required" in capsys.readouterr().err


# ==================================================================== list cmd


def test_main_list_offline(clean_env, capsys):
    assert cli.main(["list", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "Scenarios (2) in" in out
    assert "john-doe" in out and "priya-sharma" in out
    assert "John Doe" in out and "Priya Sharma" in out
    assert f"AI    : {OFFLINE_LABEL}" in out
    assert "(offline mode)" in out
    assert "Port  : 4310 (default for demo/run/ask; override with --port)" in out


def test_main_list_verbose_shows_patients(clean_env, capsys):
    assert cli.main(["list", "--offline", "--verbose"]) == 0
    out = capsys.readouterr().out
    assert "patient: John Doe | admission bed: GW-2" in out
    assert "patient: Priya Sharma | admission bed: ED-2" in out


def test_main_list_with_placeholder_key_reports_missing_key(clean_env, capsys):
    clean_env.setenv("GEMINI_API_KEY", "your-gemini-api-key-here")
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert f"AI    : {OFFLINE_LABEL}" in out
    assert "(no usable GEMINI_API_KEY)" in out


def test_main_list_with_real_looking_key_shows_gemini_without_calling_it(clean_env, capsys):
    clean_env.setenv("GEMINI_API_KEY", "AIzaSyA1b2C3d4E5f6G7h8I9j0")
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert f"AI    : gemini:{DEFAULT_MODEL}" in out
    assert f"using {DEFAULT_MODEL} (timeout 25000 ms)" in out


def test_main_list_forced_offline_overrides_real_key(clean_env, capsys):
    clean_env.setenv("GEMINI_API_KEY", "AIzaSyA1b2C3d4E5f6G7h8I9j0")
    assert cli.main(["list", "--offline"]) == 0
    out = capsys.readouterr().out
    assert f"AI    : {OFFLINE_LABEL}" in out
    assert "(offline mode)" in out


def test_main_list_llm_offline_env(clean_env, capsys):
    clean_env.setenv("GEMINI_API_KEY", "AIzaSyA1b2C3d4E5f6G7h8I9j0")
    clean_env.setenv("LLM_OFFLINE", "1")
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert f"AI    : {OFFLINE_LABEL}" in out
    assert "(offline mode)" in out


def test_main_list_empty_scenarios_dir(clean_env, tmp_path, capsys):
    clean_env.setenv("ADT_SCENARIOS_DIR", str(tmp_path))
    assert cli.main(["list", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "Scenarios (0)" in out
    assert "(none found)" in out
    assert str(tmp_path) in out


def test_main_list_invalid_scenario_json_returns_1(clean_env, tmp_path, capsys):
    bad = tmp_path / "broken.json"
    bad.write_text("{not valid json", encoding="utf-8")
    clean_env.setenv("ADT_SCENARIOS_DIR", str(tmp_path))
    assert cli.main(["list", "--offline"]) == 1
    captured = capsys.readouterr()
    assert "Error: Could not read scenario" in captured.err
    assert "broken.json" in captured.err


# ============================================================ early failure modes


def test_main_unknown_scenario_fails_before_launching(clean_env, capsys):
    assert cli.main(["run", "--scenario", "nobody", "--offline"]) == 1
    captured = capsys.readouterr()
    assert "Error: Unknown scenario 'nobody'." in captured.err
    assert "Available: john-doe, priya-sharma." in captured.err
    assert "Demo app" not in captured.out
    assert "Run summary" not in captured.out


def test_main_unhealthy_base_url_fails_before_launching(clean_env, capsys):
    url = dead_url()
    assert cli.main(["demo", "--base-url", url, "--offline"]) == 1
    captured = capsys.readouterr()
    assert f"Error: No healthy WardFlow demo app was found at {url} (checked /health)." in captured.err
    assert "Demo app" not in captured.out
    assert "Run summary" not in captured.out


def test_main_ask_blank_command_fails_before_launching(clean_env, capsys):
    assert cli.main(["ask", "   ", "--offline"]) == 1
    captured = capsys.readouterr()
    assert "Error: ask needs a command" in captured.err
    assert "Demo app" not in captured.out


def test_main_ask_prints_plan_before_server_resolution_failure(clean_env, capsys):
    url = dead_url()
    assert cli.main(["ask", "admit John Doe bed=ED-1", "--offline", "--base-url", url]) == 1
    captured = capsys.readouterr()
    out = captured.out
    assert "Ask         : admit John Doe bed=ED-1" in out
    assert "Command     : admit" in out
    assert "Plan source : offline" in out
    assert "  scenario  : john-doe" in out
    assert '  overrides : {"admission": {"bed": "ED-1"}}' in out
    assert out.index("Ask         :") < out.index("Command     :") < out.index("Plan source : offline")
    assert "Demo app" not in out
    assert "No healthy WardFlow demo app was found" in captured.err
    assert "Run summary" not in out


# ====================================================================== helpers


def test_project_root_and_scenarios_dir(clean_env, tmp_path, monkeypatch):
    root = cli._project_root()
    assert root.name == "adt-automation"
    assert (root / "adt").is_dir()
    assert cli._scenarios_dir() == root / "scenarios"
    monkeypatch.setenv("ADT_SCENARIOS_DIR", str(tmp_path))
    assert cli._scenarios_dir() == tmp_path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 4310),
        ("", 4310),
        ("   ", 4310),
        ("4321", 4321),
        ("0", 0),
        ("65535", 65535),
        ("abc", 4310),
        ("-1", 4310),
        ("65536", 4310),
    ],
)
def test_default_port_env(clean_env, raw, expected):
    if raw is not None:
        clean_env.setenv("ADT_DEMO_PORT", raw)
    assert cli._default_port() == expected


def test_make_client_honours_force_offline(clean_env):
    clean_env.setenv("GEMINI_API_KEY", "AIzaSyA1b2C3d4E5f6G7h8I9j0")
    enabled, config = cli._make_client(False)
    assert enabled.available is True
    assert config.offline is False
    assert enabled.label == f"gemini:{DEFAULT_MODEL}"

    forced, forced_config = cli._make_client(True)
    assert forced.available is False
    assert forced_config.offline is True
    assert forced_config.api_key == "AIzaSyA1b2C3d4E5f6G7h8I9j0"
    assert forced.label == OFFLINE_LABEL

    clean_env.delenv("GEMINI_API_KEY", raising=False)
    missing, missing_config = cli._make_client(False)
    assert missing.available is False
    assert missing_config.has_key is False


@pytest.mark.parametrize(
    ("config", "force", "expected"),
    [
        (LlmConfig(), False, "no usable GEMINI_API_KEY"),
        (LlmConfig(api_key="AIzaSyA1b2C3d4E5f6G7h8I9j0"), False, ""),
        (LlmConfig(api_key="AIzaSyA1b2C3d4E5f6G7h8I9j0", offline=True), False, "offline mode"),
        (LlmConfig(), True, "offline mode"),
        (LlmConfig(api_key="AIzaSyA1b2C3d4E5f6G7h8I9j0", offline=True), True, "offline mode"),
    ],
)
def test_offline_reason_matrix(config, force, expected):
    assert cli._offline_reason(config, force) == expected


def test_pick_scenario_defaults_and_errors(scenarios):
    assert cli._pick_scenario(scenarios, None)[0] == "john-doe"
    assert cli._pick_scenario(scenarios, "   ")[0] == "john-doe"
    assert cli._pick_scenario(scenarios, "priya-sharma")[0] == "priya-sharma"
    with pytest.raises(cli.CliError) as excinfo:
        cli._pick_scenario(scenarios, "nobody")
    assert "Unknown scenario 'nobody'" in str(excinfo.value)
    assert "Available: john-doe, priya-sharma." in str(excinfo.value)
    assert "python -m adt list" in str(excinfo.value)


def test_pick_scenario_without_john_doe_uses_sorted_first(scenarios):
    subset = {"priya-sharma": scenarios["priya-sharma"]}
    assert cli._pick_scenario(subset, None)[0] == "priya-sharma"
    both_reordered = {"zoe": scenarios["priya-sharma"], "amy": scenarios["john-doe"]}
    assert cli._pick_scenario(both_reordered, None)[0] == "amy"


def test_pick_scenario_empty_folder_raises(clean_env, tmp_path, monkeypatch):
    monkeypatch.setenv("ADT_SCENARIOS_DIR", str(tmp_path))
    with pytest.raises(cli.CliError) as excinfo:
        cli._pick_scenario({}, None)
    assert "No scenario files were found in" in str(excinfo.value)
    assert str(tmp_path) in str(excinfo.value)


def test_load_scenarios_uses_env_dir(clean_env, scenarios):
    loaded = cli._load_scenarios()
    assert set(loaded) == {"john-doe", "priya-sharma"}


def test_print_plan_with_and_without_details(capsys):
    cli._print_plan(
        Plan(
            workflow="transfer",
            scenario="john-doe",
            patient_ref="REG-2026-0001",
            overrides={"transfer": {"to_bed": "ICU-1"}},
            source="gemini",
            note="from model",
        )
    )
    out = capsys.readouterr().out
    assert "Command     : transfer" in out
    assert "Plan source : gemini" in out
    assert "  scenario  : john-doe" in out
    assert "  patient   : REG-2026-0001" in out
    assert '  overrides : {"transfer": {"to_bed": "ICU-1"}}' in out
    assert "  note      : from model" in out

    cli._print_plan(Plan(workflow="admit"))
    plain = capsys.readouterr().out
    assert "Command     : admit" in plain
    assert "Plan source : offline" in plain
    assert "  scenario  : (default)" in plain
    assert "  patient   : (new patient from scenario)" in plain
    assert "overrides" not in plain and "note" not in plain


# ------------------------------------------------------------- _print_result


def make_result(**overrides):
    data = {
        "registration_number": "REG-2026-0001",
        "patient_name": "John Doe",
        "workflow": "full_cycle",
        "steps": [{"stage": "admit", "action": "Completed the admission form", "detail": "Admitted John Doe."}],
        "drafts": [{"name": "summary", "source": "template", "text": "A discharge summary."}],
        "heals": [],
        "record": {"status": "discharged", "full_name": "John Doe"},
    }
    data.update(overrides)
    return CycleResult(**data)


def test_print_result_standard_summary(capsys):
    result = make_result(
        drafts=[
            {"name": "summary", "source": "template", "text": "x" * 200},
            {"name": "education_note", "source": "gemini", "text": "Short   note\nwith lines."},
        ],
        heals=[
            {
                "action": "click",
                "description": "Submit button",
                "original": "#old",
                "healed": "#new",
            }
        ],
    )
    cli._print_result(result, verbose=False)
    out = capsys.readouterr().out
    assert "Run summary" in out
    assert "Patient      : John Doe" in out
    assert "Registration : REG-2026-0001" in out
    assert "Workflow     : full_cycle" in out
    assert "Final status : Discharged (discharged)" in out
    assert "Steps (1)" in out
    assert "  1. [admit] Completed the admission form — Admitted John Doe." in out
    assert "Drafts (2)" in out
    assert f"  - summary [template]: {'x' * 107}..." in out
    assert "  - education_note [gemini]: Short note with lines." in out
    assert "Selector heals (1)" in out
    assert "  - click: #old -> #new (Submit button)" in out
    assert "Final patient record:" not in out
    assert "Done: REG-2026-0001 | John Doe | full_cycle | 1 steps | 2 drafts | 1 heals" in out


def test_print_result_empty_steps_drafts_and_no_heals(capsys):
    cli._print_result(
        make_result(steps=[], drafts=[], heals=[], record={"status": "unknown_status"}), verbose=False
    )
    out = capsys.readouterr().out
    assert "Steps (0)\n  (none)" in out
    assert "Drafts (0)\n  (none)" in out
    assert "Selector heals: none" in out
    assert "Final status : unknown_status" in out
    assert "Done: REG-2026-0001 | John Doe | full_cycle | 0 steps | 0 drafts | 0 heals" in out


def test_print_result_verbose_shows_record_json_and_full_draft(capsys):
    long_text = "y" * 300
    result = make_result(
        drafts=[{"name": "summary", "source": "gemini", "text": long_text}],
        record={"status": "in_care", "bed": "ICU-1"},
    )
    cli._print_result(result, verbose=True)
    out = capsys.readouterr().out
    assert f"  - summary [gemini]: {long_text}" in out
    assert "Final status : In care (in_care)" in out
    assert "Final patient record:" in out
    assert '"bed": "ICU-1"' in out
    assert '"status": "in_care"' in out


def test_print_result_missing_record_status(capsys):
    cli._print_result(make_result(record=None, steps=[], drafts=[], heals=[]), verbose=False)
    out = capsys.readouterr().out
    assert "Final status : unknown" in out
    assert "Final patient record:" not in out


# --------------------------------------------------------------- _screenshot_path


def test_screenshot_path_names_and_collision_counter(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_project_root", lambda: tmp_path)

    class FixedDateTime:
        @classmethod
        def now(cls):
            return SimpleNamespace(strftime=lambda fmt: "20260102-030405")

    monkeypatch.setattr(cli, "datetime", FixedDateTime)
    args = Namespace(subcommand="demo", scenario="john-doe")

    first = cli._screenshot_path(args, "success")
    assert first == tmp_path / "screenshots" / "success-demo-john-doe-20260102-030405.png"
    assert first.parent.is_dir()
    first.write_bytes(b"png")

    second = cli._screenshot_path(args, "success")
    assert second == tmp_path / "screenshots" / "success-demo-john-doe-20260102-030405-2.png"
    second.write_bytes(b"png")
    third = cli._screenshot_path(args, "success")
    assert third.name == "success-demo-john-doe-20260102-030405-3.png"

    error = cli._screenshot_path(namespace := Namespace(subcommand="ask", scenario=None), "error")
    assert error.name == "error-ask-20260102-030405.png"
    assert namespace.subcommand == "ask"


# ------------------------------------------------------------ _resolve_browser_args


def test_resolve_browser_args_for_scenario(clean_env, scenarios, capsys):
    args = parse("run", "--scenario", "priya-sharma", "--offline")
    prepared = cli._resolve_browser_args(args)
    assert prepared["plan"] is None
    assert prepared["scenario_key"] == "priya-sharma"
    assert prepared["scenario"] == scenarios["priya-sharma"]
    assert prepared["scenarios"] == scenarios
    assert isinstance(prepared["client"], GeminiClient)
    assert prepared["client"].available is False
    assert capsys.readouterr().out == ""


def test_resolve_browser_args_default_scenario(clean_env, scenarios):
    prepared = cli._resolve_browser_args(parse("demo", "--offline"))
    assert prepared["scenario_key"] == "john-doe"


def test_resolve_browser_args_ask_builds_plan_and_prints(clean_env, scenarios, capsys):
    args = parse("ask", "admit", "Priya", "Sharma", "bed=ED-3", "--offline")
    prepared = cli._resolve_browser_args(args)
    plan = prepared["plan"]
    assert isinstance(plan, Plan)
    assert plan.workflow == "admit"
    assert plan.scenario == "priya-sharma"
    assert plan.overrides == {"admission": {"bed": "ED-3"}}
    assert plan.source == "offline"
    assert prepared["scenario"] is None
    out = capsys.readouterr().out
    assert "Ask         : admit Priya Sharma bed=ED-3" in out
    assert "Command     : admit" in out
    assert "  scenario  : priya-sharma" in out
    assert '  overrides : {"admission": {"bed": "ED-3"}}' in out


# ---------------------------------------------------------- server health/URLs


def test_healthy_live_server(live_server):
    assert cli._healthy(live_server.base_url) is True
    assert cli._healthy(live_server.base_url + "/") is True


def test_healthy_false_for_dead_or_invalid_url():
    url = dead_url()
    assert cli._healthy(url) is False
    assert cli._healthy("not a url") is False


def test_resolve_server_reuses_base_url_and_env(clean_env, live_server):
    args = parse("run", "--base-url", live_server.base_url + "/", "--offline")
    running = cli.resolve_server(args)
    assert running.base_url == live_server.base_url
    assert running.owned is False
    assert running.server is None
    running.close()  # no-op for a reused server; live_server stays up
    assert cli._healthy(live_server.base_url)

    clean_env.setenv("ADT_BASE_URL", live_server.base_url)
    running_env = cli.resolve_server(parse("run", "--offline"))
    assert running_env.base_url == live_server.base_url
    assert running_env.owned is False


def test_resolve_server_unhealthy_base_url_raises(clean_env):
    url = dead_url()
    with pytest.raises(cli.CliError) as excinfo:
        cli.resolve_server(parse("run", "--base-url", url, "--offline"))
    assert f"No healthy WardFlow demo app was found at {url} (checked /health)." in str(excinfo.value)
    assert "python -m adt serve" in str(excinfo.value)


def test_resolve_server_reuses_healthy_local_port(clean_env, live_server):
    args = parse("run", "--port", str(live_server.port), "--offline")
    running = cli.resolve_server(args)
    assert running.base_url == f"http://127.0.0.1:{live_server.port}"
    assert running.owned is False
    assert running.server is None


def test_resolve_server_starts_owned_ephemeral_server(clean_env, monkeypatch):
    monkeypatch.delenv("ADT_BASE_URL", raising=False)
    args = parse("run", "--port", "0", "--offline")
    running = cli.resolve_server(args)
    try:
        assert running.owned is True
        assert running.server is not None
        assert running.base_url.startswith("http://127.0.0.1:")
        assert not running.base_url.endswith(":0")
        assert cli._healthy(running.base_url) is True
        port = int(running.base_url.rsplit(":", 1)[1])
        assert port == running.server.server_port
    finally:
        running.close()
    assert running.server is None
    assert cli._healthy(running.base_url) is False
    running.close()  # closing twice is safe


@pytest.mark.parametrize("port", ["-1", "65536", "70000"])
def test_resolve_server_invalid_port_raises(clean_env, port):
    with pytest.raises(cli.CliError) as excinfo:
        cli.resolve_server(parse("run", "--port", port, "--offline"))
    assert f"Invalid port {port}" in str(excinfo.value)
    assert "between 0 and 65535" in str(excinfo.value)


def test_resolve_server_uses_env_port_when_no_flag(clean_env):
    # Port 0 via env is valid and yields an ephemeral owned server.
    clean_env.setenv("ADT_DEMO_PORT", "0")
    running = cli.resolve_server(parse("run", "--offline"))
    try:
        assert running.owned is True
        assert cli._healthy(running.base_url)
    finally:
        running.close()


def test_running_server_dataclass_defaults():
    running = cli.RunningServer(base_url="http://example.test")
    assert running.owned is False
    assert running.server is None
    assert running.thread is None
    running.close()


# --------------------------------------------------------------- pacing (--slow)


def test_parser_slow_defaults_to_none_and_accepts_seconds():
    assert parse("demo").slow is None
    assert parse("run", "--slow", "0.5").slow == 0.5
    assert parse("ask", "assess Priya Sharma", "--slow", "0").slow == 0.0


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["demo", "--offline"], 0),
        (["demo", "--offline", "--headed"], 250),
        (["demo", "--offline", "--slow", "0.6"], 600),
        (["demo", "--offline", "--slow", "0"], 0),
        (["demo", "--offline", "--headed", "--slow", "0"], 0),
        (["demo", "--offline", "--headed", "--slow", "0.1"], 100),
    ],
)
def test_delay_ms_defaults_and_slow_override(clean_env, argv, expected):
    assert cli._delay_ms(parse(*argv)) == expected


@pytest.mark.parametrize("bad", ["-0.1", "nan", "inf"])
def test_delay_ms_rejects_negative_or_non_finite(bad):
    with pytest.raises(cli.CliError) as excinfo:
        cli._delay_ms(Namespace(headed=True, slow=float(bad)))
    assert "--slow must be a number of seconds, zero or greater." in str(excinfo.value)


def test_delay_ms_reads_namespace_without_slow_attribute(clean_env):
    assert cli._delay_ms(Namespace(headed=False)) == 0
    assert cli._delay_ms(Namespace(headed=True)) == 250


@pytest.mark.parametrize(
    ("env_value", "argv", "expected"),
    [
        ("0.4", ["demo", "--offline"], 400),
        ("0.4", ["demo", "--offline", "--headed"], 400),
        ("0", ["demo", "--offline", "--headed"], 0),
        ("1.5", ["demo", "--offline"], 1500),
        ("0.4", ["demo", "--offline", "--slow", "0.1"], 100),
        ("0.4", ["demo", "--offline", "--slow", "0"], 0),
        ("  ", ["demo", "--offline", "--headed"], 250),
        ("", ["demo", "--offline"], 0),
    ],
)
def test_delay_ms_env_variable_and_precedence(clean_env, env_value, argv, expected):
    clean_env.setenv("ADT_SLOW_SECONDS", env_value)
    assert cli._delay_ms(parse(*argv)) == expected


@pytest.mark.parametrize("bad", ["abc", "-0.5", "nan", "inf", "1,5"])
def test_delay_ms_rejects_invalid_env_value(clean_env, bad):
    clean_env.setenv("ADT_SLOW_SECONDS", bad)
    with pytest.raises(cli.CliError) as excinfo:
        cli._delay_ms(parse("demo", "--offline"))
    assert "ADT_SLOW_SECONDS must be a number of seconds, zero or greater." in str(excinfo.value)


def test_resolve_browser_args_reads_slow_env(clean_env, scenarios):
    clean_env.setenv("ADT_SLOW_SECONDS", "0.3")
    assert cli._resolve_browser_args(parse("run", "--offline"))["delay_ms"] == 300
    assert cli._resolve_browser_args(parse("run", "--offline", "--slow", "0.2"))["delay_ms"] == 200


def test_resolve_browser_args_includes_delay_ms(clean_env, scenarios):
    assert cli._resolve_browser_args(parse("run", "--offline"))["delay_ms"] == 0
    assert cli._resolve_browser_args(parse("run", "--offline", "--headed"))["delay_ms"] == 250
    assert cli._resolve_browser_args(parse("run", "--offline", "--slow", "0.4"))["delay_ms"] == 400
    prepared = cli._resolve_browser_args(parse("ask", "assess Priya Sharma", "--offline", "--headed"))
    assert prepared["delay_ms"] == 250
    assert prepared["plan"].workflow == "assess"


# --------------------------------------------------------------- HITL (--hitl)


def test_parser_hitl_flags_defaults_toggles_and_timeout():
    for argv in (("demo",), ("run",), ("ask", "admit Priya Sharma")):
        args = parse(*argv)
        assert args.hitl is None
        assert args.hitl_timeout is None

    assert parse("demo", "--offline", "--hitl").hitl is True
    assert parse("run", "--offline", "--no-hitl").hitl is False
    asked = parse("ask", "admit Priya Sharma", "--offline", "--hitl", "--hitl-timeout", "30")
    assert asked.hitl is True and asked.hitl_timeout == 30.0
    assert parse("demo", "--offline", "--hitl-timeout", "0").hitl_timeout == 0.0
    assert parse("demo", "--offline", "--hitl-timeout", "12.5").hitl_timeout == 12.5


@pytest.mark.parametrize(
    ("env_value", "argv", "expected"),
    [
        (None, ["demo", "--offline"], False),
        ("", ["demo", "--offline"], False),
        ("1", ["demo", "--offline"], True),
        ("true", ["demo", "--offline"], True),
        (" TRUE ", ["demo", "--offline"], True),
        ("t", ["demo", "--offline"], True),
        ("yes", ["demo", "--offline"], True),
        ("y", ["demo", "--offline"], True),
        ("on", ["demo", "--offline"], True),
        ("0", ["demo", "--offline"], False),
        ("false", ["demo", "--offline"], False),
        ("no", ["demo", "--offline"], False),
        ("n", ["demo", "--offline"], False),
        ("off", ["demo", "--offline"], False),
        ("f", ["demo", "--offline"], False),
        ("1", ["demo", "--offline", "--no-hitl"], False),
        ("0", ["demo", "--offline", "--hitl"], True),
        # An explicit flag wins over the environment, even if the env value is invalid.
        ("maybe", ["demo", "--offline", "--hitl"], True),
        ("maybe", ["demo", "--offline", "--no-hitl"], False),
    ],
)
def test_hitl_enabled_env_values_and_flag_precedence(clean_env, env_value, argv, expected):
    if env_value is not None:
        clean_env.setenv("ADT_HITL", env_value)
    assert cli._hitl_enabled(parse(*argv)) is expected


@pytest.mark.parametrize("bad", ["maybe", "2", "enabled", "truthy"])
def test_hitl_enabled_rejects_invalid_env_value(clean_env, bad):
    clean_env.setenv("ADT_HITL", bad)
    with pytest.raises(cli.CliError) as excinfo:
        cli._hitl_enabled(parse("demo", "--offline"))
    assert str(excinfo.value) == (
        "ADT_HITL must be a boolean value (1/0, true/false, yes/no, on/off)."
    )


@pytest.mark.parametrize(
    ("env_value", "flag_value", "expected"),
    [
        (None, None, 900.0),
        ("", None, 900.0),
        ("   ", None, 900.0),
        ("30", None, 30.0),
        ("0", None, 0.0),
        ("0.5", None, 0.5),
        ("30", 12.5, 12.5),
        ("30", 0.0, 0.0),
        # The explicit flag wins even when the environment value is invalid.
        ("bogus", 5.0, 5.0),
        ("-2", 5.0, 5.0),
    ],
)
def test_hitl_timeout_env_values_and_flag_precedence(
    clean_env, env_value, flag_value, expected
):
    if env_value is not None:
        clean_env.setenv("ADT_HITL_TIMEOUT_S", env_value)
    argv = ["demo", "--offline"]
    if flag_value is not None:
        argv += ["--hitl-timeout", str(flag_value)]
    assert cli._hitl_timeout_s(parse(*argv)) == expected


@pytest.mark.parametrize("bad", ["abc", "-1", "-0.1", "nan", "inf", "-inf", "1,5"])
def test_hitl_timeout_rejects_invalid_env_value(clean_env, bad):
    clean_env.setenv("ADT_HITL_TIMEOUT_S", bad)
    with pytest.raises(cli.CliError) as excinfo:
        cli._hitl_timeout_s(parse("demo", "--offline"))
    assert str(excinfo.value) == (
        "ADT_HITL_TIMEOUT_S must be a number of seconds, zero or greater."
    )


@pytest.mark.parametrize("bad", ["-1", "-0.1", "nan", "inf", "-inf"])
def test_hitl_timeout_rejects_invalid_flag_value(clean_env, bad):
    args = parse("demo", "--offline", f"--hitl-timeout={bad}")
    with pytest.raises(cli.CliError) as excinfo:
        cli._hitl_timeout_s(args)
    assert str(excinfo.value) == (
        "--hitl-timeout must be a number of seconds, zero or greater."
    )


def test_reviewer_name_env_trim_default_and_max_length(clean_env):
    assert cli._reviewer_name() == ""
    clean_env.setenv("ADT_REVIEWER", "  Dr. Anita Rao  ")
    assert cli._reviewer_name() == "Dr. Anita Rao"
    clean_env.setenv("ADT_REVIEWER", "   ")
    assert cli._reviewer_name() == ""
    clean_env.setenv("ADT_REVIEWER", "x" * 80)
    assert cli._reviewer_name() == "x" * 80
    clean_env.setenv("ADT_REVIEWER", "x" * 81)
    with pytest.raises(cli.CliError) as excinfo:
        cli._reviewer_name()
    assert str(excinfo.value) == "ADT_REVIEWER is too long (max 80 characters)."


def test_review_url_encodes_reviewer_query():
    assert cli._review_url("http://127.0.0.1:4310") == "http://127.0.0.1:4310/review"
    assert cli._review_url("http://127.0.0.1:4310/") == "http://127.0.0.1:4310/review"
    assert cli._review_url("http://127.0.0.1:4310", "Dr. Rao") == (
        "http://127.0.0.1:4310/review?reviewer=Dr.+Rao"
    )
    assert cli._review_url("http://127.0.0.1:4310/", "A&B C") == (
        "http://127.0.0.1:4310/review?reviewer=A%26B+C"
    )


def test_resolve_browser_args_reads_hitl_env_and_flags(clean_env, capsys):
    default = cli._resolve_browser_args(parse("demo", "--offline"))
    assert default["hitl"] is False
    assert default["hitl_timeout_s"] == 900.0
    assert default["reviewer"] == ""

    clean_env.setenv("ADT_HITL", "yes")
    clean_env.setenv("ADT_HITL_TIMEOUT_S", "12.5")
    clean_env.setenv("ADT_REVIEWER", "Dr. Rao")
    prepared = cli._resolve_browser_args(parse("run", "--offline"))
    assert prepared["hitl"] is True
    assert prepared["hitl_timeout_s"] == 12.5
    assert prepared["reviewer"] == "Dr. Rao"

    overridden = cli._resolve_browser_args(
        parse("run", "--offline", "--no-hitl", "--hitl-timeout", "0.5")
    )
    assert overridden["hitl"] is False
    assert overridden["hitl_timeout_s"] == 0.5
    assert overridden["reviewer"] == "Dr. Rao"

    asked = cli._resolve_browser_args(
        parse("ask", "admit Priya Sharma bed=ED-3", "--offline", "--hitl")
    )
    assert asked["hitl"] is True and asked["hitl_timeout_s"] == 12.5
    assert asked["reviewer"] == "Dr. Rao"
    assert asked["plan"] is not None and asked["plan"].workflow == "admit"
    assert "Ask         : admit Priya Sharma bed=ED-3" in capsys.readouterr().out


def test_resolve_browser_args_rejects_invalid_hitl_settings_before_plan(clean_env, capsys):
    cases = [
        ({"ADT_HITL": "maybe"}, "ADT_HITL must be a boolean value (1/0, true/false, yes/no, on/off)."),
        (
            {"ADT_HITL": "1", "ADT_HITL_TIMEOUT_S": "abc"},
            "ADT_HITL_TIMEOUT_S must be a number of seconds, zero or greater.",
        ),
        (
            {"ADT_HITL": "1", "ADT_HITL_TIMEOUT_S": "-2"},
            "ADT_HITL_TIMEOUT_S must be a number of seconds, zero or greater.",
        ),
        (
            {"ADT_HITL": "1", "ADT_REVIEWER": "x" * 81},
            "ADT_REVIEWER is too long (max 80 characters).",
        ),
    ]
    for extra, message in cases:
        for name in ("ADT_HITL", "ADT_HITL_TIMEOUT_S", "ADT_REVIEWER"):
            clean_env.delenv(name, raising=False)
        for name, value in extra.items():
            clean_env.setenv(name, value)

        with pytest.raises(cli.CliError) as excinfo:
            cli._resolve_browser_args(parse("demo", "--offline"))
        assert str(excinfo.value) == message

        # For ask, the invalid config fails before the plan is printed.
        with pytest.raises(cli.CliError) as excinfo:
            cli._resolve_browser_args(
                parse("ask", "admit Priya Sharma bed=ED-3", "--offline")
            )
        assert str(excinfo.value) == message
    assert capsys.readouterr().out == ""


def test_print_result_includes_reviews_block_when_present(capsys):
    result = make_result(
        reviews=[
            {
                "id": "REV-0001", "kind": "stage", "stage": "admit", "target": "admit",
                "decision": "approved", "reviewer": "Dr. Rao", "note": "Looks good", "edited": False,
            },
            {
                "id": "REV-0002", "kind": "draft", "stage": "transfer", "target": "handoff_note",
                "decision": "approved", "reviewer": "Dr. Rao", "note": "", "edited": True,
            },
            {
                "id": "REV-0003", "kind": "draft", "stage": "discharge", "target": "summary",
                "decision": "rejected", "reviewer": "Reviewer", "note": "Too short", "edited": False,
            },
            {
                "id": "REV-0004", "kind": "stage", "stage": "discharge", "target": "discharge",
                "decision": "approved", "reviewer": "", "note": "", "edited": False,
            },
        ]
    )
    cli._print_result(result, verbose=False)
    out = capsys.readouterr().out
    assert "Drafts (1)" in out
    assert "Reviews (4)" in out
    assert "  1. [REV-0001] stage:admit — approved by Dr. Rao — Looks good" in out
    assert "  2. [REV-0002] draft:handoff_note — approved by Dr. Rao (edited)" in out
    assert "  3. [REV-0003] draft:summary — rejected — Too short" in out
    assert "  4. [REV-0004] stage:discharge — approved by Reviewer" in out
    assert out.index("Drafts (1)") < out.index("Reviews (4)") < out.index("Selector heals: none")


def test_print_result_omits_reviews_block_when_no_reviews(capsys):
    cli._print_result(make_result(), verbose=False)
    out = capsys.readouterr().out
    assert "Reviews (" not in out
    assert "Drafts (1)" in out and "Selector heals: none" in out
