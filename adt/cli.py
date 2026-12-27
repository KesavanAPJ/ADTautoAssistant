"""Command-line launcher for the WardFlow ADT automation.

The launcher is the stage manager: it reads the command, starts (or reuses) the
Flask demo hospital, prepares the Gemini client and plan, opens Chromium, hands
the page to ``AdtRunner`` and prints a readable summary.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlencode

from adt.llm.gemini import GeminiClient, LlmConfig
from adt.llm.planner import Plan, plan_command
from adt.models import STAGES, STATUS_LABELS, Scenario, load_scenarios

DEFAULT_PORT = 4310
DEFAULT_SCENARIO = "john-doe"
# Pacing delay (seconds) between browser actions/stages for --headed runs.
DEFAULT_SLOW_SECONDS = 0.25
# Default seconds to wait for each human review decision (0 waits indefinitely).
DEFAULT_HITL_TIMEOUT_S = 900.0
HITL_TRUE_VALUES = ("1", "true", "t", "yes", "y", "on")
HITL_FALSE_VALUES = ("", "0", "false", "f", "no", "n", "off")


class CliError(RuntimeError):
    """A user-facing launcher error (bad scenario, port busy, server missing...)."""


@dataclass
class RunningServer:
    """A demo hospital either started in-process or reused at an existing URL."""

    base_url: str
    owned: bool = False
    server: Any = None
    thread: threading.Thread | None = None

    def close(self) -> None:
        if not self.owned or self.server is None:
            return
        try:
            self.server.shutdown()
        except Exception:
            pass
        try:
            self.server.server_close()
        except Exception:
            pass
        if self.thread is not None:
            self.thread.join(timeout=3)
        self.server = None


# --------------------------------------------------------------------- helpers
def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _scenarios_dir() -> Path:
    env = (os.environ.get("ADT_SCENARIOS_DIR") or "").strip()
    if env:
        return Path(env)
    return _project_root() / "scenarios"


def _load_scenarios() -> dict[str, Scenario]:
    try:
        return load_scenarios(_scenarios_dir())
    except ValueError as exc:
        raise CliError(str(exc)) from exc


def _default_port() -> int:
    raw = (os.environ.get("ADT_DEMO_PORT") or "").strip()
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        return DEFAULT_PORT
    return port if 0 <= port <= 65535 else DEFAULT_PORT


def _make_client(force_offline: bool) -> tuple[GeminiClient, LlmConfig]:
    config = LlmConfig.from_env()
    if force_offline:
        config = LlmConfig(
            api_key=config.api_key,
            model=config.model,
            timeout_ms=config.timeout_ms,
            offline=True,
        )
    return GeminiClient(config), config


def _offline_reason(config: LlmConfig, force_offline: bool) -> str:
    if force_offline or config.offline:
        return "offline mode"
    if not config.has_key:
        return "no usable GEMINI_API_KEY"
    return ""


def _healthy(base_url: str) -> bool:
    url = base_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=1.0) as response:
            if getattr(response, "status", 200) != 200:
                return False
            payload = json.loads(response.read().decode("utf-8"))
            return isinstance(payload, dict) and payload.get("status") == "ok"
    except Exception:
        return False


def _port_in_use(port: int) -> bool:
    if port <= 0:
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.4)
            return sock.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return False


def _start_owned_server(port: int, verbose: bool) -> RunningServer:
    from werkzeug.serving import make_server

    from adt.server.app import create_app
    from adt.server.store import Store

    logging.getLogger("werkzeug").setLevel(logging.INFO if verbose else logging.ERROR)
    try:
        server = make_server("127.0.0.1", port, create_app(Store()), threaded=True)
    except (OSError, SystemExit) as exc:
        raise CliError(f"Could not start the demo server on port {port}: {exc}") from None

    actual_port = server.server_port
    base_url = f"http://127.0.0.1:{actual_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="adt-demo-server")
    thread.start()

    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        if _healthy(base_url):
            return RunningServer(base_url=base_url, owned=True, server=server, thread=thread)
        time.sleep(0.05)

    try:
        server.shutdown()
        server.server_close()
    except Exception:
        pass
    raise CliError(f"The demo server started on port {actual_port} but did not become healthy in time.")


def resolve_server(args: argparse.Namespace, verbose: bool = False) -> RunningServer:
    """Connect to --base-url / ADT_BASE_URL, or start/reuse a local demo server."""
    base_url = (getattr(args, "base_url", None) or os.environ.get("ADT_BASE_URL") or "").strip()
    if base_url:
        base_url = base_url.rstrip("/")
        if not _healthy(base_url):
            raise CliError(
                f"No healthy WardFlow demo app was found at {base_url} (checked /health). "
                "Start one with 'python -m adt serve' or omit --base-url to let the launcher start it."
            )
        return RunningServer(base_url=base_url, owned=False)

    port = getattr(args, "port", None)
    if port is None:
        port = _default_port()
    if port < 0 or port > 65535:
        raise CliError(f"Invalid port {port}; choose a number between 0 and 65535.")

    candidate = f"http://127.0.0.1:{port}"
    if port > 0 and _healthy(candidate):
        return RunningServer(base_url=candidate, owned=False)
    if _port_in_use(port):
        raise CliError(
            f"Port {port} is already in use by another program. "
            "Choose another --port or pass --base-url to reuse an existing demo app."
        )
    return _start_owned_server(port, verbose)


# --------------------------------------------------------------------- commands
def _print_plan(plan: Plan) -> None:
    print(f"Command     : {plan.workflow}")
    print(f"Plan source : {plan.source}")
    print(f"  scenario  : {plan.scenario or '(default)'}")
    print(f"  patient   : {plan.patient_ref or '(new patient from scenario)'}")
    if plan.overrides:
        print(f"  overrides : {json.dumps(plan.overrides, ensure_ascii=False)}")
    if plan.note:
        print(f"  note      : {plan.note}")


def _pick_scenario(scenarios: dict[str, Scenario], requested: str | None) -> tuple[str, Scenario]:
    if not scenarios:
        raise CliError(
            f"No scenario files were found in {_scenarios_dir()}. "
            "Add JSON scenarios there or set ADT_SCENARIOS_DIR."
        )
    key = (requested or "").strip()
    if not key:
        key = DEFAULT_SCENARIO if DEFAULT_SCENARIO in scenarios else sorted(scenarios)[0]
    if key not in scenarios:
        raise CliError(
            f"Unknown scenario {key!r}. Available: {', '.join(sorted(scenarios))}. "
            "Run 'python -m adt list' to see them."
        )
    return key, scenarios[key]


def _screenshot_path(args: argparse.Namespace, prefix: str) -> Path:
    directory = _project_root() / "screenshots"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parts = [prefix, str(args.subcommand)]
    if getattr(args, "scenario", None):
        parts.append(str(args.scenario))
    base = "-".join(parts) + f"-{stamp}"
    path = directory / f"{base}.png"
    counter = 2
    while path.exists():
        path = directory / f"{base}-{counter}.png"
        counter += 1
    return path


def _print_result(result: Any, verbose: bool) -> None:
    record = result.record if isinstance(result.record, dict) else {}
    status = str(record.get("status") or "unknown")
    status_label = STATUS_LABELS.get(status, status)

    print()
    print("Run summary")
    print("-----------")
    print(f"Patient      : {result.patient_name}")
    print(f"Registration : {result.registration_number}")
    print(f"Workflow     : {result.workflow}")
    print(f"Final status : {status_label}" + (f" ({status})" if status_label != status else ""))

    print(f"Steps ({len(result.steps)})")
    for index, step in enumerate(result.steps, 1):
        print(
            f"  {index}. [{step.get('stage', '')}] {step.get('action', '')} — {step.get('detail', '')}"
        )
    if not result.steps:
        print("  (none)")

    print(f"Drafts ({len(result.drafts)})")
    for draft in result.drafts:
        text = " ".join(str(draft.get("text") or "").split())
        if not verbose and len(text) > 110:
            text = text[:107].rstrip() + "..."
        print(f"  - {draft.get('name', 'draft')} [{draft.get('source', '')}]: {text}")
    if not result.drafts:
        print("  (none)")

    reviews = getattr(result, "reviews", None) or []
    if reviews:
        print(f"Reviews ({len(reviews)})")
        for index, review in enumerate(reviews, 1):
            kind = str(review.get("kind") or "review")
            target = str(
                review.get("target")
                or review.get("draft_name")
                or review.get("stage")
                or ""
            )
            status = str(review.get("decision") or review.get("status") or "")
            if status == "approved":
                detail = f"approved by {review.get('reviewer') or 'Reviewer'}"
            else:
                detail = status or "decided"
            if review.get("edited"):
                detail += " (edited)"
            note = str(review.get("note") or "").strip()
            if note:
                detail += f" — {note}"
            print(f"  {index}. [{review.get('id', '')}] {kind}:{target} — {detail}")

    if result.heals:
        print(f"Selector heals ({len(result.heals)})")
        for heal in result.heals:
            print(
                f"  - {heal.get('action', '')}: {heal.get('original', '')} -> "
                f"{heal.get('healed', '')} ({heal.get('description', '')})"
            )
    else:
        print("Selector heals: none")

    if verbose and record:
        print("Final patient record:")
        print(json.dumps(record, indent=2, ensure_ascii=False))

    print(
        f"Done: {result.registration_number} | {result.patient_name} | {result.workflow} | "
        f"{len(result.steps)} steps | {len(result.drafts)} drafts | {len(result.heals)} heals"
    )


def _cmd_list(args: argparse.Namespace) -> int:
    force_offline = bool(getattr(args, "offline", False))
    scenarios = _load_scenarios()
    client, config = _make_client(force_offline)

    print(f"Scenarios ({len(scenarios)}) in {_scenarios_dir()}")
    if not scenarios:
        print("  (none found)")
    for key in sorted(scenarios):
        scenario = scenarios[key]
        name = f"{scenario.patient.get('first_name', '')} {scenario.patient.get('last_name', '')}".strip()
        title = scenario.title or name or "(untitled)"
        print(f"  {key:<16} {title}")
        if args.verbose:
            bed = scenario.admission.get("bed", "")
            print(f"  {'':<16} patient: {name or '(unnamed)'} | admission bed: {bed or '(none)'}")

    print()
    print(f"AI    : {client.label}")
    reason = _offline_reason(config, force_offline)
    if reason:
        print(f"        ({reason})")
    else:
        print(f"        using {config.model} (timeout {config.timeout_ms} ms)")
    print(f"Port  : {_default_port()} (default for demo/run/ask; override with --port)")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    running = resolve_server(args, verbose=bool(args.verbose))
    if not running.owned:
        print(f"Demo hospital already running at {running.base_url}")
        return 0
    print(f"WardFlow demo hospital running at {running.base_url}")
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping demo server.")
        return 130
    finally:
        running.close()


def _delay_ms(args: argparse.Namespace) -> int:
    """Pacing delay in milliseconds: --slow, then ADT_SLOW_SECONDS, then the headed default."""
    raw = getattr(args, "slow", None)
    source = "--slow"
    if raw is None:
        env_raw = (os.environ.get("ADT_SLOW_SECONDS") or "").strip()
        if env_raw:
            source = "ADT_SLOW_SECONDS"
            try:
                raw = float(env_raw)
            except ValueError:
                raise CliError("ADT_SLOW_SECONDS must be a number of seconds, zero or greater.") from None
        else:
            raw = DEFAULT_SLOW_SECONDS if bool(getattr(args, "headed", False)) else 0.0
    if not math.isfinite(raw) or raw < 0:
        raise CliError(f"{source} must be a number of seconds, zero or greater.")
    return int(round(raw * 1000))


def _hitl_enabled(args: argparse.Namespace) -> bool:
    """HITL on/off: --hitl/--no-hitl, then ADT_HITL, then off by default."""
    flag = getattr(args, "hitl", None)
    if flag is not None:
        return bool(flag)
    raw = (os.environ.get("ADT_HITL") or "").strip().lower()
    if raw in HITL_TRUE_VALUES:
        return True
    if raw in HITL_FALSE_VALUES:
        return False
    raise CliError("ADT_HITL must be a boolean value (1/0, true/false, yes/no, on/off).")


def _hitl_timeout_s(args: argparse.Namespace) -> float:
    """Per-review timeout in seconds: --hitl-timeout, then ADT_HITL_TIMEOUT_S, then 900."""
    raw = getattr(args, "hitl_timeout", None)
    source = "--hitl-timeout"
    if raw is None:
        env_raw = (os.environ.get("ADT_HITL_TIMEOUT_S") or "").strip()
        if env_raw:
            source = "ADT_HITL_TIMEOUT_S"
            try:
                raw = float(env_raw)
            except ValueError:
                raise CliError(f"{source} must be a number of seconds, zero or greater.") from None
        else:
            raw = DEFAULT_HITL_TIMEOUT_S
    if not math.isfinite(raw) or raw < 0:
        raise CliError(f"{source} must be a number of seconds, zero or greater.")
    return float(raw)


def _reviewer_name() -> str:
    reviewer = (os.environ.get("ADT_REVIEWER") or "").strip()
    if len(reviewer) > 80:
        raise CliError("ADT_REVIEWER is too long (max 80 characters).")
    return reviewer


def _review_url(base_url: str, reviewer: str = "") -> str:
    url = f"{base_url.rstrip('/')}/review"
    if reviewer:
        url += "?" + urlencode({"reviewer": reviewer})
    return url


def _resolve_browser_args(args: argparse.Namespace) -> dict[str, Any]:
    """Load scenarios and (for ask) build the plan before any server/browser starts."""
    force_offline = bool(getattr(args, "offline", False))
    client, _config = _make_client(force_offline)
    scenarios = _load_scenarios()
    delay_ms = _delay_ms(args)
    hitl = _hitl_enabled(args)
    hitl_timeout_s = _hitl_timeout_s(args)
    reviewer = _reviewer_name()

    if args.subcommand == "ask":
        text = " ".join(args.text).strip()
        if not text:
            raise CliError('ask needs a command, e.g. python -m adt ask "run full cycle for John Doe".')
        plan = plan_command(text, scenarios, client)
        print(f"Ask         : {text}")
        _print_plan(plan)
        return {
            "client": client,
            "scenarios": scenarios,
            "plan": plan,
            "scenario": None,
            "delay_ms": delay_ms,
            "hitl": hitl,
            "hitl_timeout_s": hitl_timeout_s,
            "reviewer": reviewer,
        }

    key, scenario = _pick_scenario(scenarios, getattr(args, "scenario", None))
    return {
        "client": client,
        "scenarios": scenarios,
        "plan": None,
        "scenario": scenario,
        "scenario_key": key,
        "delay_ms": delay_ms,
        "hitl": hitl,
        "hitl_timeout_s": hitl_timeout_s,
        "reviewer": reviewer,
    }


def _cmd_browser(args: argparse.Namespace) -> int:
    from playwright.sync_api import sync_playwright

    from adt.automation import AdtRunner

    prepared = _resolve_browser_args(args)
    client: GeminiClient = prepared["client"]
    scenarios: dict[str, Scenario] = prepared["scenarios"]
    plan: Plan | None = prepared["plan"]
    scenario: Scenario | None = prepared["scenario"]
    delay_ms: int = prepared["delay_ms"]
    hitl: bool = prepared["hitl"]
    hitl_timeout_s: float = prepared["hitl_timeout_s"]
    reviewer: str = prepared["reviewer"]

    running = resolve_server(args, verbose=bool(args.verbose))
    review_url = _review_url(running.base_url, reviewer) if hitl else ""
    try:
        print(f"Demo app    : {running.base_url} ({'reused existing' if not running.owned else 'started in-process'})")
        print(f"AI          : {client.label}")
        print(f"Browser     : Chromium ({'headed' if args.headed else 'headless'})")
        if delay_ms > 0:
            print(f"Pace        : {delay_ms} ms per action")
        if hitl:
            print(f"Review URL  : {review_url}", flush=True)

        def _on_review(review: dict[str, Any]) -> None:
            kind = str(review.get("kind") or "review")
            stage = str(review.get("stage") or "")
            title = str(review.get("title") or "")
            print(
                f"Review needed: {review.get('id', '')} [{kind}: {stage}] {title} — open {review_url}",
                flush=True,
            )

        if scenario is not None:
            print(f"Scenario    : {prepared.get('scenario_key')} — {scenario.title or prepared.get('scenario_key')}")
        if plan is None:
            print(f"Through     : {args.through}")
        elif args.through:
            print(f"Through     : {args.through}")

        result = None
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=not args.headed)
                context = browser.new_context(viewport={"width": 1366, "height": 950})
                page = context.new_page()
                try:
                    runner = AdtRunner(
                        page,
                        running.base_url,
                        client,
                        delay_ms=delay_ms,
                        hitl=hitl,
                        review_timeout_s=hitl_timeout_s,
                        on_review=_on_review if hitl else None,
                    )
                    if plan is not None:
                        result = runner.run_plan(plan, scenarios, through=args.through)
                    else:
                        assert scenario is not None
                        result = runner.run_scenario(scenario, through=args.through or "discharge")
                    if args.screenshot:
                        shot = _screenshot_path(args, "success")
                        page.screenshot(path=str(shot), full_page=True)
                        print(f"Screenshot  : {shot}")
                except Exception:
                    if args.screenshot:
                        try:
                            shot = _screenshot_path(args, "error")
                            page.screenshot(path=str(shot), full_page=True)
                            print(f"Error screenshot: {shot}", file=sys.stderr)
                        except Exception:
                            pass
                    raise
                finally:
                    if args.keep_open:
                        try:
                            input("Press Enter to close the browser...")
                        except (EOFError, KeyboardInterrupt):
                            pass
                    try:
                        browser.close()
                    except Exception:
                        pass
        finally:
            running.close()

        _print_result(result, verbose=bool(args.verbose))
        return 0
    except Exception:
        running.close()
        raise


# --------------------------------------------------------------------- parser
def _add_offline_verbose(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline mode (no Gemini calls; templates + rule parser).",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Show extra detail in the output.")


def _add_browser_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--headed", action="store_true", help="Show the Chromium window while running.")
    parser.add_argument(
        "--screenshot",
        action="store_true",
        help="Save a full-page screenshot of the final page to screenshots/.",
    )
    parser.add_argument(
        "--slow",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Pause between browser actions and stages, in seconds "
            f"(env: ADT_SLOW_SECONDS; default: {DEFAULT_SLOW_SECONDS:g} with --headed, "
            "0 when headless; use --slow 0 to disable)."
        ),
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Leave the browser window open and wait for Enter before closing it.",
    )
    parser.add_argument(
        "--hitl",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Pause before every stage submission and generated draft until a human approves, "
            "edits, or rejects it on the web review page (env: ADT_HITL; --no-hitl disables)."
        ),
    )
    parser.add_argument(
        "--hitl-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Seconds to wait for each human review decision, 0 to wait indefinitely "
            f"(env: ADT_HITL_TIMEOUT_S; default {DEFAULT_HITL_TIMEOUT_S:g})."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Use an already-running demo hospital at this URL instead of starting one (env: ADT_BASE_URL).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Port for the in-process demo hospital (env: ADT_DEMO_PORT, default {DEFAULT_PORT}).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adt",
        description="WardFlow ADT automation — drive the demo hospital in a real browser, step by step.",
        epilog=(
            "Examples:\n"
            "  python -m adt list\n"
            "  python -m adt demo --headed\n"
            "  python -m adt run --scenario priya-sharma --through assess\n"
            '  python -m adt ask "run full cycle for Priya Sharma transfer reason=\'closer monitoring\'"\n'
            "  python -m adt serve --port 4310\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="subcommand", metavar="COMMAND")

    demo = sub.add_parser(
        "demo",
        help="Run a bundled scenario end-to-end in Chromium.",
        description="Start (or reuse) the demo hospital, run a scenario in Chromium, print the summary and clean up.",
    )
    demo.add_argument(
        "--scenario", "-s", default=None,
        help="Scenario key to run (default: john-doe if present, otherwise the first alphabetically).",
    )
    demo.add_argument(
        "--through", choices=STAGES, default="discharge", metavar="STAGE",
        help="Stop after this stage (admit, assess, care, transfer, discharge; default: discharge).",
    )
    _add_browser_flags(demo)
    _add_offline_verbose(demo)

    run = sub.add_parser(
        "run",
        help="Run a chosen scenario (optionally stopping early).",
        description="Run one scenario from the scenarios folder in Chromium.",
    )
    run.add_argument(
        "--scenario", "-s", default=None,
        help="Scenario key to run (default: john-doe if present, otherwise the first alphabetically).",
    )
    run.add_argument(
        "--through", choices=STAGES, default="discharge", metavar="STAGE",
        help="Stop after this stage (admit, assess, care, transfer, discharge; default: discharge).",
    )
    _add_browser_flags(run)
    _add_offline_verbose(run)

    ask = sub.add_parser(
        "ask",
        help="Turn a plain-English command into a plan and run it.",
        description="Understand a plain-English ADT command (Gemini if available, offline parser otherwise) and run it.",
    )
    ask.add_argument(
        "text", nargs="+", metavar="TEXT",
        help='Command text, e.g. "run full cycle for Priya Sharma" (quotes optional).',
    )
    ask.add_argument(
        "--through", choices=STAGES, default=None, metavar="STAGE",
        help="For a full-cycle plan, stop after this stage.",
    )
    _add_browser_flags(ask)
    _add_offline_verbose(ask)

    serve = sub.add_parser(
        "serve",
        help="Start only the demo hospital app (for clicking around yourself).",
        description="Start the WardFlow demo hospital app in the background and wait for Ctrl+C.",
    )
    serve.add_argument(
        "--port", type=int, default=None,
        help=f"Port to listen on (env: ADT_DEMO_PORT, default {DEFAULT_PORT}).",
    )
    serve.add_argument("--verbose", "-v", action="store_true", help="Show request logs from the demo server.")

    listing = sub.add_parser(
        "list",
        help="List available scenarios and show AI mode.",
        description="Show scenario files and whether Gemini is active or offline mode is in effect.",
    )
    _add_offline_verbose(listing)

    return parser


# ----------------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns an exit code: 0 ok, 1 failure, 2 usage, 130 interrupt."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass

    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 2

    if not getattr(args, "subcommand", None):
        parser.print_help()
        return 2

    try:
        if args.subcommand == "list":
            return _cmd_list(args)
        if args.subcommand == "serve":
            return _cmd_serve(args)
        if args.subcommand in ("demo", "run", "ask"):
            return _cmd_browser(args)
        parser.print_help()
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if getattr(args, "verbose", False):
            traceback.print_exc()
        return 1
