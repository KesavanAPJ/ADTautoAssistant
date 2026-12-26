# WardFlow ADT Automation

Browser automation for a hospital **ADT** workflow — **A**dmission → **A**ssessment → **C**are → **T**ransfer → **D**ischarge — built with **Python 3.11**, **Playwright (sync API)**, a bundled **Flask** demo hospital, an optional thin **Google Gemini** wrapper (`google-genai`), and **pytest**.

The automation drives the demo hospital like a person would: it opens real pages in Chromium, fills and submits the forms, reads the red/green/amber banners, and then verifies every step against the server's JSON API. Gemini is optional and strictly assistive — if it is unavailable, slow, or returns something invalid, everything falls back to deterministic parsers and templates.

> **Synthetic data only.** This is an educational demo, not a medical device. Do not use it with real patient data or for real clinical decisions.

---

## Contents

1. [What it does](#1-what-it-does)
2. [Architecture](#2-architecture)
3. [Project layout](#3-project-layout)
4. [Requirements and setup](#4-requirements-and-setup)
5. [Configuration](#5-configuration)
6. [How to run](#6-how-to-run)
7. [Natural-language `ask` commands](#7-natural-language-ask-commands)
8. [Technical end-to-end flow](#8-technical-end-to-end-flow)
9. [Server rules (`store.py`)](#9-server-rules-storepy)
10. [Gemini layer and fallback behavior](#10-gemini-layer-and-fallback-behavior)
11. [Scenarios](#11-scenarios)
12. [Tests](#12-tests)
13. [Troubleshooting and notes](#13-troubleshooting-and-notes)

---

## 1. What it does

- **Bundled demo hospital** (`adt/server/`): a Flask app with a bed board, an admission form, a patient chart, assessment / care round / transfer / discharge forms, and a small JSON API. All state is in memory and resets whenever the process restarts.
- **Playwright automation** (`adt/automation/`): `AdtRunner` executes one of the fixed workflows:
  - `full_cycle` — admit → assess → care → transfer → discharge (optionally stopped early with `--through`)
  - `admit`, `assess`, `care`, `transfer`, `discharge` — single-stage workflows on an existing chart
- **Resilient driver** (`ResilientDriver`): performs click / fill / select / check-through named selector targets. If a selector stops matching, it asks Gemini to choose a replacement from the visible DOM candidates, records the healing, and retries. Offline, it fails loudly instead of guessing.
- **Natural-language commands** (`python -m adt ask "..."`): turned into a validated `Plan` by the planner — Gemini if available, deterministic keyword/`key=value` parsing otherwise.
- **Document drafting**: the transfer handoff note, discharge summary, and patient education note are drafted from recorded chart facts only — Gemini if available and valid, fact-only templates otherwise.
- **Deterministic hospital rules**: every clinical, bed, vital-sign, and discharge rule lives in `adt/server/store.py`; neither Gemini nor the runner makes these decisions.
- **CLI launcher** (`python -m adt ...`): starts or reuses the demo hospital, opens Chromium, runs the plan/scenario, prints a summary, and cleans up.
- **Offline test suite**: 530 tests (unit + real-browser end-to-end + CLI subprocess end-to-end) that never call Gemini and clean up screenshots they create.

> **Demo timing:** a full cycle runs in seconds because the scenario already contains every stage's data. Real ADT unfolds over hours or days across different people and systems — see [8.6 Demo timing vs real-world ADT](#86-demo-timing-vs-real-world-adt).

---

## 2. Architecture

```text
                         +----------------------------------+
                         |  Terminal: python -m adt ...     |
                         +----------------+-----------------+
                                          |
                         +----------------v-----------------+
                         |  adt/cli.py                      |
                         |  argument parsing, .env loading, |
                         |  Gemini config, server lifecycle,|
                         |  Chromium lifecycle, Run summary |
                         +------+-------------------+-------+
                                |                   |
               +----------------v-----+   +---------v-----------+
               |  adt/llm/            |   |  adt/automation/    |
               |  gemini.py  client   |   |  runner.py          |
               |  planner.py command  |<--|  driver.py          |
               |  drafter.py docs     |   |  selectors.py       |
               |  locator.py healing  |   +---------+-----------+
               +----------------------+             |
                                                    | Playwright sync API
                                                    | (headless/headed Chromium)
                                          +---------v-----------+
                                          |  adt/server/        |
                                          |  app.py  pages+API  |
                                          |  store.py rules     |
                                          |  templates/ static/ |
                                          +---------------------+

               adt/models.py: shared vocabulary (statuses, workflows, override fields, Scenario, PatientRecord)
               scenarios/*.json: synthetic patient journeys
               tests/: unit + browser e2e + CLI subprocess e2e
```

### Responsibilities

| Module | Responsibility |
|---|---|
| `adt/models.py` | Single source of truth for statuses, `STAGES`, `WORKFLOWS`, `OVERRIDE_FIELDS`, `WORKFLOW_SECTIONS`, `Scenario` (load/merge overrides), `PatientRecord`, `AdtError`. |
| `adt/server/store.py` | In-memory `Store`: beds, patients, admission/assessment/care/transfer/discharge transitions, validation rules, audit trail, stats. **Only place clinical/bed rules live.** |
| `adt/server/app.py` | Flask routes: HTML pages (`/dashboard`, `/patients/new`, `/patients/<reg>`, `/patients/<reg>/assessment`, `/care`, `/transfer`, `/discharge`) and JSON API (`/health`, `/api/beds`, `/api/patients/<reg>`, `/api/state`). |
| `adt/server/templates/`, `static/` | Jinja2 pages, CSS, `data-testid` hooks used by the automation. |
| `adt/automation/selectors.py` | `Target(selector, description)` plus every selector/description the automation touches (`field("bed")`, `SUBMIT_*`, banners, chart sections, ...). |
| `adt/automation/driver.py` | `ResilientDriver`: retries/waits with timeout, candidate collection JS, selector healing via `locator`, heal log. |
| `adt/automation/runner.py` | `AdtRunner`: stage methods (`admit`, `record_assessment`, `record_care`, `transfer`, `discharge`), API verification after each submit, plan/scenario orchestration, `CycleResult`. |
| `adt/llm/gemini.py` | `LlmConfig` (env parsing, placeholder-key rejection) and `GeminiClient` (lazy SDK client, timeout, `generate()` never raises). |
| `adt/llm/planner.py` | `plan_command()`: command text → validated `Plan` (Gemini JSON path + deterministic offline parser path). |
| `adt/llm/drafter.py` | `draft_handoff_note`, `draft_discharge_summary`, `draft_patient_education`: facts → text, Gemini or template, returning `Draft(text, source)`. |
| `adt/llm/locator.py` | `heal_selector()`: failed description + live DOM candidates → Gemini picks an index → validated replacement selector. |
| `adt/cli.py` | `list`, `demo`, `run`, `ask`, `serve` commands; server resolution/reuse; browser launch; summary output; exit codes. |
| `scenarios/` | Synthetic scenario JSON files (`john-doe`, `priya-sharma`). |
| `tests/` | `unit/` (no browser), `e2e/` (live Flask + Chromium / CLI subprocesses), shared helpers in `tests/support.py`. |

### Key design rules

- **Rules stay deterministic.** Consent, bed availability, vital ranges, assessment-before-care/discharge, transfer destinations, clinical/billing flags, and length limits are enforced only by `store.py`. The LLM never decides or overrides them.
- **Gemini is optional and boxed in.** It is used for exactly three things: command → plan JSON, chart-facts → document text, and failed-selector → candidate index. Every output is validated; invalid output is rejected.
- **Automatic fallback.** No usable key, `--offline`, `LLM_OFFLINE=1`, timeout, SDK/network error, empty reply, or invalid reply all lead to the deterministic path. The one exception is selector healing, which has no safe fallback and raises a clear `DriverError`.
- **Verify, don't assume.** After each form submit the runner reads the server's JSON API and compares stored values with what was intended; mismatches raise `RunnerError("Verification failed ...")`.

---

## 3. Project layout

```text
C:\Projects\adt-automation\
├── adt\
│   ├── __init__.py
│   ├── __main__.py              # python -m adt → cli.main()
│   ├── cli.py                   # list / demo / run / ask / serve
│   ├── models.py                # shared models and vocabulary
│   ├── automation\
│   │   ├── __init__.py
│   │   ├── driver.py            # ResilientDriver + DriverError
│   │   ├── runner.py            # AdtRunner + RunnerError + CycleResult
│   │   └── selectors.py         # Target / tid / css / field / bed / patient_row + constants
│   ├── llm\
│   │   ├── __init__.py
│   │   ├── gemini.py            # LlmConfig + GeminiClient
│   │   ├── planner.py           # Plan + plan_command
│   │   ├── drafter.py           # Draft + three draft_* functions
│   │   └── locator.py           # heal_selector
│   └── server\
│       ├── __init__.py
│       ├── app.py               # Flask app factory `create_app(store=None)`
│       ├── store.py             # Store + rules
│       ├── static\styles.css
│       └── templates\           # base, dashboard, admission, chart, assessment, care, transfer, discharge, error
├── scenarios\
│   ├── john-doe.json
│   └── priya-sharma.json
├── screenshots\                 # created by --screenshot; gitignored
├── tests\
│   ├── conftest.py              # project_root, scenarios, store, app, client, offline_client, live_server
│   ├── support.py               # FakeLLM, LiveServer, offline_client, form builders
│   ├── unit\                    # test_gemini, test_planner, test_drafter, test_locator, test_server, test_cli, test_runner
│   └── e2e\                     # conftest (browser/page), test_adt_cycle, test_cli_e2e
├── .env.example                 # configuration template (no secrets)
├── .gitignore
├── pytest.ini                   # pythonpath = . ; testpaths = tests
├── requirements.txt
└── README.md
```

---

## 4. Requirements and setup

- **Python 3.11+**
- Windows (PowerShell examples below); Linux/macOS work the same with the equivalent venv paths.
- Chromium installed for Playwright (the setup step downloads it).
- No Gemini API key is required to run anything or to run the tests.

### Setup (PowerShell, from the project root)

```powershell
cd C:\Projects\adt-automation
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m playwright install chromium
```

Optional: activate the virtual environment for shorter commands:

```powershell
.\.venv\Scripts\Activate.ps1
```

If script execution is blocked by policy, keep using the explicit `.\.venv\Scripts\python.exe` prefix shown throughout this README.

### Runtime dependencies (`requirements.txt`)

```text
flask>=3.0,<4
google-genai>=1.0
python-dotenv>=1.0
playwright>=1.48
pytest>=8.0
```

### Optional `.env`

The CLI loads a `.env` file from the working directory automatically (via `python-dotenv`). No `.env` with secrets is included. To enable Gemini:

```powershell
Copy-Item .env.example .env
# then edit .env and set a real GEMINI_API_KEY
```

`.env` is gitignored. If you copy `.env.example` unchanged, its placeholder key is detected and the tool stays offline. Without a `.env`, the tool is still fully functional offline.

---

## 5. Configuration

Environment variables (a `.env` in the project root or normal environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key. Missing or placeholder-looking keys keep the tool offline. |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Model name passed to the Gemini SDK. |
| `LLM_TIMEOUT_MS` | `25000` | Per-request timeout in milliseconds. Invalid or non-positive values fall back to 25000. |
| `LLM_OFFLINE` | `0` | Truthy values (`1`, `true`, `yes`, `on`) force offline mode (no Gemini calls at all). |
| `ADT_DEMO_PORT` | `4310` | Default port for the demo hospital when `--port` is not given. Invalid/out-of-range values fall back to 4310. `0` means an ephemeral port. |
| `ADT_BASE_URL` | *(unset)* | If set, reuse an already-running demo hospital at this URL (must pass `/health`). `--base-url` overrides it. |
| `ADT_SCENARIOS_DIR` | `<project>/scenarios` | Folder to load `*.json` scenarios from. |
| `ADT_SLOW_SECONDS` | *(unset)* | Pacing delay in seconds between browser actions and stages. When unset: `0.25` for `--headed` runs, `0` for headless. `0` disables pacing. Invalid/negative values are rejected as a configuration error. `--slow` overrides it. |

CLI flags override environment variables (`--offline`, `--base-url`, `--port`, `--slow`).

A key is considered usable when it is non-empty, not wrapped in `<...>`, not a known placeholder, and does not contain placeholder fragments (`your-`, `your_`, `placeholder`, `changeme`, `example`, `replace-me`, `replace_me`). `python -m adt list` shows whether Gemini is active or offline, without making any network call.

---

## 6. How to run

Run every command from `C:\Projects\adt-automation` using the venv interpreter (or after activating the venv, plain `python`). Examples include `--offline` so they never contact Gemini; omit it to let Gemini assist when a real key is configured.

### Commands

| Command | What it does |
|---|---|
| `python -m adt list [--verbose] [--offline]` | Lists scenario files and shows Gemini/offline status and the default port. `--verbose` adds patient name and admission bed per scenario. |
| `python -m adt demo [options]` | Starts (or reuses) the demo hospital, runs a bundled scenario through the browser, prints a summary, and cleans up. Headless by default — see [Seeing the demo in a browser window](#seeing-the-demo-in-a-browser-window) for watching it in a visible browser. Same options as `run`. |
| `python -m adt run --scenario NAME --through STAGE [options]` | Runs one named scenario, optionally stopping after `admit`, `assess`, `care`, `transfer`, or `discharge` (default: full cycle to `discharge`). |
| `python -m adt ask "COMMAND" [--through STAGE] [options]` | Converts a plain-English command to a validated `Plan`, prints it, then runs it in the browser. |
| `python -m adt serve [--port PORT] [--verbose]` | Starts only the demo hospital and waits for Ctrl+C. If a healthy demo hospital is already listening on the port, prints where it is running and exits 0. |

### Options

| Flag | Available on | Meaning |
|---|---|---|
| `--scenario NAME`, `-s NAME` | `demo`, `run` | Scenario key (default: `john-doe` if present, else the alphabetically first scenario). |
| `--through STAGE` | `demo`, `run`, `ask` | Stop after `admit`, `assess`, `care`, `transfer`, or `discharge`. For `ask` it applies to a `full_cycle` plan. |
| `--headed` | `demo`, `run`, `ask` | Show the Chromium window instead of running headless. Headed runs are paced by default (`--slow 0.25`). |
| `--slow SECONDS` | `demo`, `run`, `ask` | Pause after each browser action and between stages, in seconds (e.g. `--slow 0.5`). Precedence: `--slow`, then `ADT_SLOW_SECONDS`, then default `0.25` with `--headed` or `0` when headless. Use `--slow 0` to disable pacing even when headed. Negative or non-finite values are rejected. |
| `--screenshot` | `demo`, `run`, `ask` | Save a full-page screenshot to `screenshots\` when the run ends (also on failure, named `error-...`, path printed to stderr). |
| `--keep-open` | `demo`, `run`, `ask` | Wait for Enter before closing the browser. |
| `--base-url URL` | `demo`, `run`, `ask` | Reuse a running demo hospital at `URL` instead of starting one. |
| `--port PORT` | `demo`, `run`, `ask` | Port for the in-process demo hospital (default `ADT_DEMO_PORT` or 4310). `0` picks a free port. |
| `--offline` | `list`, `demo`, `run`, `ask` | Force offline mode: no Gemini calls, templates + rule parser only. |
| `--verbose`, `-v` | `list`, `demo`, `run`, `ask`, `serve` | More detail: scenario details in `list`; full drafts and final chart JSON in the run summary; request logs for `serve`; traceback on CLI errors. |

Screenshots are named `screenshots\<success|error>-<subcommand>[-<scenario>]-<YYYYMMDD-HHMMSS>.png`, with `-2`, `-3`, ... added if a file with that name already exists.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Success (`list`, `serve` already running, or the run completed). |
| `1` | Failure: unknown scenario, unhealthy `--base-url`, rejected/blocked step, verification failure, invalid port, bad scenario JSON, etc. Error message is printed to stderr as `Error: ...`. |
| `2` | Usage error: no command, unknown command, invalid `--through` choice, missing `ask` text. |
| `130` | Interrupted with Ctrl+C or Ctrl+C while waiting in `serve`. |

### Server resolution

When a browser command (`demo`, `run`, `ask`) runs, it needs a demo hospital:

1. If `--base-url` or `ADT_BASE_URL` is set: `GET <url>/health` must return `{"status": "ok"}`; otherwise exit 1 (`No healthy WardFlow demo app was found at ...`). The server is **reused** and left running afterwards.
2. Otherwise choose a port: `--port`, else `ADT_DEMO_PORT`, else `4310`.
   - If the port is > 0 and `http://127.0.0.1:<port>/health` is healthy: **reuse** that server.
   - If something else already accepts connections on the port: error (`Port <port> is already in use by another program`).
   - Otherwise start a new in-process Flask server (werkzeug `make_server`, daemon thread) on `127.0.0.1:<port>`, wait up to 6 s for `/health`, use it for the run, and **shut it down** afterwards.
3. `--port 0` always starts an owned server on an OS-assigned free port.

Because an owned server is stopped at the end of the run, state persists across commands only when you start a long-lived server (`serve`) and point later commands at it.

### Quick start examples (PowerShell)

```powershell
# See scenarios and current AI mode
.\.venv\Scripts\python.exe -m adt list --offline

# Full offline ADT cycle for the default scenario (John Doe), headless
.\.venv\Scripts\python.exe -m adt demo --offline

# Watch it run in a visible browser (automatically paced) and keep the final screen
.\.venv\Scripts\python.exe -m adt demo --headed --keep-open --offline

# Priya Sharma only through the assessment stage, with a screenshot
.\.venv\Scripts\python.exe -m adt run --scenario priya-sharma --through assess --offline --screenshot

# Ask in plain English
.\.venv\Scripts\python.exe -m adt ask "admit Priya Sharma bed=ED-3" --offline

# Start a long-lived demo hospital in one terminal...
.\.venv\Scripts\python.exe -m adt serve --port 4310

# ...then drive the same chart from other terminals
.\.venv\Scripts\python.exe -m adt ask "admit Priya Sharma bed=ED-3" --offline --base-url http://127.0.0.1:4310
.\.venv\Scripts\python.exe -m adt ask "assess Priya Sharma spo2=97" --offline --base-url http://127.0.0.1:4310
.\.venv\Scripts\python.exe -m adt ask 'discharge Priya Sharma follow_up="Surgical clinic in 2 weeks"' --offline --base-url http://127.0.0.1:4310
```

### Seeing the demo in a browser window

`python -m adt demo --offline` is valid, but **Chromium runs headless by default**, so no window appears — the command prints the run summary and exits. To watch it in a real browser window:

```powershell
cd C:\Projects\adt-automation
.\.venv\Scripts\python.exe -m adt demo --offline --headed --keep-open
```

- `--headed` shows the Chromium window instead of running headless.
- `--keep-open` leaves the final patient chart on screen and waits for **Enter** in the terminal before closing.
- Add `--screenshot` to also save a full-page PNG into `screenshots\`.
- **Headed runs are paced automatically.** By default there is a 0.25 s pause after each browser action (fill, select, check, click) and between stages, so the forms and banners are actually visible — a full cycle takes roughly 10–15 s instead of a few seconds. When pacing is active the header shows e.g. `Pace        : 250 ms per action`.
- Control the pace with `--slow SECONDS`: `--slow 0.5` is slower, `--slow 0` disables pacing, and `--slow 0.1` is quicker. Headless runs default to `0` (no delay), so tests stay fast.
- You can make the default persistent by setting `ADT_SLOW_SECONDS` (in the environment or a `.env` file), e.g. `ADT_SLOW_SECONDS=0.4`. Precedence is **`--slow SECONDS` → `ADT_SLOW_SECONDS` → headed default (0.25) / headless default (0)**. An invalid or negative `ADT_SLOW_SECONDS` fails the command with a configuration error instead of being silently ignored.
- `--keep-open` is still recommended: pacing slows the run, but the browser closes right after the summary unless you keep it open. The final chart shows the **Discharged** status pill, the released bed, and the drafted summary and education note.

To explore the hospital UI yourself instead of running the automation, start only the server:

```powershell
.\.venv\Scripts\python.exe -m adt serve --port 4310
```

Then open `http://127.0.0.1:4310/dashboard` in your own browser. The server stays up until you press Ctrl+C in the terminal. (`python` works directly only when the venv is activated with `.\.venv\Scripts\Activate.ps1`; otherwise keep using the explicit `.\.venv\Scripts\python.exe` path.)

### Reading the output

`ask` prints the plan first, then the run header, then the summary:

```text
Ask         : admit Priya Sharma bed=ED-3
Command     : admit
Plan source : offline
  scenario  : priya-sharma
  patient   : (new patient from scenario)
  overrides : {"admission": {"bed": "ED-3"}}
Demo app    : http://127.0.0.1:4310 (started in-process)
AI          : offline (templates + rules)
Browser     : Chromium (headless)
Through     : discharge

Run summary
-----------
Patient      : Priya Sharma
Registration : REG-2026-0001
Workflow     : admit
Final status : Admitted (admitted)
Steps (1)
  1. [admit] Completed the admission form — Admitted Priya Sharma as REG-2026-0001 to Emergency bed ED-3.
Drafts (0)
  (none)
Selector heals: none
Done: REG-2026-0001 | Priya Sharma | admit | 1 steps | 0 drafts | 0 heals
```

- `Final status` shows the status label, plus the raw status in parentheses when they differ (e.g. `Assessed (assessed)`, `In care (in_care)`).
- `Steps` lists one line per executed stage: `[stage] action — detail`.
- `Drafts` lists each document drafted during the run with its source (`template` or `gemini`); long drafts are shortened unless `--verbose`.
- If any selector was healed, a `Selector heals (N)` block lists `action: original -> healed (description)`; otherwise `Selector heals: none`.
- `--verbose` additionally prints the full final patient record as JSON and full draft texts.
- On failure the CLI prints setup lines already produced, then `Error: ...` on stderr and exits 1 (with no `Run summary` / `Done:` line); `--verbose` also prints the traceback.

---

## 7. Natural-language `ask` commands

`ask` joins its text arguments with spaces, so quoting the whole command is optional unless values contain spaces. Examples:

```powershell
python -m adt ask admit Priya Sharma bed=ED-3 --offline
python -m adt ask "care round for Priya Sharma orders='IV antibiotics and pain relief' diagnostics='Repeat CBC normal.'" --offline
python -m adt ask 'transfer Priya Sharma transfer.reason="Ward observation after surgery"' --offline
python -m adt ask 'discharge Priya Sharma follow_up="Surgical clinic in 2 weeks"' --offline
python -m adt ask "run full cycle for John Doe billing_cleared=no" --offline
python -m adt ask "run full cycle for Priya Sharma" --through care --offline
```

In PowerShell, wrapping the command in single quotes lets you keep double quotes inside values. In other shells use the equivalent quoting.

The result is a **`Plan`** (not a list of steps):

```python
Plan(
    workflow="admit",                 # full_cycle | admit | assess | care | transfer | discharge
    scenario="priya-sharma",          # "" when no scenario is named
    patient_ref="",                   # optional REG-... or MRN-...
    overrides={"admission": {"bed": "ED-3"}},
    source="offline",                 # "offline" or "gemini"
    note="",                          # fallback / skipped-field notes
)
```

- **Offline parser** (used when Gemini is unavailable or its reply is rejected):
  - **Workflow** is detected by keywords; full-cycle phrases (`full cycle`, `complete/whole/entire cycle/journey`, `end-to-end`, `all stages`, `from admission to discharge`, `everything`) win first; otherwise the earliest matching keyword among `admit`/`admission`/`register`/`new patient`, `assess`/`assessment`, `care`/`care round`/`round`, `transfer`/`move`, `discharge`/`send ... home`/`going home`. No keyword defaults to `full_cycle` with a note.
  - **Scenario** matches by key (`priya-sharma`), full name (`Priya Sharma`), or a unique first name (`Priya`).
  - **Patient reference** is any `REG-<4 digits>-<4 digits>` or `MRN-<alnum>`; it is uppercased. Without one, single-stage workflows use the named scenario's MRN and therefore require that patient to have been admitted already.
  - **Overrides** are `key=value` pairs where the value may be double-quoted, single-quoted, or a bare non-space token. The key may be a bare field (`bed=ED-3`, `spo2=97`, `billing_cleared=no`), `section.field` (`transfer.reason=...`), or `section_field` (`discharge_follow_up=...`). Booleans accept `true/yes/y/on/1` and `false/no/n/off/0`; numbers are parsed and checked to be integral for integer fields. A field is only accepted if its section is allowed for the chosen workflow; unknown fields, disallowed sections, or invalid values are skipped and noted (not guessed).
- **With Gemini available**, the planner sends the command, the scenario list, and the allowed schema (workflows, scenarios, override fields per section, sections per workflow). Gemini must return a JSON object with `workflow`, `scenario`, `patient_ref`, `overrides`, and `note`. Every field is strictly re-validated; if anything is invalid the planner falls back to the offline parser and records `Gemini plan was invalid; used offline parser` (or `Gemini returned no plan; used offline parser`) in `note`.
- Field values can override the scenario for that run only. For example `billing_cleared=no` makes the final discharge step be rejected by the server, while `bed=ED-3` must be an existing, available bed or the server rejects the admission.
- Supported override sections and fields are defined in `adt/models.py` (`OVERRIDE_FIELDS` / `WORKFLOW_SECTIONS`) and mirrored in section 11.

---

## 8. Technical end-to-end flow

### 8.1 Command startup

1. `python -m adt <args>` → `adt.cli.main()`: loads `.env` (if present), parses arguments with argparse.
2. For `ask`: `plan_command(text, scenarios, client)` produces the validated `Plan` and the CLI prints it **before** any server or browser starts.
3. `_make_client()` builds `LlmConfig.from_env()` (offline forced with `--offline`) and a `GeminiClient`.
4. Scenarios are loaded from `ADT_SCENARIOS_DIR` or `<project>/scenarios`.
5. `resolve_server()` connects to / starts the demo hospital (see section 6) and the CLI prints `Demo app : ... (started in-process | reused existing)`.
6. Chromium is launched with `playwright.sync_api.sync_playwright()` — headless unless `--headed` — in a 1366×950 viewport. `AdtRunner(page, base_url, client, delay_ms=...)` is created with an 8 s default action timeout and the pacing delay (`_delay_ms`: `--slow` seconds × 1000 if given, else `ADT_SLOW_SECONDS` × 1000, else 250 ms when `--headed`, else 0). When pacing is active the header prints `Pace        : <N> ms per action`.

### 8.2 Stage flow at a glance

| # | Stage | Page opened | Driver actions | Server transition (`store.py`) | Runner verification (JSON API) |
|---|---|---|---|---|---|
| 1 | **Admit** | `GET /patients/new`, form `POST`s to the same URL | fill 10 text fields, select `sex`, check `consent`, select `bed`, click `[data-testid="submit-admission"]` | validates fields/consent/bed/MRN; creates `PatientRecord` with status `admitted`; occupies bed; audit `admitted`; redirects to `/patients/{reg}` | `GET /api/patients/{reg}`: name, sex, DOB, MRN, bed, department, status `admitted`, consent true; `GET /api/beds`: bed occupied by this registration |
| 2 | **Assess** | `/patients/{reg}/assessment` | fill 6 vitals + 3 text areas, click `submit-assessment` | validates vital ranges and BP ordering; stores `assessment`; `admitted` → `assessed` (reassessment keeps `in_care`); audit `assessment_recorded`; notice `Clinical assessment recorded.` | assessment present with all 9 fields equal to submitted values; status `assessed` or `in_care` |
| 3 | **Care** | `/patients/{reg}/care` | fill `note`, `orders`, `medications_administered`, `diagnostics`, click `submit-care` | requires assessment and not discharged; appends care round (with `recorded_at`); status → `in_care`; audit `care_round_recorded`; notice `Inpatient care round recorded.` | care-round count increased by exactly 1; status `in_care`; last round's 4 fields match |
| 4 | **Transfer** | `/patients/{reg}/transfer` | if handoff blank: draft it (Gemini/template); derive destination department from `/api/beds`; select `to_bed`; fill `reason`, `handoff_note`; click `submit-transfer` | requires a different, existing, available bed; reason and handoff (min 20 chars); releases old bed; occupies new bed; appends transfer record; audits `transferred`; notice `Patient transferred and handoff recorded.` | bed = destination; latest transfer `from_bed`/`to_bed`/`reason`/`handoff_note` match; old bed available; new bed occupied by this registration |
| 5 | **Discharge** | `/patients/{reg}/discharge` | if `summary`/`education_note` blank: draft them; compute `documentation_source`; check amber warning banner; check `clinically_ready`/`billing_cleared`; fill summary, follow-up, education; select source; click `submit-discharge` | requires assessment and status `assessed`/`in_care`; both readiness flags; summary ≥40, education ≥20, follow-up present; records discharge; releases bed; status → `discharged`; audit `discharged`; notice `Patient discharged. Bed released.` | status `discharged`; stored summary/follow-up/education match; `documentation_source` matches; both flags stored `True`; previous bed available |

`full_cycle` runs these in order and `--through` stops after the named stage. A single-stage `run_plan` workflow runs only its stage on an existing chart, resolving the patient first by `REG-...` directly or by `MRN-...` via `GET /api/state` (and using the named scenario's MRN if no `patient_ref` is given).

### 8.3 Detailed stage mechanics

**Admission (`AdtRunner.admit`)**
- `scenario.patient` and `scenario.admission` are merged into form data (scenario override values already merged by `with_overrides`).
- Fills `first_name`, `last_name`, `dob`, `mrn`, `phone`, `address`, `insurance_provider`, `policy_number`, `admitting_physician`, `admission_reason`; selects `sex`; checks `consent` according to the boolean; selects `bed` by bed id.
- Submits; waits for navigation; reads the red error banner. If present: `RunnerError("Admission rejected: <banner text>")`.
- Extracts the registration from `/patients/REG-...` in the URL, then verifies through the API as shown above.

**Assessment (`record_assessment`)**
- Fills `temperature_c`, `heart_rate`, `respiratory_rate`, `bp_systolic`, `bp_diastolic`, `spo2`, `history`, `exam`, `home_medications`.
- Numeric formatting uses `g` style for floats (e.g. `37.2`, `38.2`), plain integers for integers; blanks become empty strings so the server reports a missing-field error.
- Error banner → `RunnerError("Assessment rejected: <banner text>")`.
- Verification compares the stored values with numeric tolerance and trimmed string equality.

**Care round (`record_care`)**
- Fills `note`, `orders`, `medications_administered`, `diagnostics`; submits; error banner → `RunnerError("Care round rejected: <banner text>")`.
- Verifies exactly one new round was appended and its fields match. In a full cycle, every entry in `scenario.care` is submitted in order. In a single-stage `care` plan, all entries in the merged scenario's `care` list are submitted (or one empty round if the list is empty).

**Transfer (`transfer`)**
- Reads the patient and bed board *before* submitting. The destination department is taken from the live bed board entry for `to_bed`, not trusted from the scenario.
- If `handoff_note` is blank, `draft_handoff_note(before_chart, context, llm)` is called and the result recorded as the `handoff_note` draft; if the scenario/override provides a non-blank handoff note it is used as-is (step detail says `handoff note provided`).
- Fills `to_bed`, `reason`, `handoff_note`; submits; error banner → `RunnerError("Transfer rejected: <banner text>")`.
- Verifies transfer record and both bed states.

**Discharge (`discharge`)**
- Reads the patient first; if already discharged, raises `RunnerError("Patient REG-... is already discharged.")` before touching the form.
- If `summary` is blank, drafts with `draft_discharge_summary(before_chart, context, llm)` and records draft `summary`; if `education_note` is blank, drafts with `draft_patient_education(...)` and records draft `education_note`. Non-blank provided values are used as-is and not drafted.
- `documentation_source` is `"ai_assisted"` when any draft recorded in this run came from Gemini (`source == "gemini"`), otherwise `"manual"`. If the user supplied both documents and no draft was produced, it is `"manual"`.
- Opens the discharge page. If the amber warning banner is visible (assessment missing), raises `RunnerError("Discharge blocked: <warning text>")` before filling anything.
- Sets the `clinically_ready` and `billing_cleared` checkboxes to the scenario/override booleans, fills summary, follow-up, education, selects the documentation source, and submits.
- Error banner → `RunnerError("Discharge rejected: <banner text>")` — this is how server rules such as missing consent-like flags (`billing_cleared=no`, `clinically_ready=no`) surface.
- Verifies status, stored documents, source, flags, and released bed.

### 8.4 Verification and results

- Every stage verifies via `page.context.request.get("<base_url>/api/...")`; verification mismatches raise `RunnerError("Verification failed after <stage>: ...")`.
- **Pacing:** `ResilientDriver` sleeps `delay_ms` after each `click`, `fill`, `select`, and `set_checked`; `AdtRunner._run_full_cycle` also sleeps `delay_ms` before each stage after admission. With `delay_ms=0` (the default for headless runs and for direct `AdtRunner`/`ResilientDriver` use in tests) there is no sleep at all. The CLI derives `delay_ms` via `_delay_ms(args)`: `--slow` seconds if given, else `ADT_SLOW_SECONDS` if set, else 0.25 s when `--headed`, else 0.
- `CycleResult` fields: `registration_number`, `patient_name`, `workflow`, `steps` (list of `{stage, action, detail}`), `drafts` (list of `{name, source, text}`), `heals` (list of `{action, description, original, healed}`), `record` (the final patient JSON from the API).
- The CLI prints the summary from `CycleResult`; on success it closes the browser and then an owned server. On failure, an owned server is also closed, an optional error screenshot is saved, and the exception message is printed as `Error: ...` with exit code 1.

### 8.5 Worked example — John Doe full cycle (offline)

For `python -m adt demo --offline`:

1. Scenario `scenarios/john-doe.json` loads: John Doe, MRN `MRN-100234`, admitted to General Ward `GW-2` under Dr. Anita Rao for community-acquired pneumonia.
2. Admit → `REG-<year>-0001`, status `admitted`, bed `GW-2` occupied.
3. Assess → vitals T 38.2 C, HR 104, RR 22, BP 118/76, SpO2 94 plus history/exam/home medications; status `assessed`.
4. Care round 1 → note, orders, medications, diagnostics (chest X-ray / labs) stored on the care round; status `in_care`.
5. Transfer → handoff note drafted from the chart (`SITUATION / BACKGROUND / ASSESSMENT / RECOMMENDATION`, source `template`); move `GW-2` → ICU `ICU-1`; `GW-2` released, `ICU-1` occupied.
6. Discharge → summary and education note drafted from all recorded facts (source `template`); flags true → status `discharged`, `ICU-1` released, documentation source `manual`.
7. Final audit actions: `admitted`, `assessment_recorded`, `care_round_recorded`, `transferred`, `discharged`. All 12 beds available again; the chart page shows the status pill `Discharged`, the stored summary and education note, and the read-only message.

### 8.6 Demo timing vs real-world ADT

In the demo, one browser session runs admit → assess → care → transfer → discharge back-to-back in a few seconds because the scenario JSON already contains every stage's data. **Real hospital ADT does not happen like that:**

- **Time passes between stages** — hours or days. Admission (ED/ward), initial assessment, repeated care rounds (daily or more often), transfer when clinically needed, and discharge when ready are separate events triggered by different people at different times.
- **Different users and systems** — admission clerk, nurse, doctor, bed manager, billing staff, often in separate EHR modules or interfaces (HL7/FHIR), not one Flask app.
- **Human review gates** — handoff notes, discharge summaries, and education notes are drafts to be reviewed, edited, and signed; consent, clinical readiness, and billing clearance are verified by staff.
- **Persistent state** — a real system needs a database with concurrency, authentication, roles, and audit trails. The demo `Store` is in-memory and resets when its process exits.
- **Changing UI / integrations** — real deployments prefer stable APIs and contracts over DOM scraping; selector healing here demonstrates resilience for UI-driven automation.
- **Privacy and security** — real patient data requires access control, encryption, and approved LLM use (or none) for documents.

How this project relates to that reality:

- The **stage logic and deterministic rules are the same concepts**; only the orchestration into a single fast run is a demo shortcut.
- **Stages can already run separately, later, in separate processes** against the same chart: single-stage workflows (`assess`, `care`, `transfer`, `discharge`) take an existing `REG-...` / `MRN-...` reference, and a long-lived `python -m adt serve` server (used via `--base-url` or `ADT_BASE_URL`) preserves state between commands — for example, `admit Priya Sharma` today and `assess Priya Sharma` or `discharge Priya Sharma` in another terminal later.
- `full_cycle` / `demo` / `run` are convenient for exercising and verifying the complete path in one go (and for tests); the single-stage `run_plan` workflows model acting on an existing chart at a later point in time.

What production use would add on top: a persistent database, a scheduler/queue or event triggers per stage instead of one sequential runner loop, per-stage jobs with human approval gates, integration with the hospital's real systems via APIs instead of the bundled Flask pages, and authentication/PHI controls. The `AdtRunner` stage methods, `store.py` rules, and planner/drafter fallbacks are deliberately separated so the same per-stage logic could be reused in that setting.

---

## 9. Server rules (`store.py`)

The store starts with 12 beds across three departments:

- Emergency: `ED-1`, `ED-2`, `ED-3`
- General Ward: `GW-1` … `GW-6`
- ICU: `ICU-1`, `ICU-2`, `ICU-3`

Status lifecycle: `admitted` → `assessed` (first assessment only) → `in_care` (after any care round; later reassessments keep `in_care`) → `discharged`. Transfers do not change status. Discharged patients are locked out of assessment, care, transfer, and discharge submissions; the chart becomes read-only and the bed is released.

Registration numbers are `REG-<current year>-<seq:04d>` using a global sequence; if MRN is blank on admission the server assigns `MRN-9<seq:05d>`.

### Admission
- Required: first name (≤80), last name (≤80), DOB (`YYYY-MM-DD`, not in the future, year ≥1900), sex (`Male`, `Female`, `Other`), phone (≤40), address (≤240), insurance provider (≤120), policy number (≤80), admitting physician (≤120), admission reason (≤500), assigned bed.
- Consent checkbox must be checked (`Patient consent must be obtained before admission.`).
- Bed must exist and be available; MRN is optional, unique, ≤40 chars.
- Registration number is generated by the server and returned via redirect to the chart.

### Initial / updated assessment
- Required vitals (numbers only; whole numbers where noted):

  | Field | Label | Range | Whole number |
  |---|---|---|---|
  | `temperature_c` | Temperature (C) | 30.0–45.0 | no |
  | `heart_rate` | Heart rate | 20–250 | yes |
  | `respiratory_rate` | Respiratory rate | 4–60 | yes |
  | `bp_systolic` | Systolic blood pressure | 50–260 | yes |
  | `bp_diastolic` | Diastolic blood pressure | 20–160 | yes |
  | `spo2` | SpO2 | 50–100 | yes |

- Diastolic must be lower than systolic.
- Required text: medical history (≤4000), physical examination (≤4000), home medications (≤2000).
- An assessment on an already-discharged patient is rejected.

### Care round
- Requires an existing assessment and a patient not discharged.
- Required fields (each 1–4000 characters): round note, treatment orders, medications administered, diagnostics. Diagnostics live on the care round, not on the assessment.
- Appends to `care_rounds` with a `recorded_at` timestamp; sets status `in_care`.

### Transfer
- Requires a patient not discharged; destination bed must exist, be available, and differ from the current bed.
- Required: transfer reason (1–500) and handoff note (20–4000).
- Frees the old bed, occupies the destination bed, updates the patient's department/bed to the destination's department, and appends a transfer record (`from_bed`, `from_department`, `to_bed`, `to_department`, `reason`, `handoff_note`, `transferred_at`).

### Discharge
- Rejected if already discharged, if there is no assessment, or if status is not `assessed`/`in_care`.
- `clinically_ready` and `billing_cleared` must both be true on the submitted form.
- Required: summary (40–8000), follow-up plan (1–1000), education note (20–4000).
- `documentation_source` must be `manual` or `ai_assisted` (anything else is coerced to `manual`).
- Stores the discharge record, frees the occupied bed, sets status `discharged`, audits `discharged`.

### Pages, notices, API

- Successful POSTs redirect to the chart with a notice query parameter, shown in the green notice banner: `Patient admitted. Registration number REG-...`, `Clinical assessment recorded.`, `Inpatient care round recorded.`, `Patient transferred and handoff recorded.`, `Patient discharged. Bed released.`
- Rejected POSTs re-render the form with HTTP 422 and the red error banner (`data-testid="error-banner"`). Unknown pages return the 404 page; unknown patients return 404.
- A GET of `/patients/<reg>/discharge` for a patient without an assessment shows the amber warning banner (`data-testid="warning-banner"`): `The initial clinical assessment is still pending; discharge will be rejected until it is recorded.` A discharged patient's discharge page redirects to the chart with notice `This patient has already been discharged.`
- JSON API: `GET /health` → `{"status":"ok"}`; `GET /api/beds` → `{"beds":[...]}`; `GET /api/patients/<reg>` → patient record (404 with `{"error": ...}` if unknown); `GET /api/state` → `{"beds": [...], "patients": [...]}`.

---

## 10. Gemini layer and fallback behavior

Gemini is optional. `LlmConfig.from_env()` reads the env variables from section 5. `GeminiClient.available` is true only when `offline` is false **and** the API key passes the placeholder filter. The SDK client (`google.genai.Client` with `api_key` and an `HttpOptions(timeout=...)`) is created lazily on the first real call. `GeminiClient.generate()` returns `None` instead of raising for unavailable/blank prompts, empty responses, or any SDK/network/timeout exception, and records `last_error`.

### 10.1 Planner (`adt/llm/planner.py`)

- **Gemini path**: `COMMAND` + `SCENARIOS` + `SCHEMA` prompt, system instruction constraining the exact JSON shape, `max_output_tokens=500`, `temperature=0.0`. Optional markdown fences are stripped before JSON parsing.
- **Strict validation** (`_validate_llm_plan`): workflow must be in `WORKFLOWS`; scenario must resolve to a real scenario key/alias or be blank; `patient_ref` must match `REG-...`/`MRN-...` or be blank; every override section must be allowed for the workflow; every field must be allowed in its section; every value must coerce correctly; `note` must be a string/blank and is truncated to 500 chars. Any failure rejects the whole Gemini plan.
- **Fallback**: unavailable client → offline parser only. Gemini error/empty reply → offline parser with note `Gemini returned no plan; used offline parser`. Invalid Gemini reply → offline parser with note `Gemini plan was invalid; used offline parser`. Both offline and Gemini plans end as a `Plan(source="offline"|"gemini")`.
- The planner only maps words to workflows, scenario, patient reference, and allowed override values. It never encodes clinical rules or step sequences.

### 10.2 Drafter (`adt/llm/drafter.py`)

Three functions share the same pattern:

| Function | Document type | Length range | Token cap | Context used for templates |
|---|---|---|---|---|
| `draft_discharge_summary(patient, context, llm)` | discharge summary | 80–4000 chars | 800 | admission details, follow-up plan, education topics |
| `draft_patient_education(patient, context, llm)` | patient education note | 40–2000 chars | 450 | education topics, follow-up plan |
| `draft_handoff_note(patient, context, llm)` | transfer handoff note | 60–3000 chars | 600 | planned destination department/bed, transfer reason |

- Returns `Draft(text=..., source="gemini"|"template")`.
- **Gemini input**: a `FACTS:` JSON payload containing only recorded chart facts — patient (`full_name`, `registration_number`, `mrn`, `dob`, `sex`), admission (`department`, `bed`, `admitting_physician`, `admission_reason`, `admitted_at`), `assessment`, `care_rounds`, `transfers`, and the current planned details (context). The system instruction says to write only from the facts, not invent diagnoses/medications/results/dates/advice, and to return plain text without markdown or fences. `temperature=0.2`.
- **Gemini output is rejected** (falling back to the template) if it is not a string, is empty, contains a code fence (` ``` `), or is outside the document's length range. Exceptions also fall back.
- **Templates** are deterministic and fact-only:
  - Summary: patient and registration header, admission line, reason for admission, baseline vitals (or "No baseline assessment..."), medical history / physical examination / home medications, each care round (note, orders, medications administered, diagnostics), each transfer (from → to, reason, handoff note), disposition, follow-up plan, education topics.
  - Education: patient name, key points from education topics, follow-up, and standard adherence/seek-care instructions; padded/truncated deterministically to the allowed range.
  - Handoff: SBAR — situation (patient, registration, MRN, current department/bed, admission reason, planned destination, transfer reason), background (vitals, history, exam, home meds), assessment (latest care round note and diagnostics), recommendation (latest treatment orders and administered medications, hand over to receiving team).
- The template inputs are the chart as recorded on the server; during a full cycle the discharge summary therefore describes the chart at discharge time (e.g. current ICU bed after the transfer) as well as the full transfer history.
- When a non-blank `handoff_note` / `summary` / `education_note` is supplied by the scenario or plan override, the runner uses it directly and does not draft that document.

### 10.3 Selector healing (`adt/llm/locator.py` + `adt/automation/driver.py`)

- Every driver action uses a `Target(selector, description)`; `selectors.py` holds all targets and human descriptions (e.g. `field("bed")` → `#bed`, "Assigned bed dropdown on the admission form").
- `ResilientDriver._find()` waits for the selector to become visible within the timeout. If it does not match:
  1. Collect visible interactive DOM candidates with JavaScript (up to 80), filtered by action kind (`click` → buttons/links; `fill` → inputs/textareas; `select` → selects; `check` → checkboxes/radios; `any` → interactive elements). Each candidate has a computed selector, `tag`, `role`, `type`, `testid`, `id`, `name`, `text`, `aria_label`, `placeholder`, `href`.
  2. If there are no candidates → `DriverError("... no visible candidates were found on the page to heal from.")`.
  3. If the LLM is missing/unavailable → `DriverError("... selector healing is unavailable (offline / no Gemini key).")`.
  4. `heal_selector(description, candidates, llm)` sends the failed selector and purpose plus the numbered candidate list to Gemini (`temperature=0.0`, `max_output_tokens=60`) and requires a reply that is exactly a JSON object `{"index": <int>}` with the index in range (booleans and extra keys rejected).
  5. Invalid reply → `DriverError("... selector healing could not choose a replacement from N live candidates.")`; healed selector not visible → `DriverError("... did not match a visible element either.")`.
  6. On success, retries the action with the healed selector and records `{action, description, original, healed}` in `driver.heals` (surfaced in the run summary).
- Heals are reset at the start of each run (`AdtRunner._begin` → `driver.reset_heals()`).
- Healing applies to `click`, `fill`, `select`, `set_checked`, and `text`; `text_if_visible` (used for banners/notices) and `exists` never heal and never wait long.

### 10.4 Fallback summary

| Situation | Planner | Drafter | Selector healing |
|---|---|---|---|
| No usable key / `--offline` / `LLM_OFFLINE=1` | Offline keyword + `key=value` parser | Fact-only templates (`source="template"`) | Clear `DriverError`, nothing clicked/filled |
| API error / timeout / empty reply | Offline parser, note `Gemini returned no plan; used offline parser` | Fact-only templates | `DriverError` ("could not choose a replacement...") |
| Invalid Gemini content (bad JSON/schema, too short/long, fences) | Offline parser, note `Gemini plan was invalid; used offline parser` | Fact-only templates | `DriverError` ("could not choose a replacement...") |
| Valid Gemini output | Validated `Plan(source="gemini")` | `Draft(source="gemini")`; discharge `documentation_source="ai_assisted"` | Healed selector used and logged |

Regardless of which path was used, `store.py` remains the authority for whether a form submission is accepted.

---

## 11. Scenarios

Scenarios live in `scenarios/*.json` (or `ADT_SCENARIOS_DIR`). The loader keys each scenario by its `name` (defaults to the file stem). Two scenarios are bundled:

| Key | Patient | Journey |
|---|---|---|
| `john-doe` | John Doe, MRN `MRN-100234` | Community-acquired pneumonia: General Ward `GW-2` → ICU `ICU-1` → discharge. |
| `priya-sharma` | Priya Sharma, MRN `MRN-100871` | Acute appendicitis: Emergency `ED-2` → General Ward `GW-4` → discharge. |

Scenario shape (all sections optional; defaults are empty):

```json
{
  "name": "example-patient",
  "title": "Short description",
  "patient": {
    "first_name": "Ada", "last_name": "Lovelace", "dob": "1985-12-10", "sex": "Female",
    "mrn": "MRN-200001", "phone": "555-0100", "address": "1 Example Street",
    "insurance_provider": "Example Health", "policy_number": "EX-123456", "consent": true
  },
  "admission": {
    "bed": "GW-1", "admitting_physician": "Dr. Example", "admission_reason": "Observation"
  },
  "assessment": {
    "temperature_c": 37.1, "heart_rate": 78, "respiratory_rate": 16,
    "bp_systolic": 120, "bp_diastolic": 76, "spo2": 98,
    "history": "...", "exam": "...", "home_medications": "..."
  },
  "care": [
    {
      "note": "...", "orders": "...",
      "medications_administered": "...", "diagnostics": "..."
    }
  ],
  "transfer": {
    "to_bed": "GW-2", "reason": "...", "handoff_note": ""
  },
  "discharge": {
    "clinically_ready": true, "billing_cleared": true,
    "follow_up": "...", "education_topics": "..."
  }
}
```

- `transfer` may be `null`/omitted to skip the transfer stage in a full cycle; `care` may be an empty list to skip care rounds (the patient then stays `assessed` until discharge).
- `transfer.to_department` is optional; the runner derives the destination department from the live bed board.
- A blank `transfer.handoff_note`, `discharge.summary`, or `discharge.education_note` causes the runner to draft that document. `documentation_source` is computed by the runner, not read from the scenario.
- **Override sections and fields** (`adt/models.py`; used by planner overrides and `Scenario.with_overrides`):

| Section | Fields | Allowed workflows |
|---|---|---|
| `patient` | `first_name`, `last_name`, `dob`, `sex`, `mrn`, `phone`, `address`, `insurance_provider`, `policy_number`, `consent` | `full_cycle`, `admit` |
| `admission` | `bed`, `admitting_physician`, `admission_reason` | `full_cycle`, `admit` |
| `assessment` | `temperature_c`, `heart_rate`, `respiratory_rate`, `bp_systolic`, `bp_diastolic`, `spo2`, `history`, `exam`, `home_medications` | `full_cycle`, `assess` |
| `care` | `note`, `orders`, `medications_administered`, `diagnostics` | `full_cycle`, `care` |
| `transfer` | `to_bed`, `reason`, `handoff_note` | `full_cycle`, `transfer` |
| `discharge` | `clinically_ready`, `billing_cleared`, `follow_up`, `education_topics`, `summary`, `education_note` | `full_cycle`, `discharge` |

- Overrides merge onto a **copy** of the scenario; the originals in memory are untouched. For `care`, overrides update the first care round if one exists, otherwise create a single round with the overridden fields.
- To add your own scenario, drop a new `*.json` file in `scenarios\` (or point `ADT_SCENARIOS_DIR` at a folder); it will appear in `python -m adt list` and can be used with `--scenario` or named in `ask`. Choose a bed that exists and is free when the scenario runs; `--offline` runs start from a fresh in-memory server, while reused servers keep earlier state.

---

## 12. Tests

The test suite is fully offline: no test calls Gemini. Gemini-specific code paths are exercised with in-process fake LLM objects (`FakeLLM` in `tests/support.py`); browser end-to-end tests use real headless Chromium against a live in-process Flask server; CLI end-to-end tests launch `python -m adt` as subprocesses (Playwright sync cannot be nested in the same thread as another Playwright loop, and this also verifies real process exit codes and server lifecycle).

From `C:\Projects\adt-automation`:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -m pytest
```

At the time of writing the full suite is **530 tests** and takes roughly **95 seconds** on a typical machine (browser/subprocess tests dominate):

- **505 unit tests** (`tests\unit\`) — fast, no browser:
  - `test_gemini.py`: env parsing, defaults, placeholder-key rejection, offline values, timeout/error/empty handling, `generate()` behavior.
  - `test_planner.py`: offline keyword/scenario/reference/override parsing, coercion, notes, Gemini valid/normalized/fenced/defaults/invalid/empty/error responses, fallbacks.
  - `test_drafter.py`: template fact-only content for both scenarios, length bounds and padding/truncation, Gemini payload and validation, fallback behavior.
  - `test_locator.py`: candidate handling, prompt content, strict JSON index validation, failure paths.
  - `test_server.py`: Flask routes, store transitions and rule boundaries, audit trail, API, escaping, banners, post-discharge lockout.
  - `test_cli.py`: parser defaults, exit codes, env handling, server resolution/reuse/ephemeral ports, plan/result printing, screenshot naming, `--slow` / `ADT_SLOW_SECONDS` pacing defaults, precedence and validation.
  - `test_runner.py`: `CycleResult`, validation errors for unknown stages/workflows/scenarios/missing references, pacing delay propagation.
- **17 browser end-to-end tests** (`tests\e2e\test_adt_cycle.py`): full offline John Doe cycle; partial Priya run; staged admit → assess → care → transfer → discharge plans on one chart; server-rule rejections reached through the runner (billing/clinical flags, consent, missing assessment, unknown patient references); fake-Gemini planner driving a full cycle; fake-Gemini drafts (`ai_assisted`) and invalid drafts falling back to templates (`manual`); selector healing for click/fill/select/check and its offline/invalid/no-candidate failure modes; runner surfacing heals and failing cleanly offline; configured action pacing (sleeps only when `delay_ms` > 0).
- **8 CLI subprocess end-to-end tests** (`tests\e2e\test_cli_e2e.py`): `list` / key configuration, usage errors and help, early failures before any browser launch, `demo --through assess --screenshot` (verifies the PNG and removes it), `ask` plan-before-run output, rejected discharge exit code 1 and owned-server shutdown, and the cross-process `serve` + reuse + multi-step workflow including closing the server.

Useful subsets / selection (standard pytest; there is no custom scenario option):

```powershell
# Unit tests only
.\.venv\Scripts\python.exe -m pytest tests\unit -q

# Browser tests only
.\.venv\Scripts\python.exe -m pytest tests\e2e\test_adt_cycle.py -q

# CLI subprocess tests only
.\.venv\Scripts\python.exe -m pytest tests\e2e\test_cli_e2e.py -q

# One module / one test / keyword expression
.\.venv\Scripts\python.exe -m pytest tests\unit\test_planner.py -q
.\.venv\Scripts\python.exe -m pytest tests\e2e\test_adt_cycle.py -k "john_doe or heal" -q

# Verbose names
.\.venv\Scripts\python.exe -m pytest --collect-only -q
```

Notes:

- Tests clear Gemini/ADT environment variables for subprocesses and never need a `.env` or API key.
- `tests\e2e\conftest.py` provides a session-scoped Chromium `browser` and a function-scoped `page` (1366×950) on pytest's main thread.
- Browser runs in `tests\e2e\test_cli_e2e.py` happen in subprocesses, and screenshot files created by the tests are deleted afterwards.
- The existing `screenshots\` PNGs from earlier manual demos are not part of the test suite and are gitignored.

---

## 13. Troubleshooting and notes

- **`Executable doesn't exist ... chromium` / Playwright launch error** — run `.\.venv\Scripts\python.exe -m playwright install chromium`.
- **`No healthy WardFlow demo app was found at ...`** — the `--base-url` / `ADT_BASE_URL` target is not reachable or did not answer `/health` with `{"status":"ok"}`. Start `python -m adt serve` first, or omit the URL to let the CLI start its own server.
- **`Port 4310 is already in use by another program`** — another non-demo process owns the port. Pass `--port 4311` (or another free port), `--port 0` for an ephemeral port, or `--base-url` to reuse a running demo hospital.
- **It says `AI : offline (templates + rules)` even though I set a key** — either `--offline` / `LLM_OFFLINE=1` is active, or the key looks like a placeholder (`your-...`, contains `placeholder`/`example`/`changeme`/`replace-me`, etc.). `python -m adt list` shows the reason.
- **A rejected run leaves the chart partly updated** — each stage is verified and committed as it happens. For example, a full cycle that reaches discharge and is rejected for `billing_cleared=no` leaves the patient admitted/assessed/in care/transferred as applicable, with the bed still occupied and no discharge record. Re-running against a fresh in-process server starts from clean state; against a reused server, use a different patient/scenario or correct the override.
- **Commands in PowerShell with quotes** — use single quotes around the whole command so double quotes survive inside values, e.g. `python -m adt ask 'discharge Priya Sharma follow_up="Surgical clinic in 2 weeks"' --offline`.
- **State disappears after `demo` / `run` / `ask`** — an in-process server is shut down when the command ends. Use `python -m adt serve` and `--base-url` / `ADT_BASE_URL` to keep state across commands and processes.
- **No `.env` is committed; never commit real keys.** `.env` is in `.gitignore`; `.env.example` contains placeholders only.
- **Scope of AI** — Gemini is used only for (1) command → validated plan JSON, (2) drafting documents from recorded chart facts, and (3) choosing a replacement selector from live DOM candidates. It never decides clinical rules, beds, vitals validity, or whether discharge is allowed.
