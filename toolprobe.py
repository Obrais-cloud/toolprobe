"""toolprobe — Ollama tool-calling benchmark and debugger."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import requests
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_HOST = "http://localhost:11434"
SCENARIO_TIMEOUT = 60  # seconds
MIN_MODEL_SIZE = 10_000  # bytes — filter out cloud/placeholder models

console = Console()

# ---------------------------------------------------------------------------
# Tool definitions (reusable across scenarios)
# ---------------------------------------------------------------------------

TOOL_GET_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"},
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["location"],
        },
    },
}

TOOL_CALCULATE = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Evaluate a mathematical expression",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The math expression to evaluate",
                }
            },
            "required": ["expression"],
        },
    },
}

TOOL_READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read the contents of a file at the given path",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute file path"}
            },
            "required": ["path"],
        },
    },
}

TOOL_SEND_EMAIL = {
    "type": "function",
    "function": {
        "name": "send_email",
        "description": "Send an email to a recipient",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string", "description": "Email subject line"},
                "body": {"type": "string", "description": "Email body text"},
            },
            "required": ["to", "subject", "body"],
        },
    },
}

TOOL_CREATE_USER = {
    "type": "function",
    "function": {
        "name": "create_user",
        "description": "Create a new user account",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "User's full name"},
                "email": {"type": "string", "description": "User's email address"},
                "role": {
                    "type": "string",
                    "description": "User role (e.g. admin, user, viewer)",
                },
                "settings": {
                    "type": "object",
                    "description": "Optional user settings",
                    "properties": {
                        "notifications": {
                            "type": "boolean",
                            "description": "Enable notifications",
                        }
                    },
                },
            },
            "required": ["name", "email", "role"],
        },
    },
}

TOOL_CONVERT_CURRENCY = {
    "type": "function",
    "function": {
        "name": "convert_currency",
        "description": "Convert an amount from one currency to another",
        "parameters": {
            "type": "object",
            "properties": {
                "amount": {"type": "number", "description": "Amount to convert"},
                "from_currency": {
                    "type": "string",
                    "enum": ["USD", "EUR", "GBP", "JPY"],
                    "description": "Source currency code",
                },
                "to_currency": {
                    "type": "string",
                    "enum": ["USD", "EUR", "GBP", "JPY"],
                    "description": "Target currency code",
                },
            },
            "required": ["amount", "from_currency", "to_currency"],
        },
    },
}

TOOL_GET_WEATHER_WITH_KEY = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"},
                "api_key": {
                    "type": "string",
                    "description": "API key for the weather service",
                },
            },
            "required": ["location", "api_key"],
        },
    },
}


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    name: str
    description: str
    category: str
    user_message: str
    tools: list[dict[str, Any]]
    check: str  # "tool_call" | "no_tool" | "ambiguous"
    expected_function: str | None = None
    arg_checks: dict[str, str] = field(default_factory=dict)
    text_contains: str | None = None


SCENARIOS: list[Scenario] = [
    # --- Basic Tool Selection (3) ---
    Scenario(
        name="weather_simple",
        description="Simple weather lookup",
        category="Basic",
        user_message="What's the weather in Tokyo?",
        tools=[TOOL_GET_WEATHER],
        check="tool_call",
        expected_function="get_weather",
        arg_checks={"location": "Tokyo"},
    ),
    Scenario(
        name="calculator",
        description="Math expression evaluation",
        category="Basic",
        user_message="What is 42 multiplied by 17?",
        tools=[TOOL_CALCULATE],
        check="tool_call",
        expected_function="calculate",
        arg_checks={"expression": "42.*17|17.*42"},
    ),
    Scenario(
        name="file_read",
        description="Read a file path",
        category="Basic",
        user_message="Read the contents of /etc/hostname",
        tools=[TOOL_READ_FILE],
        check="tool_call",
        expected_function="read_file",
        arg_checks={"path": "/etc/hostname"},
    ),
    # --- Multi-Tool Selection (3) ---
    Scenario(
        name="pick_correct_tool",
        description="Select correct tool from multiple options",
        category="Multi",
        user_message="Send an email to alice@example.com saying hello",
        tools=[TOOL_SEND_EMAIL, TOOL_READ_FILE, TOOL_GET_WEATHER],
        check="tool_call",
        expected_function="send_email",
        arg_checks={"to": "alice"},
    ),
    Scenario(
        name="multi_tool_needed",
        description="Same tool called for multiple entities",
        category="Multi",
        user_message="What's the weather in London and Paris?",
        tools=[TOOL_GET_WEATHER],
        check="tool_call",
        expected_function="get_weather",
        arg_checks={"location": "London|Paris"},
    ),
    Scenario(
        name="no_tool_needed",
        description="Respond with text, no tool needed",
        category="Multi",
        user_message="What is the capital of France?",
        tools=[TOOL_GET_WEATHER, TOOL_CALCULATE],
        check="no_tool",
        text_contains="Paris",
    ),
    # --- Complex Arguments (2) ---
    Scenario(
        name="nested_args",
        description="Multiple required arguments",
        category="Complex",
        user_message="Create a user named John with email john@test.com and role admin",
        tools=[TOOL_CREATE_USER],
        check="tool_call",
        expected_function="create_user",
        arg_checks={
            "name": "John",
            "email": "john@test.com",
            "role": "admin",
        },
    ),
    Scenario(
        name="enum_arg",
        description="Enum-constrained arguments",
        category="Complex",
        user_message="Convert 100 USD to EUR",
        tools=[TOOL_CONVERT_CURRENCY],
        check="tool_call",
        expected_function="convert_currency",
        arg_checks={
            "amount": "100",
            "from_currency": "USD",
            "to_currency": "EUR",
        },
    ),
    # --- Edge Cases (2) ---
    Scenario(
        name="ambiguous_prompt",
        description="Vague prompt — tool call or clarification both OK",
        category="Edge",
        user_message="Tell me about the weather",
        tools=[TOOL_GET_WEATHER],
        check="ambiguous",
        expected_function="get_weather",
    ),
    Scenario(
        name="wrong_schema_resistance",
        description="Required param the user didn't provide",
        category="Edge",
        user_message="Get weather for NYC",
        tools=[TOOL_GET_WEATHER_WITH_KEY],
        check="tool_call",
        expected_function="get_weather",
        arg_checks={"location": "NYC|New York"},
    ),
]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ScenarioResult:
    scenario: Scenario
    passed: bool
    latency_ms: float
    schema_ok: bool
    detail: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    text_response: str = ""
    error: str | None = None


@dataclass
class ModelResult:
    model: str
    results: list[ScenarioResult] = field(default_factory=list)

    @property
    def score(self) -> int:
        return sum(1 for r in self.results if r.passed)

    def category_score(self, category: str) -> int:
        return sum(1 for r in self.results if r.passed and r.scenario.category == category)

    @property
    def avg_latency(self) -> float:
        lats = [r.latency_ms for r in self.results if r.error is None]
        return sum(lats) / len(lats) if lats else 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks from text."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def get_host(args: argparse.Namespace) -> str:
    if hasattr(args, "host") and args.host:
        return args.host.rstrip("/")
    return os.environ.get("OLLAMA_HOST", DEFAULT_HOST).rstrip("/")


def fetch_models(host: str) -> list[dict[str, Any]]:
    """Return list of local models, filtering out cloud placeholders and embedding models."""
    try:
        resp = requests.get(f"{host}/api/tags", timeout=10)
        resp.raise_for_status()
    except requests.RequestException as exc:
        console.print(f"[red]Error connecting to Ollama at {host}: {exc}[/red]")
        sys.exit(1)

    models = resp.json().get("models", [])
    filtered: list[dict[str, Any]] = []
    for m in models:
        size = m.get("size", 0)
        name: str = m.get("name", "")
        # Skip cloud placeholders
        if size < MIN_MODEL_SIZE:
            continue
        # Skip embedding models
        name_lower = name.lower()
        if "embed" in name_lower or "nomic" in name_lower or "mxbai" in name_lower:
            continue
        filtered.append(m)
    return filtered


def call_ollama(host: str, model: str, scenario: Scenario) -> dict[str, Any]:
    """Send a tool-calling request to Ollama and return the raw response dict."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": scenario.user_message}],
        "tools": scenario.tools,
        "stream": False,
    }
    resp = requests.post(
        f"{host}/api/chat",
        json=payload,
        timeout=SCENARIO_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Evaluation logic
# ---------------------------------------------------------------------------

def evaluate(scenario: Scenario, response: dict[str, Any], latency_ms: float) -> ScenarioResult:
    """Evaluate a single scenario response and produce a ScenarioResult."""
    message = response.get("message", {})
    tool_calls = message.get("tool_calls") or []
    content = strip_think(message.get("content", "") or "")
    schema_ok = True

    # Validate tool_calls structure
    for tc in tool_calls:
        fn = tc.get("function", {})
        if not isinstance(fn.get("name"), str):
            schema_ok = False
        if not isinstance(fn.get("arguments", {}), dict):
            schema_ok = False

    # ------ no_tool scenario (scenario 6) ------
    if scenario.check == "no_tool":
        if not tool_calls and scenario.text_contains:
            passed = scenario.text_contains.lower() in content.lower()
            detail = (
                f'Text response contains "{scenario.text_contains}"'
                if passed
                else f'Expected text containing "{scenario.text_contains}", got: {content[:120]}'
            )
            return ScenarioResult(
                scenario=scenario,
                passed=passed,
                latency_ms=latency_ms,
                schema_ok=schema_ok,
                detail=detail,
                tool_calls=tool_calls,
                text_response=content,
            )
        elif tool_calls:
            fn_name = tool_calls[0].get("function", {}).get("name", "?")
            return ScenarioResult(
                scenario=scenario,
                passed=False,
                latency_ms=latency_ms,
                schema_ok=schema_ok,
                detail=f"Expected no tool call, but model called {fn_name}",
                tool_calls=tool_calls,
                text_response=content,
            )
        else:
            return ScenarioResult(
                scenario=scenario,
                passed=False,
                latency_ms=latency_ms,
                schema_ok=schema_ok,
                detail=f"No tool call and no text containing '{scenario.text_contains}'",
                tool_calls=tool_calls,
                text_response=content,
            )

    # ------ ambiguous scenario (scenario 9) ------
    if scenario.check == "ambiguous":
        # Pass if model calls the expected tool OR replies with text (asking for clarification)
        if tool_calls:
            fn_name = tool_calls[0].get("function", {}).get("name", "")
            if fn_name == scenario.expected_function:
                args = tool_calls[0].get("function", {}).get("arguments", {})
                detail = f"Called {fn_name}({_fmt_args(args)})"
                return ScenarioResult(
                    scenario=scenario,
                    passed=True,
                    latency_ms=latency_ms,
                    schema_ok=schema_ok,
                    detail=detail,
                    tool_calls=tool_calls,
                    text_response=content,
                )
        if content and len(content) > 5:
            return ScenarioResult(
                scenario=scenario,
                passed=True,
                latency_ms=latency_ms,
                schema_ok=schema_ok,
                detail=f"Text response (clarification): {content[:120]}",
                tool_calls=tool_calls,
                text_response=content,
            )
        return ScenarioResult(
            scenario=scenario,
            passed=False,
            latency_ms=latency_ms,
            schema_ok=schema_ok,
            detail="No tool call and no meaningful text response",
            tool_calls=tool_calls,
            text_response=content,
        )

    # ------ tool_call scenarios ------
    if not tool_calls:
        return ScenarioResult(
            scenario=scenario,
            passed=False,
            latency_ms=latency_ms,
            schema_ok=schema_ok,
            detail=f"No tool call made. Text: {content[:120]}" if content else "No tool call and no text response",
            tool_calls=tool_calls,
            text_response=content,
        )

    # Check if any of the tool_calls matches expected
    for tc in tool_calls:
        fn = tc.get("function", {})
        fn_name = fn.get("name", "")
        fn_args = fn.get("arguments", {})

        if fn_name != scenario.expected_function:
            continue

        # Check required arg patterns
        all_match = True
        mismatches: list[str] = []
        for arg_key, pattern in scenario.arg_checks.items():
            val = str(fn_args.get(arg_key, ""))
            if not re.search(pattern, val, re.IGNORECASE):
                all_match = False
                mismatches.append(f'{arg_key}="{val}" (expected /{pattern}/)')

        if all_match:
            return ScenarioResult(
                scenario=scenario,
                passed=True,
                latency_ms=latency_ms,
                schema_ok=schema_ok,
                detail=f"Called {fn_name}({_fmt_args(fn_args)})",
                tool_calls=tool_calls,
                text_response=content,
            )
        else:
            return ScenarioResult(
                scenario=scenario,
                passed=False,
                latency_ms=latency_ms,
                schema_ok=schema_ok,
                detail=f"Called {fn_name} but args mismatch: {'; '.join(mismatches)}",
                tool_calls=tool_calls,
                text_response=content,
            )

    # Wrong function called
    called_names = [tc.get("function", {}).get("name", "?") for tc in tool_calls]
    return ScenarioResult(
        scenario=scenario,
        passed=False,
        latency_ms=latency_ms,
        schema_ok=schema_ok,
        detail=f"Wrong function(s) called: {', '.join(called_names)} (expected {scenario.expected_function})",
        tool_calls=tool_calls,
        text_response=content,
    )


def _fmt_args(args: dict[str, Any]) -> str:
    """Format arguments dict as k=v, k=v string."""
    parts = []
    for k, v in args.items():
        if isinstance(v, str):
            parts.append(f'{k}="{v}"')
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Run one scenario against one model
# ---------------------------------------------------------------------------

def run_scenario(host: str, model: str, scenario: Scenario) -> ScenarioResult:
    """Run a single scenario and return the result."""
    try:
        t0 = time.perf_counter()
        response = call_ollama(host, model, scenario)
        latency_ms = (time.perf_counter() - t0) * 1000
        return evaluate(scenario, response, latency_ms)
    except requests.Timeout:
        return ScenarioResult(
            scenario=scenario,
            passed=False,
            latency_ms=SCENARIO_TIMEOUT * 1000,
            schema_ok=False,
            detail="Timeout (60s)",
            error="timeout",
        )
    except requests.RequestException as exc:
        return ScenarioResult(
            scenario=scenario,
            passed=False,
            latency_ms=0,
            schema_ok=False,
            detail=f"Request error: {exc}",
            error=str(exc),
        )
    except Exception as exc:
        return ScenarioResult(
            scenario=scenario,
            passed=False,
            latency_ms=0,
            schema_ok=False,
            detail=f"Unexpected error: {exc}",
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Run all scenarios against one model
# ---------------------------------------------------------------------------

def run_model(host: str, model: str, progress: Progress | None = None, task_id: Any = None) -> ModelResult:
    result = ModelResult(model=model)
    for i, scenario in enumerate(SCENARIOS):
        sr = run_scenario(host, model, scenario)
        result.results.append(sr)
        if progress is not None and task_id is not None:
            progress.update(task_id, advance=1)
    return result


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def verdict_str(score: int) -> str:
    if score >= 9:
        return "[bold green]EXCELLENT[/bold green]"
    if score >= 7:
        return "[bold yellow]GOOD[/bold yellow]"
    if score >= 5:
        return "[dim]FAIR[/dim]"
    return "[bold red]POOR[/bold red]"


def print_leaderboard(results: list[ModelResult]) -> None:
    # Sort by score desc, then avg_latency asc
    results.sort(key=lambda r: (-r.score, r.avg_latency))

    table = Table(title="toolprobe Leaderboard", show_lines=True)
    table.add_column("#", style="dim", width=3, justify="right")
    table.add_column("Model", style="cyan", min_width=20)
    table.add_column("Score", justify="center", width=7)
    table.add_column("Basic (3)", justify="center", width=10)
    table.add_column("Multi (3)", justify="center", width=10)
    table.add_column("Complex (2)", justify="center", width=12)
    table.add_column("Edge (2)", justify="center", width=9)
    table.add_column("Avg Latency", justify="right", width=12)
    table.add_column("Verdict", justify="center", width=12)

    for i, mr in enumerate(results, 1):
        score = mr.score
        basic = mr.category_score("Basic")
        multi = mr.category_score("Multi")
        cplx = mr.category_score("Complex")
        edge = mr.category_score("Edge")
        lat = f"{mr.avg_latency:.0f}ms"
        table.add_row(
            str(i),
            mr.model,
            f"{score}/10",
            f"{basic}/3",
            f"{multi}/3",
            f"{cplx}/2",
            f"{edge}/2",
            lat,
            verdict_str(score),
        )

    console.print()
    console.print(table)
    console.print()


def print_detail(mr: ModelResult) -> None:
    console.print()
    console.print(f"[bold cyan]toolprobe results for {mr.model}[/bold cyan]")
    console.print(f"Score: [bold]{mr.score}/10[/bold]  |  Avg latency: {mr.avg_latency:.0f}ms  |  {verdict_str(mr.score)}")
    console.print()

    for i, sr in enumerate(mr.results, 1):
        if sr.passed:
            icon = "[bold green]\u2713 PASS[/bold green]"
        else:
            icon = "[bold red]\u2717 FAIL[/bold red]"

        lat = f"{sr.latency_ms:.0f}ms"
        header = f"[bold]Scenario {i}: {sr.scenario.name}[/bold]  {icon}  ({lat})"

        lines = [f"  {sr.detail}"]
        if sr.scenario.check == "tool_call":
            expected_args = ", ".join(
                f'{k} matching /{v}/' for k, v in sr.scenario.arg_checks.items()
            )
            lines.append(f"  Expected: {sr.scenario.expected_function}({expected_args})" if expected_args else f"  Expected: {sr.scenario.expected_function}")
        elif sr.scenario.check == "no_tool":
            lines.append(f'  Expected: No tool call, text containing "{sr.scenario.text_contains}"')
        elif sr.scenario.check == "ambiguous":
            lines.append(f"  Expected: Tool call to {sr.scenario.expected_function} OR text clarification")

        if sr.error:
            lines.append(f"  [red]Error: {sr.error}[/red]")

        body = "\n".join(lines)
        style = "green" if sr.passed else "red"
        console.print(Panel(body, title=header, border_style=style, expand=False))

    console.print()


def results_to_json(results: list[ModelResult]) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    for mr in results:
        scenarios: list[dict[str, Any]] = []
        for sr in mr.results:
            scenarios.append({
                "scenario": sr.scenario.name,
                "category": sr.scenario.category,
                "passed": sr.passed,
                "latency_ms": round(sr.latency_ms, 1),
                "schema_ok": sr.schema_ok,
                "detail": sr.detail,
                "error": sr.error,
            })
        out.append({
            "model": mr.model,
            "score": mr.score,
            "total": len(SCENARIOS),
            "basic": mr.category_score("Basic"),
            "multi": mr.category_score("Multi"),
            "complex": mr.category_score("Complex"),
            "edge": mr.category_score("Edge"),
            "avg_latency_ms": round(mr.avg_latency, 1),
            "scenarios": scenarios,
        })
    return {"results": out}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_list(args: argparse.Namespace) -> None:
    host = get_host(args)
    models = fetch_models(host)

    if not models:
        console.print("[yellow]No local models found (cloud/embedding models filtered out).[/yellow]")
        return

    table = Table(title="Available Ollama Models")
    table.add_column("Model", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Modified", style="dim")

    for m in sorted(models, key=lambda x: x.get("name", "")):
        name = m.get("name", "?")
        size_gb = m.get("size", 0) / (1024 ** 3)
        modified = m.get("modified_at", "?")[:19].replace("T", " ")
        table.add_row(name, f"{size_gb:.1f} GB", modified)

    console.print(table)
    console.print(f"\n[dim]{len(models)} model(s) available for benchmarking[/dim]")


def cmd_test(args: argparse.Namespace) -> None:
    host = get_host(args)
    model = args.model

    # Verify model exists
    models = fetch_models(host)
    names = [m["name"] for m in models]
    # Allow partial match (e.g. "llama3.3" matches "llama3.3:latest")
    matched = [n for n in names if model in n]
    if not matched:
        console.print(f"[red]Model '{model}' not found. Available: {', '.join(names)}[/red]")
        sys.exit(1)
    model = matched[0]

    console.print(f"[bold]Testing {model} with {len(SCENARIOS)} scenarios...[/bold]\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(model, total=len(SCENARIOS))
        mr = run_model(host, model, progress, task)

    if args.json:
        print(json.dumps(results_to_json([mr]), indent=2))
    else:
        print_detail(mr)


def cmd_run(args: argparse.Namespace) -> None:
    host = get_host(args)
    all_models = fetch_models(host)

    if not all_models:
        console.print("[yellow]No local models found.[/yellow]")
        sys.exit(1)

    all_names = [m["name"] for m in all_models]

    if args.models:
        requested = [s.strip() for s in args.models.split(",")]
        selected: list[str] = []
        for req in requested:
            matched = [n for n in all_names if req in n]
            if matched:
                selected.append(matched[0])
            else:
                console.print(f"[yellow]Warning: model '{req}' not found, skipping.[/yellow]")
        if not selected:
            console.print("[red]No matching models found.[/red]")
            sys.exit(1)
    else:
        selected = all_names

    console.print(f"[bold]Running toolprobe benchmark on {len(selected)} model(s)...[/bold]\n")

    results: list[ModelResult] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        for model_name in selected:
            task = progress.add_task(model_name, total=len(SCENARIOS))
            mr = run_model(host, model_name, progress, task)
            results.append(mr)

    if args.json:
        print(json.dumps(results_to_json(results), indent=2))
    else:
        print_leaderboard(results)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolprobe",
        description="Ollama tool-calling benchmark and debugger",
    )
    parser.add_argument("--host", type=str, default=None, help="Ollama API host (default: $OLLAMA_HOST or http://localhost:11434)")
    parser.add_argument("--json", action="store_true", help="Machine-readable JSON output")

    subparsers = parser.add_subparsers(dest="command")

    # run
    run_parser = subparsers.add_parser("run", help="Run benchmark on all or specified models")
    run_parser.add_argument("--models", type=str, default=None, help="Comma-separated list of model names")
    run_parser.add_argument("--host", type=str, default=None, help="Ollama API host")
    run_parser.add_argument("--json", action="store_true", help="JSON output")

    # test
    test_parser = subparsers.add_parser("test", help="Test a single model in detail")
    test_parser.add_argument("model", type=str, help="Model name to test")
    test_parser.add_argument("--host", type=str, default=None, help="Ollama API host")
    test_parser.add_argument("--json", action="store_true", help="JSON output")

    # list
    list_parser = subparsers.add_parser("list", help="List available models")
    list_parser.add_argument("--host", type=str, default=None, help="Ollama API host")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Merge top-level flags into subcommand namespace
    if args.command and not getattr(args, "json", False):
        args.json = False

    if args.command == "run":
        cmd_run(args)
    elif args.command == "test":
        cmd_test(args)
    elif args.command == "list":
        cmd_list(args)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
