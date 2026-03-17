# toolprobe

Ollama tool-calling benchmark and debugger. Tests how well local models handle function calling via Ollama's native tool-calling API.

## Installation

```bash
pip install -e .
```

## Usage

### Run the full benchmark suite

```bash
# Test all local models
toolprobe run

# Test specific models
toolprobe run --models llama3.3,qwen2.5

# JSON output
toolprobe run --json

# Custom Ollama host
toolprobe run --host http://192.168.1.10:11434
```

### Test a single model in detail

```bash
toolprobe test llama3.3
```

### List available models

```bash
toolprobe list
```

## Benchmark Scenarios (10)

| # | Category | Scenario | Tests |
|---|----------|----------|-------|
| 1 | Basic | weather_simple | Simple tool call with required + optional args |
| 2 | Basic | calculator | Expression-based tool call |
| 3 | Basic | file_read | Path-based tool call |
| 4 | Multi-Tool | pick_correct_tool | Selecting the right tool from 3 options |
| 5 | Multi-Tool | multi_tool_needed | Calling the same tool for multiple entities |
| 6 | Multi-Tool | no_tool_needed | Knowing when NOT to call a tool |
| 7 | Complex | nested_args | Multiple required arguments |
| 8 | Complex | enum_arg | Enum-constrained arguments |
| 9 | Edge | ambiguous_prompt | Handling vague prompts gracefully |
| 10 | Edge | wrong_schema_resistance | Calling tools despite missing info |

## Scoring

Each scenario scores 0 or 1. The leaderboard shows per-category breakdowns, average latency, and a verdict:

- 9-10: EXCELLENT
- 7-8: GOOD
- 5-6: FAIR
- 0-4: POOR

## Environment Variables

- `OLLAMA_HOST` — Ollama API base URL (default: `http://localhost:11434`)
