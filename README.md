# NVIDIA NIM + OpenAI LLM Speed Benchmark

Benchmarks a curated model catalog with one prompt and ranks models by provider-reported visible output tokens per second.

- NVIDIA models use the OpenAI-compatible NVIDIA NIM API directly.
- OpenAI models use your current ChatGPT Plus/Pro `/connect` OAuth connection through a temporary local OpenCode server.
- OpenAI OAuth tokens remain inside OpenCode and are never copied into this project.

## Setup

Create a virtual environment and install the Python dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Add the NVIDIA API key to `.env`:

```dotenv
NVIDIA_API_KEY=your_key_here
```

For the OpenAI subscription models, install OpenCode and connect the provider in the TUI:

```text
/connect
OpenAI
ChatGPT Pro/Plus (browser)
```

No OpenAI credential belongs in `.env`. The benchmark starts an authenticated OpenCode server on a loopback-only `127.0.0.1` port selected by OpenCode and stops it when the run finishes.

## Run

Existing `results.json` files from older versions contain streamed chunk counts rather than token usage. Start the first run of this version with `--restart`:

```bash
# Benchmark every model in models.json
python benchmark.py --restart

# Benchmark only the connected OpenAI 5.6 models
python benchmark.py --restart --models openai/gpt-5.6-sol,openai/gpt-5.6-luna,openai/gpt-5.6-terra

# Mix providers in one run
python benchmark.py --restart --models nvidia/z-ai/glm-5.2,openai/gpt-5.6-sol

# Continue an interrupted current-format run
python benchmark.py --resume
```

Bare model IDs remain supported when they are unambiguous:

```bash
python benchmark.py --restart --models z-ai/glm-5.2,gpt-5.6-sol
```

The same comma-separated filter can be set as `BENCHMARK_MODELS` in `.env`. The CLI flag takes precedence.

## Metrics

- `tokens` is provider-reported visible output token usage, not the number of streamed chunks. Separately reported reasoning tokens are excluded.
- `tokens_per_second` is visible output tokens divided by total request time, including time to first visible text.
- `ttft_s` measures time to the first visible text delta.
- `reasoning_tokens` records separately reported reasoning usage when available.

OpenAI timing includes OpenCode prompt handling because OpenCode owns the subscription OAuth flow. Server startup, session creation, event subscription, result retrieval, and session cleanup happen outside the timed interval. NVIDIA timing starts immediately before the direct API request. The OpenAI models use their default generation settings and reasoning effort; NVIDIA requests retain the existing `temperature=0.7` and 300-token output cap.

Results are saved to `results.json` after every model and keyed by provider plus model ID, so a current-format run is safe to interrupt and resume.

## Visualize

Run the allowlisted loopback server and open the chart:

```bash
python serve_results.py
# Open http://localhost:8080/visualize.html
```

The server exposes only `visualize.html` and `results.json`; it does not expose `.env` or other project files. Use `--port` to select a different port.

## Test

The automated tests do not call either provider:

```bash
python -m unittest -v test_benchmark.py
```

## Files

| File | Purpose |
|---|---|
| `benchmark.py` | Runs provider-aware benchmarks and manages the local OpenCode adapter |
| `models.json` | Curated NVIDIA and OpenAI model catalog |
| `results.json` | Generated benchmark output |
| `visualize.html` | Animated cross-provider result chart |
| `serve_results.py` | Loopback-only allowlisted visualization server |
| `test_benchmark.py` | Offline unit tests |
