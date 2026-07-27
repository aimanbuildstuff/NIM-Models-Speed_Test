import argparse
import base64
import json
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).resolve().parent
MODELS_FILE = ROOT / "models.json"
RESULTS_FILE = ROOT / "results.json"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
PROMPT = "What is the capital of India? Please answer in one sentence."
RESULT_METRIC = "visible_output_tokens"
RATE_LIMIT_WAIT = 12
REQUEST_TIMEOUT = 60
OPENCODE_STARTUP_TIMEOUT = 15


def model_key(model):
    return f"{model['provider']}/{model['id']}"


def result_key(result):
    return f"{result.get('provider', 'nvidia')}/{result['id']}"


def completed_result_keys(results):
    return {
        result_key(result) for result in results if result.get("status") == "ok"
    }


def parse_requested_models(value):
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_requested_models(cli_value, environment_value):
    if cli_value is not None:
        return parse_requested_models(cli_value)
    return parse_requested_models(environment_value or None)


def filter_models(models, requested):
    if requested is None:
        return models, []

    requested_set = set(requested)
    filtered = [
        model
        for model in models
        if model["id"] in requested_set or model_key(model) in requested_set
    ]
    matched = {
        selector
        for selector in requested
        if any(selector in (model["id"], model_key(model)) for model in models)
    }
    return filtered, sorted(requested_set - matched)


def load_results(path, restart=False):
    if restart and path.exists():
        path.unlink()
        print(f"Deleted {path.name}; starting fresh.")

    try:
        with path.open(encoding="utf-8") as handle:
            results = json.load(handle)
    except FileNotFoundError:
        return []

    if not isinstance(results, list):
        raise ValueError(f"{path.name} must contain a JSON array")

    required = {
        "provider",
        "id",
        "label",
        "metric",
        "status",
        "tokens",
        "tokens_per_second",
    }
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            raise ValueError(f"{path.name} contains an invalid result at index {index}")
        if result.get("metric") != RESULT_METRIC:
            raise ValueError(
                f"{path.name} contains legacy chunk-count results. "
                "Run with --restart before using provider-reported token metrics."
            )
        if not required.issubset(result):
            raise ValueError(f"{path.name} contains an invalid result at index {index}")
        if result["status"] not in {"ok", "error"}:
            raise ValueError(f"{path.name} contains an invalid status at index {index}")
        if any(
            not isinstance(result[field], str) or not result[field]
            for field in ("provider", "id", "label")
        ):
            raise ValueError(f"{path.name} contains invalid identity fields at index {index}")
        if (
            isinstance(result["tokens"], bool)
            or not isinstance(result["tokens"], int)
            or result["tokens"] < 0
        ):
            raise ValueError(f"{path.name} contains invalid token usage at index {index}")
        if (
            isinstance(result["tokens_per_second"], bool)
            or not isinstance(result["tokens_per_second"], (int, float))
            or result["tokens_per_second"] < 0
        ):
            raise ValueError(f"{path.name} contains invalid throughput at index {index}")
    return results


def save_results(path, results):
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def parse_sse_events(lines):
    data_lines = []
    for raw_line in lines:
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        line = line.rstrip("\r\n")

        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    yield event
            continue

        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())

    if data_lines:
        try:
            event = json.loads("\n".join(data_lines))
        except json.JSONDecodeError:
            return
        if isinstance(event, dict):
            yield event


def parse_opencode_response(response):
    info = response.get("info", {})
    if info.get("error"):
        raise RuntimeError(f"OpenCode model error: {json.dumps(info['error'])[:500]}")

    tokens = info.get("tokens", {})
    output_tokens = tokens.get("output")
    if not isinstance(output_tokens, int):
        raise RuntimeError("OpenCode response did not include output token usage")

    full_text = "".join(
        part.get("text", "")
        for part in response.get("parts", [])
        if part.get("type") == "text"
    )
    return full_text, output_tokens, tokens.get("reasoning", 0)


def process_opencode_event(event, session_id, text_part_ids):
    properties = event.get("properties", {})
    if properties.get("sessionID") != session_id:
        return False

    if event.get("type") == "message.part.updated":
        part = properties.get("part", {})
        if part.get("type") == "text" and part.get("id"):
            text_part_ids.add(part["id"])
        return False

    return (
        event.get("type") == "message.part.delta"
        and properties.get("partID") in text_part_ids
        and properties.get("field") == "text"
        and bool(properties.get("delta"))
    )


def handle_termination(signum, frame):
    raise KeyboardInterrupt


class OpenCodeServer:
    def __init__(
        self,
        directory,
        request_timeout=REQUEST_TIMEOUT,
        startup_timeout=OPENCODE_STARTUP_TIMEOUT,
    ):
        self.directory = Path(directory).resolve()
        self.request_timeout = request_timeout
        self.startup_timeout = startup_timeout
        self.process = None
        self.url = None
        self._password = secrets.token_urlsafe(32)
        credentials = base64.b64encode(
            f"opencode:{self._password}".encode("utf-8")
        ).decode("ascii")
        self._authorization = f"Basic {credentials}"
        self._startup_lines = queue.Queue()
        self._logs = deque(maxlen=50)

    def start(self):
        binary = os.getenv("OPENCODE_BIN", "opencode")
        executable = shutil.which(binary)
        if not executable:
            raise RuntimeError(
                f"OpenCode executable '{binary}' was not found. Install OpenCode and run /connect for OpenAI first."
            )

        environment = os.environ.copy()
        environment["OPENCODE_SERVER_USERNAME"] = "opencode"
        environment["OPENCODE_SERVER_PASSWORD"] = self._password
        try:
            self.process = subprocess.Popen(
                [
                    executable,
                    "serve",
                    "--hostname=127.0.0.1",
                    "--port=0",
                    "--log-level=ERROR",
                ],
                cwd=self.directory,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

            threading.Thread(
                target=self._drain_stream,
                args=(self.process.stdout, True),
                daemon=True,
            ).start()
            threading.Thread(
                target=self._drain_stream,
                args=(self.process.stderr, False),
                daemon=True,
            ).start()

            deadline = time.monotonic() + self.startup_timeout
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    details = "\n".join(self._logs)
                    raise RuntimeError(
                        f"OpenCode server exited during startup{': ' + details if details else ''}"
                    )
                try:
                    line = self._startup_lines.get(
                        timeout=min(0.2, max(0.01, deadline - time.monotonic()))
                    )
                except queue.Empty:
                    continue
                if "opencode server listening" not in line.lower():
                    continue
                match = re.search(r"https?://[^\s]+", line)
                if match:
                    self.url = match.group(0).rstrip(".,")
                    return self

            details = "\n".join(self._logs)
            raise RuntimeError(
                f"Timed out waiting for OpenCode server startup{': ' + details if details else ''}"
            )
        except BaseException:
            self.close()
            raise

    def _drain_stream(self, stream, publish):
        if stream is None:
            return
        for line in stream:
            clean = line.rstrip()
            self._logs.append(clean)
            if publish:
                self._startup_lines.put(clean)

    def _request_url(self, path):
        query = urlencode({"directory": str(self.directory)})
        return f"{self.url}{path}?{query}"

    def _headers(self, content_type=False):
        headers = {
            "Accept": "application/json",
            "Authorization": self._authorization,
        }
        if content_type:
            headers["Content-Type"] = "application/json"
        return headers

    def request(self, method, path, payload=None, timeout=None):
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
        request = Request(
            self._request_url(path),
            data=data,
            method=method,
            headers=self._headers(content_type=payload is not None),
        )
        try:
            with urlopen(request, timeout=timeout or self.request_timeout) as response:
                body = response.read()
        except HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"OpenCode {method} {path} failed ({error.code}): {body[:500]}"
            ) from error
        except URLError as error:
            raise RuntimeError(f"OpenCode {method} {path} failed: {error.reason}") from error

        if not body:
            return None
        try:
            return json.loads(body)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"OpenCode {method} {path} returned invalid JSON"
            ) from error

    def preflight_openai(self, model_ids):
        providers = self.request("GET", "/provider")
        if "openai" not in providers.get("connected", []):
            raise RuntimeError(
                "OpenAI is not connected in OpenCode. Run OpenCode, use /connect, and choose ChatGPT Plus/Pro."
            )

        openai = next(
            (provider for provider in providers.get("all", []) if provider.get("id") == "openai"),
            None,
        )
        if not openai:
            raise RuntimeError("OpenCode did not expose the OpenAI provider")

        available = set(openai.get("models", {}))
        missing = sorted(set(model_ids) - available)
        if missing:
            raise RuntimeError(
                "OpenCode does not expose these connected OpenAI models: "
                + ", ".join(missing)
            )

    def _open_event_stream(self):
        request = Request(
            self._request_url("/event"),
            method="GET",
            headers={
                "Accept": "text/event-stream",
                "Authorization": self._authorization,
            },
        )
        try:
            return urlopen(request, timeout=self.request_timeout)
        except (HTTPError, URLError) as error:
            raise RuntimeError(f"Could not subscribe to OpenCode events: {error}") from error

    def benchmark(self, model_id, prompt, progress):
        session = self.request(
            "POST",
            "/session",
            {
                "title": f"Benchmark: openai/{model_id}",
                "permission": [
                    {"permission": "*", "pattern": "*", "action": "deny"}
                ],
            },
        )
        session_id = session["id"]
        event_stream = None
        listener = None
        stop_listener = threading.Event()
        response_finished = threading.Event()
        timing = {"start": None, "first_text": None}
        text_part_ids = set()
        listener_errors = []

        try:
            event_stream = self._open_event_stream()

            def listen():
                try:
                    for event in parse_sse_events(event_stream):
                        if stop_listener.is_set():
                            return
                        properties = event.get("properties", {})
                        if process_opencode_event(event, session_id, text_part_ids):
                            if timing["first_text"] is None:
                                timing["first_text"] = time.perf_counter()
                            progress()
                        if properties.get("sessionID") != session_id:
                            continue
                        status = properties.get("status", {})
                        if event.get("type") == "session.error":
                            listener_errors.append(
                                RuntimeError(
                                    f"OpenCode session error: {json.dumps(properties.get('error'))[:500]}"
                                )
                            )
                            response_finished.set()
                        elif event.get("type") == "session.idle" or (
                            event.get("type") == "session.status"
                            and isinstance(status, dict)
                            and status.get("type") == "idle"
                        ):
                            response_finished.set()
                except Exception as error:
                    if not stop_listener.is_set():
                        listener_errors.append(error)
                        response_finished.set()

            listener = threading.Thread(target=listen, daemon=True)
            listener.start()

            timing["start"] = time.perf_counter()
            try:
                self.request(
                    "POST",
                    f"/session/{quote(session_id, safe='')}/prompt_async",
                    {
                        "model": {"providerID": "openai", "modelID": model_id},
                        "parts": [{"type": "text", "text": prompt}],
                    },
                )
                if not response_finished.wait(timeout=self.request_timeout):
                    raise RuntimeError(
                        f"OpenCode model did not finish within {self.request_timeout}s"
                    )
                if listener_errors:
                    raise listener_errors[0]
                elapsed = time.perf_counter() - timing["start"]
                messages = self.request(
                    "GET", f"/session/{quote(session_id, safe='')}/message"
                )
                response = next(
                    (
                        message
                        for message in reversed(messages)
                        if message.get("info", {}).get("role") == "assistant"
                    ),
                    None,
                )
                if response is None:
                    raise RuntimeError("OpenCode session finished without an assistant message")
            except Exception:
                try:
                    self.request(
                        "POST", f"/session/{quote(session_id, safe='')}/abort"
                    )
                except Exception:
                    pass
                raise
        finally:
            stop_listener.set()
            if event_stream is not None:
                event_stream.close()
            if listener is not None:
                listener.join(timeout=1)
            try:
                self.request("DELETE", f"/session/{quote(session_id, safe='')}")
            except Exception:
                pass

        full_text, output_tokens, reasoning_tokens = parse_opencode_response(response)
        if full_text and timing["first_text"] is None and listener_errors:
            raise RuntimeError(f"OpenCode event stream failed: {listener_errors[0]}")

        first_text = timing["first_text"]
        ttft = first_text - timing["start"] if first_text is not None else None
        return full_text, output_tokens, reasoning_tokens, elapsed, ttft

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.process = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def benchmark_nvidia(client, model_id, prompt, progress):
    start = time.perf_counter()
    first_text = None
    output_tokens = None
    reasoning_tokens = 0
    full_text = ""

    stream = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=300,
        stream=True,
        stream_options={"include_usage": True},
    )

    for chunk in stream:
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            completion_tokens = getattr(usage, "completion_tokens", None)
            if completion_tokens is not None:
                output_tokens = completion_tokens
            details = getattr(usage, "completion_tokens_details", None)
            reported_reasoning = getattr(details, "reasoning_tokens", None)
            if reported_reasoning is not None:
                reasoning_tokens = reported_reasoning

        choices = getattr(chunk, "choices", None)
        if not choices:
            continue
        delta = choices[0].delta
        content = getattr(delta, "content", None) if delta else None
        if content:
            if first_text is None:
                first_text = time.perf_counter()
            full_text += content
            progress()

    elapsed = time.perf_counter() - start
    if output_tokens is None:
        raise RuntimeError(
            "NVIDIA stream did not report completion token usage; true tok/s cannot be calculated"
        )
    output_tokens = max(0, output_tokens - reasoning_tokens)
    ttft = first_text - start if first_text is not None else None
    return full_text, output_tokens, reasoning_tokens, elapsed, ttft


def benchmark_model(model, nvidia_client=None, opencode_server=None):
    provider = model["provider"]
    model_id = model["id"]
    label = model["label"]
    print(f"\n-> {label} ({model_key(model)})")

    def progress():
        print(".", end="", flush=True)

    try:
        if provider == "nvidia":
            values = benchmark_nvidia(nvidia_client, model_id, PROMPT, progress)
        elif provider == "openai":
            values = opencode_server.benchmark(model_id, PROMPT, progress)
        else:
            raise RuntimeError(f"Unsupported provider: {provider}")

        full_text, output_tokens, reasoning_tokens, elapsed, ttft = values
        tokens_per_second = output_tokens / elapsed if elapsed > 0 else 0
        print(
            f"\n   {output_tokens} output tokens in {elapsed:.2f}s "
            f"= {tokens_per_second:.1f} tok/s"
        )
        return {
            "provider": provider,
            "id": model_id,
            "label": label,
            "metric": RESULT_METRIC,
            "status": "ok",
            "total_time_s": round(elapsed, 3),
            "tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "tokens_per_second": round(tokens_per_second, 2),
            "ttft_s": round(ttft, 3) if ttft is not None else None,
            "response_preview": full_text[:120],
        }
    except Exception as error:
        message = str(error)
        print(f"\n   ERROR: {message[:120]}")
        return {
            "provider": provider,
            "id": model_id,
            "label": label,
            "metric": RESULT_METRIC,
            "status": "error",
            "error": message[:500],
            "total_time_s": None,
            "tokens": 0,
            "reasoning_tokens": 0,
            "tokens_per_second": 0,
            "ttft_s": None,
        }


def build_parser():
    parser = argparse.ArgumentParser(description="Multi-provider LLM Speed Benchmark")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--resume",
        action="store_true",
        help="Continue from completed provider/model pairs (default)",
    )
    group.add_argument(
        "--restart", action="store_true", help="Delete results.json and start from scratch"
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            "Comma-separated model IDs or provider/model IDs to benchmark. "
            "Overrides BENCHMARK_MODELS from .env."
        ),
    )
    return parser


def main(argv=None):
    load_dotenv(ROOT / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    requested = resolve_requested_models(
        args.models, os.getenv("BENCHMARK_MODELS")
    )

    try:
        with MODELS_FILE.open(encoding="utf-8") as handle:
            models = json.load(handle)
        models, missing = filter_models(models, requested)
        if missing:
            print(
                "Warning: requested models not found in models.json and skipped: "
                + ", ".join(missing)
            )
        if requested is not None:
            print(
                f"Filtering to {len(models)} model(s): "
                + ", ".join(model_key(model) for model in models)
            )
        if not models:
            print("Error: no matching models to benchmark.", file=sys.stderr)
            return 1

        results = load_results(RESULTS_FILE, restart=args.restart)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    done_keys = completed_result_keys(results)
    pending = [model for model in models if model_key(model) not in done_keys]
    if results:
        print(
            f"Resuming; {len(models) - len(pending)} selected models already done, "
            f"{len(pending)} remaining."
        )
    else:
        print(f"Starting fresh; {len(models)} models to benchmark.")

    nvidia_client = None
    opencode_server = None
    previous_sigterm_handler = signal.signal(signal.SIGTERM, handle_termination)
    try:
        if any(model["provider"] == "nvidia" for model in pending):
            api_key = os.getenv("NVIDIA_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "NVIDIA_API_KEY is required when NVIDIA models are selected"
                )
            nvidia_client = OpenAI(
                base_url=NVIDIA_BASE_URL,
                api_key=api_key,
                timeout=REQUEST_TIMEOUT,
            )

        openai_ids = [
            model["id"] for model in pending if model["provider"] == "openai"
        ]
        if openai_ids:
            opencode_server = OpenCodeServer(ROOT)
            opencode_server.start()
            opencode_server.preflight_openai(openai_ids)

        for index, model in enumerate(pending):
            result = benchmark_model(model, nvidia_client, opencode_server)
            results = [
                existing
                for existing in results
                if result_key(existing) != model_key(model)
            ]
            results.append(result)
            save_results(RESULTS_FILE, results)

            if index < len(pending) - 1:
                wait = RATE_LIMIT_WAIT * 2 if "429" in result.get("error", "") else RATE_LIMIT_WAIT
                if wait > RATE_LIMIT_WAIT:
                    print(f"   Rate limited; waiting {wait}s...")
                time.sleep(wait)
    except KeyboardInterrupt:
        print("\nInterrupted; partial results remain resumable.", file=sys.stderr)
        return 130
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if opencode_server is not None:
            opencode_server.close()
        signal.signal(signal.SIGTERM, previous_sigterm_handler)

    selected_keys = {model_key(model) for model in models}
    selected_results = [
        result for result in results if result_key(result) in selected_keys
    ]
    failures = [result for result in selected_results if result["status"] == "error"]
    outcome = "Completed with errors" if failures else "Done"
    print(f"\n\n{outcome}. Results saved to {RESULTS_FILE.name}")
    print("\nTop 5 by provider-reported visible output tokens/second:")
    ranked = sorted(
        [result for result in results if result["status"] == "ok"],
        key=lambda result: result["tokens_per_second"],
        reverse=True,
    )
    for index, result in enumerate(ranked[:5], 1):
        print(
            f"  {index}. {result['label']} ({result['provider']}): "
            f"{result['tokens_per_second']} tok/s"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
