import json
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import benchmark
import serve_results


class ModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.models = [
            {"provider": "nvidia", "id": "org/model", "label": "NVIDIA Model"},
            {"provider": "openai", "id": "gpt-test", "label": "OpenAI Model"},
        ]

    def test_filter_accepts_bare_and_provider_qualified_ids(self):
        selected, missing = benchmark.filter_models(
            self.models, ["org/model", "openai/gpt-test"]
        )

        self.assertEqual(selected, self.models)
        self.assertEqual(missing, [])

    def test_empty_environment_filter_means_all_models(self):
        self.assertIsNone(benchmark.resolve_requested_models(None, ""))
        self.assertEqual(benchmark.resolve_requested_models("", "ignored"), [])

    def test_filter_reports_unknown_ids(self):
        selected, missing = benchmark.filter_models(self.models, ["missing"])

        self.assertEqual(selected, [])
        self.assertEqual(missing, ["missing"])

    def test_explicit_empty_filter_selects_nothing(self):
        requested = benchmark.parse_requested_models(", ,")
        selected, missing = benchmark.filter_models(self.models, requested)

        self.assertEqual(requested, [])
        self.assertEqual(selected, [])
        self.assertEqual(missing, [])


class ResultPersistenceTests(unittest.TestCase):
    def test_load_results_rejects_legacy_chunk_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps([{"id": "org/model", "tokens": 3}]))

            with self.assertRaisesRegex(ValueError, "--restart"):
                benchmark.load_results(path)

    def test_load_results_accepts_current_metric(self):
        results = [
            {
                "provider": "openai",
                "id": "gpt-test",
                "label": "GPT Test",
                "metric": benchmark.RESULT_METRIC,
                "status": "ok",
                "tokens": 4,
                "tokens_per_second": 4.2,
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps(results))

            self.assertEqual(benchmark.load_results(path), results)

    def test_load_results_rejects_invalid_current_fields(self):
        result = {
            "provider": "openai",
            "id": "gpt-test",
            "label": "GPT Test",
            "metric": benchmark.RESULT_METRIC,
            "status": "ok",
            "tokens": 4,
            "tokens_per_second": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps([result]))

            with self.assertRaisesRegex(ValueError, "throughput"):
                benchmark.load_results(path)

    def test_result_keys_include_provider(self):
        self.assertEqual(
            benchmark.result_key({"provider": "openai", "id": "gpt-test"}),
            "openai/gpt-test",
        )
        self.assertEqual(
            benchmark.result_key({"id": "org/model"}), "nvidia/org/model"
        )

    def test_only_successful_results_are_completed(self):
        results = [
            {"provider": "openai", "id": "ok", "status": "ok"},
            {"provider": "openai", "id": "retry", "status": "error"},
        ]

        self.assertEqual(
            benchmark.completed_result_keys(results), {"openai/ok"}
        )

    def test_save_results_replaces_file_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            benchmark.save_results(path, [{"id": "new"}])

            self.assertEqual(json.loads(path.read_text()), [{"id": "new"}])
            self.assertFalse(path.with_suffix(".json.tmp").exists())


class StreamParsingTests(unittest.TestCase):
    def test_parse_sse_events_handles_keepalives_and_multiple_data_lines(self):
        lines = [
            b": keepalive\n",
            b"\n",
            b"data: {\"type\":\"message.part.delta\",\n",
            b"data: \"properties\":{\"delta\":\"Hi\"}}\n",
            b"\n",
            b"data: not-json\n",
            b"\n",
        ]

        self.assertEqual(
            list(benchmark.parse_sse_events(lines)),
            [
                {
                    "type": "message.part.delta",
                    "properties": {"delta": "Hi"},
                }
            ],
        )

    def test_parse_opencode_response_uses_output_and_reasoning_usage(self):
        response = {
            "info": {"tokens": {"output": 12, "reasoning": 7}},
            "parts": [
                {"type": "text", "text": "New "},
                {"type": "reasoning", "text": "hidden"},
                {"type": "text", "text": "Delhi"},
            ],
        }

        self.assertEqual(
            benchmark.parse_opencode_response(response), ("New Delhi", 12, 7)
        )

    def test_parse_opencode_response_requires_usage(self):
        with self.assertRaisesRegex(RuntimeError, "output token usage"):
            benchmark.parse_opencode_response({"info": {"tokens": {}}, "parts": []})

    def test_only_deltas_for_known_text_parts_are_visible(self):
        text_part_ids = set()
        reasoning = {
            "type": "message.part.updated",
            "properties": {
                "sessionID": "session-1",
                "part": {"id": "reasoning-1", "type": "reasoning"},
            },
        }
        text = {
            "type": "message.part.updated",
            "properties": {
                "sessionID": "session-1",
                "part": {"id": "text-1", "type": "text"},
            },
        }
        reasoning_delta = {
            "type": "message.part.delta",
            "properties": {
                "sessionID": "session-1",
                "partID": "reasoning-1",
                "field": "text",
                "delta": "hidden",
            },
        }
        text_delta = {
            "type": "message.part.delta",
            "properties": {
                "sessionID": "session-1",
                "partID": "text-1",
                "field": "text",
                "delta": "visible",
            },
        }

        self.assertFalse(
            benchmark.process_opencode_event(reasoning, "session-1", text_part_ids)
        )
        self.assertFalse(
            benchmark.process_opencode_event(text, "session-1", text_part_ids)
        )
        self.assertFalse(
            benchmark.process_opencode_event(
                reasoning_delta, "session-1", text_part_ids
            )
        )
        self.assertTrue(
            benchmark.process_opencode_event(text_delta, "session-1", text_part_ids)
        )


class NvidiaBenchmarkTests(unittest.TestCase):
    def test_benchmark_uses_final_stream_usage(self):
        text_chunk = SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Delhi"))],
        )
        usage_chunk = SimpleNamespace(
            usage=SimpleNamespace(
                completion_tokens=4,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=1),
            ),
            choices=[],
        )
        completions = Mock()
        completions.create.return_value = [text_chunk, usage_chunk]
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        progress = Mock()

        with patch.object(
            benchmark.time, "perf_counter", side_effect=[10.0, 10.25, 11.0]
        ):
            result = benchmark.benchmark_nvidia(
                client, "org/model", "prompt", progress
            )

        self.assertEqual(result, ("Delhi", 3, 1, 1.0, 0.25))
        self.assertEqual(progress.call_count, 1)
        self.assertTrue(completions.create.call_args.kwargs["stream_options"]["include_usage"])

    def test_benchmark_rejects_stream_without_usage(self):
        completions = Mock()
        completions.create.return_value = []
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

        with patch.object(benchmark.time, "perf_counter", side_effect=[1.0, 2.0]):
            with self.assertRaisesRegex(RuntimeError, "true tok/s"):
                benchmark.benchmark_nvidia(client, "org/model", "prompt", Mock())


class OpenCodePreflightTests(unittest.TestCase):
    def test_preflight_requires_connected_models(self):
        server = benchmark.OpenCodeServer(".")
        server.request = Mock(
            return_value={
                "connected": ["openai"],
                "all": [
                    {
                        "id": "openai",
                        "models": {"gpt-5.6-sol": {}, "gpt-5.6-luna": {}},
                    }
                ],
            }
        )

        server.preflight_openai(["gpt-5.6-sol"])

        with self.assertRaisesRegex(RuntimeError, "gpt-5.6-terra"):
            server.preflight_openai(["gpt-5.6-terra"])

    def test_preflight_requires_openai_connection(self):
        server = benchmark.OpenCodeServer(".")
        server.request = Mock(return_value={"connected": [], "all": []})

        with self.assertRaisesRegex(RuntimeError, "/connect"):
            server.preflight_openai(["gpt-5.6-sol"])


class OpenCodeBenchmarkTests(unittest.TestCase):
    class EventStream:
        def __init__(self):
            self.lines = queue.Queue()

        def __iter__(self):
            while True:
                line = self.lines.get()
                if line is None:
                    return
                yield line

        def emit(self, event):
            self.lines.put(f"data: {json.dumps(event)}\n".encode())
            self.lines.put(b"\n")

        def close(self):
            self.lines.put(None)

    def test_async_benchmark_waits_for_visible_text_and_idle(self):
        server = benchmark.OpenCodeServer(".")
        stream = self.EventStream()
        server._open_event_stream = Mock(return_value=stream)

        def request(method, path, payload=None, timeout=None):
            if method == "POST" and path == "/session":
                return {"id": "session-1"}
            if method == "POST" and path.endswith("/prompt_async"):
                stream.emit(
                    {
                        "type": "message.part.updated",
                        "properties": {
                            "sessionID": "session-1",
                            "part": {"id": "reasoning-1", "type": "reasoning"},
                        },
                    }
                )
                stream.emit(
                    {
                        "type": "message.part.delta",
                        "properties": {
                            "sessionID": "session-1",
                            "partID": "reasoning-1",
                            "field": "text",
                            "delta": "hidden",
                        },
                    }
                )
                stream.emit(
                    {
                        "type": "message.part.updated",
                        "properties": {
                            "sessionID": "session-1",
                            "part": {"id": "text-1", "type": "text"},
                        },
                    }
                )
                stream.emit(
                    {
                        "type": "message.part.delta",
                        "properties": {
                            "sessionID": "session-1",
                            "partID": "text-1",
                            "field": "text",
                            "delta": "Delhi",
                        },
                    }
                )
                stream.emit(
                    {
                        "type": "session.idle",
                        "properties": {"sessionID": "session-1"},
                    }
                )
                return None
            if method == "GET" and path.endswith("/message"):
                return [
                    {
                        "info": {
                            "role": "assistant",
                            "tokens": {"output": 4, "reasoning": 2},
                        },
                        "parts": [{"type": "text", "text": "Delhi"}],
                    }
                ]
            if method == "DELETE":
                return None
            self.fail(f"Unexpected request: {method} {path}")

        server.request = Mock(side_effect=request)
        progress = Mock()

        with patch.object(
            benchmark.time, "perf_counter", side_effect=[10.0, 10.2, 11.0]
        ):
            result = server.benchmark("gpt-test", "prompt", progress)

        self.assertEqual(result[:4], ("Delhi", 4, 2, 1.0))
        self.assertAlmostEqual(result[4], 0.2)
        self.assertEqual(progress.call_count, 1)
        self.assertTrue(
            any(call.args[1].endswith("/prompt_async") for call in server.request.mock_calls)
        )


class ResultServerTests(unittest.TestCase):
    def test_server_allows_only_visualization_assets(self):
        self.assertEqual(
            serve_results.allowed_result_path("/"), "/visualize.html"
        )
        self.assertEqual(
            serve_results.allowed_result_path("/results.json?cache=off"),
            "/results.json",
        )
        self.assertIsNone(serve_results.allowed_result_path("/.env"))
        self.assertIsNone(serve_results.allowed_result_path("/README.md"))

    def test_termination_handler_interrupts_for_cleanup(self):
        with self.assertRaises(KeyboardInterrupt):
            benchmark.handle_termination(None, None)


if __name__ == "__main__":
    unittest.main()
