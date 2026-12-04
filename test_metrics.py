import importlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from metrics import RunMetrics, call_model
from schemas import Assessment, ParsedQuery


def response(**fields):
    return SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=100, output_tokens=20, total_tokens=120,
            input_tokens_details=SimpleNamespace(cached_tokens=40),
            output_tokens_details=SimpleNamespace(reasoning_tokens=5),
        ),
        **fields,
    )


class MetricsTests(unittest.TestCase):
    def test_totals_do_not_double_count_details(self):
        metrics = RunMetrics()
        metrics.start()
        try:
            for _ in range(2):
                call_model(Mock(return_value=response()))
        finally:
            metrics.stop()
        self.assertEqual(metrics.llm_calls, 2)
        self.assertEqual(metrics.input_tokens, 200)
        self.assertEqual(metrics.output_tokens, 40)
        self.assertEqual(metrics.total_tokens, 240)
        self.assertEqual(metrics.cached_input_tokens, 80)
        self.assertEqual(metrics.reasoning_tokens, 10)
        self.assertIn("TOKEN_USAGE_STATUS: complete", metrics.lines())

    def test_failed_and_missing_usage_calls_are_partial(self):
        metrics = RunMetrics()
        metrics.start()
        try:
            call_model(Mock(return_value=response()))
            with self.assertRaises(TimeoutError):
                call_model(Mock(side_effect=TimeoutError))
            call_model(Mock(return_value=SimpleNamespace(usage=None)))
        finally:
            metrics.stop()
        self.assertEqual(metrics.llm_calls, 3)
        self.assertEqual(metrics.missing_usage_calls, 2)
        self.assertEqual(metrics.total_tokens, 120)
        self.assertIn("TOKEN_USAGE_STATUS: partial", metrics.lines())

    def test_incomplete_response_still_records_reported_usage(self):
        metrics = RunMetrics()
        metrics.start()
        try:
            returned = call_model(Mock(return_value=response(status="incomplete")))
            self.assertEqual(returned.status, "incomplete")
        finally:
            metrics.stop()
        self.assertEqual(metrics.total_tokens, 120)

    def test_missing_optional_details_are_not_assumed_zero(self):
        metrics = RunMetrics()
        metrics.record_usage(SimpleNamespace(input_tokens=100, output_tokens=20, total_tokens=120))
        self.assertIsNone(metrics.cached_input_tokens)
        self.assertIsNone(metrics.reasoning_tokens)

    def test_run_scope_resets_and_timer_uses_elapsed_time(self):
        first, second = RunMetrics(), RunMetrics()
        with patch("metrics.perf_counter", side_effect=[10.0, 12.5, 20.0, 21.0]):
            first.start()
            try:
                call_model(Mock(return_value=response()))
            finally:
                first.stop()
            # A standalone invocation must not change the completed run.
            call_model(Mock(return_value=response()))
            second.start()
            second.stop()
        self.assertEqual(first.total_tokens, 120)
        self.assertEqual(second.total_tokens, 0)
        self.assertEqual(first.elapsed_seconds, 2.5)
        self.assertEqual(second.elapsed_seconds, 1.0)
        self.assertIn("TOKEN_USAGE_STATUS: no_requests", second.lines())

    def test_real_graph_collects_node_and_web_search_usage(self):
        import main

        parse_module = importlib.import_module("nodes.parse_query")
        web_module = importlib.import_module("tools.web_search")
        metrics = RunMetrics()
        place = {"id": "a", "rating": 4.8, "location": {"latitude": 47.6, "longitude": -122.3}}

        def parse(**kwargs):
            parsed = (
                ParsedQuery(intent="dish_search", location="Seattle", dish="dumplings")
                if kwargs["text_format"] is ParsedQuery else
                Assessment(decision="generate", reason="Evidence collected.")
            )
            return response(status="completed", output_parsed=parsed)

        with (
            patch.object(parse_module.client.responses, "parse", side_effect=parse),
            patch.object(parse_module.client.responses, "create", return_value=response(status="completed", output_text="Answer")),
            patch.object(web_module, "OpenAI") as web_client,
            patch.dict("os.environ", {"LLM_API_KEY": "offline-test", "LLM_MODEL_ID": "offline-model"}),
            patch("tools.function_tools.geocode_location", return_value=place["location"]),
            patch("tools.function_tools.search_places", return_value=[place]),
        ):
            web_client.return_value.__enter__.return_value.responses.create.return_value = response(
                status="completed", output_text="Menu evidence"
            )
            metrics.start()
            try:
                updates = list(main.build_graph().stream(
                    {"messages": ["Find dumplings near Seattle."], "max_tool_calls": 8},
                    stream_mode="updates",
                ))
            finally:
                metrics.stop()
        self.assertIn("generate_answer", updates[-1])
        # One extraction, three assessments, one final answer, one web request.
        self.assertEqual(metrics.llm_calls, 6)
        self.assertEqual(metrics.total_tokens, 720)
        self.assertEqual(metrics.missing_usage_calls, 0)

    def test_commented_llm_planner_is_instrumented_when_restored(self):
        planning = importlib.import_module("nodes.planning")
        lines = Path(planning.__file__).read_text(encoding="utf-8").splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("# def plan_batch("))
        source = []
        for line in lines[start:]:
            if not line.startswith("#"):
                break
            source.append(line[2:] if line.startswith("# ") else "")
        namespace = dict(vars(planning))
        exec("\n".join(source), namespace)
        tool_call = Mock()
        tool_call.model_dump.return_value = {
            "type": "function_call", "name": "web_search", "arguments": "{}", "call_id": "test_call",
        }
        metrics = RunMetrics()
        with patch.object(planning.client.responses, "create", return_value=response(status="completed", output=[tool_call])):
            metrics.start()
            try:
                namespace["plan_batch"]({
                    "messages": ["Test"], "parsed_query": ParsedQuery(intent="recommendation"), "max_tool_calls": 8,
                }, instructions="Test")
            finally:
                metrics.stop()
        self.assertEqual(metrics.llm_calls, 1)
        self.assertEqual(metrics.total_tokens, 120)


if __name__ == "__main__":
    unittest.main()
