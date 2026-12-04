import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import EvaluationLog, load_test_cases
from schemas import ConstraintCheck, ParsedQuery, ToolCallResult


CASE_FILE = Path(__file__).with_name("intent_test_cases.txt")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_test_cases(CASE_FILE)

    def test_load_all_cases_and_types(self):
        self.assertEqual(len(self.cases), 30)
        self.assertEqual(set(Counter(case["intent"] for case in self.cases).values()), {5})
        self.assertIs(self.cases[2]["hard_constraints"]["open_now"], True)
        self.assertEqual(self.cases[2]["hard_constraints"]["features"], ["takeout"])
        self.assertEqual(self.cases[-1]["hard_constraints"], {})

    def test_missing_intent_identifies_case_and_field(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.txt"
            path.write_text(
                "BEGIN_CASE\nID: REC01\nQUERY: Recommend restaurants.\nEND_CASE\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Test case REC01: missing INTENT"):
                load_test_cases(path)

    def test_snapshot_excludes_later_defaults(self):
        case = self.cases[0]
        log = EvaluationLog(case["query"], case)
        parsed = ParsedQuery(intent=case["intent"], min_rating=4.5)
        log.record("parse_query", {"parsed_query": parsed})
        parsed.max_distance_km = 3.0
        parsed.features.append("takeout")
        log.record("check_constraints", {"parsed_query": parsed, "constraint_check": ConstraintCheck(status="passed")})
        log.record("generate_answer", {"final_answer": "Done"})
        summary = log.render()
        self.assertIn("RESULT: PASS", summary)
        self.assertNotIn("max_distance_km:", summary)
        self.assertNotIn("features:", summary)

    def test_missing_and_extra_constraints_fail(self):
        case = self.cases[0]
        log = EvaluationLog(case["query"], case)
        log.record("parse_query", {"parsed_query": ParsedQuery(intent=case["intent"], features=["takeout"])})
        log.record("generate_answer", {"final_answer": "Done"})
        summary = log.render()
        self.assertIn("RESULT: FAIL", summary)
        self.assertIn("min_rating: expected 4.5; actual null", summary)
        self.assertIn("features: expected []; actual takeout", summary)

    def test_intent_mismatch(self):
        case = self.cases[0]
        log = EvaluationLog(case["query"], case)
        log.record("parse_query", {"parsed_query": ParsedQuery(intent="restaurant_search", min_rating=4.5)})
        log.record("generate_answer", {"final_answer": "Done"})
        self.assertIn("INTENT_MATCH: false", log.render())
        self.assertIn("HARD_CONSTRAINTS_MATCH: true", log.render())
        self.assertIn("RESULT: FAIL", log.render())

    def test_list_order_numbers_and_false(self):
        constraints = {"features": ["takeout", "delivery"], "open_now": False, "max_distance_km": 2}
        case = {"id": "CUSTOM", "intent": "restaurant_search", "hard_constraints": constraints}
        log = EvaluationLog("Test", case)
        parsed = ParsedQuery(intent=case["intent"], features=["delivery", "takeout"], open_now=False, max_distance_km=2.0)
        log.record("parse_query", {"parsed_query": parsed})
        log.record("generate_answer", {"final_answer": "Done"})
        self.assertIn("RESULT: PASS", log.render())
        self.assertIn("open_now: false", log.render())

    def test_cumulative_history_preserves_retries_without_duplicates(self):
        log = EvaluationLog("Test")
        first = ToolCallResult(call_id="1", tool="search_places", arguments={}, output="Error", status="error")
        second = ToolCallResult(call_id="2", tool="search_places", arguments={}, output="[]")
        log.record("execute_tools", {"tool_history": [first]})
        log.record("replan", {})
        log.record("execute_tools", {"tool_history": [first, second]})
        self.assertIn("TOOL_SEQUENCE: search_places(error), search_places(success)", log.render())
        self.assertIn("NODE_PATH: execute_tools, replan, execute_tools", log.render())

    def test_no_reference_is_not_evaluated(self):
        log = EvaluationLog("Test")
        log.record("parse_query", {"parsed_query": ParsedQuery(intent="out_of_scope")})
        log.record("generate_answer", {"final_answer": "Only restaurant query please."})
        self.assertIn("RESULT: NOT_EVALUATED", log.render())

    def test_error_retains_completed_comparison(self):
        case = self.cases[0]
        log = EvaluationLog(case["query"], case)
        log.record("parse_query", {"parsed_query": ParsedQuery(intent=case["intent"], min_rating=4.5)})
        log.error = "TimeoutError"
        self.assertIn("INTENT_MATCH: true", log.render())
        self.assertIn("RESULT: ERROR", log.render())
        self.assertIn("ERROR: TimeoutError", log.render())
        self.assertIn("RESULT: ERROR", EvaluationLog("Test", case).render())

    def test_main_writes_summary_on_success_and_error(self):
        import main

        for failing in (False, True):
            with self.subTest(failing=failing), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / CASE_FILE.name).write_text(CASE_FILE.read_text(encoding="utf-8"), encoding="utf-8")

                def stream(*args, **kwargs):
                    yield {"parse_query": {"parsed_query": ParsedQuery(intent="out_of_scope")}}
                    if failing:
                        raise RuntimeError("Simulated failure without network access")
                    yield {"check_constraints": {"constraint_check": ConstraintCheck(status="invalid")}}
                    yield {"generate_answer": {"final_answer": "Only restaurant query please."}}

                with (
                    patch.object(main, "__file__", str(root / "main.py")),
                    patch.object(main, "build_graph", return_value=SimpleNamespace(stream=stream)),
                    patch.object(main, "client") as client,
                    patch("sys.argv", ["main.py", "--test-id", "OOS01"]),
                ):
                    for name in ("OOS01", "OOS01_002"):
                        if failing:
                            with self.assertRaises(RuntimeError):
                                main.main()
                        else:
                            main.main()
                        self.assertTrue((root / "outputs" / name / "evaluation.txt").is_file())
                    self.assertEqual(client.close.call_count, 2)
                run = root / "outputs" / "OOS01"
                summary = (run / "evaluation.txt").read_text(encoding="utf-8")
                self.assertIn("TEST_ID: OOS01", summary)
                self.assertIn("RESULT: ERROR" if failing else "RESULT: PASS", summary)
                self.assertRegex(summary, r"ELAPSED_SECONDS: \d+\.\d{3}")
                self.assertIn("TOKEN_USAGE_STATUS: no_requests", summary)
                self.assertIn("TOTAL_TOKENS: 0", summary)
                self.assertTrue((run / "full.txt").is_file())
                self.assertTrue((run / "clean.txt").is_file())


if __name__ == "__main__":
    unittest.main()
