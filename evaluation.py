
from pathlib import Path

from metrics import RunMetrics
from schemas import ParsedQuery


CONSTRAINT_DEFAULTS = {
    "min_rating": None,
    "min_review_count": None,
    "price_levels": [],
    "open_now": None,
    "max_distance_km": None,
    "features": [],
}


def load_test_cases(path: Path) -> list[dict]:
    cases = []
    case = None
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "BEGIN_CASE":
            if case is not None:
                raise ValueError("Nested BEGIN_CASE in test file.")
            case = {"hard_constraints": {}}
        elif line == "END_CASE":
            if case is None:
                raise ValueError("END_CASE without BEGIN_CASE.")
            missing = [key.upper() for key in ("id", "query", "intent") if not case.get(key)]
            if missing:
                raise ValueError(f"Test case {case.get('id') or '(unknown)'}: missing {', '.join(missing)}.")
            ParsedQuery(intent=case["intent"], **case["hard_constraints"])
            cases.append(case)
            case = None
        elif case is None:
            raise ValueError("Test data outside a case block.")
        elif raw.startswith("  "):
            if line == "none":
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            if key not in CONSTRAINT_DEFAULTS:
                raise ValueError(f"Unknown hard constraint: {key}")
            if key in ("features", "price_levels"):
                value = [item.strip() for item in value.split(",")]
            elif key == "open_now":
                if value not in ("true", "false"):
                    raise ValueError("open_now must be true or false.")
                value = value == "true"
            else:
                value = int(value) if key == "min_review_count" else float(value)
            case["hard_constraints"][key] = value
        else:
            key, value = line.split(":", 1)
            if key in ("ID", "QUERY", "INTENT"):
                case[key.lower()] = value.strip()
            elif key not in ("HARD_CONSTRAINTS", "NODE_PATH"):
                raise ValueError(f"Unknown test field: {key}")
    if case is not None:
        raise ValueError("Missing END_CASE in test file.")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate test IDs.")
    return cases


def format_value(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return ", ".join(value) if value else "[]"
    return str(value)


def normalized_constraints(data: dict) -> dict:
    return {
        key: sorted(set(data.get(key, default))) if isinstance(default, list)
        else data.get(key, default)
        for key, default in CONSTRAINT_DEFAULTS.items()
    }


class EvaluationLog:
    def __init__(self, query: str, expected: dict | None = None):
        self.query = query
        self.expected = expected
        self.parsed = None
        self.nodes = []
        self.tools = []
        self.constraint_check = "not_available"
        self.completed = False
        self.error = None
        self.metrics = RunMetrics()

    def record(self, node: str, changes: dict):
        self.nodes.append(node)
        if node == "parse_query":
            self.parsed = changes["parsed_query"].model_dump()
        if "constraint_check" in changes:
            self.constraint_check = changes["constraint_check"].status
        if "tool_history" in changes:
            self.tools = [f"{item.tool}({item.status})" for item in changes["tool_history"]]
        if "final_answer" in changes:
            self.completed = True

    def render(self) -> str:
        expected = self.expected
        actual = self.parsed
        differences = []
        intent_match = constraints_match = "not_evaluated"
        if expected is not None and actual is not None:
            intent_match = expected["intent"] == actual["intent"]
            if not intent_match:
                differences.append(f"intent: expected {expected['intent']}; actual {actual['intent']}")
            wanted = normalized_constraints(expected["hard_constraints"])
            received = normalized_constraints(actual)
            constraints_match = wanted == received
            for key in CONSTRAINT_DEFAULTS:
                if wanted[key] != received[key]:
                    differences.append(
                        f"{key}: expected {format_value(wanted[key])}; actual {format_value(received[key])}"
                    )

        result = "PASS" if intent_match is True and constraints_match is True else "FAIL"
        if self.error or not self.completed or actual is None:
            result = "ERROR"
        elif expected is None:
            result = "NOT_EVALUATED"

        def constraint_lines(data):
            if data is None:
                return ["  not_available"]
            return [
                f"  {key}: {format_value(value)}"
                for key, value in normalized_constraints(data).items()
                if value is not None and value != []
            ] or ["  none"]

        lines = [
            "BEGIN_EVALUATION",
            f"TEST_ID: {expected['id'] if expected is not None else 'none'}",
            f"QUERY: {self.query.replace(chr(13), ' ').replace(chr(10), ' ')}",
            f"EXPECTED_INTENT: {expected['intent'] if expected is not None else 'not_available'}",
            f"ACTUAL_INTENT: {actual['intent'] if actual is not None else 'not_available'}",
            f"INTENT_MATCH: {format_value(intent_match)}",
            "EXPECTED_HARD_CONSTRAINTS:",
            *constraint_lines(expected["hard_constraints"] if expected is not None else None),
            "ACTUAL_HARD_CONSTRAINTS:",
            *constraint_lines(actual),
            f"HARD_CONSTRAINTS_MATCH: {format_value(constraints_match)}",
            f"CONSTRAINT_CHECK: {self.constraint_check}",
            f"NODE_PATH: {', '.join(self.nodes) or 'none'}",
            f"TOOL_SEQUENCE: {', '.join(self.tools) or 'none'}",
            *self.metrics.lines(),
            f"RESULT: {result}",
        ]
        if differences:
            lines.extend(["DIFFERENCES:", *(f"  {item}" for item in differences)])
        else:
            lines.append("DIFFERENCES: none" if isinstance(intent_match, bool) else "DIFFERENCES: not_evaluated")
        if result == "ERROR":
            lines.append(f"ERROR: {self.error or 'IncompleteRun'}")
        return "\n".join([*lines, "END_EVALUATION", ""])
