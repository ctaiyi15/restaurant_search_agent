import argparse
import json
from copy import deepcopy
from pathlib import Path
from pprint import pformat

from langgraph.graph import END, START, StateGraph

from evaluation import EvaluationLog, load_test_cases
from schemas import AgentState
from tools.function_tools import execute_tool
from nodes import (
    assess, check_constraints, client, execute_tools, generate_answer,
    parse_query, plan_tools, replan,
)


MAX_TOOL_CALLS = 8
MAX_RECURSION = 30

def empty_search_once(events: list[dict], *, base_runner=execute_tool):
    """Hide the first nonempty search result; keep experiment state outside the agent."""
    injected = False
    search_calls = 0

    def run_tool(name, arguments, *, state):
        nonlocal injected, search_calls
        result = base_runner(name, arguments, state=state)
        if name == "search_places":
            search_calls += 1
            if not injected and isinstance(result, list) and result:
                injected = True
                events.append({
                    "tool": name,
                    "search_call_index": search_calls,
                    "arguments": arguments,
                    "original_count": len(result),
                    "discarded_place_ids": [place["id"] for place in result],
                    "replacement": [],
                })
                return []
        return result

    return run_tool


def geocode_error_once(events: list[dict], *, base_runner=execute_tool):
    """Fail the first geocode call without making a network request or waiting."""
    injected = False

    def run_tool(name, arguments, *, state):
        nonlocal injected
        if name == "geocode_location" and not injected:
            injected = True
            result = {"error": "geocode_location failed: Timeout."}
            events.append({
                "tool": name,
                "geocode_call_index": 1,
                "arguments": arguments,
                "replacement": dict(result),
            })
            return result
        return base_runner(name, arguments, state=state)

    return run_tool


def missing_metadata_once(events: list[dict], field: str, *, base_runner=execute_tool):
    """Remove one metadata field from one search response without mutating the source."""
    injected = False
    search_calls = 0
    path = field.split(".")

    def run_tool(name, arguments, *, state):
        nonlocal injected, search_calls
        result = base_runner(name, arguments, state=state)
        if name != "search_places":
            return result
        search_calls += 1
        if injected or not isinstance(result, list) or not result:
            return result
        replacement = deepcopy(result)
        affected = []
        for place in replacement:
            container = place
            for key in path[:-1]:
                container = container.get(key) if isinstance(container, dict) else None
            if isinstance(container, dict) and container.get(path[-1]) is not None:
                del container[path[-1]]
                affected.append(place["id"])
        if not affected:
            return result
        injected = True
        events.append({
            "tool": name,
            "search_call_index": search_calls,
            "arguments": arguments,
            "removed_field": field,
            "original_count": len(result),
            "affected_place_ids": affected,
        })
        return replacement

    return run_tool


def build_graph(*, tool_runner=None):
    def execute_node(state: AgentState):
        return execute_tools(state, tool_runner=tool_runner)

    def after_constraints(state: AgentState):
        return "plan_tools" if state["constraint_check"].status == "passed" else "generate_answer"

    def after_assess(state: AgentState):
        if state["tool_budget_exhausted"]:
            return "generate_answer"
        return "replan" if state["assessment"].decision == "replan" else "generate_answer"

    builder = StateGraph(AgentState)
    builder.add_node("parse_query", parse_query)
    builder.add_node("check_constraints", check_constraints)
    builder.add_node("plan_tools", plan_tools)
    builder.add_node("execute_tools", execute_node)
    builder.add_node("assess", assess)
    builder.add_node("replan", replan)
    builder.add_node("generate_answer", generate_answer)

    builder.add_edge(START, "parse_query")
    builder.add_edge("parse_query", "check_constraints")
    builder.add_conditional_edges("check_constraints", after_constraints, {
        "plan_tools": "plan_tools", "generate_answer": "generate_answer",
    })
    builder.add_edge("plan_tools", "execute_tools")
    builder.add_edge("execute_tools", "assess")
    builder.add_conditional_edges("assess", after_assess, {
        "replan": "replan", "generate_answer": "generate_answer",
    })
    builder.add_edge("replan", "execute_tools")
    builder.add_edge("generate_answer", END)
    return builder.compile().with_config(recursion_limit= MAX_RECURSION)


def main():
    parser = argparse.ArgumentParser(description="Find restaurant information")
    parser.add_argument("query", nargs="?", help="Your restaurant request")
    parser.add_argument("--test-id", help="Run a case from intent_test_cases.txt")
    faults = parser.add_mutually_exclusive_group()
    faults.add_argument("--inject-empty-once", action="store_true",
                        help="Replace the first nonempty search_places result with [].")
    faults.add_argument("--inject-geocode-error-once", action="store_true",
                        help="Return a simulated timeout error on the first geocode_location call.")
    faults.add_argument("--inject-missing-metadata-once", metavar="FIELD",
                        choices=("rating", "userRatingCount", "priceLevel",
                                 "currentOpeningHours.openNow", "location", "outdoorSeating"),
                        help="Remove FIELD from all places in the first search response containing it.")
    parser.add_argument("--output-dir", type=Path,
                        help="Parent directory for run outputs (default: outputs).")
    args = parser.parse_args()
    test_path = Path(__file__).resolve().parent / "intent_test_cases.txt"
    try:
        cases = load_test_cases(test_path) if test_path.exists() else []
    except (ValueError, OSError) as exc:
        parser.error(f"Could not read test cases: {exc}")
    expected = None
    if args.test_id:
        expected = next((case for case in cases if case["id"] == args.test_id), None)
        if expected is None:
            parser.error(f"Unknown test ID: {args.test_id}")
        if args.query is not None and args.query.strip() != expected["query"]:
            parser.error("The query does not match the selected test case.")
        query = expected["query"]
    else:
        query = args.query if args.query is not None else input("Restaurant request: ")
        expected = next((case for case in cases if case["query"] == query.strip()), None)
    if not query.strip():
        parser.error("Please enter a restaurant request.")

    evaluation = EvaluationLog(query.strip(), expected)
    injection_events = []
    tool_runner = None
    if args.inject_empty_once:
        tool_runner = empty_search_once(injection_events)
    elif args.inject_geocode_error_once:
        tool_runner = geocode_error_once(injection_events)
    elif args.inject_missing_metadata_once:
        tool_runner = missing_metadata_once(injection_events, args.inject_missing_metadata_once)
    initial_state = {
        "messages": [query.strip()],
        "max_tool_calls": MAX_TOOL_CALLS,
    }
    try:
        output_dir = args.output_dir if args.output_dir is not None else Path(__file__).resolve().parent / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        run_number = 1
        while True:
            if expected is not None:
                name = expected["id"] if run_number == 1 else f"{expected['id']}_{run_number:03d}"
            else:
                name = f"run_{run_number:03d}"
            run_dir = output_dir / name
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                run_number += 1

        with (
            (run_dir / "full.txt").open("w", encoding="utf-8") as full,
            (run_dir / "clean.txt").open("w", encoding="utf-8") as clean,
        ):
            full.write(f"Input query:\n{query.strip()}\n")
            clean.write(f"Input query:\n{query.strip()}\n\nNodes:\n")
            full.flush()
            clean.flush()
            step = 0

            evaluation.metrics.start()
            try:
                for update in build_graph(tool_runner=tool_runner).stream(initial_state, stream_mode="updates"):
                    for node, changes in update.items():
                        evaluation.record(node, changes)
                        visible = {
                            key: value
                            for key, value in changes.items()
                            if key != "model_input"
                        }
                        full.write(f"\n===== {node} =====\n{pformat(visible, sort_dicts=False)}\n")
                        step += 1
                        clean.write(f"{step}. {node}\n")
                        if "final_answer" in changes:
                            clean.write(f"\nOutput:\n{changes['final_answer']}\n")
                        full.flush()
                        clean.flush()
            except Exception as exc:
                evaluation.error = type(exc).__name__
                raise
            finally:
                evaluation.metrics.stop()
                (run_dir / "evaluation.txt").write_text(evaluation.render(), encoding="utf-8")
                (run_dir / "fault_injection.json").write_text(json.dumps({
                    "enabled": bool(args.inject_empty_once or args.inject_geocode_error_once
                                    or args.inject_missing_metadata_once),
                    "applied": bool(injection_events),
                    "events": injection_events,
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        client.close()


if __name__ == "__main__":
    main()

