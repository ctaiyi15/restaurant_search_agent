
import argparse
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load_results(folder: Path) -> dict:
    results = {}
    required = {
        "TEST_ID", "QUERY", "EXPECTED_INTENT", "RESULT", "TOKEN_USAGE_STATUS",
        "ELAPSED_SECONDS", "LLM_CALLS", "TOTAL_TOKENS", "TOOL_SEQUENCE",
    }
    for path in sorted(folder.glob("*/evaluation.txt")):
        fields = {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line and not line[0].isspace() and ":" in line:
                key, value = line.split(":", 1)
                fields[key] = value.strip()
        missing = required - fields.keys()
        if missing:
            raise ValueError(f"{path}: missing {', '.join(sorted(missing))}")
        test_id = fields["TEST_ID"]
        if test_id == "none" or test_id in results:
            raise ValueError(f"{path}: missing or duplicate test ID {test_id}")
        for key in ("ELAPSED_SECONDS", "LLM_CALLS", "TOTAL_TOKENS"):
            value = float(fields[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{path}: invalid {key}")
            if key != "ELAPSED_SECONDS" and not value.is_integer():
                raise ValueError(f"{path}: {key} must be an integer")
            fields[key] = value if key == "ELAPSED_SECONDS" else int(value)
        fields["WEB_SEARCH_CALLS"] = sum(
            call.strip().startswith("web_search(")
            for call in fields["TOOL_SEQUENCE"].split(",")
        )
        results[test_id] = fields
    if not results:
        raise ValueError(f"No evaluation.txt files found in {folder}")
    return results


def compare(llm: dict, rule: dict) -> str:
    if llm.keys() != rule.keys():
        raise ValueError("The two folders must contain the same test IDs for a paired comparison.")
    selected = []
    out_of_scope = []
    incomplete = []
    for test_id in sorted(llm):
        left, right = llm[test_id], rule[test_id]
        if any(left[key] != right[key] for key in ("QUERY", "EXPECTED_INTENT")):
            raise ValueError(f"{test_id}: query or expected intent differs between planners")
        if left["EXPECTED_INTENT"] == "out_of_scope":
            out_of_scope.append(test_id)
        elif any(
            row["RESULT"] not in {"PASS", "FAIL"}
            or row["TOKEN_USAGE_STATUS"] != "complete"
            for row in (left, right)
        ):
            incomplete.append(test_id)
        else:
            selected.append(test_id)
    if not selected:
        raise ValueError("No completed in-scope pairs with complete token usage.")

    lines = [
        "PLANNER COMPARISON",
        f"Compared cases: {len(selected)}",
        f"Excluded out_of_scope pairs: {len(out_of_scope)}",
        f"Excluded incomplete pairs: {', '.join(incomplete) or 'none'}",
        "Values: LLM -> Rule-based; change is relative to LLM.",
        "",
    ]
    for label, field in (
        ("Model requests", "LLM_CALLS"),
        ("Total tokens", "TOTAL_TOKENS"),
        ("Average elapsed seconds", "ELAPSED_SECONDS"),
        ("Web search calls", "WEB_SEARCH_CALLS"),
    ):
        left = sum(llm[key][field] for key in selected)
        right = sum(rule[key][field] for key in selected)
        if field == "ELAPSED_SECONDS":
            left, right = left / len(selected), right / len(selected)
            values = f"{left:.2f} -> {right:.2f}"
        else:
            values = f"{left:,} -> {right:,}"
        change = f"{(right / left - 1) * 100:+.1f}%" if left else "N/A (LLM value is zero)"
        lines.append(f"{label}: {values} ({change})")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-dir", type=Path, default=ROOT / "outputs" / "llm_plan")
    parser.add_argument("--rule-dir", type=Path, default=ROOT / "outputs" / "rule_based_plan")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "planning_comparison.txt")
    args = parser.parse_args()
    try:
        summary = compare(load_results(args.llm_dir), load_results(args.rule_dir))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary, encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(summary, end="")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
