import json

from metrics import call_model
from schemas import AgentState
from tools.function_tools import available_tools
from .parse_query import client, model


def plan_batch(
    state: AgentState, *, instructions: str,
    feedback: dict | None = None,
) -> AgentState:
    remaining = state["max_tool_calls"] - len(state.get("tool_history", []))
    inputs = list(state.get("model_input", []))
    if not inputs:
        inputs.append({
            "role": "user",
            "content": json.dumps({
                "messages": state["messages"],
                "parsed_query": state["parsed_query"].model_dump(),
            }, ensure_ascii=False),
        })
    inputs.append({
        "role": "user",
        "content": json.dumps({
            "remaining_tool_calls": remaining,
            "candidate_count": len(state.get("candidates", [])),
            "filter_completed": state.get("filter_result") is not None,
            "sort_completed": state.get("sort_result") is not None,
            **(feedback or {}),
        }, ensure_ascii=False),
    })

    response = call_model(client.responses.create,
        model=model,
        instructions=instructions,
        input=inputs,
        tools=available_tools(state),
        tool_choice="required",
        parallel_tool_calls=True,
        store=False,
        reasoning={"effort": "low"},
        include=["reasoning.encrypted_content"],
    )
    if response.status != "completed":
        raise ValueError("The planning response did not complete.")

    output = [item.model_dump(exclude_none=True) for item in response.output]
    calls = [item for item in output if item["type"] == "function_call"]
    if not calls:
        raise ValueError("The planner returned no tool calls.")

    calls = calls[:remaining]
    call_ids = {call["call_id"] for call in calls}
    output = [item for item in output
              if item["type"] != "function_call" or item["call_id"] in call_ids]
    return {"model_input": inputs + output, "pending_tool_calls": calls}


# def plan_batch(
#     state: AgentState, *, instructions: str,
#     feedback: dict | None = None,
# ) -> AgentState:
#     parsed = state["parsed_query"]
#     history = state.get("tool_history", [])
#     remaining = max(0, state["max_tool_calls"] - len(history))
#     attempted = {item.tool for item in history}
#     ready = {tool["name"] for tool in available_tools(state)}
#     calls = []

#     def add_call(name, arguments):
#         if name in ready and len(calls) < remaining:
#             calls.append({
#                 "type": "function_call",
#                 "call_id": f"rule_call_{len(history) + len(calls) + 1}",
#                 "name": name,
#                 "arguments": json.dumps(arguments, ensure_ascii=False),
#             })

#     needs_origin = parsed.max_distance_km is not None or parsed.sort_by == "distance"
#     locate = (
#         needs_origin and parsed.location and not state.get("origin")
#         and "geocode_location" not in attempted
#     )

#     if remaining == 0:
#         pass
#     elif "search_places" not in attempted:
#         if locate and remaining >= 2:
#             add_call("geocode_location", {"location": parsed.location})
#         origin = state.get("origin")
#         center = (
#             {"latitude": origin["latitude"], "longitude": origin["longitude"]}
#             if origin else None
#         )
#         add_call("search_places", {"parsed": parsed.model_dump(), "center": center})
#         if (
#             parsed.intent in {"dish_search", "comparison", "info_check"}
#             and "web_search" not in attempted
#             and remaining - len(calls) > 2
#         ):
#             add_call("web_search", {"query": state["messages"][-1]})
#     elif locate:
#         add_call("geocode_location", {"location": parsed.location})
#     elif "filter_places" in ready:
#         add_call("filter_places", {})
#     elif (
#         "sort_places" in ready
#         and (state["filter_result"]["matched"] or parsed.intent in {"comparison", "info_check"})
#     ):
#         add_call("sort_places", {"sort_by": parsed.sort_by})
#     else:
#         assessment = (feedback or {}).get("assessment")
#         if assessment is None and state.get("assessment") is not None:
#             assessment = state["assessment"].model_dump()
#         assessment = assessment or {}
#         query = state["messages"][-1]
#         gaps = {
#             key: assessment[key]
#             for key in ("missing", "conflicts")
#             if assessment.get(key)
#         }
#         if gaps:
#             query += "\nEvidence to verify: " + json.dumps(gaps, ensure_ascii=False)
#         add_call("web_search", {"query": query})

#     inputs = list(state.get("model_input", []))
#     if not inputs:
#         inputs.append({
#             "role": "user",
#             "content": json.dumps({
#                 "messages": state["messages"],
#                 "parsed_query": parsed.model_dump(),
#             }, ensure_ascii=False),
#         })
#     return {"model_input": inputs + calls, "pending_tool_calls": calls}
