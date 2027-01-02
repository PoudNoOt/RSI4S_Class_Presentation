"""Data Agent capabilities. Selection is subject to host authorization."""
from protocol import dispatch as dispatch_tool
from toolkit.evidence import tools as evidence_tools
from toolkit.get_time import tool_info as time_info
from toolkit.read_tool_result import tool_info as read_result_info
from toolkit.sections import source_tools


def describe(context):
    plan = context.get("round_plan", {})
    tools = [time_info(), read_result_info(), *source_tools("data")]
    tools.extend(t for t in evidence_tools("data") if t["name"] in ("annotation_status", "fetch_data"))
    if plan.get("action") == "labels":
        tools = [t for t in tools if t["name"] not in ("replace_pipeline_code", "rewrite_pipeline")]
    if plan.get("label_budget"):
        tools.append({"name": "select_samples",
                      "description": "Acquire one Q batch immediately. Use count for seeded random or balanced "
                                     "stratified sampling (regions and species), or sample_ids for exact. "
                                     "Optional filters regions and element. Charges persist after failures.",
                      "input_schema": {"type": "object", "properties": {
                          "method": {"type": "string", "enum": ["exact", "random", "stratified"]},
                          "sample_ids": {"type": "array", "items": {"type": "string"}},
                          "regions": {"type": "array", "items": {"type": "integer"}},
                          "element": {"type": "string", "enum": ["Yb", "Er", "Nd"]},
                          "count": {"type": "integer"}, "seed": {"type": "integer"},
                          "reason": {"type": "string"}}, "required": ["method", "reason"]}})
    return tools


def dispatch(action, context):
    return dispatch_tool(action, describe(context))
