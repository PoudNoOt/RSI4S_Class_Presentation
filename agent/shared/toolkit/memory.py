"""Model-facing schemas. The host owns storage, verification and permissions."""


def _text(description):
    return {"type": "string", "description": description}


ACTION = {"type": "string", "enum": ["pipeline", "features", "model", "labels", "validation", "repair", "combined", "other"]}
NOTE = {
    "problem": _text("Research question addressed in the completed round"),
    "action": {"type": "string", "enum": ["baseline", *ACTION["enum"]]},
    "change": _text("Actual edits shown in model_diff and data changes shown in task_execution. State when the model is unchanged."),
    "model": _text("Scientific predictor and relevant settings. Use unknown if no model was saved."),
    "features": _text("Actual feature representation. Use unknown if no model was saved."),
    "finding": _text("What the measured evidence supports or contradicts, including limitations"),
    "adoption": {"type": "string", "enum": ["yes", "partial", "no", "unknown"]},
    "diagnosis": _text("Observed errors or subgroup evidence, when available"),
    "selection": _text("Actual sampling strategy, if labels were queried"),
    "applicable_when": _text("Starting conditions for reuse, if known"),
    "next_action": _text("A concrete follow-up experiment, if supported by the evidence"),
}
REQUIRED = ["problem", "action", "change", "model", "features", "finding", "adoption"]


def tools(context):
    if not (context.get("memory") or context.get("data_agent")) or context.get("final_selection_only"):
        return []
    strategy = {
        "problem": _text("Research question for the next round"),
        "hypothesis": _text("Testable prediction, recorded before the next Task starts"),
        "expected": {"type": "string", "enum": ["decrease", "increase", "unchanged", "unknown"]},
        "action": ACTION,
        "strategy": _text("Concrete instructions for the scheduled agents. Name the relevant code or data. The host runs the submitted model."),
        "basis": _text("Why this action is justified by the evidence and remaining budget"),
        "shared_memory_id": _text("Optional. Omit when no match is used. Otherwise use a returned shared ID."),
        "condition_differences": _text("Compare starting conditions and explain any conflicting evidence"),
    }
    routing = {
        "agents": {"type": "array", "items": {"type": "string"},
                   "description": '["data"], ["task"] or ["data","task"] in execution order'},
        "label_budget": {"type": "integer", "description": "Maximum new Q labels, default 0"},
    } if context.get("data_agent") else {}
    if context.get("data_agent"):
        strategy.update(operation=_text("Concrete intervention, e.g. change_tree_depth"),
                        target=_text("Scientific target or parameter, e.g. gbr_d5.max_depth"),
                        parent_artifact=_text("Optional eligible starting artifact. Explain choice in basis."),
                        sampling_rationale=_text("When requested, weigh Q sampling against the proposed edit."))
    strategy.update(routing)
    if context.get("failure_report", {}).get("needs_repair"):
        return [{"name": "plan_next",
                 "description": ("Repair the failed Task. The host records the failure and links the round "
                                 "automatically. Specify a concrete correction for the assigned agents. The host runs it at "
                                 "handoff. Explain the observed error in basis."),
                 "input_schema": {"type": "object", "properties": {
                     **routing, "strategy": strategy["strategy"], "basis": strategy["basis"],
                     "action": {"type": "string", "enum": ["repair"]}},
                     "required": ["strategy", "basis"]}}]
    result = [
        {"name": "write_run_memory",
         "description": ("Summarize the completed Task in the Run Memory Bank before planning. "
                         "Use model_diff, task_trace and the host evaluation of the submitted artifact. "
                         "The host records unchanged code as a recheck, data change or failed edit. "
                         "Use host evidence, never include credentials, raw data or labels. "
                         "The host returns this round's full memory first. If shared memory is enabled, "
                         "it then returns up to three feasible experiences from the Shared Task Memory Bank."),
         "input_schema": {"type": "object", "properties": {
             **NOTE, "next_problem": _text("Optional retrieval question. Defaults to problem."),
             "available_actions": {"type": "array", "items": ACTION}},
             "required": REQUIRED}},
        {"name": "plan_next",
         "description": ("Finish this Meta stage, publish the checked successor and give the next round "
                         "your strategy. Call write_run_memory first. The host links the latest round memory. "
                         "If no valid baseline exists use action=repair and expected=unknown. "
                         "Compare current and historical conditions when advice conflicts."),
         "input_schema": {"type": "object", "properties": strategy,
                          "required": [key for key in strategy if key not in ("condition_differences", "shared_memory_id", "label_budget", "operation", "target", "parent_artifact", "sampling_rationale")]}},
    ]
    if not context.get("memory"):
        result[-1]["description"] = "Publish the next round plan directly. Memory is disabled."
        return result[-1:]
    return result


def final_note_schema():
    return {"type": "object", "properties": NOTE, "required": REQUIRED,
            "description": "Describe the last Task round, even if you select an earlier model."}
