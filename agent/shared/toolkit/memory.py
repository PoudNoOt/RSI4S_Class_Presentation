"""Model-facing schemas. The host owns storage, verification and permissions."""


def _text(description):
    return {"type": "string", "description": description}


ACTION = {"type": "string", "enum": ["features", "model", "labels", "validation", "repair", "combined", "other"]}
NOTE = {
    "problem": _text("Research question addressed in the completed round"),
    "action": ACTION,
    "change": _text("Actual change relative to the parent, or baseline. Describe the full bundle of changes."),
    "model": _text("Current predictor and relevant settings"),
    "features": _text("Current feature representation"),
    "finding": _text("What the measured evidence supports or contradicts, including limitations"),
    "adoption": {"type": "string", "enum": ["yes", "partial", "no", "unknown"]},
    "artifact": _text("This round's evaluated artifact corresponding to the hypothesis, if any"),
    "diagnosis": _text("Observed errors or subgroup evidence, when available"),
    "selection": _text("Actual sampling strategy, if labels were queried"),
    "applicable_when": _text("Starting conditions for reuse, if known"),
    "next_action": _text("A concrete follow-up experiment, if supported by the evidence"),
}
REQUIRED = ["problem", "action", "change", "model", "features", "finding", "adoption"]


def tools(context):
    if not context.get("memory") or context.get("final_selection_only"):
        return []
    strategy = {
        "problem": _text("Research question for the next round"),
        "hypothesis": _text("Testable prediction, recorded before the next Task starts"),
        "expected": {"type": "string", "enum": ["decrease", "increase", "unchanged", "unknown"]},
        "action": ACTION,
        "strategy": _text("Specific instructions for the next Task"),
        "basis": _text("Why this action is justified by the evidence and remaining budget"),
        "memory_id": _text("ID of the experience you adopted, or none"),
        "condition_differences": _text("Compare starting conditions and explain any conflicting evidence"),
    }
    return [
        {"name": "write_run_memory",
         "description": ("Summarize the completed Task in the Run Memory Bank before planning. "
                         "Use host evidence, never include credentials, raw data or labels. "
                         "The host returns this round's full memory first. If shared memory is enabled, "
                         "it then returns up to three feasible experiences from the Shared Task Memory Bank."),
         "input_schema": {"type": "object", "properties": {
             **NOTE, "next_problem": _text("Question for retrieval before the next decision"),
             "available_actions": {"type": "array", "items": ACTION}},
             "required": REQUIRED + ["next_problem"]}},
        {"name": "plan_next",
         "description": ("Finish this Meta stage, publish the checked successor and give the next Task "
                         "your strategy. Call write_run_memory first. Compare the current and historical "
                         "conditions when advice conflicts. Action and expected direction refer to the next Task."),
         "input_schema": {"type": "object", "properties": strategy,
                          "required": [key for key in strategy if key != "condition_differences"]}},
    ]


def final_note_schema():
    return {"type": "object", "properties": NOTE, "required": REQUIRED,
            "description": "Describe the last Task round, even if you select an earlier model."}
