"""Independent tools for partial replacement and complete Python section rewrites."""


def source_tools(role):
    name = "pipeline" if role == "data" else "model"
    scope = ("Data owns imports, helpers, _label_target and features before the predictor marker or def fit."
             if role == "data" else "Task owns the predictor section including fit and predict. np and json exist.")
    paging = {"type": "object", "properties": {"offset": {"type": "integer"}, "limit": {"type": "integer"}}}
    reads = ["read_pipeline"] if role == "data" else ["read_predictor", "read_model"]
    return [
        *[{"name": tool, "description": "Read only your editable section. " + scope,
           "input_schema": paging} for tool in reads],
        {"name": "read_full_model", "description": "Inspect both sections for context only.", "input_schema": paging},
        {"name": "read_model_interface", "description": "Inspect feature calls and estimator names.",
         "input_schema": {"type": "object", "properties": {}}},
        {"name": "replace_" + name + "_code",
         "description": "Replace one unique exact substring in your section. old and new must differ. "
                        "Submit all edits together for automatic handoff. " + scope,
         "input_schema": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                          "required": ["old", "new"]}},
        {"name": "rewrite_" + name,
         "description": "Rewrite your entire section for automatic handoff. Use source (multiline Python string) OR source_lines (list of lines). "
                        "Omit the boundary marker and the other section. " + scope,
         "input_schema": {"type": "object", "properties": {
             "source": {"type": "string"}, "source_lines": {"type": "array", "items": {"type": "string"}}}, "required": []}},
    ]
