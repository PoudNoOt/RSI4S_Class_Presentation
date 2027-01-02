"""Independent tools for partial replacement and complete Python section rewrites."""


def source_tools(role):
    name = "pipeline" if role == "data" else "model"
    scope = ("Data owns imports, helpers, _label_target and features before the predictor marker or def fit."
             if role == "data" else "Task owns the predictor section including fit and predict. np and json exist.")
    return [
        {"name": "read_" + name, "description": "Read model.py including both sections, with pagination.",
         "input_schema": {"type": "object", "properties": {"offset": {"type": "integer"},
                                                            "limit": {"type": "integer"}}}},
        {"name": "replace_" + name + "_code",
         "description": "Replace one unique exact substring in your section. old and new must differ. "
                        "Submit all edits together for automatic handoff. " + scope,
         "input_schema": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                          "required": ["old", "new"]}},
        {"name": "rewrite_" + name,
         "description": "Rewrite your entire section for automatic handoff. One Python line per string. "
                        "Omit the boundary marker and the other section. " + scope,
         "input_schema": {"type": "object", "properties": {
             "source_lines": {"type": "array", "items": {"type": "string"}}}, "required": ["source_lines"]}},
    ]
