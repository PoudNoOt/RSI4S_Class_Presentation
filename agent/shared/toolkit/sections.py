"""Tools for independently editable sections of the official model.py."""


def source_tools(role):
    name = "pipeline" if role == "data" else "model"
    return [
        {"name": "read_" + name, "description": "Read model.py including both sections, with pagination.",
         "input_schema": {"type": "object", "properties": {"offset": {"type": "integer"},
                                                            "limit": {"type": "integer"}}}},
        {"name": "write_" + name,
         "description": "Replace one exact unique substring using old and new (recommended), or send "
                        "source_lines for your complete section only. Data owns everything before the "
                        "predictor marker (before def fit in demo). Task owns the predictor including fit and predict.",
         "input_schema": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"},
                          "source_lines": {"type": "array", "items": {"type": "string"}}}}},
    ]
