"""MAT_05 round routing and source boundaries. Never execute generated code here."""
import ast
from pathlib import Path

from rsi.common import digest

BOUNDARY = "# --- MAT05 predictor ---"
DATA_EDITS = {"replace_pipeline_code", "rewrite_pipeline"}
TASK_EDITS = {"replace_model_code", "rewrite_model"}
INSPECT = {"read_full_model", "read_model_interface"}
DATA_OPS = DATA_EDITS | INSPECT | {"read_pipeline", "select_samples", "fetch_data",
            "annotation_status", "finish", "llm", "read_tool_result", "get_time"}


def route(fields, remaining, repair=None):
    """Validate before publishing a successor or consuming any label budget."""
    action = fields.get("action", "repair")
    agents = fields.get("agents")
    budget = fields.get("label_budget", 0)
    if repair:
        agents = agents if agents is not None else (repair["agents"] or ["task"])
        if budget or action != "repair":
            raise ValueError("Repair cannot authorize additional labels")
        # Carry only an entirely unspent batch, never the balance of a completed purchase.
        if repair.get("label_budget") and not repair.get("labels_added"):
            if "data" not in agents:
                raise ValueError("The original unspent Q batch requires Data")
            budget = repair["label_budget"]
    if (not isinstance(agents, list) or not agents or len(agents) > 2
            or any(a not in ("data", "task") for a in agents) or len(set(agents)) != len(agents)):
        raise ValueError('Choose agents ["data"], ["task"] or ["data","task"]')
    if type(budget) is not int or not 0 <= budget <= remaining:
        raise ValueError("label_budget must be an integer within the remaining budget")
    if not repair and bool(budget) != (action in ("labels", "combined")):
        raise ValueError("Only labels and combined require positive label_budget")
    if action in ("features", "pipeline", "labels", "combined") and "data" not in agents:
        raise ValueError("This action requires Data")
    if action == "model" and agents != ["task"]:
        raise ValueError("Use task for model, or features/pipeline with both agents for joint edits")
    if action == "labels" and agents != ["data"]:
        raise ValueError("Use combined to acquire labels and edit code")
    if action == "other" and agents != ["task"]:
        raise ValueError("Specify features, pipeline, labels or combined for Data")
    if action == "repair" and not repair:
        raise ValueError("Use repair only after a failed round")
    if action == "validation":
        raise ValueError("The validation set is fixed. Choose a research edit.")
    return dict(agents=[a for a in ("data", "task") if a in agents], label_budget=budget)


def split_source(source):
    if BOUNDARY in source:
        data, predictor = source.split(BOUNDARY)
    else:
        # The pristine demo has no section marker.
        fit = next((n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "fit"), None)
        if fit is None:
            raise ValueError("Missing top-level fit function")
        lines = source.splitlines(keepends=True)
        data, predictor = "".join(lines[:fit.lineno-1]), "".join(lines[fit.lineno-1:])
    return data.strip("\n") + "\n", predictor.strip("\n") + "\n"


def sections(workspace):
    return split_source((Path(workspace) / "model.py").read_text(encoding="utf-8"))


def versions(workspace):
    return {k: digest(ast.dump(ast.parse(s))) for k, s in zip(("pipeline", "predictor"), sections(workspace))}


def _names(source):
    names = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
            names.update(t.id for t in node.targets)
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            raise ValueError("Use imports, named constants, classes and functions at module level")
    return names


def model_interface(source):
    """Describe static call sites without importing the submitted program."""
    definitions = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    def calls(name):
        return {ast.unparse(n.func) for n in ast.walk(definitions[name]) if isinstance(n, ast.Call)}
    fit, predict = calls("fit"), calls("predict")
    return dict(fit_calls_features="features" in fit, predict_calls_features="features" in predict,
                automatic_feature_integration="features" in fit & predict,
                current_regressors=sorted(x for x in fit if x.endswith(("Regressor", "Regression", "SVR"))))


def read_section(workspace, role, offset=0, limit=16000):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 50000:
        raise ValueError("Invalid pagination")
    source = sections(workspace)[0 if role == "data" else 1]
    end = offset + limit
    return dict(text=source[offset:end], offset=offset, total_chars=len(source),
                next_offset=end if end < len(source) else None, offset_unit="characters", owner=role)


def assemble(workspace, role, lines=None, old=None, new=None, *, source_text=None):
    """Accept a whole section or a single exact replacement within that section."""
    data, predictor = sections(workspace)
    source = data if role == "data" else predictor
    original = source
    if old is not None and old == new:
        raise ValueError("No change: old and new are identical. Submit different Python logic, not a copy.")
    if source_text is not None:
        if lines is not None or not isinstance(source_text, str):
            raise ValueError("Supply exactly one of source or source_lines")
        lines = [source_text]
    if lines is not None:
        if old is not None or new is not None or not isinstance(lines, list) or not all(isinstance(s, str) for s in lines):
            raise ValueError("Supply source or source_lines without old/new")
        source = "\n".join(lines).replace("\r\n", "\n").replace("\r", "\n")
        if BOUNDARY in source or ("def features(" in source and "def fit(" in source):
            left, right = split_source(source)
            other, submitted = (predictor, right) if role == "data" else (data, left)
            if ast.dump(ast.parse(other)) != ast.dump(ast.parse(submitted)):
                raise ValueError("WRONG_CODE_SECTION: full file changes the other agent's code. Submit only your section.")
            source = left if role == "data" else right
    elif isinstance(old, str) and old and isinstance(new, str):
        count = source.count(old)
        if count != 1:
            owner = "task" if role == "data" else "data"
            if not count and old in (predictor if role == "data" else data):
                raise ValueError(f"WRONG_CODE_SECTION: target_owner={owner}, current_agent={role}. "
                                 "Edit only your section. Check read_model_interface for feature calls.")
            code = "AMBIGUOUS_TARGET" if count else "TARGET_NOT_FOUND"
            raise ValueError(f"{code}: old must match exactly once in your section, found {count}. "
                             "Copy a unique block with adjacent lines, preserving whitespace.")
        source = source.replace(old, new)
    else:
        raise ValueError("Supply a nonempty old string and a new string")
    if BOUNDARY in source or len(source.encode()) > 150000:
        raise ValueError("Invalid source boundary or size")
    if ast.dump(ast.parse(source)) == ast.dump(ast.parse(original)):
        raise ValueError("No change to Python logic. Formatting alone is insufficient. Change the algorithm or features.")
    if role == "data":
        data = source
    else:
        predictor = source
    common = _names(data) & _names(predictor)
    if common or "*" in _names(data) | _names(predictor):
        raise ValueError(f"Avoid wildcard imports and duplicate names {sorted(common)}. np and json already exist.")
    for code, required in ((data, {"features", "_label_target"}), (predictor, {"fit", "predict"})):
        functions = {n.name: n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)}
        if not required <= functions.keys():
            raise ValueError(f"Keep functions {sorted(required)} in their own section")
        if "fit" in required:
            for name, dependencies in (("fit", {"features", "_label_target"}), ("predict", {"features"})):
                called = {n.id for n in ast.walk(functions[name]) if isinstance(n, ast.Name)}
                if not dependencies <= called:
                    raise ValueError(f"{name} must use {sorted(dependencies)}")
    return (data.rstrip() + "\n\n" + BOUNDARY + "\n" + predictor.lstrip("\n")).splitlines()


def check_edits(plan, before, after, acquired):
    action = plan["action"]
    if plan.get("label_budget") and not acquired:
        raise ValueError("Select a nonempty Q batch before handoff")
    if action in ("features", "pipeline", "other", "repair") or (action == "combined" and "task" not in plan["agents"]):
        if before["pipeline"] == after["pipeline"]:
            raise ValueError("No substantive Data pipeline edit was saved")
    if action == "labels" and before != after:
        raise ValueError("Labels-only rounds must preserve both code sections")
