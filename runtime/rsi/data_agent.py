"""MAT_05 round routing and source boundaries. Never execute generated code here."""
import ast
from pathlib import Path

from rsi.common import digest

BOUNDARY = "# --- MAT05 predictor ---"
DATA_EDITS = {"replace_pipeline_code", "rewrite_pipeline"}
TASK_EDITS = {"replace_model_code", "rewrite_model"}
DATA_OPS = DATA_EDITS | {"read_pipeline", "select_samples", "fetch_data",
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
        fit = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "fit")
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


def assemble(workspace, role, lines=None, old=None, new=None):
    """Accept a whole section or a single exact replacement within that section."""
    data, predictor = sections(workspace)
    source = data if role == "data" else predictor
    original = source
    if old is not None and old == new:
        raise ValueError("No change: old and new are identical. Submit different Python logic, not a copy.")
    if lines is not None:
        if old is not None or new is not None or not isinstance(lines, list) or not all(
                isinstance(s, str) and "\n" not in s and "\r" not in s for s in lines):
            raise ValueError("Supply source_lines or old/new")
        source = "\n".join(lines)
    elif isinstance(old, str) and old and source.count(old) == 1 and isinstance(new, str):
        source = source.replace(old, new)
    else:
        raise ValueError("old must match exactly once in your section and new must be a string")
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
