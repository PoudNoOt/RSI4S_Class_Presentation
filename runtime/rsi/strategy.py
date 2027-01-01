"""Check a Task's evaluated changes against the action selected by Meta."""
import ast
from difflib import unified_diff
from pathlib import Path

from rsi.common import digest
from rsi.history_view import text_prefix


def model_signatures(source):
    """Fingerprint the program and, when present, the Demo's feature extractor and its dependencies."""
    tree = ast.parse(source, filename="model.py")
    signatures = {"model_fingerprint": digest(ast.dump(tree, include_attributes=False))}
    definitions = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            definitions[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    definitions[target.id] = node
    if isinstance(definitions.get("features"), ast.FunctionDef):
        pending = {"features"}
        dependencies = {}
        while pending:
            name = pending.pop()
            node = definitions[name]
            dependencies[name] = ast.dump(node, include_attributes=False)
            references = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            pending.update((references & definitions.keys()) - dependencies.keys())
        signatures["feature_fingerprint"] = digest(dependencies)
    return signatures


def model_diff(workspace, parent_workspace, parent_artifact, stage):
    """Compare the saved source to the actual checkout, including the initial Demo."""
    path = Path(workspace) / "model.py"
    if not path.is_file():
        return dict(status="missing", parent_artifact=parent_artifact, patch="", truncated=False)
    current = path.read_text(encoding="utf-8")
    if stage == "T00":
        from benchmarks.naturebench_active.baseline import example_source
        previous = example_source("T00")
        before = "demo"
    elif parent_workspace:
        previous = (Path(parent_workspace) / "model.py").read_text(encoding="utf-8")
        before = parent_artifact
    else:
        previous, before = "", None
    signatures = model_signatures(current)
    original = model_signatures(previous) if before else {}
    status = "unchanged" if current == previous else "format_only" if signatures == original else "changed"
    patch = ""
    if status != "unchanged":
        patch = "\n".join(unified_diff(previous.splitlines(), current.splitlines(),
                                       fromfile=f"{before}/model.py" if before else "/dev/null",
                                       tofile=f"{stage}/model.py", lineterm=""))
    preview = text_prefix(patch, 8192)
    return dict(status=status, parent_artifact=before, parent_fingerprint=original.get("model_fingerprint"),
                patch=preview, truncated=preview != patch, **signatures)


def model_edit_error(action, parent, result, *, original_parent=None):
    """Check the saved source before starting an expensive fit."""
    current = result.get("model_fingerprint")
    origin = original_parent if original_parent is not None else parent
    if not current:
        return "Save a complete model.py with write_model before handoff."
    if action in ("features", "pipeline", "model", "combined") and current in (
            parent.get("model_fingerprint"), origin.get("model_fingerprint")):
        return f"Apply the Meta {action} strategy in model.py. Formatting alone does not change the model."
    if action == "features" and origin.get("feature_fingerprint") and (
            origin["feature_fingerprint"] == result.get("feature_fingerprint")):
        return "Apply the Meta features strategy. The features function and its dependencies are unchanged."
    return None


def execution_evidence(action, parent, result, *, required_action=None, original_parent=None):
    """Use the actual evaluated program and memberships, independent of the Task's summary."""
    parent = parent or {}
    result = result or {}
    evaluated = bool(result.get("valid_primary_score") and result.get("automatic") and not result.get("reused"))
    original = parent.get("model_fingerprint")
    current = result.get("model_fingerprint")
    same_model = bool(original and current and original == current)
    changed = bool(current and not same_model)
    train = parent.get("training_audit", {}).get("authorized_training_sha256")
    new_train = result.get("training_audit", {}).get("authorized_training_sha256")
    training_changed = bool(train and new_train and train != new_train)
    cohort = parent.get("validation_cohort", {}).get("sha256")
    new_cohort = result.get("validation_cohort", {}).get("sha256")
    validation_changed = bool(cohort and new_cohort and cohort != new_cohort)
    required = required_action or action
    origin = original_parent if original_parent is not None else parent
    error = model_edit_error(required, parent, result, original_parent=origin)
    if not error and evaluated:
        initial_train = origin.get("training_audit", {}).get("authorized_training_sha256")
        if required in ("labels", "combined") and not (initial_train and new_train and initial_train != new_train):
            error = f"The {required} strategy requires a changed training set. Check acquired labels."
        elif required == "other" and not (changed or training_changed or validation_changed):
            error = "The planned change to the model or data was missing."
    return dict(action=action, required_action=required, parent_artifact=parent.get("artifact"),
                original_parent=origin.get("artifact"), artifact=result.get("artifact"),
                host_evaluation=evaluated, model_reused=action != "baseline" and same_model, model_changed=changed,
                training_changed=training_changed, validation_changed=validation_changed,
                strategy_executed=error is None, error=error or result.get("error"))
