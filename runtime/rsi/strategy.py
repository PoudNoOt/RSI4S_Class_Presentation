"""Check a Task's evaluated changes against the action selected by Meta."""
import ast
from pathlib import Path

from rsi.common import digest


def model_fingerprint(path):
    """Compare Python syntax without executing generated code or counting formatting edits."""
    tree = ast.parse(Path(path).read_bytes(), filename="model.py")
    return digest(ast.dump(tree, include_attributes=False))


def model_edit_error(action, original, current):
    """Check the saved source before starting an expensive fit."""
    if not current:
        return "Save a complete model.py with write_model before handoff."
    if action in ("features", "model", "combined") and current == original:
        return f"Apply the Meta {action} strategy in model.py. Formatting alone does not change the model."
    return None


def execution_evidence(action, parent, result):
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
    error = model_edit_error(action, original, current)
    if not error and evaluated:
        if action in ("labels", "combined") and not training_changed:
            error = f"The {action} strategy requires a changed training set. Check acquired labels."
        elif action == "other" and not (changed or training_changed or validation_changed):
            error = "The planned change to the model or data was missing."
    return dict(action=action, parent_artifact=parent.get("artifact"), artifact=result.get("artifact"),
                host_evaluation=evaluated, model_reused=action != "baseline" and same_model, model_changed=changed,
                training_changed=training_changed, validation_changed=validation_changed,
                strategy_executed=error is None, error=error or result.get("error"))
