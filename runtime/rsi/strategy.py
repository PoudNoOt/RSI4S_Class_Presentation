"""Check a Task's evaluated changes against the action selected by Meta."""
import ast
from pathlib import Path

from rsi.common import digest


def model_fingerprint(path):
    """Compare Python syntax without executing generated code or counting formatting edits."""
    tree = ast.parse(Path(path).read_bytes(), filename="model.py")
    return digest(ast.dump(tree, include_attributes=False))


def execution_evidence(action, parent, result):
    """Use the actual evaluated program and memberships, independent of the Task's summary."""
    parent = parent or {}
    result = result or {}
    valid = bool(result.get("valid_primary_score"))
    active = valid and not result.get("automatic") and not result.get("reused")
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
    error = None
    if not active:
        error = "Call evaluate yourself and obtain a valid score for the current model before handoff."
    elif action in ("features", "model") and not changed:
        error = f"Apply the Meta {action} strategy in model.py and call evaluate again. Formatting alone does not change the model."
    elif action == "labels" and not training_changed:
        error = "The labels strategy requires a changed training set. Check acquired labels and evaluate the updated set."
    elif action == "combined" and not (changed and training_changed):
        error = "The combined strategy requires changes to both the model and the training set. Apply both and evaluate."
    elif action == "other" and not (changed or training_changed or validation_changed):
        error = "Implement the planned change to the model or data and call evaluate again."
    return dict(action=action, parent_artifact=parent.get("artifact"), artifact=result.get("artifact"),
                active_evaluation=active, model_reused=action != "baseline" and same_model, model_changed=changed,
                training_changed=training_changed, validation_changed=validation_changed,
                strategy_executed=error is None, error=error)
