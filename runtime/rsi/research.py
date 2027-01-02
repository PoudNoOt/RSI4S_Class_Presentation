"""MAT_05 host evidence, plan checks and bounded planning context."""
import re

from rsi.memory_policy import compare, valid_number


def score_card(parent, result, best=False):
    """A positive error change means deterioration. Improvement has the opposite sign."""
    before, after = parent.get("score"), result.get("score")
    delta = result.get("improvement_pct")
    if not valid_number(after):
        direction = "unscored"
    elif not parent.get("artifact"):
        direction = "baseline"
    elif not result.get("comparable") or not valid_number(before):
        direction = "not_comparable"
    else:
        direction = "improvement" if after < before else "regression" if after > before else "unchanged"
    return dict(parent_artifact=parent.get("artifact"), artifact=result.get("artifact"),
                parent_mse_x1000=before, current_mse_x1000=after, direction=direction,
                error_change_pct=-delta if delta is not None else None,
                passed_5pct_threshold=delta is not None and abs(delta) >= 5,
                is_new_best=best, conclusion=f"Validation MSE_x1000: {before} -> {after} ({direction}).")


def evaluation_card(parent, result, rows):
    def observed(e):
        return dict(artifact=e.get("artifact"), scope=e.get("validation_cohort", {}).get("sha256"),
                    score=e.get("raw_scores", {}).get("sunset_1", {}).get("MSE_x1000")
                    if e.get("valid_primary_score") else None)
    start, end = observed(parent), observed(result)
    end.update(compare(start, end))
    previous = [r["mse_x1000"] for r in rows if r["cohort"] == end["scope"]]
    return score_card(start, end, bool(previous and valid_number(end["score"]) and end["score"] < min(previous)))


def parents(rows):
    if not rows:
        return dict(latest_valid_artifact=None, best_valid_artifact=None)
    latest = rows[-1]
    best = min((row for row in rows if row["cohort"] == latest["cohort"]),
               key=lambda row: (row["mse_x1000"], row["artifact"]))
    return dict(latest_valid_artifact=latest["artifact"], best_valid_artifact=best["artifact"])


def planning_context(runs, rows, coverage, remaining):
    cards = [r["score_card"] for r in runs if r.get("score_card")]
    latest = next((r for r in reversed(runs) if r.get("data_execution", {}).get("grouped_errors")), {})
    errors = latest.get("data_execution", {}).get("grouped_errors", {})
    stagnant = len(cards) >= 2 and all(c["direction"] in ("unscored", "regression", "unchanged")
                                      or (c["direction"] == "improvement" and not c["passed_5pct_threshold"])
                                      for c in cards[-2:])
    groups = coverage.get("by_regions_and_elements", {})
    return dict(**parents(rows), eligible_parents=[r["artifact"] for r in rows],
                recent_results=cards[-4:], group_error_stage=latest.get("run_id"),
                grouped_errors=dict(list(errors.items())[:16]),
                q_pool=dict(remaining_labels=remaining, methods=["exact", "random", "stratified"],
                            available=sum(groups.get("pool", {}).values()),
                            train_coverage=dict(list(groups.get("train", {}).items())[:16]),
                            uncovered=coverage.get("uncovered", [])[:16],
                            assessment_required=bool(stagnant and remaining and groups.get("pool"))))


SAMPLING = re.compile(r"stratified sampl|分层采样|分层抽样|(?:acquir|purchas|query|buy)\w* (?:new |additional |q )*labels", re.I)


def intent(fields):
    """Canonicalize common MAT_05 targets, retaining free-form hypotheses for other edits."""
    text = str(fields.get("strategy", "")).casefold()
    target = str(fields.get("target") or "").strip().casefold()
    operation = str(fields.get("operation") or "").strip().casefold()
    if re.search(r"yb\W{0,6}er|er\W{0,6}yb", text):
        target = "yb_er"
    if (re.search(r"feature|特征", text) and re.search(r"incorporat|integrat|include|use (?:the |this )|接入|引入|利用", text)
            and not re.search(r"weight|regulariz|depth|loss|estimators|ablat|remove|加权|消融|正则", text)):
        operation = "integrate_feature"
    if "max_leaf_nodes" in text or "leaf node" in text:
        operation, target = "adjust", "max_leaf_nodes"
    elif "n_estimators" in text or "tree count" in text or "number of trees" in text:
        operation, target = "adjust", "n_estimators"
    elif "max_depth" in text or "tree depth" in text:
        operation, target = "adjust", "max_depth"
    elif target == "yb_er" and fields.get("agents") == ["data"] and not re.search("remove|ablat|删除|消融", text):
        operation = "add_interaction"

    def normalize(value):
        return re.sub(r"[\W_]+", "", value.casefold())
    return dict(research_object="predictor" if fields.get("agents") == ["task"] else "pipeline",
                operation=normalize(operation or text), target=normalize(target),
                scientific_hypothesis=str(fields.get("hypothesis", ""))[:400])


def new_evidence(fields, research, previous):
    """A repeat must cite an eligible measurement produced after the last failed repair."""
    cutoff = previous.get("exhausted_after")
    basis = str(fields.get("basis", ""))
    if not cutoff:
        return False
    for artifact in research.get("eligible_parents", []):
        stage = artifact.partition("-")[0]
        if (stage[1:].isdigit() and int(stage[1:]) > int(cutoff[1:]) and artifact in basis
                and basis.replace(artifact, "").strip(" .:")):
            return True
    return False


def validate_plan(fields, research, exhausted, repair):
    signature = intent(fields)
    if repair:
        return signature
    strategy = str(fields.get("strategy", ""))
    if (signature["research_object"] == "predictor" and signature["operation"] == "integratefeature"
            and research.get("interface", {}).get("automatic_feature_integration")):
        raise ValueError("fit and predict already call features. Choose a predictor algorithm change or route feature design to Data.")
    if SAMPLING.search(strategy) and not fields.get("label_budget") and not re.search(
            r"without|do not|no new|不购买|不新增|existing train", strategy, re.I):
        raise ValueError("For Q sampling choose labels or combined with Data and positive label_budget. "
                         "For training-only resampling explicitly say existing training data.")
    for previous in exhausted:
        if (all(signature[k] == previous[k] for k in ("research_object", "operation", "target"))
                and not new_evidence(fields, research, previous)):
            raise ValueError("This experiment exhausted its repairs. Change the operation or target, "
                             "or cite a newer eligible artifact in basis and explain the new evidence.")
    if research["q_pool"]["assessment_required"] and not fields.get("label_budget"):
        rationale = str(fields.get("sampling_rationale", "")).strip()
        if not rationale and not re.search(r"\bQ\b|sampl|label|采样|标签|选样", str(fields.get("basis", "")), re.I):
            raise ValueError("Assess Q sampling in sampling_rationale. Explain why to defer it or authorize a batch.")
    return signature


def reconcile(note, data, execution, card, decision):
    """Separate subjective interpretation from validated fields before retrieval or publication."""
    issues = []
    claim = " ".join(str(note.get(k, "")) for k in ("change", "finding", "selection"))
    labels = data.get("labels_added", 0)
    method = (data.get("selection") or {}).get("method")
    if labels and (not method or (data.get("selection") or {}).get("labels_added") != labels):
        issues.append("missing_sampling_receipt")
    if SAMPLING.search(claim) and not labels:
        issues.append("no_confirmed_sampling")
    if re.search(r"stratified|分层", claim, re.I) and method != "stratified":
        issues.append("unverified_stratification")
    if card["direction"] == "regression" and re.search(r"decreas|improv|reduc|lower|下降|改善|降低", note["finding"], re.I):
        issues.append("wrong_score_direction")
    if card["direction"] == "improvement" and re.search(r"increas|worsen|regress|上升|退化", note["finding"], re.I):
        issues.append("wrong_score_direction")
    if note["action"] == "baseline" and execution["action"] != "baseline":
        issues.append("incorrect_baseline")
    changes = []
    if data.get("pipeline_changed"):
        changes.append("feature code" if data.get("features_changed") else "data pipeline")
    if data.get("predictor_changed"):
        changes.append("predictor")
    if labels:
        changes.append(f"{labels} Q labels ({method})")
    if execution["action"] != "baseline" and not execution["strategy_executed"] and changes:
        issues.append("unconfirmed_execution")
    if changes and card["current_mse_x1000"] is not None:
        actual = ("combined" if len(changes) > 1 else "labels" if labels else
                  "model" if data.get("predictor_changed") else
                  "features" if data.get("features_changed") else "pipeline")
        if note["action"] not in (actual, "repair", "other"):
            issues.append("action_mismatch")
        if SAMPLING.search(str(decision.get("strategy", ""))) and not labels:
            issues.append("sampling_not_verified")
        receipt = data.get("selection") or {}
        sampling = f"{method} count={labels} seed={receipt.get('seed')}" if labels else "No Q labels purchased"
        note.update(action=actual, selection=sampling,
                    change="Changed " + ", ".join(changes) + ". " + data.get("edit_summary", "")[:420],
                    finding=card["conclusion"])
    if issues:
        note.update(adoption="unknown" if changes else "no", diagnosis="Needs review: " + ", ".join(issues))
        for key in ("applicable_when", "next_action"):
            note.pop(key, None)
    return issues
