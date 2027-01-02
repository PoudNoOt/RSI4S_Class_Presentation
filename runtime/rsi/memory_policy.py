"""Evidence rules for the Run Memory Bank and Shared Task Memory Bank."""
from __future__ import annotations

from decimal import Decimal
import math
import re

from rsi.common import digest

RUN_NAME = "Run Memory Bank"
SHARED_NAME = "Shared Task Memory Bank"
MAX_READS = 3
ACTIONS = ("pipeline", "features", "model", "labels", "validation", "repair", "combined", "other")
DIRECTIONS = ("decrease", "increase", "unchanged", "unknown")
ADOPTION = ("yes", "partial", "no", "unknown")
METRIC = "sunset_1/MSE_x1000"


def normalized(text):
    return " ".join(text.casefold().split())


def valid_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check_text(fields, required, optional=()):
    if not isinstance(fields, dict) or not set(required) <= fields.keys() or fields.keys() - set(required) - set(optional):
        raise ValueError("Expected fields: " + ", ".join(required) + "; optional: " + ", ".join(optional))
    result = {}
    for name, value in fields.items():
        if not isinstance(value, str) or not value.strip() or len(value) > 800:
            raise ValueError(f"{name} must be a non-empty string of at most 800 characters")
        result[name] = value.strip()
    return result


def check_note(fields):
    required = ("problem", "action", "change", "model", "features", "finding", "adoption")
    note = check_text(fields, required, ("artifact", "diagnosis", "applicable_when", "next_action", "selection"))
    if note["action"] not in (*ACTIONS, "baseline") or note["adoption"] not in ADOPTION:
        raise ValueError("Use a supported action and adoption status")
    return note


def check_plan(fields, visible_ids):
    required = ("problem", "hypothesis", "expected", "action", "strategy", "basis", "memory_id")
    plan = check_text(fields, required, ("condition_differences",))
    if plan["expected"] not in DIRECTIONS or plan["action"] not in ACTIONS:
        raise ValueError("Use a supported expected direction and action")
    if plan["memory_id"] != "none" and plan["memory_id"] not in visible_ids:
        raise ValueError("Reference a returned memory ID or use none")
    return plan


def compare(parent, current, expected="unknown", noise=None):
    """Compare actual validation scores under the same protocol, never the aggregate reward."""
    result = {"improvement_pct": None, "flags": [], "opposite": False, "comparable": False,
              "noise_pct": noise, "hypothesis_status": "unknown"}
    if not parent or parent.get("scope") != current.get("scope") or not current.get("scope"):
        return result
    before, after = parent.get("score"), current.get("score")
    if not valid_number(before) or not valid_number(after):
        return result
    result["comparable"] = True
    if before == 0:
        return result
    change = (Decimal(str(before)) - Decimal(str(after))) * 100 / Decimal(str(before))
    result["improvement_pct"] = float(change)
    if change >= 5:
        result["flags"].append("improvement")
    elif change <= -5:
        result["flags"].append("regression")
    result["opposite"] = (expected == "decrease" and change < 0 or expected == "increase" and change > 0)
    if result["opposite"]:
        result["hypothesis_status"] = "pending"
        if noise is not None and abs(change) > Decimal(str(noise)):
            result["flags"].append("unexpected")
            result["hypothesis_status"] = "contradicted"
    elif expected in DIRECTIONS[:-1]:
        result["hypothesis_status"] = "supported" if (change != 0) == (expected != "unchanged") else "pending"
    return result


def error_key(error):
    """Match repeated failures without treating changing sandbox paths as new errors."""
    error = re.sub(r'"(?:time_limit_seconds|seconds)"\s*:\s*[\d.]+', "", error)
    return normalized(re.sub(r"(?<!\w)(?:[A-Za-z]:)?[/\\][^\s,;]+", "<path>", error))


def historical_noise(parent, observations):
    """Use the largest previous repeat difference for the same program and inputs."""
    if not parent or not parent.get("score") or not parent.get("training_hash"):
        return None
    keys = ("scope", "training_hash", "model_hash")
    repeats = [o["score"] for o in observations if not o["reused"] and o["score"] is not None
               and all(o.get(k) == parent.get(k) for k in keys)]
    if len(repeats) < 2:
        return None
    return 100 * (max(repeats) - min(repeats)) / parent["score"]


def experience_key(record, shared):
    """Group observations, retaining distinct starting conditions for cross-run use."""
    decision = record.get("decision") or {}
    note = record["note"]
    change = record["execution"]
    key = {"action": note["action"], "change": normalized(note["change"])}
    if shared:
        start = record["start"]
        key.update(problem=normalized(decision.get("problem", note["problem"])),
                   start={k: start.get(k) for k in ("scope", "model_hash", "training_hash", "train_size")},
                   model_change=change["model_change"], labels=change["labels_added"],
                   selection=normalized(note.get("selection", "")))
    else:
        key["hypothesis"] = normalized(decision.get("hypothesis", note["problem"]))
    return digest(key)


def direction(record):
    change = record["result"]["improvement_pct"]
    if change is None:
        return "failure" if record["result"]["error"] else "unknown"
    return "improvement" if change > 0 else "regression" if change < 0 else "unchanged"


def summarize_experience(key, records):
    """Only independent runs count toward verification. Keep opposing observations."""
    verified = {r["experiment"] for r in records if not r["result"]["reused"]}
    outcomes = {direction(r) for r in records}
    scores = [r["result"]["improvement_pct"] for r in records if r["result"]["improvement_pct"] is not None]
    disagreement = "improvement" in outcomes and "regression" in outcomes
    if disagreement:
        state = "disputed" if any(abs(s) >= 5 for s in scores) else "pending"
    elif len(verified) >= 2 and len(outcomes) == 1:
        state = "verified"
    else:
        state = "candidate"
    first = records[0]
    return {"id": "shared:" + key, "status": state, "independent_runs": len(verified),
            "problem": (first.get("decision") or {}).get("problem", first["note"]["problem"]),
            "action": first["note"]["action"], "change": first["note"]["change"],
            "start": first["start"], "examples": records}


def _words(text):
    return set(re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", normalized(text)))


def rank(experience, problem, current):
    """Use the current problem and starting state before reliability or relative gains."""
    start = experience["start"]
    words = _words(problem)
    related = _words(experience["problem"])
    overlap = len(words & related) / max(1, len(words | related))
    if not overlap:
        return None
    size = current.get("train_size") or 0
    distance = abs(size - (start.get("train_size") or 0)) / max(1, size)
    gains = [r["result"]["improvement_pct"] for r in experience["examples"]
             if r["result"]["improvement_pct"] is not None]
    return (normalized(problem) == normalized(experience["problem"]), overlap,
            start.get("features") == current.get("features"),
            start.get("model_hash") == current.get("model_hash"),
            start.get("model") == current.get("model"), -distance,
            start.get("scope") == current.get("scope"),
            start.get("training_hash") == current.get("training_hash"),
            experience["status"] == "verified", experience["independent_runs"],
            sum(gains) / len(gains) if gains else 0)


def retrieve(experiences, problem, current, actions, labels_left, seconds_left):
    """Choose a success, a different feasible approach and a counterexample if present."""
    ranked = []
    for item in experiences:
        if item["status"] in ("invalid", "review") or item["action"] not in actions:
            continue
        if item["start"].get("data_version") != current.get("data_version"):
            continue
        if item["start"].get("scorer") != current.get("scorer"):
            continue
        if seconds_left <= 0 or min(r["cost"]["seconds"] for r in item["examples"]) > seconds_left:
            continue
        if any(r["execution"]["labels_added"] > labels_left for r in item["examples"]):
            continue
        if item["action"] == "labels" and not labels_left:
            continue
        order = rank(item, problem, current)
        if order is not None:
            ranked.append((order, item))
    ranked.sort(key=lambda row: row[0], reverse=True)
    items = [item for _, item in ranked]
    positive = [i for i in items if any(direction(r) == "improvement" for r in i["examples"])]
    negative = [i for i in items if any(direction(r) in ("regression", "failure") for r in i["examples"])]
    chosen = positive[:1]
    alternative = next((i for i in items if i not in chosen and i not in negative
                        and all(i["change"] != r["change"] for r in chosen)), None)
    if alternative:
        chosen.append(alternative)
    counter = next((i for i in negative if i not in chosen), None)
    if counter:
        chosen.append(counter)
    return chosen[:MAX_READS]
