"""Connect the two memory banks to verified Task outcomes and Meta decisions."""
from __future__ import annotations

from pathlib import Path

from rsi.common import digest, write_json
from rsi.memory_policy import (
    ACTIONS, MAX_READS, METRIC, RUN_NAME, SHARED_NAME, check_note, check_plan, compare,
    direction, error_key, historical_noise, normalized, retrieve, valid_number,
)
from rsi.memory_store import RunMemoryBank, SharedTaskMemoryBank


def _cost(record):
    before, after = record["budget_before"], record["budget_after"]
    return {"seconds": record["wall_seconds"], "calls": after["calls"] - before["calls"],
            "input_tokens": after["reported_prompt_tokens"] - before["reported_prompt_tokens"],
            "output_tokens": after["reported_completion_tokens"] - before["reported_completion_tokens"],
            "unknown_usage_calls": after["unknown_usage_calls"] - before["unknown_usage_calls"]}


def _observation(evaluation, artifact, data_version, scorer, budget):
    """Derive numerical evidence from the host record, never from the agent's prose."""
    audit = evaluation.get("training_audit", {})
    cohort = evaluation.get("validation_cohort", {})
    files = artifact.get("files", {})
    model_hash = files.get("model.py")
    value = evaluation.get("raw_scores", {}).get("sunset_1", {}).get("MSE_x1000")
    verified = (evaluation.get("valid_primary_score") is True and valid_number(value)
                and evaluation.get("test_truth_read") is False and not evaluation.get("error")
                and audit.get("status") == "passed" and audit.get("sample_id_overlap") == 0
                and audit.get("group_id_overlap") == 0 and cohort.get("sha256") and cohort.get("samples")
                and audit.get("fitting_records") and audit.get("authorized_training_sha256")
                and model_hash and evaluation.get("fitted_artifact", {}).get("files", {}).get("model.py") == model_hash
                and evaluation.get("inference_verification", {}).get("source_files_sha256") == digest(files))
    scope = digest([data_version, scorer, METRIC, cohort, budget]) if verified else None
    return {"artifact": artifact.get("id"), "attempt": evaluation.get("attempt"),
            "model_hash": model_hash, "train_size": audit.get("fitting_records"),
            "training_hash": audit.get("authorized_training_sha256"), "validation": cohort,
            "scope": scope, "data_version": data_version, "scorer": scorer,
            "score": value if verified else None, "reused": bool(evaluation.get("reused")),
            "error": str(evaluation.get("error") or "")[:500],
            "audit": audit.get("status"), "snapshot": evaluation.get("snapshot")}


def _compact(experience):
    """Expose the decision evidence, not raw logs, local paths, samples or labels."""
    items = experience["examples"]
    representative = [items[-1]]
    for item in reversed(items[:-1]):
        if item["result"]["improvement_pct"] is None:
            continue
        value = item["result"]["improvement_pct"]
        last = representative[0]["result"]["improvement_pct"]
        if last is None or value * last < 0:
            representative.append(item)
            break
    return {"id": experience["id"], "status": experience["status"],
            "independent_runs": experience["independent_runs"], "problem": experience["problem"],
            "change": experience["change"], "action": experience["action"],
            "start": {key: experience["start"].get(key) for key in ("model", "features", "train_size", "validation")},
            "evidence": [{"source": row["id"], "improvement_pct": row["result"]["improvement_pct"],
                          "finding": row["note"]["finding"], "applicable_when": row["note"].get("applicable_when"),
                          "next_action": row["note"].get("next_action"), "cost": row["cost"]}
                         for row in representative]}


class ExperimentMemory:
    """One coordinator per experiment. The shared snapshot never changes during a run."""

    def __init__(self, directory, config, evaluation, journal):
        self.directory = Path(directory)
        self.experiment = self.directory.name
        self.task = config["task"]
        self.journal = journal
        self.evaluation = evaluation
        self.mode = config.get("memory_mode", "both")
        if self.mode not in ("run", "both"):
            raise ValueError("Invalid memory mode")
        self.run = RunMemoryBank(self.directory)
        self.shared = None
        self.version, self.experiences, self.best = 0, {}, {}
        pin = config.get("memory_snapshot")
        self.can_publish = config.get("publish_memory", True) and pin is None
        if self.mode == "both":
            root = Path(config.get("memory_root", self.directory.parent / "memory"))
            self.shared = SharedTaskMemoryBank(root / (self.task + ".sqlite"))
            self.version, self.experiences, self.best = self.shared.snapshot(pin)
        self.data_version = evaluation.evidence.manifest["public_sha256"]
        self.scorer = evaluation.source_hash
        self.budget = {"seconds": config["budget"]["solve_seconds"],
                       "labels": evaluation.evidence.manifest["annotation_budget"],
                       "rounds": config["rounds"], "model": config["model"]}
        self.latest = None
        self.last_write = None
        self.decision = None
        self.pending = None
        self.observations = {}
        self.descriptions = {}
        self.errors = {}
        self.reproduced = set()
        self.baseline = None
        self.retrieved = []
        self.read_ids = set()
        self.published = None
        self.actions = []
        self.journal.add("memory_start", **self.info())

    def info(self):
        return {"mode": self.mode, "run_bank": RUN_NAME, "shared_bank": SHARED_NAME if self.shared else None,
                "snapshot": self.version if self.shared else None, "published_version": self.published,
                "baseline": self.baseline, "pending_round": self.pending["stage"] if self.pending else None}

    def observe_task(self, task):
        """Capture the completed round before the next Meta session starts."""
        stage = task["run_id"]
        artifacts = {a["id"]: a for a in task["artifacts"]}
        parent_id = task.get("artifact_parent")
        parent = self.observations.get(parent_id)
        start = {**(parent or {}), **self.descriptions.get(parent_id, {})}
        start.update(artifact=parent_id, data_version=self.data_version, scorer=self.scorer)
        noise = historical_noise(parent, self.observations.values())
        attempts = []
        for evaluation in task["evaluations"]:
            artifact = artifacts.get(evaluation.get("artifact"), {})
            item = _observation(evaluation, artifact, self.data_version, self.scorer, self.budget)
            expected = self.decision["expected"] if self.decision else "unknown"
            item.update(compare(parent, item, expected, noise))
            if item["score"] is not None:
                if not self.baseline:
                    self.baseline = item["artifact"]
                    item["flags"].append("baseline")
                scope, value = item["scope"], item["score"]
                if scope in self.best and value < self.best[scope]:
                    item["flags"].append("best")
                self.best[scope] = min(value, self.best.get(scope, value))
            elif item["error"] and item["model_hash"] and not item["reused"]:
                signature = (item["model_hash"], parent_id, error_key(item["error"]))
                if signature in self.errors and signature not in self.reproduced:
                    item["flags"].append("reproducible_failure")
                    item["previous_failure"] = self.errors[signature]
                    self.reproduced.add(signature)
                self.errors[signature] = item["artifact"]
            if item["artifact"]:
                self.observations[item["artifact"]] = item
            attempts.append(item)
        self.pending = {"stage": stage, "task": self.task, "experiment": self.experiment,
                        "id": f"run:{self.experiment}:{stage}", "target": METRIC,
                        "source_record": f"records/{stage}.json",
                        "task_version": task["task_version"], "meta_version": task["meta_version"],
                        "status": task["status"], "task_summary": str(task.get("summary") or "")[:1500],
                        "task_error": str(task.get("error") or "")[:500],
                        "decision": self.decision, "start": start, "attempts": attempts,
                        "handoff_artifact": (task.get("handoff") or {}).get("artifact"),
                        "baseline_source": task.get("baseline_source"),
                        "fallback": task.get("fallback"),
                        "cost": _cost(task), "budget": self.budget,
                        "remaining_seconds": self.evaluation.remaining(),
                        "remaining_labels": self.evaluation.annotation_status()["annotations_remaining"],
                        "evaluations": len(attempts),
                        "fits": sum(not item["reused"] and (item["score"] is not None or
                                    "Scientific worker failed" in item["error"]) for item in attempts)}
        self.read_ids.clear()
        self.retrieved = []
        self.last_write = None

    def context(self, role, stage):
        if role == "task":
            if not self.latest:
                return {}
            return {"previous_round": self._read(self.latest, stage), "strategy": self.decision}
        if self.pending:
            return {"round_to_summarize": self.pending, "shared_enabled": self.shared is not None}
        if self.latest:
            return {"previous_round": self._read(self.latest, stage)}
        return {}

    def _read(self, memory_id, reader):
        if memory_id not in self.read_ids and len(self.read_ids) >= MAX_READS:
            raise ValueError("Run Memory Bank limit: three distinct memories per round")
        record = self.run.read(memory_id)
        self.read_ids.add(memory_id)
        self.journal.add("memory_read", bank=RUN_NAME, reader=reader, memory_id=memory_id)
        return record

    def _record(self, fields):
        if self.pending is None:
            raise ValueError("No completed Task awaits a memory")
        note = check_note(fields)
        attempts = self.pending["attempts"]
        # Older clients may pass a reference. It must belong to this round, but
        # the host always chooses the evidence from the recorded evaluations.
        supplied = note.pop("artifact", None)
        if supplied and supplied != self.pending["handoff_artifact"] and not any(
                a["artifact"] == supplied for a in attempts):
            raise ValueError("Use an artifact from this Task round")
        result = next((a for a in reversed(attempts) if a["score"] is not None), None)
        if result is None and attempts:
            result = attempts[-1]
        if result is None:
            result = {"artifact": None, "score": None, "scope": None, "model_hash": None, "reused": False,
                      "improvement_pct": None, "error": self.pending["task_error"], "flags": []}
        if result["artifact"]:
            note["artifact"] = result["artifact"]
        start = self.pending["start"]
        parent = start.get("model_hash")
        decision = self.pending["decision"] or {}
        labels = decision.get("labels_added", 0)
        model_changed = bool(parent and result["model_hash"] != parent)
        change = {"model_change": [parent, result["model_hash"]], "labels_added": labels,
                  "task_version": self.pending["task_version"], "agent_changes": decision.get("agent_changes", []),
                  "combined": bool(labels and model_changed)}
        flags = sorted({flag for attempt in attempts for flag in attempt["flags"]})
        verified = bool(start.get("score") is not None and result.get("artifact") and (labels or model_changed)
                        and (result["score"] is not None and result["comparable"]
                             or "reproducible_failure" in result["flags"]))
        if labels and not note.get("selection"):
            verified = False
        if result["score"] is not None and result.get("training_hash") != start.get("training_hash") and not labels:
            verified = False
        return {**self.pending, "note": note, "execution": change, "flags": flags,
                "result": result, "verified_evidence": verified}

    def _save(self, record, writer):
        self.run.save(record)
        self.latest = record["id"]
        self.pending = None
        result = record["result"]
        if result["artifact"]:
            self.descriptions[result["artifact"]] = {k: record["note"][k] for k in ("model", "features")}
        self.journal.add("memory_written", bank=RUN_NAME, writer=writer, memory_id=self.latest,
                         flags=record["flags"], retained=bool(record["flags"]))

    def write_round(self, fields, writer):
        """Meta supplies the interpretation. The host supplies and checks the evidence."""
        if self.pending is None and self.last_write:
            previous_writer, previous_fields, response = self.last_write
            if previous_writer == writer and previous_fields == fields:
                return response
            raise ValueError("This round is already saved. Use plan_next with the returned memory.")
        fields = dict(fields)
        original = dict(fields)
        problem = fields.pop("next_problem", fields.get("problem"))
        actions = fields.pop("available_actions", list(ACTIONS))
        if not isinstance(problem, str) or not problem.strip() or len(problem) > 800:
            raise ValueError("Specify next_problem for retrieval")
        if not isinstance(actions, list) or not actions or any(a not in ACTIONS for a in actions):
            raise ValueError("Specify a non-empty list of feasible actions")
        self.actions = actions
        record = self._record(fields)
        self._save(record, writer)
        latest = self._read(self.latest, writer)
        current = {**latest["result"], **latest["note"], "data_version": self.data_version, "scorer": self.scorer}
        labels_left = self.evaluation.annotation_status()["annotations_remaining"]
        seconds_left = self.evaluation.remaining()
        prior = self.run.history(self.latest)
        related = sorted((r for r in prior if r["note"]["action"] in actions),
                         key=lambda r: (normalized(r["note"]["problem"]) == normalized(problem),
                                        r["result"]["model_hash"] == current["model_hash"]), reverse=True)[:MAX_READS - 1]
        local = [self._read(row["id"], writer) for row in related]
        self.retrieved = retrieve(self.experiences.values(), problem, current, actions, labels_left, seconds_left)
        next_operations = ["plan_next"]
        if self.baseline:
            next_operations.insert(0, "query_labels")
        response = {"status": "saved", "memory_id": self.latest, "next_operations": next_operations,
                    RUN_NAME: {"latest": latest, "related": local}}
        if self.shared:
            self.journal.add("memory_search", bank=SHARED_NAME, reader=writer, version=self.version,
                             problem=problem, actions=actions, labels_left=labels_left, seconds_left=seconds_left,
                             ids=[item["id"] for item in self.retrieved])
            response[SHARED_NAME] = {"snapshot": self.version, "matches": [_compact(i) for i in self.retrieved]}
        self.last_write = (writer, original, response)
        return response

    def plan(self, fields):
        if self.pending or not self.latest:
            raise ValueError("Call write_run_memory before plan_next")
        fields = dict(fields)
        shared_ids = {item["id"] for item in self.retrieved}
        shared_id = fields.pop("shared_memory_id", None)
        if shared_id is not None and shared_id not in shared_ids:
            raise ValueError("Use a returned Shared Task Memory Bank ID or omit shared_memory_id")
        if fields.get("memory_id") in (None, "none"):
            fields["memory_id"] = shared_id or self.latest
        visible = self.read_ids | shared_ids
        decision = check_plan(fields, visible)
        decision["round_memory_id"] = self.latest
        if decision["memory_id"] in shared_ids:
            decision["shared_memory_id"] = decision["memory_id"]
        if not self.baseline and decision["action"] != "repair":
            raise ValueError("No valid baseline. Use action=repair and address the failed evaluation first.")
        if decision["action"] not in self.actions:
            raise ValueError("Use one of the available actions declared for retrieval")
        recent = self.run.read(self.latest)
        for experience in self.retrieved:
            if experience["action"] != recent["note"]["action"]:
                continue
            if any({direction(recent), direction(row)} == {"improvement", "regression"}
                   for row in experience["examples"]) and not decision.get("condition_differences"):
                raise ValueError("Compare conditions in condition_differences before resolving opposing outcomes")
        return decision

    def save_fallback_note(self, writer):
        """Preserve host evidence without inventing a score or an Agent interpretation."""
        if self.pending:
            attempts = self.pending["attempts"]
            scored = any(item["score"] is not None for item in attempts)
            finding = ("See the recorded validation result." if scored else
                       (attempts[-1]["error"] if attempts else self.pending["task_error"])
                       or "No valid evaluation was recorded.")
            note = dict(problem="Review the last Task outcome", action="other" if scored else "repair",
                        change="See recorded Task artifacts and execution history.",
                        model="See recorded model.py" if any(a["model_hash"] for a in attempts) else "Unknown",
                        features="Not determined by the host", finding=finding, adoption="unknown")
            record = self._record(note)
            record.update(note_source="host_fallback", verified_evidence=False)
            self._save(record, writer)

    def recover(self, writer, reason):
        self.save_fallback_note(writer)
        recent = self.run.read(self.latest)
        repair = recent["result"]["score"] is None
        if repair:
            strategy = ("Inspect the last evaluation error. Write a self-contained model.py using write_model, "
                        "then call evaluate to establish a valid baseline before requesting labels.")
        else:
            strategy = ("Resume the validated model. Check the recorded results and test one focused "
                        "improvement with evaluate on the same validation cohort.")
        return dict(problem="Recover after an incomplete Meta stage", hypothesis="Verify a runnable model",
                    action="repair" if repair else "other", expected="unknown", strategy=strategy,
                    basis=reason, memory_id=self.latest, round_memory_id=self.latest, source="host_fallback")

    def validate_final_note(self, fields):
        self._record(fields)

    def after_meta(self, meta, plan, changes):
        if plan is None:
            self.decision = None
            return
        queries = [t["response"] for t in meta["trace"] if t["request"].get("op") == "query_labels"
                   and "newly_annotated" in t["response"]]
        self.decision = {**plan, "stage": meta["run_id"], "task_version": meta["task_version"],
                         "meta_version": meta["meta_version"], "agent_changes": changes,
                         "cost": _cost(meta), "labels_added": sum(q["newly_annotated"] for q in queries),
                         "queries": [q["query_id"] for q in queries]}
        self.journal.add("memory_decision", **self.decision)

    def finish(self, final):
        """Read-only final Meta can return a note, but only the host writes after selection."""
        if self.pending and final and final["status"] == "finished":
            for event in reversed(final["trace"]):
                request = event["request"]
                if request.get("op") == "finish_experiment" and "memory" in request and not event["response"].get("error"):
                    self._save(self._record(request["memory"]), final["run_id"])
                    break
        if self.pending:
            self.journal.add("memory_pending", stage=self.pending["stage"], reason="Missing Meta summary")
        if self.shared and self.can_publish and final and final["status"] == "finished" and not self.pending:
            self.published = self.shared.publish(self.experiment, list(self.run.archived()))
            self.journal.add("memory_published", bank=SHARED_NAME, version=self.published)
        write_json(self.directory / "memory.json", self.info())
        return self.info()
