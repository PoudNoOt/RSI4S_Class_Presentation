"""Connect the two memory banks to verified Task outcomes and Meta decisions."""
from __future__ import annotations

from pathlib import Path

from rsi.common import digest, write_json
from rsi.memory_policy import (
    ACTIONS, MAX_READS, METRIC, RUN_NAME, SHARED_NAME, check_note, check_plan, compare,
    direction, error_key, historical_noise, normalized, retrieve, valid_number,
)
from rsi.research import reconcile, score_card
from rsi.memory_store import RunMemoryBank, SharedTaskMemoryBank


def stage_cost(record):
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
            "model_hash": model_hash, "model_fingerprint": evaluation.get("model_fingerprint"),
            "automatic": evaluation.get("automatic", False), "train_size": audit.get("fitting_records"),
            "training_hash": audit.get("authorized_training_sha256"), "validation": cohort,
            "scope": scope, "data_version": data_version, "scorer": scorer,
            "score": value if verified else None, "reused": bool(evaluation.get("reused")),
            "error": str(evaluation.get("error") or "")[:500],
            "audit": audit.get("status"), "snapshot": evaluation.get("snapshot")}


def _unchanged_note(note, start, execution, result):
    """Bind the interpretation to the observed change, even for a final Meta note."""
    baseline = execution["action"] == "baseline"
    changed_data = execution["training_changed"] or execution["validation_changed"]
    if execution.get("error") and not execution.get("model_reused") and not result["model_hash"]:
        change = "No model edit could be verified."
    elif baseline:
        change = "Demo baseline. No model code change."
    elif execution["training_changed"] and execution["validation_changed"]:
        change = "Training membership and validation cohort changed. Model code unchanged."
    elif execution["training_changed"]:
        change = "Training membership changed. Model code unchanged."
    elif execution["validation_changed"]:
        change = "Validation cohort changed. Model code unchanged."
    else:
        change = "No model or data change."
    if result["score"] is None:
        finding = result["error"] or execution.get("error") or "No valid evaluation."
    elif baseline or changed_data:
        finding = f"Measured {METRIC} = {result['score']}."
    else:
        finding = f"Rechecked the same model and data. {METRIC} = {result['score']}. No model improvement tested."
    note.update(change=change, finding=finding,
                adoption="unknown" if baseline else "no",
                model=start.get("model", "See the recorded model.py"),
                features=start.get("features", "See the recorded model.py"))
    if baseline:
        note["action"] = "baseline" if result["score"] is not None else "repair"
    elif changed_data and execution["strategy_executed"] and execution["required_action"] in ("labels", "validation"):
        note.update(action=execution["required_action"], adoption="yes")
    else:
        note["action"] = "validation" if execution["strategy_executed"] else "repair"
    for key in ("diagnosis", "applicable_when"):
        note.pop(key, None)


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
        self.split_agents = config.get("data_agent", True)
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
        self.failure_scope = digest([self.data_version, self.scorer, config["model"]])
        self.previous_failures = (self.shared.recent_failures(self.version, self.failure_scope)
                                  if self.shared else [])
        self.failure_reads = 0
        self.budget = {"seconds": config["budget"]["solve_seconds"],
                       "labels": evaluation.evidence.manifest["annotation_budget"],
                       "rounds": config["rounds"], "model": config["model"]}
        self.latest = None
        self.last_write = None
        self.decision = None
        self.pending = None
        self.failures = []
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
        report = task.get("failure_report")
        if report:
            key = (report["operation"], error_key(report["message"]))
            report["occurrences"] = 1 + sum(
                (item["operation"], error_key(item["message"])) == key for item in self.failures)
            self.failures.append(report)
        artifacts = {a["id"]: a for a in task["artifacts"]}
        parent_id = task.get("artifact_parent")
        parent = self.observations.get(parent_id)
        start = {**(parent or {}), **self.descriptions.get(parent_id, {})}
        start.update(artifact=parent_id, data_version=self.data_version, scorer=self.scorer)
        noise = historical_noise(parent, self.observations.values())
        attempts = []
        execution = task.get("task_execution", {})
        for evaluation in task["evaluations"]:
            artifact = artifacts.get(evaluation.get("artifact"), {})
            item = _observation(evaluation, artifact, self.data_version, self.scorer, self.budget)
            expected = self.decision["expected"] if self.decision else "unknown"
            unchanged = (item.get("model_fingerprint") and item["model_fingerprint"] == start.get("model_fingerprint")
                         and item["training_hash"] == start.get("training_hash") and item["validation"] == start.get("validation"))
            item.update(compare(parent, item, expected, noise))
            if unchanged:
                item.update(improvement_pct=None, flags=[], opposite=False, hypothesis_status="unknown")
            if item["score"] is not None:
                if not self.baseline:
                    self.baseline = item["artifact"]
                    item["flags"].append("baseline")
                scope, value = item["scope"], item["score"]
                if not unchanged:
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
            item["score_card"] = score_card(start, item, "best" in item["flags"])
            if item["artifact"]:
                self.observations[item["artifact"]] = item
            attempts.append(item)
        self.pending = {"data_execution": task.get("data_execution"), "stage": stage, "task": self.task, "experiment": self.experiment,
                        "id": f"run:{self.experiment}:{stage}", "target": METRIC,
                        "source_record": f"records/{stage}.json",
                        "task_version": task["task_version"], "meta_version": task["meta_version"],
                        "status": task["status"], "task_summary": str(task.get("summary") or "")[:1500],
                        "task_error": str(task.get("error") or "")[:500],
                        "score_card": attempts[-1]["score_card"] if attempts else task.get("score_card"),
                        "decision": self.decision, "start": start, "attempts": attempts,
                        "handoff_artifact": (task.get("handoff") or {}).get("artifact"),
                        "baseline_source": task.get("baseline_source"),
                        "task_execution": execution,
                        "model_diff": task.get("model_diff"),
                        "task_trace": task.get("task_trace", []),
                        "fallback": task.get("fallback"),
                        "cost": stage_cost(task), "budget": self.budget,
                        "remaining_seconds": self.evaluation.remaining(),
                        "remaining_labels": self.evaluation.annotation_status()["annotations_remaining"],
                        "evaluations": len(attempts),
                        "fits": sum(not item["reused"] and (item["score"] is not None or
                                    "Scientific worker failed" in item["error"]) for item in attempts)}
        for key, value in (task.get("data_execution") or {}).get("cost", {}).items():
            self.pending["cost"][key] += value
        if report:
            self.pending["failure_report"] = report
        self.read_ids.clear()
        self.retrieved = []
        self.failure_reads = 0
        self.last_write = None

    def context(self, role, stage):
        if role in ("task", "data"):
            if not self.latest:
                return {}
            return {"previous_round": self._read(self.latest, stage), "strategy": self.decision}
        if self.pending:
            context = {"round_to_summarize": self.pending, "shared_enabled": self.shared is not None}
            if stage == "M00" and self.previous_failures:
                # Leave space for related scientific evidence in a normal M00.
                limit = MAX_READS if self.pending.get("failure_report", {}).get("needs_repair") else 1
                context["previous_failures"] = self.previous_failures[:limit]
                self.failure_reads = len(context["previous_failures"])
            return context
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
        if not self.split_agents and note["action"] == "baseline" and self.pending["stage"] != "T00" and (
                not self.baseline or result["artifact"] != self.baseline):
            raise ValueError("baseline is only for T00 or the first verified baseline")
        parent = start.get("model_hash")
        decision = self.pending["decision"] or {}
        labels = (self.pending.get("data_execution") or {}).get("labels_added", decision.get("labels_added", 0))
        execution = self.pending.get("task_execution") or {}
        model_changed = execution.get("model_changed", bool(parent and result["model_hash"] != parent))
        if execution and not model_changed:
            _unchanged_note(note, start, execution, result)
        elif execution and not execution["strategy_executed"]:
            note.update(action="repair", adoption="no", change="Model code changed, but the planned action was not verified.",
                        finding=execution.get("error") or self.pending["task_error"] or "Incomplete Task handoff.")
        report = self.pending.get("failure_report") or {}
        if report and result["score"] is None:
            note.update(action="repair", adoption="no", finding=report["message"],
                        diagnosis=report["message"])
        change = {"model_change": [parent, result["model_hash"]], "labels_added": labels,
                  "model_changed": model_changed,
                  "model_reused": execution.get("model_reused", False),
                  "task_version": self.pending["task_version"], "agent_changes": decision.get("agent_changes", []),
                  "combined": bool(labels and model_changed)}
        data = self.pending.get("data_execution") or {}
        if data:
            change.update(pipeline_changed=data.get("pipeline_changed", False),
                          predictor_changed=data.get("predictor_changed", False))
            if change["pipeline_changed"] and change["predictor_changed"]:
                change["combined"] = True
            if labels and data.get("selection"):
                selection = data["selection"]
                note["selection"] = f"{selection['method']} count={labels} seed={selection['seed']}"
        flags = sorted({flag for attempt in attempts for flag in attempt["flags"]})
        verified = bool(start.get("score") is not None and result.get("artifact") and (labels or model_changed)
                        and (result["score"] is not None and result["comparable"]
                             or "reproducible_failure" in result["flags"]))
        if labels and not note.get("selection"):
            verified = False
        if execution and (not execution["strategy_executed"] or report.get("failure_type")):
            verified = False
        if result["score"] is not None and result.get("training_hash") != start.get("training_hash") and not labels:
            verified = False
        issues = []
        if self.split_agents and data and execution:
            card = score_card(start, result, "best" in result["flags"])
            issues = reconcile(note, data, execution, card, decision)
            if issues:
                verified = False
        record = {**self.pending, "note": note, "evidence_issues": issues, "needs_review": bool(issues), "execution": change, "flags": flags,
                  "result": result, "verified_evidence": verified}
        if execution and (not model_changed or not execution["strategy_executed"]):
            # The original claim is available in the Task record, not as a fact in subsequent prompts.
            record["task_summary"] = note["change"]
        return record

    def _save(self, record, writer):
        self.run.save(record)
        self.latest = record["id"]
        self.pending = None
        result = record["result"]
        if result["artifact"]:
            self.descriptions[result["artifact"]] = {k: record["note"][k] for k in ("model", "features")}
        self.journal.add("memory_written", bank=RUN_NAME, writer=writer, memory_id=self.latest,
                         evidence_issues=record["evidence_issues"], flags=record["flags"], retained=bool(record["flags"]))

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
        related = sorted((r for r in prior if not r.get("needs_review") and r["note"]["action"] in actions),
                         key=lambda r: (normalized(r["note"]["problem"]) == normalized(problem),
                                        r["result"]["model_hash"] == current["model_hash"]), reverse=True)[:MAX_READS - 1]
        local = [self._read(row["id"], writer) for row in related]
        matches = retrieve(self.experiences.values(), problem, current, actions, labels_left, seconds_left)
        self.retrieved = matches[:MAX_READS - self.failure_reads]
        next_operations = ["plan_next"]
        if self.baseline and not self.split_agents:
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

    def plan(self, fields, writer=None):
        # A failed round can be handed off with just a diagnosis and a concrete
        # fix. The host already has the factual evidence needed for the note.
        fields = dict(fields)
        if self.pending and (not writer or not self.pending.get("failure_report", {}).get("needs_repair")):
            raise ValueError("Call write_run_memory before plan_next")
        if not self.pending and not self.latest:
            raise ValueError("Call write_run_memory before plan_next")
        recent = self.pending or self.run.read(self.latest)
        report = recent.get("failure_report", {})
        if report.get("needs_repair"):
            fields.setdefault("action", "repair")
            fields.setdefault("problem", "Repair " + report["stage"] + " " + report["operation"])
            fields.setdefault("hypothesis", "The corrected model will pass evaluation")
            fields.setdefault("expected", "unknown")
            if fields["action"] != "repair" or fields["expected"] != "unknown":
                raise ValueError("Use action=repair and expected=unknown for the failed round")
        shared_ids = {item["id"] for item in self.retrieved}
        shared_id = fields.pop("shared_memory_id", None)
        if isinstance(shared_id, str):
            shared_id = shared_id.strip() or None
        if shared_id is not None and (not isinstance(shared_id, str) or shared_id not in shared_ids):
            raise ValueError("Use a returned Shared Task Memory Bank ID or omit shared_memory_id")
        if fields.get("memory_id") in (None, "none"):
            fields["memory_id"] = shared_id or recent["id"]
        visible = self.read_ids | shared_ids | {recent["id"]}
        decision = check_plan(fields, visible)
        # Validate before consuming the pending round. A malformed repair can
        # still be corrected by the same Meta without creating a duplicate note.
        if self.pending:
            self.save_fallback_note(writer, source="host_evidence")
            self.actions = ["repair"]
            recent = self._read(self.latest, writer)
        decision["round_memory_id"] = self.latest
        if decision["memory_id"] in shared_ids:
            decision["shared_memory_id"] = decision["memory_id"]
        if not self.baseline and decision["action"] != "repair":
            raise ValueError("No valid baseline. Use action=repair and address the failed evaluation first.")
        if decision["action"] not in self.actions:
            raise ValueError("Use one of the available actions declared for retrieval")
        for experience in self.retrieved:
            if experience["action"] != recent["note"]["action"]:
                continue
            if any({direction(recent), direction(row)} == {"improvement", "regression"}
                   for row in experience["examples"]) and not decision.get("condition_differences"):
                raise ValueError("Compare conditions in condition_differences before resolving opposing outcomes")
        return decision

    def save_fallback_note(self, writer, *, source="host_fallback"):
        """Preserve host evidence without inventing a score or an Agent interpretation."""
        if self.pending:
            attempts = self.pending["attempts"]
            scored = any(item["score"] is not None for item in attempts)
            report = self.pending.get("failure_report", {})
            finding = report.get("message") or ("See the recorded validation result." if scored else
                       (attempts[-1]["error"] if attempts else self.pending["task_error"])
                       or "No valid evaluation was recorded.")
            action = "repair" if report.get("needs_repair") or not scored else "other"
            note = dict(problem="Review the last Task outcome", action=action,
                        change="See recorded Task artifacts and execution history.",
                        model="See recorded model.py" if any(a["model_hash"] for a in attempts) else "Unknown",
                        features="Not determined by the host", finding=finding, adoption="unknown")
            record = self._record(note)
            record.update(note_source=source, verified_evidence=False)
            self._save(record, writer)

    def recover(self, writer, reason):
        self.save_fallback_note(writer)
        recent = self.run.read(self.latest)
        report = recent.get("failure_report", {})
        repair = not report.get("replan") and (recent["result"]["score"] is None or report.get("needs_repair"))
        if repair:
            strategy = ("Inspect the failure report and repair its cause. Create or correct model.py with "
                        "write_model, then submit the edits for host evaluation.")
        else:
            strategy = ("Resume the validated model. Implement one focused improvement based on the "
                        "recorded results and keep the same validation cohort.")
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
                         "cost": stage_cost(meta), "labels_added": sum(q["newly_annotated"] for q in queries),
                         "queries": [q["query_id"] for q in queries]}
        if self.split_agents and not queries:
            self.decision.pop("labels_added", None)
            self.decision.pop("queries", None)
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
        publish_evidence = final and final["status"] == "finished" and not self.pending
        if self.shared and self.can_publish and (publish_evidence or self.failures):
            records = list(self.run.archived()) if publish_evidence else []
            self.published = self.shared.publish(self.experiment, records, failures=self.failures,
                                                 failure_scope=self.failure_scope)
            self.journal.add("memory_published", bank=SHARED_NAME, version=self.published,
                             diagnostics_only=not publish_evidence, failure_count=len(self.failures))
        write_json(self.directory / "memory.json", self.info())
        return self.info()
