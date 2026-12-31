"""Offline regression tests. The fixture contains development summaries only."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))

from main import parse_args
from rsi.common import digest
from rsi.memory import ExperimentMemory
from rsi.memory_policy import RUN_NAME, SHARED_NAME, compare
from rsi.memory_store import SharedTaskMemoryBank
from rsi.schedule import session_context


def note(stage, **changes):
    fields = dict(problem="reduce residual error", action="features", change="add overlap",
                  model="tree ensemble", features="overlap", finding="Check the effect on validation",
                  adoption="yes", applicable_when="baseline with no overlap", next_action="add overlap")
    if stage == 0:
        fields.update(change="baseline", adoption="unknown", features="base")
    fields.update(changes)
    return fields


def plan(memory_id="none"):
    return dict(problem="reduce residual error", action="features", strategy="add overlap",
                expected="decrease", hypothesis="overlap reduces error", basis="residual pattern",
                memory_id=memory_id)


def task(index, score, *, cohort="val", model=None, reused=False, error=None, parent=None):
    stage = f"T{index:02d}"
    artifact = stage + "-A0"
    files = {"model.py": model or f"model-{index}"}
    audit = dict(status="passed", sample_id_overlap=0, group_id_overlap=0, fitting_records=457,
                 authorized_training_sha256="training")
    evaluation = dict(artifact=artifact, attempt=0, raw_scores={"sunset_1": {"MSE_x1000": score}},
                      valid_primary_score=True, validation_cohort={"sha256": cohort, "samples": 100},
                      training_audit=audit, inference_verification={"source_files_sha256": digest(files)},
                      fitted_artifact={"files": files}, test_truth_read=False, reused=reused,
                      error=error, snapshot=f"sessions/{stage}/attempts/0000")
    before = dict(calls=0, reported_prompt_tokens=0, reported_completion_tokens=0, unknown_usage_calls=0)
    after = dict(before, calls=1, reported_prompt_tokens=150, reported_completion_tokens=60)
    return dict(run_id=stage, status="finished", task_version="t", meta_version="m", wall_seconds=2.5,
                budget_before=before, budget_after=after, trace=[], summary="Task result",
                artifact_parent=parent or (f"T{index-1:02d}-A0" if index else None),
                artifacts=[dict(id=artifact, files=files)], evaluations=[evaluation])


class MemoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = dict(task="MAT_05", memory_root=self.root / "shared", rounds=40,
                           model="deepseek-flash", budget={"solve_seconds": 36000})
        self.events = []
        self.journal = SimpleNamespace(add=lambda event, **data: self.events.append((event, data)))
        self.evaluation = SimpleNamespace(evidence=SimpleNamespace(
            manifest={"public_sha256": "data", "annotation_budget": 2785}), source_hash="scorer",
            annotation_status=lambda: {"annotations_remaining": 2000}, remaining=lambda: 1000)

    def start(self, run, **options):
        directory = self.root / run
        directory.mkdir()
        return ExperimentMemory(directory, {**self.config, **options}, self.evaluation, self.journal)

    def step(self, memory, index, score, **kwargs):
        record = task(index, score, **kwargs)
        memory.observe_task(record)
        meta = f"M{index:02d}"
        response = memory.write_round(dict(note(index), next_problem=plan()["problem"]), meta)
        decision = memory.plan(plan(memory.latest))
        memory.after_meta(dict(record, run_id=meta), decision, [])
        return response

    def finish(self, memory, score=90, **options):
        self.step(memory, 0, 100)
        memory.observe_task(task(1, score, **options))
        final = dict(run_id="M-final", status="finished", trace=[
            {"request": {"op": "finish_experiment", "artifact": "T00-A0", "memory": note(1)}, "response": {}}])
        return memory.finish(final)

    def test_40_rounds_and_overrides(self):
        args = parse_args(["--bundle", "."])
        self.assertEqual((args.rounds, args.memory_mode), (40, "both"))
        self.assertEqual(session_context(vars(args), "task", 39)["run_id"], "T39")
        self.assertEqual(session_context(vars(args), "meta", 38)["future_stages"], ["T39"])
        args = parse_args(["--bundle", ".", "--rounds", "3", "--seconds", "60", "--memory-snapshot", "0"])
        self.assertEqual((args.rounds, args.seconds, args.no_publish), (3, 60, True))

    def test_threshold_boundaries_and_noncomparable_scores(self):
        before = dict(score=100, scope="same")
        for value, expected in [(95, ["improvement"]), (105, ["regression"]), (96, []), (104, [])]:
            self.assertEqual(compare(before, dict(score=value, scope="same"))["flags"], expected)
        self.assertIsNone(compare(before, dict(score=90, scope="other"))["improvement_pct"])
        self.assertIsNone(compare(dict(score=0, scope="same"), before)["improvement_pct"])
        opposite = compare(before, dict(score=102, scope="same"), "decrease")
        self.assertTrue(opposite["opposite"])
        self.assertFalse(opposite["flags"])
        self.assertIn("unexpected", compare(before, dict(score=102, scope="same"), "decrease", 1)["flags"])

    def test_immediate_handoff_and_expiration(self):
        memory = self.start("run1")
        self.step(memory, 0, 100)
        self.step(memory, 1, 80)
        response = self.step(memory, 2, 83)
        latest = response[RUN_NAME]["latest"]
        self.assertFalse(latest["flags"])
        self.assertEqual(memory.context("task", "T03")["previous_round"], latest)
        self.assertEqual(memory.context("task", "T03")["strategy"]["stage"], "M02")
        self.step(memory, 3, 105)
        with self.assertRaises(ValueError):
            memory.run.read(latest["id"])
        self.assertEqual(len(list(memory.run.archived())), 4)
        self.assertLessEqual(len(memory.read_ids), 3)

    def test_shared_snapshot_and_independence(self):
        first = self.start("first")
        second = self.start("second")
        self.assertEqual(self.finish(first)["published_version"], 1)
        self.assertEqual(second.version, 0)
        self.assertFalse(self.step(second, 0, 100)[SHARED_NAME]["matches"])
        third = self.start("third")
        found = self.step(third, 0, 100)[SHARED_NAME]["matches"]
        self.assertEqual(found[0]["status"], "candidate")
        self.assertEqual(found[0]["evidence"][0]["improvement_pct"], 10)
        self.assertEqual(first.shared.publish("first", list(first.run.archived())), 1)
        self.assertEqual(self.finish(self.start("fourth"))["published_version"], 2)
        verified = next(iter(first.shared.snapshot()[1].values()))
        self.assertEqual((verified["status"], verified["independent_runs"]), ("verified", 2))
        self.finish(self.start("fifth"), score=120)
        disputed = next(iter(first.shared.snapshot()[1].values()))
        self.assertEqual(disputed["status"], "disputed")
        self.assertEqual(len(disputed["examples"]), 3)
        self.assertEqual(next(iter(first.shared.snapshot(1)[1].values()))["status"], "candidate")
        self.assertEqual(third.version, 1)

    def test_evidence_filtering_and_review(self):
        for number, options in enumerate((dict(cohort="other"), dict(reused=True), dict(model="model-0"))):
            memory = self.start(f"run{number}")
            self.finish(memory, **options)
            self.assertFalse(memory.shared.snapshot()[1])
        memory = self.start("valid")
        self.finish(memory)
        shared = SharedTaskMemoryBank(memory.shared.path)
        experience = next(iter(shared.snapshot()[1].values()))
        shared.mark(experience["id"], "invalid", "bad validation")
        self.assertFalse(self.step(self.start("after"), 0, 100)[SHARED_NAME]["matches"])
        pinned = self.start("pinned", memory_snapshot=4)
        self.assertTrue(self.step(pinned, 0, 100)[SHARED_NAME]["matches"])
        self.assertFalse(pinned.can_publish)

    def test_blank_shared_memory_id_is_optional(self):
        memory = self.start("blank")
        memory.observe_task(task(0, 100))
        memory.write_round(note(0), "M00")
        for empty in ("", " \t ", None):
            decision = memory.plan(dict(plan(), shared_memory_id=empty))
            self.assertEqual(decision["memory_id"], memory.latest)
            self.assertNotIn("shared_memory_id", decision)
        with self.assertRaisesRegex(ValueError, "Shared Task"):
            memory.plan(dict(plan(), shared_memory_id="shared:invented"))

    def test_metadata_is_checked_and_baseline_is_not_shared(self):
        memory = self.start("baseline")
        memory.observe_task(task(0, 100))
        with self.assertRaises(ValueError):
            memory.plan(plan())
        with self.assertRaises(ValueError):
            memory.write_round(dict(note(0), next_problem="error", artifact="T99-A0"), "M00")
        with self.assertRaises(ValueError):
            memory.write_round(dict(note(0), next_problem="error", score=0), "M00")
        memory.write_round(dict(note(0), next_problem="error"), "M00")
        with self.assertRaises(ValueError):
            memory.plan(plan("shared:invented"))
        self.assertEqual(memory.run.read(memory.latest)["result"]["score"], 100)
        memory.finish(dict(run_id="M-final", status="finished", trace=[]))
        self.assertFalse(memory.shared.snapshot()[1])

    def test_unscored_handoff_and_idempotent_note(self):
        memory = self.start("handoff")
        failed = task(0, None, error="Missing model.py")
        failed["evaluations"][0]["valid_primary_score"] = False
        failed["artifacts"].append({"id": "T00-A2", "files": {}})
        failed["handoff"] = {"artifact": "T00-A2"}
        memory.observe_task(failed)
        fields = note(0, artifact="T00-A2", action="repair")
        saved = memory.write_round(fields, "M00")
        self.assertEqual(memory.write_round(fields, "M00"), saved)
        self.assertEqual(sum(event == "memory_written" for event, _ in self.events), 1)
        latest = memory.run.read(memory.latest)
        self.assertEqual(latest["handoff_artifact"], "T00-A2")
        self.assertEqual(latest["result"]["artifact"], "T00-A0")
        self.assertIsNone(latest["result"]["score"])
        self.assertEqual(saved["next_operations"], ["plan_next"])
        self.assertRaisesRegex(ValueError, "repair", memory.plan, plan())
        self.assertRaisesRegex(ValueError, "Shared Task", memory.plan, dict(plan(), shared_memory_id="shared:missing"))
        decision = memory.plan(dict(plan(), action="repair", expected="unknown"))
        self.assertEqual(decision["round_memory_id"], saved["memory_id"])
        self.assertEqual(decision["memory_id"], saved["memory_id"])

    def test_failed_experiment_shares_only_diagnostics_at_next_start(self):
        failed = self.start("failed")
        concurrent = self.start("concurrent")
        record = task(0, None, error="Missing model.py")
        record["evaluations"][0]["valid_primary_score"] = False
        record["failure_report"] = dict(stage="T00", status="failed", operation="evaluate",
                                        message="Missing model.py", needs_repair=True)
        failed.observe_task(record)
        with self.assertRaises(ValueError):
            failed.plan({"strategy": "Create model.py"}, writer="M00")
        self.assertIsNotNone(failed.pending)
        failed.finish(None)
        self.assertFalse(concurrent.previous_failures)
        self.assertFalse(failed.shared.snapshot()[1])
        self.assertFalse(failed.shared.snapshot()[2])
        next_run = self.start("next")
        next_run.observe_task(task(0, 100))
        previous = next_run.context("meta", "M00")["previous_failures"]
        self.assertEqual(previous[0]["message"], "Missing model.py")
        self.assertNotIn("previous_failures", next_run.context("meta", "M01"))
        self.assertFalse(self.start("pinned", memory_snapshot=0).previous_failures)
        self.assertFalse(self.start("other_model", model="Qwen/Qwen3-8B").previous_failures)
        self.assertFalse(self.start("local", memory_mode="run").previous_failures)

    def test_repeated_failure_and_run_only(self):
        memory = self.start("local", memory_mode="run")
        self.step(memory, 0, 100)
        for index in (1, 2):
            response = self.step(memory, index, None, model="bad-model", parent="T00-A0",
                                 error="ValueError: wrong feature count")
        self.assertNotIn(SHARED_NAME, response)
        self.assertIn("reproducible_failure", response[RUN_NAME]["latest"]["flags"])
        self.assertFalse((self.root / "shared").exists())

    def test_unexpected_result_uses_earlier_independent_fits(self):
        memory = self.start("noise")
        self.step(memory, 0, 100, model="baseline")
        self.step(memory, 1, 101, model="baseline")
        response = self.step(memory, 2, 104)
        result = response[RUN_NAME]["latest"]["result"]
        self.assertIn("unexpected", result["flags"])
        self.assertEqual(result["hypothesis_status"], "contradicted")
        self.assertAlmostEqual(result["noise_pct"], 100 / 101)

    def test_conflicting_advice_requires_explanation(self):
        self.finish(self.start("positive"))
        memory = self.start("negative")
        self.step(memory, 0, 100)
        memory.observe_task(task(1, 115))
        outcome = memory.write_round(dict(note(1), next_problem=plan()["problem"]), "M01")
        candidate = outcome[SHARED_NAME]["matches"][0]
        with self.assertRaisesRegex(ValueError, "condition_differences"):
            memory.plan(plan(candidate["id"]))
        decision = memory.plan(dict(plan(candidate["id"]), condition_differences="Different feature response"))
        self.assertEqual(decision["memory_id"], candidate["id"])

    def test_shared_action_filter_and_read_only_mode(self):
        self.finish(self.start("first"))
        memory = self.start("eval", publish_memory=False)
        memory.observe_task(task(0, 100))
        outcome = memory.write_round(dict(note(0), next_problem=plan()["problem"],
                                          available_actions=["labels"]), "M00")
        self.assertEqual(outcome[SHARED_NAME]["matches"], [])
        with self.assertRaises(ValueError):
            memory.plan(plan())
        memory.finish(dict(status="finished", trace=[]))
        self.assertEqual(memory.shared.snapshot()[0], 1)

    def test_annotation_cost_and_combined_change(self):
        memory = self.start("combined")
        self.step(memory, 0, 100)
        meta = dict(task(0, 100), run_id="M00", trace=[
            dict(request={"op": "query_labels"}, response={"newly_annotated": 808, "query_id": 1})])
        memory.after_meta(meta, plan(), ["prompt.txt"])
        updated = task(1, 60)
        updated["evaluations"][0]["training_audit"].update(fitting_records=1265, authorized_training_sha256="more")
        memory.observe_task(updated)
        outcome = memory.write_round(dict(note(1, action="combined", selection="stratified"),
                                          next_problem=plan()["problem"]), "M01")
        current = outcome[RUN_NAME]["latest"]
        self.assertTrue(current["execution"]["combined"])
        self.assertEqual(current["execution"]["labels_added"], 808)
        self.assertEqual(current["decision"]["agent_changes"], ["prompt.txt"])
        self.assertEqual(current["result"]["train_size"], 1265)
        self.assertEqual(current["cost"]["input_tokens"], 150)
        memory.finish(dict(status="finished", trace=[]))
        self.evaluation.annotation_status = lambda: {"annotations_remaining": 807}
        second = self.start("low-budget")
        self.assertFalse(self.step(second, 0, 100)[SHARED_NAME]["matches"])


if __name__ == "__main__":
    unittest.main()
