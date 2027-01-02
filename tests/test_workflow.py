"""Run the actual scheduler, agent entry points and tools with offline fixtures."""
from contextlib import ExitStack, nullcontext
from io import StringIO
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_memory import note, plan, task
from benchmarks.naturebench_active.baseline import write_model
from benchmarks.naturebench_active.common import sha256
from benchmarks.naturebench_active.runtime import ActiveEvaluation
from rsi import harness, runtime
from rsi.api import Budget
from rsi.common import digest
from rsi.context import ToolResults
from rsi.history_view import json_bytes
from rsi.local_qwen import APIRequestError, LocalQwen, LocalQwenMemoryError
from rsi.recovery import MASK_ERROR, StageFailures
from rsi.store import hashes
from rsi.strategy import execution_evidence, model_diff, model_signatures

ROOT = Path(__file__).resolve().parents[1]


def agent_step(agent, state, context, response):
    """Load the trusted seed code in process. No generated code is run in this fixture."""
    paths = [str(agent.source), str(ROOT / "agent/shared"), *sys.path]
    modules = {k: v for k, v in sys.modules.items()
               if k not in ("tools", "protocol", "toolkit") and not k.startswith("toolkit.")}
    with patch.object(sys, "path", paths), patch.object(sys, "modules", modules):
        return runpy.run_path(str(agent.source / "entry.py"))["step"](state, context, response)


def io(operation, deadline, **args):
    if operation == "model_diff":
        return model_diff(**args)
    if operation == "write_model":
        return write_model(**args)
    if operation == "hashes":
        return hashes(Path(args["source"]))
    if operation in ("snapshot", "copy"):
        target = Path(args["target"])
        shutil.copytree(args["source"], target)
        return hashes(target)
    if operation == "artifact_signature":
        return {"signature": [], "reusable": False}
    raise AssertionError(operation)


class Evaluation:
    def __init__(self, directory):
        self.directory = directory
        self.task = "MAT_05"
        self.evaluation_phases = {}
        self.evidence = SimpleNamespace(problem=directory, manifest={"public_sha256": "data", "annotation_budget": 2785})
        self.source_hash = "scorer"
        self.state = SimpleNamespace(should_skip=False, total_paused=0, primary_table={"sunset_1": {"metric": "MSE_x1000"}},
                                     get_effective_elapsed=lambda: 1)
        self.wall_deadline = None

    def start(self):
        pass

    def close(self):
        pass

    def results(self):
        return {}

    def remaining(self):
        return 36000

    def wall_remaining(self):
        return 36000

    def annotation_status(self):
        return {"annotations_remaining": 2785, "protocol": "naturebench-active"}

    def prepare_baseline(self):
        return dict(training_records=457, validation_records=100, example_inputs={"input": {"constraints": []}})

    def submission_contract(self):
        return ActiveEvaluation.submission_contract(self)

    def validation_cohort(self, **kwargs):
        return {"samples": 100, "sha256": "val"}

    def evaluate(self, directory, timeout):
        index = int(directory.parents[1].name[1:])
        evaluation = task(index, 100 - index)["evaluations"][0]
        files = hashes(directory / "workspace")
        if "model.py" not in files:
            raise ValueError("Save self-contained model.py")
        evaluation.update(aggregate_improvement=1.0, benchmark_protocol="naturebench-active",
                          fitted_artifact={"files": files}, inference_verification={"source_files_sha256": digest(files)})
        return evaluation

    def selection_candidates(self, records):
        valid = {e["artifact"] for r in records for e in r["evaluations"] if e["valid_primary_score"]}
        candidates = {a["id"]: a for r in records for a in r["artifacts"] if a["id"] in valid}
        return candidates, {"eligible": len(candidates)}

    def select_submission(self, records, decision):
        candidates, report = self.selection_candidates(records)
        return candidates[decision["artifact"]], report


class FailedInitialFit(Evaluation):
    def evaluate(self, directory, timeout):
        if directory.parents[1].name == "T00" and directory.name == "0000":
            raise TypeError(MASK_ERROR)
        return super().evaluate(directory, timeout)


def write_predictor(value):
    lines = ["def fit(task, records):", f"    return {value}.0",
             "def predict(model, records):", "    return [{'target': model} for row in records]"]
    return json.dumps({"tool_name": "write_model", "tool_input": {"source_lines": lines}})


class Model:
    def __init__(self, budget, journal):
        self.budget = budget
        self.prompts = {}

    def complete(self, messages, kind, identity, remaining, **kwargs):
        self.budget.calls += 1
        stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
        prompts = self.prompts.setdefault(stage, [])
        prompts.append(messages)
        text = "\n".join(m["content"] for m in messages)
        if kind == "task":
            assert "run.py" not in text
            assert "read_model" in messages[0]["content"] and "write_model" in messages[0]["content"]
            for name in ("evaluate", "bash", "python"):
                assert f"'name': '{name}'" not in messages[0]["content"]
            assert "Bash runs with pipefail" not in messages[0]["content"]
            if stage == "T00":
                assert "model.py" in text and "fit(task, records)" in text and "predict(model, records)" in text
                assert "initial_evaluation" not in text and "T00-A0" not in text
                return json.dumps({"response": "Retained the demo baseline"})
            else:
                previous = f"T{int(stage[1:])-1:02d}"
                assert f"run:fixture:{previous}" in text and "add overlap" in text
                if len(prompts) == 1:
                    return write_predictor(int(stage[1:]))
            return json.dumps({"response": "Saved the requested edit"})
        if stage == "M-final":
            assert "finish_experiment.memory" in text
            assert "model_diff" in text
            for unrelated in ("write_run_memory", "plan_next", "annotation_status", "select_validation",
                              "query_labels", "final_submission", "fit(task, records)", "predict(model, records)"):
                assert unrelated not in messages[0]["content"], unrelated
            return json.dumps({"tool_name": "finish_experiment", "tool_input": {
                "artifact": "T00-A0", "reason": "Select the baseline for this test", "memory": note(39)}})
        if len(prompts) == 1:
            assert "'name': 'read_artifact'" in messages[0]["content"]
            assert "model_diff" in text
            if "Call plan_next directly" in text:
                return json.dumps({"tool_name": "plan_next", "tool_input": {
                    "strategy": "Repair the inherited baseline", "basis": "Task failure"}})
            assert "call write_run_memory" in text and "then call plan_next" in text
            assert "task_trace" in text and "host_evaluation" in text
            assert f'"score": {100 - int(stage[1:])}' in text
            assert "return a final response" not in text.lower()
            return json.dumps({"tool_name": "write_run_memory", "tool_input": {
                **note(int(stage[1:])), "next_problem": plan()["problem"]}})
        assert "Run Memory Bank" in text and "Shared Task Memory Bank" in text
        return json.dumps({"tool_name": "plan_next", "tool_input": plan()})


class WorkflowTests(unittest.TestCase):
    def test_meta_reads_artifact_and_cannot_claim_a_change_on_recheck(self):
        class Recheck(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "M00":
                    self.budget.calls += 1
                    turns = self.prompts.setdefault(stage, [])
                    turns.append(messages)
                    if len(turns) == 1:
                        assert "'name': 'read_artifact'" in messages[0]["content"]
                        return json.dumps({"tool_name": "read_artifact", "tool_input": {
                            "artifact": "T00-A0", "path": "model.py"}})
                    if len(turns) == 2:
                        assert "def features(records)" in messages[-2]["content"]
                        return json.dumps({"tool_name": "write_run_memory", "tool_input": note(0)})
                    return json.dumps({"tool_name": "plan_next", "tool_input": dict(plan(), action="validation")})
                if stage == "T01":
                    self.budget.calls += 1
                    return json.dumps({"response": "Added new features"})
                if stage == "M-final":
                    assert '"status": "unchanged"' in messages[1]["content"]
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, records, events = self.run_fixture(2, Recheck)
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual(records["T00"]["model_diff"]["status"], "unchanged")
        self.assertFalse(records["T00"]["execution"]["model_changed"])
        self.assertEqual(records["T01"]["note"]["adoption"], "no")
        self.assertEqual(records["T01"]["note"]["action"], "validation")
        self.assertNotIn("add overlap", records["T01"]["note"]["change"])
        self.assertNotIn("Added new features", records["T01"]["task_summary"])
        self.assertFalse(records["T01"]["verified_evidence"])
        self.assertTrue(any(e["event"] == "history_read" and e["request"]["op"] == "read_artifact" for e in events))

    def test_repeated_repairs_keep_the_original_strategy_and_reject_unchanged_code(self):
        class Retry(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage not in ("T01", "T02", "T03"):
                    return super().complete(messages, kind, identity, remaining, **kwargs)
                self.budget.calls += 1
                turns = self.prompts.setdefault(stage, [])
                turns.append(messages)
                if len(turns) == 1:
                    if stage != "T01":
                        assert '"original_action": "features"' in messages[1]["content"]
                        assert '"original_strategy": "add overlap"' in messages[1]["content"]
                    lines = (ROOT / "example/T00.py").read_text(encoding="utf-8").splitlines()
                    if stage == "T02":
                        lines.insert(0, "# Updated")
                    if stage == "T03":
                        lines.insert(lines.index("        F.append(f)"), "        f.append(n * rout)")
                    return json.dumps({"tool_name": "write_model", "tool_input": {"source_lines": lines}})
                return json.dumps({"response": "Applied the original feature plan"})

        result, records, events = self.run_fixture(4, Retry)
        self.assertEqual(result["incomplete_rounds"], ["T01", "T02"])
        self.assertEqual(result["recovered_rounds"], 1)
        self.assertEqual([e["verified"] for e in events if e["event"] == "repair_result"], [False, True])
        self.assertEqual([e["run_id"] for e in events if e["event"] == "evaluation"], ["T00", "T03"])
        self.assertEqual(records["T01"]["model_diff"]["status"], "unchanged")
        self.assertEqual(records["T02"]["model_diff"]["status"], "format_only")
        self.assertEqual(records["T02"]["note"]["adoption"], "no")
        self.assertEqual(records["T03"]["task_execution"]["original_parent"], "T00-A0")
        self.assertIn("+        f.append(n * rout)", records["T03"]["model_diff"]["patch"])

    def test_model_diff_has_a_bounded_preview(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "model.py"
            source.write_text("def features(records):\n    return " + repr("界" * 5000), encoding="utf-8")
            diff = model_diff(temp, None, None, "T01")
            self.assertTrue(diff["truncated"])
            self.assertLessEqual(json_bytes(diff["patch"]), 8192)
            self.assertEqual(diff["status"], "changed")

    def test_feature_repair_rejects_regressor_only_edits(self):
        source = (ROOT / "example/T00.py").read_text(encoding="utf-8")
        original = model_signatures(source)
        candidate = model_signatures(source.replace("max_depth=5", "max_depth=6"))
        result = execution_evidence("repair", original, candidate, required_action="features")
        self.assertTrue(result["model_changed"])
        self.assertFalse(result["strategy_executed"])
        self.assertIn("features function", result["error"])
        changed = model_signatures(source.replace("MAXREG = 5", "MAXREG = 6"))
        self.assertTrue(execution_evidence("repair", original, changed, required_action="features")["strategy_executed"])
        # A fitting fix can preserve a feature change already present in the failed candidate.
        corrected = model_signatures(source.replace("MAXREG = 5", "MAXREG = 6").replace("max_depth=5", "max_depth=6"))
        self.assertTrue(execution_evidence("repair", changed, corrected, required_action="features",
                                           original_parent=original)["strategy_executed"])

    def test_rejects_promise_and_cosmetic_rewrite_then_accepts_actual_change(self):
        class Attempts(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "T01":
                    self.budget.calls += 1
                    turns = self.prompts.setdefault(stage, [])
                    turns.append(messages)
                    if len(turns) == 1:
                        return json.dumps({"response": "I will edit this model later"})
                    if len(turns) == 2:
                        assert "Apply the Meta features strategy" in messages[-2]["content"]
                        source = (ROOT / "example/T00.py").read_text(encoding="utf-8")
                        lines = ["# Unchanged predictor", *[line for line in source.splitlines() if line.strip()]]
                        return json.dumps({"tool_name": "write_model", "tool_input": {"source_lines": lines}})
                    if len(turns) == 4:
                        assert "Formatting alone" in messages[-2]["content"]
                        return write_predictor(2)
                    return json.dumps({"response": "Completed"})
                reply = super().complete(messages, kind, identity, remaining, **kwargs)
                if stage == "M00" and len(self.prompts[stage]) == 2:
                    return json.dumps({"tool_name": "plan_next", "tool_input": dict(plan(), shared_memory_id=" ")})
                return reply

        result, records, events = self.run_fixture(2, Attempts)
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual(result["fallback_count"], 0)
        self.assertNotIn("shared_memory_id", records["T01"]["decision"])
        self.assertEqual(records["T01"]["result"]["artifact"], "T01-A0")
        self.assertEqual(records["T01"]["model_diff"]["parent_artifact"], "T00-A0")
        self.assertIn("+    return 2.0", records["T01"]["model_diff"]["patch"])
        self.assertTrue(records["T01"]["task_execution"]["model_changed"])
        self.assertEqual(sum(e.get("run_id") == "T01" and e["event"] == "evaluation" for e in events), 1)

    def test_label_request_reuses_model_and_runs_host_once(self):
        class RequestEvaluation(Evaluation):
            def evidence_dispatch(self, op, request, kind, run_id, remaining, tool_call):
                assert op == "request_labels"
                return {"status": "pending_meta_decision", "request_id": "request-1"}

        class Recheck(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "T01":
                    self.budget.calls += 1
                    turns = self.prompts.setdefault(stage, [])
                    turns.append(messages)
                    if len(turns) == 1:
                        return json.dumps({"tool_name": "request_labels", "tool_input": {"reason": "More data"}})
                    raise AssertionError("Task resumed after an accepted label request")
                reply = super().complete(messages, kind, identity, remaining, **kwargs)
                if stage == "M00" and len(self.prompts[stage]) == 2:
                    return json.dumps({"tool_name": "plan_next", "tool_input": dict(plan(), action="validation")})
                return reply

        result, records, events = self.run_fixture(3, Recheck, RequestEvaluation)
        self.assertEqual(result["incomplete_rounds"], [])
        self.assertEqual(result["reused_model_rounds"], ["T01"])
        self.assertFalse(records["T01"]["verified_evidence"])
        self.assertEqual(records["T01"]["model_diff"]["status"], "unchanged")
        self.assertEqual(records["T01"]["note"]["adoption"], "no")
        self.assertEqual(records["T01"]["note"]["change"], "No model or data change.")
        self.assertFalse(records["T01"]["execution"]["model_changed"])
        self.assertIsNone(records["T01"]["result"]["improvement_pct"])
        self.assertTrue(records["T01"]["task_execution"]["host_evaluation"])
        self.assertEqual(sum(e["event"] == "model_reused" for e in events), 1)
        self.assertEqual(records["T01"]["handoff_artifact"], "T01-A0")
        self.assertEqual(records["T01"]["evaluations"], 1)

    def test_label_and_combined_actions_require_actual_training_changes(self):
        base = dict(valid_primary_score=True, model_fingerprint="base", automatic=True,
                    training_audit={"authorized_training_sha256": "train"})
        augmented = dict(base, training_audit={"authorized_training_sha256": "train+Q"})
        self.assertFalse(execution_evidence("labels", base, base)["strategy_executed"])
        self.assertTrue(execution_evidence("labels", base, augmented)["strategy_executed"])
        self.assertFalse(execution_evidence("combined", base, augmented)["strategy_executed"])
        self.assertTrue(execution_evidence("combined", base, dict(augmented, model_fingerprint="new"))["strategy_executed"])
        self.assertFalse(execution_evidence("repair", augmented, base, required_action="combined",
                                            original_parent=base)["strategy_executed"])
        self.assertTrue(execution_evidence("repair", augmented, dict(augmented, model_fingerprint="new"),
                                           required_action="combined", original_parent=base)["strategy_executed"])

    def test_early_finish_cannot_replace_a_planned_edit(self):
        class Promise(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                if kind == "task":
                    self.budget.calls += 1
                    return json.dumps({"response": "I will follow the strategy later."})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, records, events = self.run_fixture(2, Promise)
        self.assertEqual(result["incomplete_rounds"], ["T01"])
        self.assertEqual(result["host_evaluation_rounds"], 1)
        self.assertEqual(result["valid_rounds"], 1)
        self.assertEqual(records["T01"]["evaluations"], 0)
        self.assertEqual(records["T01"]["note"]["adoption"], "no")
        self.assertEqual([e["artifact"] for e in events if e["event"] == "evaluation"], ["T00-A0"])

    def test_host_scores_only_the_final_t00_submission(self):
        class Rewrite(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "T00":
                    self.budget.calls += 1
                    turns = self.prompts.setdefault(stage, [])
                    turns.append(messages)
                    if len(turns) == 1:
                        assert "T00-A0" not in messages[1]["content"]
                        return json.dumps({"tool_name": "read_model", "tool_input": {}})
                    if len(turns) == 2:
                        assert "def fit(" in messages[-2]["content"]
                        return write_predictor(0)
                    if len(turns) == 3:
                        return write_predictor(9)
                    return json.dumps({"response": "Saved a replacement predictor"})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, records, events = self.run_fixture(2, Rewrite)
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual(result["memory"]["baseline"], "T00-A0")
        self.assertEqual(result["fallback_count"], 0)
        attempts = records["T00"]["attempts"]
        self.assertEqual(len(attempts), 1)
        self.assertEqual(records["T00"]["model_diff"]["parent_artifact"], "demo")
        self.assertIn("+    return 9.0", records["T00"]["model_diff"]["patch"])
        self.assertNotEqual(attempts[0]["model_hash"], sha256(ROOT / "example/T00.py"))
        self.assertEqual(records["T01"]["start"]["artifact"], "T00-A0")
        self.assertEqual(result["meta_selection"]["decision"]["artifact"], "T00-A0")
        scores = [e for e in events if e["event"] == "evaluation" and e["run_id"] == "T00"]
        self.assertEqual([e["baseline_source"] for e in scores], ["task_generated"])
        self.assertTrue(scores[0]["automatic"])
        self.assertGreater(events.index(scores[0]), max(i for i, e in enumerate(events)
                                                       if e["event"] == "agent_llm" and e["run_id"] == "T00"))
        self.assertEqual(records["T00"]["task_trace"][-1]["sha256"], attempts[0]["model_hash"])

    def test_task_cannot_run_model_and_worker_exit_keeps_baseline(self):
        class Interrupted(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "T00":
                    self.budget.calls += 1
                    if self.exit_worker:
                        raise APIRequestError("Local Qwen worker exited unexpectedly", retryable=True)
                    return json.dumps({"tool_name": self.tool, "tool_input": {}})
                if stage == "T01":
                    self.budget.calls += 1
                    if not self.prompts.get(stage):
                        self.prompts[stage] = [messages]
                        return write_predictor(1)
                    return json.dumps({"response": "Applied repair"})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        for tool in ("evaluate", "bash", "python", None):
            Interrupted.tool = tool
            Interrupted.exit_worker = tool is None
            with self.subTest(tool=tool), patch.object(
                    runtime, "bash", return_value={"returncode": 0, "stdout": ""}) as shell:
                result, records, events = self.run_fixture(2, Interrupted)
                self.assertEqual(result["incomplete_rounds"], ["T00"])
                self.assertEqual(result["recovered_rounds"], 1)
                self.assertEqual(shell.call_count, 0)
                self.assertEqual(records["T00"]["baseline_source"], "example_initial")
                self.assertEqual(records["T01"]["start"]["artifact"], "T00-A0")
                scores = [e for e in events if e["event"] == "evaluation" and e["run_id"] == "T00"]
                self.assertEqual([e["automatic"] for e in scores], [True])
                actions = [e["response"] for e in events if e["event"] == "agent_action" and e["run_id"] == "T00"]
                if tool:
                    self.assertIn("Unknown tool", actions[0]["error"])
                    self.assertIn("write_model", actions[1]["repair_instruction"])

    def test_qwen_oom_preserves_worker_and_accounts_for_input(self):
        with tempfile.TemporaryDirectory() as temp, patch("rsi.local_qwen.select_gpu", return_value=(0, "gpu")):
            worker = LocalQwen(temp)
            worker.journal = SimpleNamespace(add=lambda *args, **kwargs: None)
            worker.budget = Budget({"api_calls": None, "api_tokens": None}, worker.journal)
            reply = {"error": "cuda_out_of_memory", "prompt_tokens": 22000, "free_bytes": 1000}
            worker.process = SimpleNamespace(stdin=StringIO(), stdout=StringIO(json.dumps(reply) + "\n"),
                                             poll=lambda: None)
            with patch("rsi.local_qwen.request_deadline", return_value=nullcontext()):
                with self.assertRaises(LocalQwenMemoryError):
                    worker.complete([{"role": "user", "content": "test"}], "task", "v1", 120)
                self.assertEqual(worker.budget.prompt_tokens, 22000)
                self.assertEqual(worker.budget.completion_tokens, 0)
                self.assertIsNotNone(worker.process)
                with self.assertRaises(APIRequestError) as exited:
                    worker.complete([{"role": "user", "content": "test"}], "task", "v1", 120)
                self.assertTrue(exited.exception.retryable)

    def test_shorter_context_after_oom(self):
        class LargeHistory(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "T00":
                    self.budget.calls += 1
                    turns = self.prompts.setdefault(stage, [])
                    if len(turns) < 4:
                        turns.append(messages)
                        return json.dumps({"tool_name": "read_model", "tool_input": {"offset": len(turns)}})
                    size = sum(len(m["content"]) for m in messages)
                    if not hasattr(self, "failed_size"):
                        self.failed_size = size
                        raise LocalQwenMemoryError("CUDA out of memory", retryable=True)
                    if len(turns) == 4:
                        assert size < self.failed_size and any("history_archive" in m["content"] for m in messages)
                        turns.append(messages)
                        return json.dumps({"response": "Retained demo"})
                    return json.dumps({"response": "Complete"})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        replies = [dict(text=str(i) * 9000) for i in range(4)]
        with patch.object(runtime, "read_text", side_effect=replies):
            result, _, events = self.run_fixture(1, LargeHistory)
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual(sum(e["event"] == "local_qwen_history_reduced" for e in events), 1)

    def test_rejected_model_keeps_previous_source(self):
        with tempfile.TemporaryDirectory() as temp:
            lines = ["def fit(task, records):", "    return 1", "def predict(model, records):", "    return []"]
            write_model(temp, lines)
            target = Path(temp) / "model.py"
            before = target.read_bytes()
            for invalid in (lines[:2], ["def fit("], ["a\nb"], ["raise RuntimeError()", *lines[:2]]):
                with self.assertRaises(ValueError):
                    write_model(temp, invalid)
                self.assertEqual(target.read_bytes(), before)

    def test_mixed_errors_and_worker_restart(self):
        failures = StageFailures("meta")
        for i in range(4):
            self.assertIsNone(failures.observe("plan_next", {"error": f"Invalid argument {i}"}))
        self.assertIn("Five failures", failures.observe("write_run_memory", {"error": "Invalid note"}))

        with patch("rsi.local_qwen.select_gpu", return_value=(0, "gpu")):
            worker = LocalQwen(".")
        worker.info = {"revision": "fixture", "context_window": 65536}
        worker.journal = SimpleNamespace(add=lambda *args, **kwargs: None)
        with patch.object(worker, "_start") as start:
            worker.ensure_running(45)
            start.assert_called_once_with(45)
            with self.assertRaisesRegex(APIRequestError, "single restart"):
                worker.ensure_running(45)

    def test_fetch_data_spectrum_preview_and_exact_readback(self):
        label = {"wavelength_spectrum_x": list(range(600)), "wavelength_spectrum_y": [1.25] * 600}
        records = [dict(sample_id=str(i), split="D0", role="train", acquired=1,
                        inputs={"input": {"constraints": [{"radius": 20}]}, "description": "x" * 1800},
                        label=label)
                   for i in range(256)]
        page = dict(records=records, next_offset=263)
        request = dict(op="fetch_data", split="D0", offset=7)
        with tempfile.TemporaryDirectory() as temp:
            results = ToolResults(temp, "T00")
            display, metrics = results.publish(2, request, page)
            self.assertEqual((display["offset"], display["record_count"], display["next_offset"]), (7, 256, 263))
            self.assertEqual([row["sample_id"] for row in display["records"]], [str(i) for i in range(10)])
            sample = display["records"][0]
            self.assertEqual(sample["inputs"], records[0]["inputs"])
            self.assertEqual(sample["label_array_lengths"], dict.fromkeys(label, 600))
            self.assertNotIn("label", sample)
            self.assertNotIn("preview_json", display)
            self.assertGreater(json_bytes(display), 4 * 1024)
            self.assertLessEqual(json_bytes(display), 16 * 1024)
            self.assertIn("fetch_data_preview", metrics["display_changes"])
            call_id = display["_tool_result"]["call_id"]
            self.assertEqual(json.loads(Path(metrics["raw_record"]).read_text(encoding="utf-8"))["response"], page)
            self.assertIn("1.25", results.read({"call_id": call_id})["text"])

    def test_fetch_data_unlabeled_and_empty_pages(self):
        with tempfile.TemporaryDirectory() as temp:
            results = ToolResults(temp, "M00", policy={"tool_display_bytes": 1024})
            request = dict(op="fetch_data", split="Q", offset=8)
            row = dict(sample_id="q8", split="Q", acquired=0, inputs={"large": "x" * 500}, label=None)
            rows = [row, dict(row, sample_id="q9")]
            display, _ = results.publish(1, request, dict(records=rows, next_offset=10))
            self.assertLessEqual(json_bytes(display), 1024)
            self.assertEqual([item["sample_id"] for item in display["records"]], ["q8", "q9"])
            for item in display["records"]:
                self.assertFalse(item["label_available"])
                self.assertNotIn("label_array_lengths", item)
            empty, _ = results.publish(2, dict(request, offset=10), dict(records=[], next_offset=10))
            self.assertEqual((empty["records"], empty["record_count"], empty["next_offset"]), ([], 0, 10))

    def run_fixture(self, rounds, model=Model, evaluation=Evaluation, **options):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            directory = root / "fixture"
            config = dict(data_agent=False, mode="fixed", model="deepseek-flash", python=sys.executable, data_root=str(root),
                          memory_root=str(root / "memory"), budget=dict(solve_seconds=36000, wall_seconds=36000,
                          api_calls=None, api_tokens=None), sandbox_resources={}, naturebench_active=True)
            config.update(rounds=rounds, reuse_artifacts=True)
            config.update(options)
            stack.enter_context(patch.object(harness, "create_evaluation", return_value=evaluation(directory)))
            stack.enter_context(patch.object(harness, "infrastructure", return_value={}))
            stack.enter_context(patch.object(runtime, "run_io", io))
            stack.enter_context(patch.object(runtime, "publish_history", return_value={}))
            stack.enter_context(patch.object(runtime.ProcessAgent, "step", agent_step))
            stack.enter_context(patch.object(runtime, "Sandbox", return_value=SimpleNamespace()))
            stack.enter_context(patch("rsi.development.Sandbox", return_value=SimpleNamespace()))
            stack.enter_context(patch("rsi.store.Store.archive_task_source", return_value=None))
            stack.enter_context(patch("rsi.store.seal"))
            stack.enter_context(patch("rsi.development.seal"))
            stack.enter_context(patch.object(harness, "token_report"))
            stack.enter_context(patch("rsi.store.Store.artifact", lambda store, identity, deadline=None:
                                      next(a for record in store.records() for a in record["artifacts"]
                                           if a["id"] == identity)))
            result = harness.run_task(config, "MAT_05", directory, client_factory=model, verify=False)
            records = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                       for p in (directory / "memory_records").glob("T*.json")}
            events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            return result, records, events

    def test_p0_baseline_and_repeated_noop_across_reads(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class Same(RoutedModel):
            plans = [("model", ["task"])]

            def complete(self, messages, kind, *args, **kwargs):
                if kind == "task":
                    self.budget.calls += 1
                    if len(self.prompts.setdefault("task", [])) == 1:
                        self.prompts["task"].append(messages)
                        return json.dumps(dict(tool_name="read_model", tool_input={}))
                    self.prompts["task"].append(messages)
                    return json.dumps(dict(tool_name="replace_model_code", tool_input=dict(old="fit", new="fit")))
                reply = json.loads(super().complete(messages, kind, *args, **kwargs))
                if reply.get("tool_name") == "write_run_memory":
                    reply["tool_input"]["action"] = "baseline"
                return json.dumps(reply)

        result, records, _ = self.run_fixture(2, Same, PoolEvaluation, data_agent=True)
        self.assertEqual(records["T00"]["note"]["action"], "baseline")
        trace = records["T01"]["task_trace"]
        self.assertEqual(len(trace), 3, str(trace)[:500])
        self.assertIn("identical", trace[-1]["error"])
        self.assertFalse(records["T01"]["task_execution"]["strategy_executed"])
        self.assertEqual(result["meta_selection"]["decision"]["source"], "only_eligible")
        self.assertEqual(result["meta_selection"]["api_usage"]["calls"], 0)
        self.assertIsNone(result["memory"]["pending_round"])
        self.assertEqual(result["fallback_count"], 0)

    def test_p0_bad_final_choice(self):
        from test_data_agent import RoutedModel, PoolEvaluation
        prompts = []

        class BadFinal(RoutedModel):
            def complete(self, messages, kind, *args, **kwargs):
                if json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"] == "M-final":
                    prompts.append(str(messages))
                    self.budget.calls += 1
                    return json.dumps(dict(tool_name="select_final_artifact",
                                           tool_input=dict(artifact="T09-A0", reason="invalid")))
                return super().complete(messages, kind, *args, **kwargs)

        result, records, _ = self.run_fixture(2, BadFinal, PoolEvaluation, data_agent=True)
        for key in ("eligible_models", "T00-A0", "T01-A0", "mse_x1000"):
            self.assertIn(key, prompts[0])
        selection = result["meta_selection"]
        self.assertEqual(selection["review_status"], "retry_limit")
        self.assertEqual(selection["api_usage"]["calls"], 2)
        self.assertEqual(selection["decision"]["source"], "host_fallback")
        self.assertEqual(selection["decision"]["artifact"], "T01-A0")
        self.assertEqual(selection["decision"]["mse_x1000"], 99)
        self.assertIsNone(result["memory"]["pending_round"])
        self.assertEqual(result["fallback_count"], 1)

        class DifferentCohort(PoolEvaluation):
            def evaluate(self, directory, timeout):
                result = super().evaluate(directory, timeout)
                if directory.parents[1].name == "T01":
                    result["validation_cohort"] = dict(samples=100, sha256="other")
                return result

        result, _, _ = self.run_fixture(2, BadFinal, DifferentCohort, data_agent=True)
        self.assertEqual(result["meta_selection"]["decision"]["artifact"], "T00-A0")

    def test_p0_failed_planning_routes_concrete_experiment(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class BadPlan(RoutedModel):
            def complete(self, messages, kind, *args, **kwargs):
                reply = json.loads(super().complete(messages, kind, *args, **kwargs))
                if reply.get("tool_name") == "plan_next":
                    reply["tool_input"]["action"] = "baseline"
                return json.dumps(reply)

        result, records, _ = self.run_fixture(2, BadPlan, PoolEvaluation, data_agent=True)
        decision = records["T01"]["decision"]
        self.assertEqual(decision["source"], "host_fallback")
        self.assertEqual(decision["agents"], ["data"])
        self.assertIn("Yb-Er", decision["strategy"])
        self.assertEqual(decision["label_budget"], 0)

    def test_research_rollback_and_memory_conflicts(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class Worse(PoolEvaluation):
            def evaluate(self, directory, timeout):
                result = super().evaluate(directory, timeout)
                result["raw_scores"]["sunset_1"]["MSE_x1000"] = 100 if directory.parents[1].name == "T00" else 102
                return result

        class Regress(RoutedModel):
            def complete(self, messages, kind, *args, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage in ("M00", "D01", "M-final"):
                    return super().complete(messages, kind, *args, **kwargs)
                self.budget.calls += 1
                if kind == "task":
                    return json.dumps(dict(tool_name="replace_model_code",
                                           tool_input=dict(old="F.append", new="G.append")))
                if stage == "M04":
                    if stage not in self.prompts:
                        self.prompts[stage] = []
                        return json.dumps(dict(tool_name="write_run_memory", tool_input=note(4)))
                    return json.dumps(dict(tool_name="plan_next", tool_input=dict(
                        plan(), agents=["task"], action="model", strategy="Increase the tree count",
                        sampling_rationale="Keep samples fixed to isolate the new parameter")))
                if stage == "M01":
                    if stage not in self.prompts:
                        self.prompts[stage] = []
                        return json.dumps(dict(tool_name="write_run_memory", tool_input=note(
                            1, finding="MSE decreased slightly", change="stratified sampling")))
                    return json.dumps(dict(tool_name="plan_next", tool_input=dict(
                        plan(), agents=["task"], action="model", strategy="Increase tree depth")))
                return json.dumps(dict(tool_name="plan_next", tool_input=dict(
                    strategy="Edit the predictor section", basis="target was in the wrong section")))

        result, records, events = self.run_fixture(6, Regress, Worse, data_agent=True)
        self.assertEqual(result["latest_valid_artifact"], "T01-A0")
        self.assertEqual(result["best_valid_artifact"], "T00-A0")
        rollback = next(e for e in events if e["event"] == "strategy_rollback")
        self.assertEqual(rollback["artifact"], "T00-A0")
        self.assertEqual(records["T05"]["start"]["artifact"], "T00-A0")
        row = records["T01"]
        self.assertTrue(row["needs_review"])
        self.assertFalse(row["verified_evidence"])
        self.assertEqual(row["score_card"]["direction"], "regression")
        self.assertIn("wrong_score_direction", row["evidence_issues"])
        self.assertIn("no_confirmed_sampling", row["evidence_issues"])
        self.assertIn("WRONG_CODE_SECTION", records["T02"]["task_trace"][0]["error"])

    def test_research_predictor_rewrite_and_parent_choice(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class Rewrite(RoutedModel):
            def complete(self, messages, kind, *args, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "T02":
                    self.budget.calls += 1
                    ops = self.prompts.setdefault(stage, [])
                    ops.append(messages)
                    if len(ops) <= 3:
                        return json.dumps(dict(tool_name=["read_full_model", "read_model_interface", "read_predictor"][len(ops)-1],
                                               tool_input={}))
                    source = (ROOT / "example/T00.py").read_text(encoding="utf8")
                    source = source[source.index("def fit("):].replace("max_depth=5", "max_depth=6")
                    return json.dumps(dict(tool_name="rewrite_model", tool_input=dict(source=source)))
                reply = json.loads(super().complete(messages, kind, *args, **kwargs))
                if stage == "M01" and reply.get("tool_name") == "plan_next":
                    reply["tool_input"].update(parent_artifact="T00-A0", basis="Isolate depth from feature changes")
                return json.dumps(reply)

        result, records, events = self.run_fixture(3, Rewrite, PoolEvaluation, data_agent=True)
        self.assertEqual(result["completed_task_runs"], 3, result.get("error"))
        self.assertEqual(records["T02"]["start"]["artifact"], "T00-A0")
        responses = [e["response"] for e in events if e["event"] == "agent_action" and e["run_id"] == "T02"]
        self.assertIn("def features", responses[0]["text"])
        self.assertTrue(responses[1]["automatic_feature_integration"])
        self.assertNotIn("def features", responses[2]["text"])
        self.assertIn("def fit", responses[2]["text"])
        self.assertEqual(responses[3]["handoff"], "automatic")

    def test_data_task_and_joint_rounds(self):
        from test_data_agent import RoutedModel, PoolEvaluation
        result, records, events = self.run_fixture(5, RoutedModel, PoolEvaluation, data_agent=True)
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual(result["completed_task_runs"], 5, str([(e.get("run_id"), e.get("response"))
            for e in events if e["event"] == "agent_action" and e["response"].get("error")])[:1500])
        self.assertEqual([e["run_id"] for e in events if e["event"] == "evaluation"],
                         ["T00", "T01", "T02", "T03", "T04"])
        calls = {e["run_id"] for e in events if e["event"] == "agent_llm"}
        self.assertEqual({s for s in calls if s.startswith(("D", "T"))}, {"D01", "T02", "D03", "T03", "D04"})
        for i, flags in enumerate([(False, False), (True, False), (False, True), (True, True), (False, False)]):
            data = records[f"T{i:02d}"]["data_execution"]
            self.assertEqual((data["pipeline_changed"], data["predictor_changed"]), flags)
        self.assertEqual(records["T04"]["execution"]["labels_added"], 2)
        self.assertTrue(records["T04"]["task_execution"]["training_changed"])
        self.assertEqual(records["T03"]["cost"]["calls"], 2)
        self.assertEqual([e["run_id"] for e in events if e["event"] == "automatic_handoff"],
                         ["D01", "T02", "D03", "T03", "D04"])
        self.assertEqual(records["T01"]["data_execution"]["successful_writes"], 1)

    def test_combined_data_handoff_waits_for_both_operations(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class Combined(RoutedModel):
            plans = [("combined", ["data"])]
            purchase_first = False

            def complete(self, messages, kind, identity, remaining, **kwargs):
                if kind == "data":
                    history = self.prompts.setdefault("D01", [])
                    history.append(messages)
                    self.budget.calls += 1
                    assert len(history) <= 2
                    if self.purchase_first == (len(history) == 1):
                        name, args = "select_samples", dict(method="random", count=2, reason="coverage")
                    else:
                        name, args = "replace_pipeline_code", dict(old="F.append(f)", new="F.append(f + [rout])")
                    return json.dumps({"tool_name": name, "tool_input": args})
                reply = json.loads(super().complete(messages, kind, identity, remaining, **kwargs))
                if reply.get("tool_name") == "plan_next":
                    reply["tool_input"]["label_budget"] = 2
                return json.dumps(reply)

        for first in (True, False):
            with self.subTest(purchase_first=first):
                Combined.purchase_first = first
                result, records, events = self.run_fixture(2, Combined, PoolEvaluation, data_agent=True)
                self.assertEqual(result["completed_task_runs"], 2)
                self.assertTrue(records["T01"]["execution"]["combined"])
                self.assertEqual(records["T01"]["cost"]["calls"], 2)
                self.assertEqual(sum(e["event"] == "automatic_handoff" for e in events), 1)

    def test_task_format_only_edit_does_not_trigger_handoff(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class FormatFirst(RoutedModel):
            plans = [("model", ["task"])]

            def complete(self, messages, kind, identity, remaining, **kwargs):
                if kind == "task":
                    history = self.prompts.setdefault("T01", [])
                    history.append(messages)
                    self.budget.calls += 1
                    new = "n_estimators = 600" if len(history) == 1 else "n_estimators=650"
                    old = "n_estimators=600"
                    return json.dumps({"tool_name": "replace_model_code", "tool_input": dict(old=old, new=new)})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, records, events = self.run_fixture(2, FormatFirst, PoolEvaluation, data_agent=True)
        self.assertEqual(result["completed_task_runs"], 2)
        self.assertEqual(records["T01"]["cost"]["calls"], 2)
        self.assertEqual(sum(e["event"] == "automatic_handoff" for e in events), 1)
        self.assertIn("Formatting alone", records["T01"]["task_trace"][0]["error"])

    def test_repair_cap_rolls_back_and_replans(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class FailedFits(PoolEvaluation):
            def evaluate(self, directory, timeout):
                if directory.parents[1].name in ("T01", "T02", "T03"):
                    raise ValueError("synthetic fit failure")
                # The failed snapshots added features. None should survive the rollback.
                source = (directory / "workspace/model.py").read_text()
                assert "F.append(f)" in source
                return super().evaluate(directory, timeout)

        class Replan(RoutedModel):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage in ("M00", "M-final"):
                    return super().complete(messages, kind, identity, remaining, **kwargs)
                self.budget.calls += 1
                index = int(stage[1:])
                if kind == "data":
                    old = "F.append(f)" if index == 1 else f"F.append(f + [{index-1}])"
                    name, args = "replace_pipeline_code", dict(old=old, new=f"F.append(f + [{index}])")
                elif kind == "task":
                    name, args = "replace_model_code", dict(old="n_estimators=600", new="n_estimators=605")
                elif stage in ("M01", "M02"):
                    name, args = "plan_next", dict(strategy="Fix feature code", basis="failed fit")
                else:
                    assert "rollback_artifact" in messages[1]["content"]
                    assert "synthetic fit failure" in messages[1]["content"]
                    turns = self.prompts.setdefault(stage, [])
                    turns.append(messages)
                    if len(turns) == 1:
                        name, args = "write_run_memory", note(index)
                    elif len(turns) == 2:
                        name, args = "plan_next", dict(plan(), agents=["data"])
                    else:
                        name, args = "plan_next", dict(plan(), action="model", agents=["task"],
                                                       strategy="Increase GBR tree count")
                return json.dumps({"tool_name": name, "tool_input": args})

        result, records, events = self.run_fixture(5, Replan, FailedFits, data_agent=True)
        self.assertEqual(result["incomplete_rounds"], ["T01", "T02", "T03"], result.get("error"))
        self.assertEqual(result["exhausted_strategies"], ["T03"])
        self.assertEqual([e["attempt"] for e in events if e["event"] == "repair_planned"], [1, 2])
        self.assertTrue(any("exhausted its repairs" in str(e.get("response")) for e in events))
        self.assertEqual(records["T04"]["start"]["artifact"], "T00-A0")
        self.assertEqual(records["T04"]["decision"]["action"], "model")
        self.assertFalse(records["T03"]["verified_evidence"])
        self.assertEqual(records["T03"]["failure_report"]["failure_type"], "evaluation")

    def test_data_partial_edit_and_cause_visible_to_meta(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class Partial(RoutedModel):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "D01":
                    self.budget.calls += 1
                    old = "100.0 + max(I, 0.0)" if not self.prompts.get(stage) else "ABSENT"
                    self.prompts[stage] = [messages]
                    return json.dumps({"tool_name": "replace_pipeline_code", "tool_input":
                                       dict(old=old, new="100.0 + max(I, 0)")})
                if stage == "M01":
                    self.budget.calls += 1
                    assert "old must match exactly once" in messages[1]["content"]
                    assert "100.0 + max(I, 0)" in messages[1]["content"]
                    return json.dumps({"tool_name": "plan_next", "tool_input": {
                        "strategy": "Append radius", "basis": "Wrong block"}})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, records, events = self.run_fixture(3, Partial, PoolEvaluation, data_agent=True)
        self.assertEqual(result["incomplete_rounds"], ["T01"])
        self.assertEqual(result["fallback_count"], 0)
        record = records["T01"]
        self.assertTrue(record["data_execution"]["pipeline_changed"])
        self.assertEqual(record["data_execution"]["model_diff"]["status"], "changed")
        self.assertEqual(record["failure_report"]["operation"], "replace_pipeline_code")
        self.assertIn("old must match", record["note"]["finding"])
        self.assertEqual(result["recovered_rounds"], 1)

    def test_data_repair_and_budget(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class RepairData(RoutedModel):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "D01":
                    self.budget.calls += 1
                    return json.dumps({"response": "No edit"})
                if stage == "M01":
                    self.budget.calls += 1
                    return json.dumps({"tool_name": "plan_next", "tool_input": {
                        "strategy": "Append the radial descriptor", "basis": "feature edit missing"}})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, records, events = self.run_fixture(3, RepairData, PoolEvaluation, data_agent=True)
        self.assertEqual(result["incomplete_rounds"], ["T01"])
        self.assertEqual(records["T01"]["data_execution"]["status"], "retry_limit")
        self.assertEqual(records["T02"]["task_execution"]["required_action"], "features")
        self.assertEqual([e["run_id"] for e in events if e["event"] == "evaluation"], ["T00", "T02"])

    def test_routing_without_memory(self):
        from test_data_agent import RoutedModel, PoolEvaluation

        class Direct(RoutedModel):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if kind == "meta":
                    self.budget.calls += 1
                    if stage == "M-final":
                        return json.dumps({"tool_name": "finish_experiment", "tool_input": {
                            "artifact": "T01-A0", "reason": "verified improvement"}})
                    return json.dumps({"tool_name": "plan_next", "tool_input": dict(plan(), agents=["data"])})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, _, events = self.run_fixture(2, Direct, PoolEvaluation, data_agent=True, memory_mode="off")
        self.assertEqual(result["completed_task_runs"], 2, result.get("error"))
        self.assertIn("D01", [e["run_id"] for e in events if e["event"] == "agent_llm"])

    def test_failed_round_repair_and_continuation(self):
        class BrokenFit(Evaluation):
            def evaluate(self, directory, timeout):
                if directory.parents[1].name == "T01":
                    raise TypeError(MASK_ERROR)
                return super().evaluate(directory, timeout)

        class Repair(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                text = "\n".join(m["content"] for m in messages)
                if stage == "M01":
                    self.budget.calls += 1
                    assert MASK_ERROR in text and "failure_report" in text
                    return json.dumps({"tool_name": "plan_next", "tool_input": {
                        "strategy": "Convert ys to a NumPy array", "basis": "List indexed by a mask"}})
                if stage == "T02":
                    self.budget.calls += 1
                    assert "Convert ys to a NumPy array" in text and "run:fixture:T01" in text
                    if not self.prompts.get(stage):
                        self.prompts[stage] = [messages]
                        return write_predictor(2)
                    return json.dumps({"response": "Saved corrected model"})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, records, events = self.run_fixture(3, Repair, BrokenFit)
        self.assertEqual(result["research_status"], "completed", result.get("error"))
        self.assertEqual(result["incomplete_rounds"], ["T01"])
        self.assertEqual(result["recovered_rounds"], 1)
        self.assertEqual(result["valid_rounds"], 2)
        self.assertIsNone(records["T01"]["result"]["score"])
        self.assertEqual(records["T01"]["note_source"], "host_evidence")
        self.assertEqual(records["T02"]["decision"]["action"], "repair")
        self.assertEqual(records["T02"]["task_execution"]["required_action"], "features")
        self.assertEqual(records["T02"]["task_execution"]["original_parent"], "T00-A0")
        self.assertEqual(records["T02"]["start"]["artifact"], "T01-A0")
        self.assertTrue(records["T01"]["task_execution"]["strategy_executed"])
        self.assertFalse(records["T01"]["task_execution"]["host_evaluation"])
        self.assertEqual(records["T01"]["evaluations"], 1)
        self.assertEqual(result["failure_records"][0]["repair"]["source"], "meta")
        self.assertEqual(sum(e["event"] == "repair_result" for e in events), 1)

    def test_task_limit_and_meta_crash_preserve_repair(self):
        class Loop(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "T01":
                    self.budget.calls += 1
                    return json.dumps({"tool_name": "get_time", "tool_input": {}})
                if stage == "T02":
                    self.budget.calls += 1
                    assert "repair_plan" in messages[1]["content"]
                    if not self.prompts.get(stage):
                        self.prompts[stage] = [messages]
                        return write_predictor(2)
                    return json.dumps({"response": "Saved repair"})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        step = agent_step

        def crash(agent, state, context, response):
            if context.get("session_info", {}).get("run_id") == "M01":
                raise runtime.AgentProcessFailed("Meta process failed")
            return step(agent, state, context, response)

        with patch.object(sys.modules[__name__], "agent_step", crash):
            result, records, events = self.run_fixture(3, Loop)
        self.assertEqual(result["attempted_task_runs"], 3)
        self.assertEqual(result["incomplete_rounds"], ["T01"])
        self.assertEqual(records["T02"]["decision"]["source"], "host_fallback")
        self.assertEqual(records["T02"]["decision"]["action"], "repair")
        self.assertEqual(sum(e.get("run_id") == "T01" and e["event"] == "agent_llm" for e in events), 40)

    def test_full_schedule(self):
        result, records, events = self.run_fixture(40)
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual(result["completed_task_runs"], 40)
        self.assertEqual(result["host_evaluation_rounds"], 40)
        self.assertEqual(sum(e["event"] == "evaluation" for e in events), 40)
        self.assertEqual(result["reused_model_rounds"], [])
        self.assertEqual(result["autonomous_rounds"], 40)
        self.assertEqual(result["fallback_count"], 0)
        self.assertEqual(result["memory"]["published_version"], 1)
        self.assertIsNone(result["memory"]["pending_round"])
        self.assertEqual(len(records), 40)
        self.assertEqual(records["T39"]["decision"]["stage"], "M38")
        self.assertEqual(records["T39"]["result"]["artifact"], "T39-A0")
        self.assertEqual(result["meta_selection"]["decision"]["artifact"], "T00-A0")
        writes = [e for e in events if e["event"] == "memory_written"]
        self.assertEqual(len(writes), 40)
        self.assertEqual(writes[-1]["writer"], "M-final")
        self.assertEqual(sum(e["event"] == "memory_published" for e in events), 1)

    def test_failed_model_and_repeated_planning_recover(self):
        class StuckModel(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "T00":
                    self.budget.calls += 1
                    return '{"tool_name":"bash","tool_input":{"command":"first\nsecond"}}'
                if stage == "M00":
                    self.budget.calls += 1
                    return json.dumps({"tool_name": "plan_next", "tool_input": plan("T00-A2")})
                if stage == "T01":
                    self.budget.calls += 1
                    assert "run:fixture:T00" in messages[1]["content"]
                    assert "Inspect the failure report" in messages[1]["content"]
                    if not self.prompts.get(stage):
                        self.prompts[stage] = [messages]
                        return write_predictor(1)
                    return json.dumps({"response": "Saved repair"})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, records, events = self.run_fixture(3, StuckModel)
        self.assertEqual(result["incomplete_rounds"], ["T00"])
        self.assertEqual(result["valid_rounds"], 3)
        self.assertEqual(result["autonomous_rounds"], 1)
        self.assertEqual(result["fallback_count"], 2)
        self.assertEqual(records["T00"]["baseline_source"], "example_initial")
        self.assertEqual(records["T01"]["decision"]["round_memory_id"], records["T00"]["id"])
        self.assertEqual(records["T00"]["note_source"], "host_fallback")
        errors = [e["response"] for e in events if e["event"] == "agent_action" and e["run_id"] == "M00"
                  and e["response"].get("error")]
        self.assertEqual(len(errors), 3)
        self.assertIn("shared_memory_id", errors[-2]["repair_instruction"])

    def test_meta_receives_host_feedback_without_memory(self):
        class NoMemory(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "M00":
                    self.budget.calls += 1
                    text = messages[1]["content"]
                    assert "task_feedback" in text and "T00-A0" in text and "MSE_x1000" in text
                    return json.dumps({"response": "Use a different predictor"})
                if stage == "T01":
                    self.budget.calls += 1
                    if not self.prompts.get(stage):
                        assert "Use a different predictor" in messages[1]["content"]
                        self.prompts[stage] = [messages]
                        return write_predictor(1)
                    return json.dumps({"response": "Changed the predictor"})
                if stage == "M-final":
                    self.budget.calls += 1
                    return json.dumps({"tool_name": "finish_experiment", "tool_input": {
                        "artifact": "T01-A0", "reason": "Lower validation error"}})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        result, _, events = self.run_fixture(2, NoMemory, memory_mode="off")
        self.assertEqual(result["status"], "completed", result.get("error"))
        self.assertEqual(result["host_evaluation_rounds"], 2)
        self.assertEqual(sum(e["event"] == "evaluation" for e in events), 2)

    def test_no_candidate_skips_final_model_call(self):
        result, records, events = self.run_fixture(1, Model, FailedInitialFit)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["fallback_count"], 0)
        self.assertEqual(records["T00"]["evaluations"], 1)
        self.assertEqual(result["valid_rounds"], 0)
        self.assertEqual(result["meta_selection"]["status"], "no_submission")
        self.assertEqual(result["meta_selection"]["api_usage"]["calls"], 0)
        self.assertIsNone(records["T00"]["result"]["score"])
        self.assertEqual(records["T00"]["note"]["action"], "repair")
        self.assertFalse(any(e.get("run_id") == "M-final" and e["event"] == "agent_llm" for e in events))

    def test_meta_limits_preserve_scored_model(self):
        class Loop(Model):
            def complete(self, messages, kind, identity, remaining, **kwargs):
                stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
                if stage == "M00":
                    self.budget.calls += 1
                    return json.dumps({"tool_name": "get_time", "tool_input": {}})
                if stage == "T01":
                    self.budget.calls += 1
                    turns = self.prompts.setdefault(stage, [])
                    turns.append(messages)
                    if len(turns) == 1:
                        return write_predictor(1)
                    return json.dumps({"response": "Saved improvement"})
                return super().complete(messages, kind, identity, remaining, **kwargs)

        # Less than one second triggers the scheduler's startup deadline before a checkout exists.
        for seconds, calls in ((0.1, 0), (300, 30)):
            with self.subTest(seconds=seconds), patch.object(runtime, "META_STAGE_SECONDS", seconds):
                result, records, events = self.run_fixture(2, Loop)
                self.assertEqual(result["status"], "completed", result.get("error"))
                self.assertEqual(result["fallback_count"], 1)
                self.assertEqual(records["T01"]["start"]["artifact"], "T00-A0")
                self.assertEqual(sum(e.get("run_id") == "M00" and e["event"] == "agent_llm"
                                     for e in events), calls)


if __name__ == "__main__":
    unittest.main()
