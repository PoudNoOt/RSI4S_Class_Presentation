"""Run the actual scheduler, agent entry points and tools with offline fixtures."""
from contextlib import ExitStack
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
from benchmarks.naturebench_active.runtime import ActiveEvaluation
from rsi import harness, runtime
from rsi.common import digest
from rsi.context import ToolResults
from rsi.history_view import json_bytes
from rsi.store import hashes

ROOT = Path(__file__).resolve().parents[1]


def agent_step(agent, state, context, response):
    """Load the trusted seed code in process. No generated code is run in this fixture."""
    paths = [str(agent.source), str(ROOT / "agent/shared"), *sys.path]
    modules = {k: v for k, v in sys.modules.items()
               if k not in ("tools", "protocol", "toolkit") and not k.startswith("toolkit.")}
    with patch.object(sys, "path", paths), patch.object(sys, "modules", modules):
        return runpy.run_path(str(agent.source / "entry.py"))["step"](state, context, response)


def io(operation, deadline, **args):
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

    def submission_contract(self):
        return ActiveEvaluation.submission_contract(self)

    def validation_cohort(self, **kwargs):
        return {"samples": 100, "sha256": "val"}

    def evaluate(self, directory, timeout):
        index = int(directory.parents[1].name[1:])
        evaluation = task(index, 100 - index)["evaluations"][0]
        files = hashes(directory / "workspace")
        evaluation.update(aggregate_improvement=1.0, benchmark_protocol="naturebench-active",
                          fitted_artifact={"files": files}, inference_verification={"source_files_sha256": digest(files)})
        return evaluation

    def selection_candidates(self, records):
        candidates = {a["id"]: a for r in records for a in r["artifacts"]}
        return candidates, {"eligible": len(candidates)}

    def select_submission(self, records, decision):
        candidates, report = self.selection_candidates(records)
        return candidates[decision["artifact"]], report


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
            if stage == "T00":
                assert "model.py" in text and "fit(task, records)" in text and "predict(model, records)" in text
                assert "Call evaluate" in text
            if stage != "T00":
                previous = f"T{int(stage[1:])-1:02d}"
                assert f"run:fixture:{previous}" in text and "add overlap" in text
            return json.dumps({"response": "Completed the requested experiment"})
        if stage == "M-final":
            assert "finish_experiment.memory" in text
            for unrelated in ("write_run_memory", "plan_next", "annotation_status", "select_validation",
                              "query_labels", "final_submission", "fit(task, records)", "predict(model, records)"):
                assert unrelated not in text, unrelated
            return json.dumps({"tool_name": "finish_experiment", "tool_input": {
                "artifact": "T00-A0", "reason": "Select the baseline for this test", "memory": note(39)}})
        if len(prompts) == 1:
            assert "call write_run_memory" in text and "then call plan_next" in text
            assert "return a final response" not in text.lower()
            return json.dumps({"tool_name": "write_run_memory", "tool_input": {
                **note(int(stage[1:])), "next_problem": plan()["problem"]}})
        assert "Run Memory Bank" in text and "Shared Task Memory Bank" in text
        return json.dumps({"tool_name": "plan_next", "tool_input": plan()})


class WorkflowTests(unittest.TestCase):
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

    def test_full_schedule(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            directory = root / "fixture"
            config = dict(mode="fixed", model="deepseek-flash", python=sys.executable, data_root=str(root),
                          memory_root=str(root / "memory"), budget=dict(solve_seconds=36000, wall_seconds=36000,
                          api_calls=None, api_tokens=None), sandbox_resources={}, naturebench_active=True)
            stack.enter_context(patch.object(harness, "create_evaluation", return_value=Evaluation(directory)))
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
            result = harness.run_task(config, "MAT_05", directory, client_factory=Model, verify=False)
            self.assertEqual(result["status"], "completed", result.get("error"))
            self.assertEqual(result["completed_task_runs"], 40)
            self.assertEqual(result["memory"]["published_version"], 1)
            self.assertIsNone(result["memory"]["pending_round"])
            self.assertEqual(len(list((directory / "memory_records").glob("T*.json"))), 40)
            last = json.loads((directory / "memory_records/T39.json").read_text(encoding="utf-8"))
            self.assertEqual(last["decision"]["stage"], "M38")
            self.assertEqual(last["result"]["artifact"], "T39-A0")
            self.assertEqual(result["meta_selection"]["decision"]["artifact"], "T00-A0")
            events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            writes = [e for e in events if e["event"] == "memory_written"]
            self.assertEqual(len(writes), 40)
            self.assertEqual(writes[-1]["writer"], "M-final")
            self.assertEqual(sum(e["event"] == "memory_published" for e in events), 1)


if __name__ == "__main__":
    unittest.main()
