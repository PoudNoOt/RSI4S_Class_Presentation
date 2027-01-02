"""Exercise the real orchestration with deterministic agents and a tiny public pool."""
import json
import sqlite3
import time
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from test_memory import note, plan
from test_workflow import Evaluation, Model
from benchmarks.naturebench_active.data_analysis import grouped_errors, profile, select_batch
from rsi.data_agent import assemble, check_edits, route, sections, versions


def make_pool(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE samples (sample_id,role,split,group_id,inputs,label,acquired)")
        for i in range(10):
            x = dict(input=dict(constraints=[dict(radius=i+1)]), dopant_concentration=[dict(Er=0.1)])
            label = dict(wavelength_spectrum_x=[300, 350, 450], wavelength_spectrum_y=[10, 0, 10])
            db.execute("INSERT INTO samples VALUES (?,?,?,?,?,?,?)",
                       (str(i), "train" if i < 2 else "val" if i < 5 else "pool",
                        "D0" if i < 5 else "Q", i, json.dumps(x), json.dumps(label) if i < 5 else None, int(i < 5)))


class PoolEvaluation(Evaluation):
    def __init__(self, directory):
        super().__init__(directory)
        self.evidence.pool = directory.parent / "public.sqlite"
        make_pool(self.evidence.pool)
        self.evidence.query = self.query
        self.purchased = []

    def query(self, ids, **kwargs):
        assert kwargs["actor"] == "data" and not self.purchased
        self.purchased.extend(ids)
        return dict(newly_annotated=len(ids), query_id=1)

    def evaluate(self, directory, timeout):
        result = super().evaluate(directory, timeout)
        if self.purchased:
            result["training_audit"]["authorized_training_sha256"] = "training+Q"
        return result


class RoutedModel(Model):
    plans = [("features", ["data"]), ("model", ["task"]), ("features", ["data", "task"]), ("labels", ["data"])]

    def complete(self, messages, kind, identity, remaining, **kwargs):
        stage = json.loads(messages[-1]["content"])["host_budget"]["session"]["run_id"]
        if stage == "M-final":
            return super().complete(messages, kind, identity, remaining, **kwargs)
        self.budget.calls += 1
        history = self.prompts.setdefault(stage, [])
        history.append(messages)
        index = int(stage[1:])
        if kind == "meta":
            if len(history) == 1:
                name, args = "write_run_memory", note(index)
            else:
                action, agents = self.plans[index]
                name, args = "plan_next", dict(plan(), agents=agents, action=action,
                                               label_budget=2 if action == "labels" else 0,
                                               sampling_rationale="Keep training fixed until the coverage experiment")
        elif len(history) > 1:
            return json.dumps({"response": "Submitted"})
        elif kind == "data" and index == 4:
            name, args = "select_samples", dict(method="stratified", count=2, reason="coverage")
        elif kind == "data":
            name, args = "replace_pipeline_code", dict(old="F.append(f)", new=f"F.append(f + [rout ** {index}])")
            if index == 3:
                args["old"] = "F.append(f + [rout ** 1])"
        else:
            name, args = "replace_model_code", dict(old="n_estimators=600" if index == 2 else "n_estimators=601",
                                             new="n_estimators=601" if index == 2 else "n_estimators=602")
        return json.dumps({"tool_name": name, "tool_input": args})


class DataTests(unittest.TestCase):
    def test_profile_selection_and_diagnostics(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.db"
            make_pool(path)
            self.assertEqual(profile(path)["ranges"]["train.target"]["mean"], 2)
            request = dict(method="stratified", count=3)
            ids, _ = select_batch(path, request, 3)
            self.assertEqual(len(set(ids)), 3)
            self.assertEqual(ids, select_batch(path, request, 3)[0])
            with self.assertRaises(ValueError):
                select_batch(path, request, 2)
            with self.assertRaises(ValueError):
                select_batch(path, dict(method="exact", sample_ids=["1"]), 1)
            with closing(sqlite3.connect(path)) as db:
                rows = [dict(sample_id=i, inputs=json.loads(x), label=json.loads(y)) for i, x, y in
                        db.execute("SELECT sample_id,inputs,label FROM samples WHERE role='val'")]
            preds = [dict(sample_id=r["sample_id"], prediction={"target": 3}) for r in rows]
            self.assertEqual(grouped_errors(rows, preds)["regions=1"]["mse_x1000"], 1000)

    def test_sqlite_ledger_counts_only_new_labels(self):
        from benchmarks.naturebench_active.evidence import Evidence
        with TemporaryDirectory() as tmp:
            evidence = Evidence.__new__(Evidence)
            evidence.pool = Path(tmp) / "public.db"
            evidence.reference = Path(tmp) / "private.db"
            evidence.ledger = Path(tmp) / "ledger.db"
            evidence.manifest = {"annotation_budget": 2}
            evidence.status = lambda: {}
            make_pool(evidence.pool)
            with closing(sqlite3.connect(evidence.reference)) as db, db:
                db.execute("CREATE TABLE samples(sample_id, label)")
                db.executemany("INSERT INTO samples VALUES (?,?)", [(str(i), "spectrum") for i in range(5, 10)])
            with closing(sqlite3.connect(evidence.ledger)) as db, db:
                db.executescript("""
                   CREATE TABLE state(key, value);
                   CREATE TABLE acquired(sample_id PRIMARY KEY, query_id);
                   CREATE TABLE queries(id INTEGER PRIMARY KEY, time, actor, reason, count);
                """)
                db.executemany("INSERT INTO state VALUES (?,?)",
                               [("phase", "research"), ("deadline", time.time()+60)])
            with self.assertRaises(PermissionError):
                evidence.query(["5"], actor="task", reason="forbidden")
            self.assertEqual(evidence.query(["5", "6"], actor="data", reason="batch")["newly_annotated"], 2)
            self.assertEqual(evidence.query(["5"], actor="data", reason="repeat")["newly_annotated"], 0)
            with self.assertRaises(ValueError):
                evidence.query(["7"], actor="data", reason="over budget")
            with closing(sqlite3.connect(evidence.pool)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM samples WHERE split='Q' AND label IS NOT NULL").fetchone()[0], 2)

    def test_repair_never_rebuys_labels(self):
        prior = dict(agents=["data"], label_budget=3)
        self.assertEqual(route({}, 5, prior)["label_budget"], 3)
        self.assertEqual(route({}, 5, dict(prior, labels_added=1))["label_budget"], 0)
        with self.assertRaises(ValueError):
            route(dict(label_budget=1), 5, prior)

    def test_p0_rewrite_and_repair(self):
        with TemporaryDirectory() as tmp:
            demo = Path(__file__).resolve().parents[1] / "example/T00.py"
            (Path(tmp) / "model.py").write_bytes(demo.read_bytes())
            before = versions(tmp)
            with self.assertRaisesRegex(ValueError, "pipeline edit"):
                check_edits(dict(action="repair", agents=["data"]), before, before, False)
            for role, source, anchor in zip(("data", "task"), sections(tmp), ("MAXREG = 5", "max_depth=5")):
                with self.assertRaisesRegex(ValueError, "identical"):
                    assemble(tmp, role, old=anchor, new=anchor)
                with self.assertRaisesRegex(ValueError, "Formatting alone"):
                    assemble(tmp, role, lines=source.splitlines())
                edited = source.replace(anchor, anchor[:-1] + "4")
                self.assertIn(edited.strip(), "\n".join(assemble(tmp, role, lines=edited.splitlines())))

    def test_routing_and_ownership(self):
        for agents, budget in [([], 1), (["task"], 1), (["data"], 4), (["data"], 0), (["data"], True)]:
            with self.assertRaises(ValueError):
                route(dict(action="labels", agents=agents, label_budget=budget), 3)
        with TemporaryDirectory() as tmp:
            demo = Path(__file__).resolve().parents[1] / "example/T00.py"
            (Path(tmp) / "model.py").write_bytes(demo.read_bytes())
            with self.assertRaises(ValueError):
                assemble(tmp, "data", old="max_depth=5", new="max_depth=4")
            with self.assertRaises(ValueError):
                assemble(tmp, "task", old="MAXREG = 5", new="MAXREG = 4")
