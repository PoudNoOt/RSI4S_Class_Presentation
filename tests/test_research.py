"""Regression cases from the ten-round MAT_05 experiment."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import test_memory  # Initialize the same offline runtime as the workflow tests.
from rsi.data_agent import assemble, model_interface, read_section, sections
from rsi.research import evaluation_card, intent, parents, planning_context, reconcile, validate_plan
from rsi.recovery import fallback_plan


class ResearchTests(unittest.TestCase):
    def test_parent_score_and_false_memory(self):
        start = test_memory.task(3, 109.44191)["evaluations"][0]
        result = test_memory.task(4, 111.69729)["evaluations"][0]
        card = evaluation_card(start, result, [dict(cohort="val", mse_x1000=109.44191)])
        self.assertEqual(card["direction"], "regression")
        self.assertAlmostEqual(card["error_change_pct"], 2.0608, places=4)
        self.assertFalse(card["passed_5pct_threshold"])
        self.assertFalse(card["is_new_best"])
        note = test_memory.note(4, finding="Validation MSE decreased slightly", change="stratified sampling")
        issues = reconcile(note, dict(pipeline_changed=True, features_changed=True, labels_added=0),
                           dict(action="features", strategy_executed=True), card, {})
        self.assertIn("wrong_score_direction", issues)
        self.assertIn("no_confirmed_sampling", issues)
        self.assertNotIn("next_action", note)
        self.assertIn("regression", note["finding"])
        self.assertNotIn("sampling", note["change"])

    def test_incomparable_and_threshold(self):
        before = test_memory.task(0, 100)["evaluations"][0]
        after = test_memory.task(1, 95)["evaluations"][0]
        self.assertTrue(evaluation_card(before, after, [])["passed_5pct_threshold"])
        after["validation_cohort"]["sha256"] = "different"
        card = evaluation_card(before, after, [])
        self.assertEqual(card["direction"], "not_comparable")
        self.assertIsNone(card["error_change_pct"])

    def test_section_reads_rewrites_and_diagnostics(self):
        with TemporaryDirectory() as tmp:
            demo = Path(__file__).resolve().parents[1] / "example/T00.py"
            full = demo.read_text(encoding="utf8")
            (Path(tmp) / "model.py").write_text(full, encoding="utf8")
            data, predictor = sections(tmp)
            self.assertEqual(read_section(tmp, "task")["text"], predictor)
            self.assertEqual(read_section(tmp, "data")["text"], data)
            self.assertTrue(model_interface(full)["automatic_feature_integration"])
            edit = predictor.replace("max_depth=5", "max_depth=6")
            for args in (dict(source_text=edit), dict(lines=[edit]), dict(lines=edit.splitlines()),
                         dict(lines=[full.replace("max_depth=5", "max_depth=6")])):
                self.assertIn("max_depth=6", "\n".join(assemble(tmp, "task", **args)))
            with self.assertRaisesRegex(ValueError, "WRONG_CODE_SECTION"):
                assemble(tmp, "task", old="F.append(f)", new="F.append(f + [n])")
            with self.assertRaisesRegex(ValueError, "WRONG_CODE_SECTION"):
                assemble(tmp, "task", lines=[full.replace("MAXREG = 5", "MAXREG = 6")])
            with self.assertRaisesRegex(ValueError, "Formatting alone"):
                assemble(tmp, "task", lines=[full])
            with self.assertRaisesRegex(ValueError, "AMBIGUOUS_TARGET"):
                assemble(tmp, "task", old="features(records)", new="features([])")
            with self.assertRaisesRegex(ValueError, "TARGET_NOT_FOUND"):
                assemble(tmp, "task", old="absent", new="x")

    def test_strategy_and_q_assessment(self):
        stalled = [dict(score_card=dict(direction="unscored"))] * 2
        ctx = planning_context(stalled, [], dict(by_regions_and_elements={"pool": {"2:Er": 3}}), 5)
        ctx["interface"] = dict(automatic_feature_integration=True)
        fields = dict(agents=["task"], strategy="Modify predictor to incorporate Yb-Er interaction feature")
        with self.assertRaisesRegex(ValueError, "already call"):
            validate_plan(fields, ctx, [], None)
        fields.update(strategy="Increase the tree count")
        with self.assertRaisesRegex(ValueError, "Assess Q"):
            validate_plan(fields, ctx, [], None)
        fields.update(sampling_rationale="Hold training data fixed for ablation")
        old = validate_plan(fields, ctx, [], None)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            validate_plan(dict(fields, strategy="Raise n_estimators in the regressor"), ctx, [old], None)
        validate_plan(dict(fields, strategy="Reduce tree depth"), ctx, [old], None)
        ctx["eligible_parents"] = ["T00-A0", "T05-A0"]
        prior = [dict(old, exhausted_after="T04")]
        with self.assertRaisesRegex(ValueError, "exhausted"):
            validate_plan(dict(fields, basis="T00-A0 has lower variance"), ctx, prior, None)
        validate_plan(dict(fields, basis="T05-A0 reduced variance with fewer features"), ctx, prior, None)
        with self.assertRaisesRegex(ValueError, "Q sampling"):
            validate_plan(dict(agents=["data"], strategy="Implement stratified sampling"), ctx, [], None)
        validate_plan(dict(agents=["data"], strategy="Use stratified sampling", label_budget=2), ctx, [], None)

    def test_cohort_and_recovery(self):
        rows = [dict(artifact=f"T0{i}-A0", cohort=c, mse_x1000=v)
                for i, (c, v) in enumerate([("other", 8), ("val", 100), ("val", 110)])]
        self.assertEqual(parents(rows), dict(best_valid_artifact="T01-A0", latest_valid_artifact="T02-A0"))
        source = 'f.append(conc_sum["Yb"] * conc_sum["Er"])\nmax_leaf_nodes=15'
        self.assertEqual(fallback_plan({}, source, "failed", set())["action"], "model")
        prior = intent(dict(agents=["data"], strategy="Add Yb-Er interaction"))
        self.assertNotIn("Yb-Er", fallback_plan(dict(exhausted_intents=[prior]), "conc_sum", "failed", set())["strategy"])
