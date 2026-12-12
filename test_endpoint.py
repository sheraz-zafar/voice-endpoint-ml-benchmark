import math
import unittest
from endpoint import GROUPS, metrics, run, Row, sample, train, tune

class EndpointTest(unittest.TestCase):
    def test_split_is_reproducible_and_test_families_are_held_out(self):
        self.assertEqual(sample("test"), sample("test"))
        self.assertFalse(set(GROUPS["test"]) & set(GROUPS["train"] + GROUPS["validation"]))
        self.assertFalse(set(sample("train")) & set(sample("validation")))

    def test_fit_uses_training_statistics_and_learns(self):
        rows = sample("train")
        model = train(rows)
        self.assertAlmostEqual(model.center[0], sum(r.x[0] for r in rows) / len(rows))
        scores = [model.probability(r.x) for r in rows]
        log_loss = -sum(math.log(p if r.end else 1-p) for r,p in zip(rows,scores))/len(rows)
        self.assertLess(log_loss, math.log(2) - .15)
        self.assertTrue(all(0 < p < 1 for p in scores))

    def test_scoring_counts_interrupt_and_hold_separately(self):
        rows = [Row("dummy", (0,0,0,0), y) for y in (1, 1, 0, 0)]
        m = metrics(rows, [.9, .1, .9, .1], .5)
        self.assertEqual([m[k] for k in ("tp", "fp", "tn", "fn")], [1,1,1,1])
        self.assertEqual(m["cost_per_decision"], 1.25)
        self.assertIsNone(metrics(rows[:2], [.9, .1], .5)["interrupt_rate"])
        with self.assertRaises(ValueError):
            metrics(rows, [.9], .5)

    def test_equal_cost_tie_selects_the_more_conservative_policy(self):
        rows = [Row("dummy", (0,0,0,0), 0), Row("dummy", (0,0,0,0), 1)]
        self.assertEqual(tune(rows, [.1, .9], [.2, .5, .6], 4), .6)

    def test_full_pipeline_reports_cost_reversal_on_distribution_shift(self):
        result = run()
        self.assertTrue(result["synthetic_only"])
        self.assertEqual(result["results"]["fixed_600ms"]["threshold"], 600)
        model, baseline = (result["results"][k] for k in ("logistic_model", "silence_baseline"))
        self.assertLess(model["validation"]["cost_per_decision"], baseline["validation"]["cost_per_decision"])
        self.assertGreater(model["test"]["cost_per_decision"], baseline["test"]["cost_per_decision"])
        self.assertEqual(model["test"]["n"], 400)
        self.assertEqual(set(model["test_by_scenario"]), set(GROUPS["test"]))

if __name__ == "__main__":
    unittest.main()
