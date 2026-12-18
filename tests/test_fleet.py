import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fleet import (benjamini_hochberg, build_fleet_report, changepoint_break,
                   cusum_bias, tier_for, variance_ratio)
from generator import generate_fleet


class TestDetectorsHandComputed(unittest.TestCase):
    def test_cusum_constant_errors(self):
        # errors all +1, sigma 1, n=4: partial sums 1,2,3,4 -> max 4,
        # statistic = 4 / (1 * sqrt(4)) = 2.0
        out = cusum_bias([1.0, 1.0, 1.0, 1.0], 1.0)
        self.assertEqual(out["statistic"], 2.0)
        self.assertEqual(out["argmax_week"], 4)
        self.assertEqual(out["direction"], 1)

    def test_cusum_zero_errors(self):
        out = cusum_bias([0.0] * 10, 2.0)
        self.assertEqual(out["statistic"], 0.0)
        self.assertEqual(out["p_value"], 1.0)

    def test_cusum_negative_direction(self):
        out = cusum_bias([-2.0, -2.0], 1.0)
        self.assertEqual(out["direction"], -1)
        self.assertAlmostEqual(out["statistic"], 4.0 / (2 ** 0.5), places=6)

    def test_changepoint_hand(self):
        # 20 zeros then 20 threes, sigma 1: best split at 20,
        # z = 3 / sqrt(1/20 + 1/20) = 9.486833; candidates 13..27 -> 15
        out = changepoint_break([0.0] * 20 + [3.0] * 20, 1.0)
        self.assertEqual(out["split_week"], 20)
        self.assertAlmostEqual(out["statistic"], 9.486833, places=6)
        self.assertEqual(out["candidates"], 15)
        self.assertLess(out["p_value"], 1e-15)

    def test_changepoint_flat_series_no_break(self):
        out = changepoint_break([0.5] * 40, 1.0)
        self.assertEqual(out["statistic"], 0.0)
        self.assertEqual(out["p_value"], 1.0)

    def test_variance_ratio_identical_windows(self):
        errs = [0.3, -1.2, 0.8, 0.1, -0.4, 1.5, -0.9, 0.2]
        out = variance_ratio(errs, errs)
        self.assertEqual(out["statistic"], 1.0)
        self.assertEqual(out["z"], 0.0)
        self.assertEqual(out["p_value"], 0.5)

    def test_variance_ratio_scaled_errors(self):
        base = [0.3, -1.2, 0.8, 0.1, -0.4, 1.5, -0.9, 0.2] * 8
        scaled = [3.0 * e for e in base]
        out = variance_ratio(scaled, base)
        self.assertAlmostEqual(out["statistic"], 9.0, places=6)
        self.assertLess(out["p_value"], 0.01)


class TestBenjaminiHochberg(unittest.TestCase):
    def test_hand_example(self):
        pairs = [("a", 0.001), ("b", 0.01), ("c", 0.04), ("d", 0.5)]
        self.assertEqual(benjamini_hochberg(pairs, q=0.05), {"a", "b"})

    def test_none_when_all_large(self):
        pairs = [("a", 0.4), ("b", 0.6), ("c", 0.9)]
        self.assertEqual(benjamini_hochberg(pairs, q=0.05), set())

    def test_all_when_all_tiny(self):
        pairs = [("a", 1e-9), ("b", 1e-8), ("c", 1e-7)]
        self.assertEqual(benjamini_hochberg(pairs, q=0.05), {"a", "b", "c"})

    def test_step_up_uses_largest_passing_rank(self):
        # rank-3 p passes its threshold, so ranks 1-2 are rejected too
        pairs = [("a", 0.02), ("b", 0.02), ("c", 0.049)]
        self.assertEqual(benjamini_hochberg(pairs, q=0.05), {"a", "b", "c"})


class TestTiers(unittest.TestCase):
    def test_tier_rule(self):
        self.assertEqual(tier_for(["bias", "break"]), (1, "act-now"))
        self.assertEqual(tier_for(["bias"]), (2, "degraded"))
        self.assertEqual(tier_for(["variance"]), (3, "watch"))
        self.assertEqual(tier_for([]), (4, "healthy"))


class TestFleetReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = build_fleet_report(generate_fleet())

    def test_headline_counts(self):
        r = self.report
        self.assertEqual(r["models"], 24)
        self.assertEqual(r["total_tests"], 72)
        self.assertEqual(r["expected_false_alerts_uncorrected"], 3.6)
        self.assertEqual(r["bh_alert_count"], 4)
        self.assertEqual(r["bh_alerted_models"], ["M07", "M15", "M19"])
        self.assertEqual(r["false_alert_models"], [])

    def test_planted_recovered_exactly(self):
        p = self.report["planted"]
        self.assertEqual(p["M07"]["primary_reason"], "bias")
        self.assertEqual(p["M07"]["tests_alerted"], ["bias"])
        self.assertEqual(p["M15"]["primary_reason"], "break")
        self.assertIn("break", p["M15"]["tests_alerted"])
        self.assertEqual(p["M19"]["primary_reason"], "variance")
        self.assertEqual(p["M19"]["tests_alerted"], ["variance"])

    def test_noisy_model_not_flagged_biased(self):
        p = self.report["planted"]["M19"]
        self.assertNotIn("bias", p["tests_alerted"])
        self.assertNotIn("break", p["tests_alerted"])

    def test_break_split_at_planted_point(self):
        d = {x["model_id"]: x for x in self.report["models_detail"]}
        self.assertEqual(d["M15"]["break"]["split_week"], 32)

    def test_triage_order_and_reasons(self):
        triage = self.report["triage"]
        self.assertEqual([t["model_id"] for t in triage], ["M15", "M07", "M19"])
        self.assertEqual([t["primary_reason"] for t in triage],
                         ["break", "bias", "variance"])
        self.assertEqual([t["tier"] for t in triage], [1, 2, 3])

    def test_clean_models_all_healthy(self):
        for d in self.report["models_detail"]:
            if d["planted"] is None:
                self.assertEqual(d["tests_alerted"], [], d["model_id"])
                self.assertEqual(d["tier"], 4, d["model_id"])

    def test_report_determinism(self):
        again = build_fleet_report(generate_fleet())
        self.assertEqual(json.dumps(self.report, sort_keys=True),
                         json.dumps(again, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
