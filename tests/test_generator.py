import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import (BASELINE_WEEKS, MONITOR_WEEKS, PLANTED, SEGMENTS,
                       generate_fleet, model_specs)


class TestGenerator(unittest.TestCase):
    def test_fleet_shape(self):
        fleet = generate_fleet()
        self.assertEqual(len(fleet["models"]), 24)
        for seg in SEGMENTS:
            self.assertEqual(
                sum(1 for m in fleet["models"] if m["segment"] == seg), 4)

    def test_window_lengths(self):
        for m in generate_fleet()["models"]:
            self.assertEqual(len(m["baseline"]), BASELINE_WEEKS)
            self.assertEqual(len(m["monitor"]), MONITOR_WEEKS)
            weeks = [r["week"] for r in m["baseline"] + m["monitor"]]
            self.assertEqual(weeks, list(range(1, BASELINE_WEEKS + MONITOR_WEEKS + 1)))

    def test_determinism(self):
        a = json.dumps(generate_fleet(), sort_keys=True)
        b = json.dumps(generate_fleet(), sort_keys=True)
        self.assertEqual(a, b)

    def test_planted_ids(self):
        specs = {s["model_id"]: s["planted"] for s in model_specs()}
        self.assertEqual(specs["M07"], "bias_creep")
        self.assertEqual(specs["M15"], "level_shift")
        self.assertEqual(specs["M19"], "noisy_unbiased")
        self.assertEqual(sum(1 for v in specs.values() if v), 3)
        self.assertEqual(PLANTED, {"M07": "bias_creep", "M15": "level_shift",
                                   "M19": "noisy_unbiased"})

    def test_error_is_actual_minus_forecast(self):
        for m in generate_fleet()["models"]:
            for r in m["baseline"] + m["monitor"]:
                self.assertAlmostEqual(r["actual"] - r["forecast"], r["error"],
                                       places=3)

    def test_planted_signatures_in_data(self):
        fleet = {m["model_id"]: m for m in generate_fleet()["models"]}
        creep = [r["error"] for r in fleet["M07"]["monitor"]]
        first = sum(creep[:16]) / 16
        last = sum(creep[-16:]) / 16
        self.assertGreater(last - first, 3.0)  # ramp reaches +1.8 sigma
        shift = [r["error"] for r in fleet["M15"]["monitor"]]
        self.assertGreater(sum(shift[32:]) / 32 - sum(shift[:32]) / 32, 5.0)
        noisy_base = [r["error"] for r in fleet["M19"]["baseline"]]
        noisy_mon = [r["error"] for r in fleet["M19"]["monitor"]]
        self.assertGreater(max(abs(e) for e in noisy_mon),
                           max(abs(e) for e in noisy_base))


if __name__ == "__main__":
    unittest.main()
