import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statsutil import chi2_sf, gamma_q, norm_cdf, norm_sf, sample_var


class TestStats(unittest.TestCase):
    def test_norm_cdf_known_points(self):
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=12)
        self.assertAlmostEqual(norm_cdf(1.959964), 0.975, places=5)
        self.assertAlmostEqual(norm_sf(1.959964), 0.025, places=5)
        self.assertAlmostEqual(norm_sf(0.0), 0.5, places=12)

    def test_chi2_df2_closed_form(self):
        # chi-square with df=2 is exponential: sf(x) = exp(-x/2)
        self.assertAlmostEqual(chi2_sf(4.0, 2), math.exp(-2.0), places=10)
        self.assertAlmostEqual(chi2_sf(9.0, 2), math.exp(-4.5), places=10)

    def test_chi2_edges(self):
        self.assertEqual(chi2_sf(0.0, 5), 1.0)
        self.assertLess(chi2_sf(30.0, 5), 0.001)
        self.assertGreater(chi2_sf(1.0, 5), 0.9)

    def test_gamma_q_half_matches_erfc(self):
        # Q(1/2, x) = erfc(sqrt(x))
        for x in (0.3, 1.5, 4.0):
            self.assertAlmostEqual(gamma_q(0.5, x), math.erfc(math.sqrt(x)),
                                   places=10)

    def test_sample_var(self):
        self.assertAlmostEqual(sample_var([1.0, 2.0, 3.0, 4.0]), 5.0 / 3.0,
                               places=12)
        self.assertEqual(sample_var([2.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
