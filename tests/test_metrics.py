import unittest

import numpy as np

from src.metrics import (brier, brier_skill, bss_test_rate, calibration_gap,
                         bootstrap_ci)


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1, 1, 0])
        self.p = np.array([0.2, 0.4, 0.7, 0.8, 0.6, 0.3])

    def test_brier_hand_calculation(self):
        self.assertAlmostEqual(brier(self.y, self.p), 0.0966666667)

    def test_brier_skill_scale(self):
        rate = self.y.mean()
        self.assertAlmostEqual(bss_test_rate(self.y, self.y), 1.0)
        self.assertAlmostEqual(
            bss_test_rate(self.y, np.full(len(self.y), rate)), 0.0
        )
        self.assertAlmostEqual(bss_test_rate(self.y, self.p), 0.6133333333)

    def test_brier_skill_rejects_invalid_reference_probability(self):
        with self.assertRaises(ValueError):
            brier_skill(self.y, self.p, 1.1)

    def test_brier_skill_is_undefined_for_zero_reference_error(self):
        y = np.zeros(4, dtype=int)
        self.assertTrue(np.isnan(brier_skill(y, np.zeros(4), 0.0)))

    def test_positive_calibration_gap_means_underprediction(self):
        under_predictions = np.clip(self.p - 0.1, 0, 1)
        self.assertGreater(calibration_gap(self.y, under_predictions), 0)

    def test_bootstrap_rejects_nonpositive_replicates(self):
        with self.assertRaises(ValueError):
            bootstrap_ci(self.y, self.p, brier, n_boot=0)


if __name__ == "__main__":
    unittest.main()
