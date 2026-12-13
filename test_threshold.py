import unittest

import numpy as np

from app.risk import classify
from experiments_step3_threshold import select_thresholds


class ThresholdTests(unittest.TestCase):
    def test_boundaries_with_reordered_classes(self):
        scores = np.array([.1999, .2, .2999, .30, .3001])
        result = classify(np.column_stack([.55 - scores, scores, np.full(5, .45)]),
                          ["Graduate", "Dropout", "Enrolled"], low=.2, high=.3)
        self.assertEqual(result.risk_level.tolist(), ["Thấp", "Trung bình", "Trung bình", "Cao", "Cao"])
        self.assertEqual(result.alert.tolist(), [False, False, False, True, True])
        self.assertEqual(result.prediction.tolist(), ["Enrolled"] * 5)
        self.assertEqual(result.adjusted_prediction.tolist(), ["Enrolled"] * 3 + ["Dropout"] * 2)

    def test_recall_constraints_and_precision_tradeoff(self):
        y = ["Dropout"] * 10 + ["Graduate"] * 3
        scores = np.array([.9] * 7 + [.6, .4, .1, .65, .5, .2])
        _, watch, alert = select_thresholds(y, scores)
        self.assertEqual(alert.threshold, .6)
        self.assertEqual(watch.threshold, .4)
        self.assertAlmostEqual(alert.precision, 8 / 9)

    def test_inconsistent_configuration_fails(self):
        with self.assertRaises(ValueError):
            classify([[.1, .2, .7]], ["Graduate", "Dropout", "Enrolled"], low=.5, high=.3)
        with self.assertRaises(ValueError):
            classify([[.1, .2, .7]], ["Graduate", "Other", "Enrolled"], low=.2, high=.3)


if __name__ == "__main__":
    unittest.main()
