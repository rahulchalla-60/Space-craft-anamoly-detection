import unittest

import numpy as np
import pandas as pd

from src.phase3.baseline import INPUT, OUT, WINDOW, calibrate, evaluate, scores


class BaselineTests(unittest.TestCase):
    def test_only_previous_samples_used(self):
        z = scores([0, 2, 4, 100], 2)
        self.assertTrue(np.isnan(z[:2]).all())
        np.testing.assert_allclose(z[2:], [3, 97])
        self.assertEqual(scores([1, 1, 5], 2)[2], 4)

    def test_validation_quantile_and_short_history(self):
        val = np.array([0., 0., 10.])
        self.assertAlmostEqual(calibrate(np.zeros(WINDOW - 1), val), 9.9)

    def test_saved_results(self):
        channels = pd.read_csv(OUT / "channels.csv").set_index("channel")
        self.assertEqual(len(channels), 81)
        self.assertNotIn("T-10", channels.index)
        for channel in pd.read_csv(INPUT / "manifest.csv").channel:
            with np.load(INPUT / f"{channel}.npz") as source, np.load(OUT / f"{channel}.npz") as result:
                valid = result["valid"]
                np.testing.assert_array_equal(valid, np.arange(len(source["test"])) >= WINDOW)
                pred = result["predictions"]
                np.testing.assert_array_equal(pred, result["scores"] > result["threshold"])
                if channel != "T-10":
                    metrics = evaluate(source["labels"], pred)
                    self.assertEqual(sum(metrics[k] for k in ("tp", "fp", "tn", "fn")), valid.sum())
                    self.assertAlmostEqual(channels.loc[channel, "f1"], metrics["f1"])
