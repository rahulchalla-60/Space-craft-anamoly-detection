import unittest

import numpy as np
import pandas as pd

from src.phase5.compare import OUT, measure


class ComparisonTests(unittest.TestCase):
    def test_inclusive_end_and_no_point_adjustment(self):
        stats, events, _ = measure(np.array([False, False, True, True, False]),
                                   [(250, 252, "point"), (254, 260, "contextual")])
        self.assertEqual([stats[k] for k in ("tp", "fp", "fn", "tn")], [1, 1, 3, 0])
        self.assertEqual(events[0]["delay"], 2)
        self.assertTrue(np.isnan(events[1]["delay"]))
        self.assertEqual(events[1]["length"], 1)

    def test_matched_outputs(self):
        frame = pd.read_csv(OUT / "channels.csv")
        self.assertEqual(len(frame), 405)
        self.assertNotIn("T-10", set(frame.channel))
        self.assertTrue((frame.groupby("channel").model.nunique() == 5).all())
        summary = pd.read_csv(OUT / "summary.csv")
        self.assertTrue((summary.events == 104).all())
        self.assertTrue((summary.tp + summary.fn == 63628).all())
        self.assertTrue((summary.fp + summary.tn == 424867).all())
        self.assertTrue((summary.hits <= summary.events).all())
        variants = pd.read_csv(OUT / "p2.csv")
        self.assertEqual(set(variants.length), {1121, 1226, 1276})
        self.assertTrue(((variants.tp + variants.fp).groupby(variants.model).nunique() == 1).all())
