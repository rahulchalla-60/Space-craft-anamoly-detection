import unittest

import numpy as np
import pandas as pd

from deployment.snapshot import DATA, MODELS, RESULTS, START, TAIL, load_channel


class SnapshotTests(unittest.TestCase):
    def test_all_channels_match_evaluation(self):
        metrics = pd.read_csv(RESULTS / "channels.csv").set_index(["channel", "model"])
        manifest = pd.read_csv(DATA / "manifest.csv")
        self.assertEqual(manifest.channel.nunique(), 82)
        for row in manifest.itertuples():
            runs, labels, proxy = load_channel(row.channel)
            self.assertEqual(labels is None, row.channel == "T-10")
            self.assertEqual(len(proxy), row.test_samples)
            predictions = {"NASA_top1pct": proxy}
            for mode in MODELS:
                table = runs[mode]
                self.assertEqual(len(table), row.test_samples)
                np.testing.assert_array_equal(table.alert, table.score > table.threshold)
                if mode != "baseline":
                    self.assertTrue(np.isfinite(table.reconstruction).all())
                predictions[mode] = table.alert.to_numpy()
            if labels is None:
                continue
            truth = labels[START:-TAIL]
            for mode, pred in predictions.items():
                p = pred[START:-TAIL]
                counts = [np.count_nonzero(mask) for mask in
                          (p & truth, p & ~truth, ~p & ~truth, ~p & truth)]
                expected = metrics.loc[(row.channel, mode), ["tp", "fp", "tn", "fn"]]
                np.testing.assert_array_equal(counts, expected.to_numpy())
