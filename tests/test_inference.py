import unittest
import numpy as np
import torch

from src.phase6.inference import BASE, CONFIG, LSTM, MODELS, intervals, predict
from src.phase2.reconstruction import ROOT


class InferenceTests(unittest.TestCase):
    def test_replay(self):
        torch.set_num_threads(CONFIG["threads"])
        for channel in ("P-2", "M-1", "T-10", "A-1", "D-9"):
            raw = np.load(ROOT / "data/test" / f"{channel}.npy")
            for mode in MODELS:
                table = predict(channel, raw, mode)
                folder = BASE if mode == "baseline" else LSTM / mode
                with np.load(folder / f"{channel}.npz") as saved:
                    # Allow float32 rounding, but require identical alert decisions.
                    np.testing.assert_allclose(table.score, saved["scores"], rtol=1e-5, atol=1e-6)
                    np.testing.assert_array_equal(table.alert, saved["predictions"])

    def test_boundaries(self):
        self.assertEqual(intervals([1, 1, 0, 1]), [(0, 1), (3, 3)])
        self.assertEqual(intervals([]), [])
        with self.assertRaises(ValueError):
            predict("M-1", np.ones((40, 25)), "multivariate")
        with self.assertRaises(ValueError):
            predict("M-1", np.ones(31))
