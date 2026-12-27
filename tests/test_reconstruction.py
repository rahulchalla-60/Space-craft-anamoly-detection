import unittest

import numpy as np

from src.phase2.reconstruction import DATA, WIDTH, load_windows, prepare


class ReconstructionTests(unittest.TestCase):
    def test_constant_training_and_unseen_extremes(self):
        train = np.ones((200, 2))
        train[160:, 0] = 100
        arrays, _ = prepare("example", train, train[-40:], None)
        self.assertEqual(arrays["scale"], 1)
        np.testing.assert_array_equal(arrays["train"][:, 0], 0)
        np.testing.assert_array_equal(arrays["validation"][:, 0], 99)
        self.assertNotIn("labels", arrays)

    def test_saved_channels(self):
        files = list((DATA / "train").glob("*.npy"))
        self.assertEqual(len(files), 82)
        for path in files:
            train = np.load(path)
            test = np.load(DATA / "test" / path.name)
            cut = len(train) * 4 // 5
            fit = train[:cut, 0]
            for split, raw, start, stop in (("train", train, 0, cut),
                                            ("validation", train, cut, len(train)),
                                            ("test", test, 0, len(test))):
                x, idx, labels = load_windows(path.stem, split, True)
                self.assertEqual(x.shape, (len(idx), WIDTH, raw.shape[1]))
                np.testing.assert_array_equal(np.unique(idx), np.arange(start, stop))
                np.testing.assert_array_equal(np.diff(idx, axis=1), 1)
                np.testing.assert_allclose(x[:, :, 0], (raw[idx, 0] - fit.mean()) /
                                           (fit.std() if np.ptp(fit) else 1), atol=1e-5)
                np.testing.assert_array_equal(x[:, :, 1:], raw[idx, 1:].astype("float32"))
                uni, _, _ = load_windows(path.stem, split)
                np.testing.assert_array_equal(uni, x[:, :, :1])
                if split != "test" or path.stem == "T-10":
                    self.assertIsNone(labels)
                elif path.stem == "P-2":
                    np.testing.assert_array_equal(labels, (idx >= 5300) & (idx <= 6575))
                else:
                    self.assertEqual(labels.shape, idx.shape)
