import unittest
import numpy as np
import torch

from src.phase4.train import Autoencoder, aggregate, loss


class LSTMTests(unittest.TestCase):
    def test_average_overlaps_with_offset(self):
        result = aggregate(np.array([[1, 2], [4, 5]]), np.array([[10, 11], [11, 12]]))
        np.testing.assert_array_equal(result, [1, 3, 5])

    def test_reconstruction_and_gradients(self):
        for width in (1, 25, 55):
            model = Autoencoder(width)
            x = torch.randn(3, 32, width)
            self.assertEqual(model(x).shape, x.shape)
            loss(model, x).backward()
            for parameter in model.parameters():
                self.assertTrue(parameter.grad is not None and torch.isfinite(parameter.grad).all())
