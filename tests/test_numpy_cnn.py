"""Tests for the NumPy forward pass (Part A).

Each NumPy operation is checked two ways:
1. against a tiny example small enough to work out by hand, and
2. against the equivalent PyTorch function on random inputs, in float64.

PyTorch is used here only as a reference to compare numbers with; src.models.numpy_cnn
does not import it.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest tests.test_numpy_cnn -v
"""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from src.models import numpy_cnn as nc

TOL = dict(rtol=1e-10, atol=1e-12)


def t(a):
    """NumPy array -> float64 torch tensor."""
    return torch.from_numpy(np.asarray(a, dtype=np.float64))


class HandWorkedExamples(unittest.TestCase):
    """Small cases whose answers were worked out on paper, independent of PyTorch."""

    def test_conv2d_by_hand(self):
        # One 3x3 input, one 2x2 filter, stride 1, no padding -> 2x2 output.
        x = np.array([[[[1, 2, 3],
                        [4, 5, 6],
                        [7, 8, 9]]]], dtype=float)
        w = np.array([[[[1, 0],
                        [0, -1]]]], dtype=float)
        b = np.array([10.0])
        # top-left: 1*1 + 2*0 + 4*0 + 5*(-1) + 10 = 6; every window gives the same: a - e = -4
        expected = np.array([[[[6, 6],
                               [6, 6]]]], dtype=float)
        np.testing.assert_allclose(nc.conv2d(x, w, b), expected)

    def test_relu_by_hand(self):
        np.testing.assert_array_equal(nc.relu(np.array([-2.0, 0.0, 3.5])), [0.0, 0.0, 3.5])

    def test_max_pool_by_hand(self):
        x = np.array([[[[1, 3, 2, 0],
                        [4, 2, 1, 5],
                        [0, 1, 7, 2],
                        [6, 2, 3, 1]]]], dtype=float)
        expected = np.array([[[[4, 5],
                               [6, 7]]]], dtype=float)
        np.testing.assert_array_equal(nc.max_pool2d(x, 2, 2), expected)

    def test_flatten_order_is_channel_row_column(self):
        x = np.arange(2 * 2 * 3).reshape(1, 2, 2, 3)
        np.testing.assert_array_equal(nc.flatten(x), np.arange(12).reshape(1, 12))

    def test_dense_by_hand(self):
        x = np.array([[1.0, 2.0]])
        w = np.array([[1.0, 1.0], [2.0, -1.0], [0.0, 3.0]])  # (out=3, in=2)
        b = np.array([0.5, 0.0, -1.0])
        np.testing.assert_allclose(nc.dense(x, w, b), [[3.5, 0.0, 5.0]])

    def test_softmax_by_hand(self):
        p = nc.softmax(np.array([[0.0, np.log(3.0)]]))
        np.testing.assert_allclose(p, [[0.25, 0.75]])

    def test_cross_entropy_by_hand(self):
        # p(true class) = 0.75 -> loss = -ln 0.75
        loss = nc.cross_entropy(np.array([[0.0, np.log(3.0)]]), np.array([1]))
        self.assertAlmostEqual(loss, -np.log(0.75), places=12)


class AgainstPyTorch(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_conv2d_matches_torch(self):
        cases = [  # (N, C_in, H, W, C_out, k, stride, padding)
            (1, 1, 5, 5, 1, 3, 1, 0),
            (2, 3, 9, 7, 4, 3, 1, 1),
            (2, 3, 10, 11, 5, 3, 2, 1),
            (1, 2, 8, 8, 3, 5, 1, 2),
            (1, 4, 6, 9, 2, 1, 1, 0),
        ]
        for n, cin, h, w_, cout, k, s, p in cases:
            with self.subTest(case=(n, cin, h, w_, cout, k, s, p)):
                x = self.rng.normal(size=(n, cin, h, w_))
                w = self.rng.normal(size=(cout, cin, k, k))
                b = self.rng.normal(size=cout)
                ours = nc.conv2d(x, w, b, stride=s, padding=p)
                ref = F.conv2d(t(x), t(w), t(b), stride=s, padding=p).numpy()
                self.assertEqual(ours.shape, ref.shape)
                np.testing.assert_allclose(ours, ref, **TOL)

    def test_conv_output_size_formula(self):
        self.assertEqual(nc.conv_output_size(128, 3, 1, 1), 128)
        self.assertEqual(nc.conv_output_size(128, 3, 1, 0), 126)
        self.assertEqual(nc.conv_output_size(128, 2, 2, 0), 64)
        self.assertEqual(nc.conv_output_size(7, 2, 2, 0), 3)  # floor

    def test_relu_matches_torch(self):
        x = self.rng.normal(size=(2, 3, 4, 5))
        np.testing.assert_array_equal(nc.relu(x), F.relu(t(x)).numpy())

    def test_max_pool_matches_torch(self):
        for size, k, s in [((2, 3, 8, 8), 2, 2), ((1, 2, 7, 9), 2, 2), ((1, 1, 9, 9), 3, 2)]:
            with self.subTest(size=size, k=k, s=s):
                x = self.rng.normal(size=size)
                ref = F.max_pool2d(t(x), kernel_size=k, stride=s).numpy()
                np.testing.assert_array_equal(nc.max_pool2d(x, k, s), ref)

    def test_flatten_matches_torch(self):
        x = self.rng.normal(size=(2, 3, 4, 5))
        np.testing.assert_array_equal(nc.flatten(x), torch.flatten(t(x), 1).numpy())

    def test_dense_matches_torch(self):
        x = self.rng.normal(size=(4, 10))
        w = self.rng.normal(size=(3, 10))
        b = self.rng.normal(size=3)
        np.testing.assert_allclose(nc.dense(x, w, b), F.linear(t(x), t(w), t(b)).numpy(), **TOL)

    def test_softmax_matches_torch_and_is_stable(self):
        z = self.rng.normal(size=(5, 3)) * 10
        z[0] = [1000.0, 999.0, -1000.0]  # would overflow exp() without the max shift
        p = nc.softmax(z)
        self.assertTrue(np.all(np.isfinite(p)))
        np.testing.assert_allclose(p.sum(axis=1), 1.0, **TOL)
        np.testing.assert_allclose(p, F.softmax(t(z), dim=1).numpy(), **TOL)

    def test_cross_entropy_matches_torch(self):
        z = self.rng.normal(size=(6, 3)) * 5
        z[0] = [800.0, -800.0, 0.0]
        y = np.array([0, 1, 2, 2, 1, 0])
        ref = F.cross_entropy(t(z), torch.from_numpy(y)).item()
        self.assertAlmostEqual(nc.cross_entropy(z, y), ref, places=10)
        per = nc.cross_entropy(z, y, reduction="none")
        np.testing.assert_allclose(per, F.cross_entropy(t(z), torch.from_numpy(y), reduction="none").numpy(), **TOL)


class FullForwardPass(unittest.TestCase):
    def test_whole_network_matches_torch(self):
        params = nc.init_params(in_channels=3, image_size=32, seed=1)
        rng = np.random.default_rng(2)
        x = rng.uniform(0, 1, size=(2, 3, 32, 32))
        y = np.array([0, 2])

        out = nc.forward(x, params, y)

        tx = t(x)
        a = F.max_pool2d(F.relu(F.conv2d(tx, t(params["conv1_w"]), t(params["conv1_b"]), padding=1)), 2, 2)
        a = F.max_pool2d(F.relu(F.conv2d(a, t(params["conv2_w"]), t(params["conv2_b"]), padding=1)), 2, 2)
        logits = F.linear(torch.flatten(a, 1), t(params["fc_w"]), t(params["fc_b"]))

        np.testing.assert_allclose(out["pool2"], a.numpy(), **TOL)
        np.testing.assert_allclose(out["logits"], logits.numpy(), **TOL)
        np.testing.assert_allclose(out["probs"], F.softmax(logits, 1).numpy(), **TOL)
        self.assertAlmostEqual(out["loss"], F.cross_entropy(logits, torch.from_numpy(y)).item(), places=10)

    def test_shapes_for_128px_leaf(self):
        params = nc.init_params(in_channels=3, image_size=128, seed=0)
        x = np.zeros((1, 3, 128, 128))
        out = nc.forward(x, params)
        expected = {
            "input": (1, 3, 128, 128),
            "conv1": (1, 8, 128, 128), "relu1": (1, 8, 128, 128), "pool1": (1, 8, 64, 64),
            "conv2": (1, 16, 64, 64), "relu2": (1, 16, 64, 64), "pool2": (1, 16, 32, 32),
            "flat": (1, 16 * 32 * 32), "logits": (1, 3), "probs": (1, 3),
        }
        for name, shape in expected.items():
            with self.subTest(stage=name):
                self.assertEqual(out[name].shape, shape)
        self.assertNotIn("loss", out)  # no label given -> no loss

    def test_bad_input_is_rejected(self):
        params = nc.init_params(in_channels=3, image_size=16, seed=0)
        with self.assertRaises(ValueError):
            nc.forward(np.zeros((3, 16, 16)), params)  # missing batch axis
        with self.assertRaises(ValueError):
            nc.conv2d(np.zeros((1, 2, 5, 5)), np.zeros((1, 3, 3, 3)), np.zeros(1))  # channel mismatch


if __name__ == "__main__":
    unittest.main()
