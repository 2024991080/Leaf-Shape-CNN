"""Tests for the Part B input pipeline, metrics and training loop.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest tests.test_training -v
"""
import unittest

import numpy as np
import torch
from sklearn import metrics as skm

from src.data import splits
from src.evaluation import metrics
from src.training import data, train


def synthetic_shapes(n_per_class=16, size=32, seed=0):
    """Three classes that do not change under 90-degree rotation or mirroring:
    0 = filled disk, 1 = ring, 2 = filled square. Random size, position and noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    xs, ys = [], []
    for cls in range(3):
        for _ in range(n_per_class):
            cy, cx = rng.uniform(12, 20, 2)
            r = rng.uniform(6, 9)
            if cls == 0:
                img = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
            elif cls == 1:
                d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
                img = (d <= r) & (d >= r - 2.5)
            else:
                img = (abs(yy - cy) <= r * 0.8) & (abs(xx - cx) <= r * 0.8)
            img = np.clip(img * 200 + 30 + rng.normal(0, 10, (size, size)), 0, 255)
            xs.append(img[None])
            ys.append(cls)
    return torch.from_numpy(np.stack(xs).astype(np.uint8)), torch.tensor(ys)


class MetricTests(unittest.TestCase):
    def test_against_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            yt = rng.integers(0, 3, 50)
            yp = np.where(rng.random(50) < 0.6, yt, rng.integers(0, 3, 50))
            cm = metrics.confusion_matrix(yt, yp)
            np.testing.assert_array_equal(cm, skm.confusion_matrix(yt, yp, labels=[0, 1, 2]))
            self.assertAlmostEqual(metrics.balanced_accuracy(cm), skm.balanced_accuracy_score(yt, yp))
            self.assertAlmostEqual(metrics.macro_f1(cm), skm.f1_score(yt, yp, average="macro"))
            self.assertAlmostEqual(metrics.accuracy(cm), skm.accuracy_score(yt, yp))

    def test_constant_guess_has_balanced_accuracy_one_third(self):
        cm = metrics.confusion_matrix([0] * 6 + [1] * 2 + [2] * 2, [0] * 10)
        self.assertAlmostEqual(metrics.accuracy(cm), 0.6)
        self.assertAlmostEqual(metrics.balanced_accuracy(cm), 1 / 3)


class PipelineTests(unittest.TestCase):
    def test_dihedral_gives_8_distinct_symmetries(self):
        x = torch.arange(9.0).reshape(1, 3, 3)
        outs = {tuple(data.dihedral(x, k, f).flatten().tolist()) for k in range(4) for f in (False, True)}
        self.assertEqual(len(outs), 8)

    def test_augment_keeps_shape_range_and_pixel_values_without_jitter(self):
        x = torch.rand(5, 3, 16, 16)
        g = torch.Generator().manual_seed(0)
        out = data.augment(x, g, jitter=False)
        self.assertEqual(out.shape, x.shape)
        for i in range(5):  # a rotation/mirror only moves pixels around
            self.assertTrue(torch.equal(out[i].flatten().sort().values, x[i].flatten().sort().values))
        jittered = data.augment(x, g, jitter=True)
        self.assertTrue(jittered.min() >= 0 and jittered.max() <= 1)

    def test_normaliser_uses_training_statistics(self):
        x = torch.randint(0, 256, (10, 3, 8, 8), dtype=torch.uint8)
        norm = data.Normaliser(x)
        z = norm(x.float() / 255)
        self.assertTrue(torch.allclose(z.mean(dim=(0, 2, 3)), torch.zeros(3), atol=1e-5))
        self.assertTrue(torch.allclose(z.std(dim=(0, 2, 3)), torch.ones(3), atol=1e-4))

    def test_batches_cover_every_index_once(self):
        g = torch.Generator().manual_seed(0)
        idx = torch.cat(list(data.batches(70, 32, shuffle=True, gen=g)))
        self.assertEqual(sorted(idx.tolist()), list(range(70)))

    def test_class_weights(self):
        w = train.class_weights(torch.tensor([0, 0, 0, 0, 1, 1, 2, 2]))
        torch.testing.assert_close(w, torch.tensor([8 / 12, 8 / 6, 8 / 6]))
        with self.assertRaises(ValueError):
            train.class_weights(torch.tensor([0, 0, 1]))


class TrainingLoopTests(unittest.TestCase):
    def test_loop_learns_a_simple_task(self):
        """If the loop is wired correctly (forward, loss, zero_grad, backward, step),
        a small CNN must learn three easy shapes. This checks the loop, not the leaves."""
        x, y = synthetic_shapes()
        _, _, hist = train.fit("gap", x, y, in_channels=1, jitter=False, epochs=25,
                               batch_size=16, lr=3e-3, seed=0, log=lambda *_: None)
        self.assertLess(hist[-1]["train_loss"], 0.5 * hist[0]["train_loss"])
        self.assertGreaterEqual(hist[-1]["train_bal_acc"], 0.8)

    def test_same_seed_gives_identical_history(self):
        x, y = synthetic_shapes(n_per_class=6)
        kw = dict(in_channels=1, jitter=True, epochs=2, batch_size=8, seed=3, log=lambda *_: None)
        h1 = train.fit("flatten", x, y, x, y, **kw)[2]
        h2 = train.fit("flatten", x, y, x, y, **kw)[2]
        for a, b in zip(h1, h2):
            self.assertEqual(a["train_loss"], b["train_loss"])
            self.assertEqual(a["val_loss"], b["val_loss"])


@unittest.skipUnless(data.PROCESSED.joinpath("color_128").is_dir() and splits.FOLDS_CSV.exists(),
                     "local processed images missing")
class RealDataTests(unittest.TestCase):
    def test_load_images_and_labels(self):
        rows = data.load_rows()[:5]
        for variant, c in data.VARIANTS.items():
            x, y = data.load_images(rows, variant)
            self.assertEqual((x.shape, x.dtype), ((5, c, 128, 128), torch.uint8))
            self.assertEqual(y.tolist(), [splits.CLASSES.index(r["final_shape"]) for r in rows])

    def test_inner_and_final_runs_never_include_the_test_fold(self):
        rows = data.load_rows()
        for test_fold in range(3):
            train_rows, test_rows = splits.outer_split(rows, test_fold)
            test_species = {r["species_folder"] for r in test_rows}
            self.assertFalse(test_species & {r["species_folder"] for r in train_rows})


if __name__ == "__main__":
    unittest.main()
