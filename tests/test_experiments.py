"""Tests for the Part 5 runner, the report and the Part 6 plots, on synthetic data only.

No real leaf result is produced by these tests.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest tests.test_experiments -v
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data.splits import CLASSES
from src.evaluation import report
from src.experiments import cv
from src.training import train
from src.visualization import plots
from tests.test_training import synthetic_shapes


def synthetic_cv_data(n_per_class=12):
    """Synthetic images with 3 folds x 3 'species' (one per class per fold).
    Pixel (0, 0) of image i holds i, so a test can tell which images were used where."""
    x, y = synthetic_shapes(n_per_class=n_per_class)
    x = x.clone()
    rows = []
    for i in range(len(y)):
        x[i, 0, 0, 0] = i
        fold = i % 3
        rows.append({"image_id": f"S{i:03d}", "species_folder": f"sp_{int(y[i])}_{fold}",
                     "species": f"species {int(y[i])}-{fold}", "final_shape": CLASSES[int(y[i])],
                     "mask_ok": "True" if i % 4 else "False", "confidence_level": "High", "fold": fold})
    return x, y, rows


class ChooseEpochsTests(unittest.TestCase):
    def test_smooth(self):
        np.testing.assert_allclose(cv.smooth(np.array([0, 3, 0, 3.0])), [1.5, 1, 2, 1.5])

    def test_picks_best_smoothed_mean_and_breaks_ties_early(self):
        h = lambda vals: [{"val_bal_acc": v} for v in vals]
        self.assertEqual(cv.choose_epochs([h([0.3, 0.5, 0.7, 0.7, 0.7, 0.6])], width=1), 3)
        # a single spike is smoothed away in favour of a stable plateau
        self.assertEqual(cv.choose_epochs([h([0.3, 0.9, 0.3, 0.6, 0.7, 0.7, 0.7])], width=3), 6)
        # mean over runs
        self.assertEqual(cv.choose_epochs([h([0.9, 0.1, 0.5]), h([0.1, 0.8, 0.5])], width=1), 1)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.rows = synthetic_cv_data()
        cls.calls = []
        real_fit = train.fit

        def spy(arch, x_train, y_train, x_val=None, y_val=None, **kw):
            cls.calls.append({"train": set(x_train[:, 0, 0, 0].tolist()),
                              "val": set(x_val[:, 0, 0, 0].tolist()) if x_val is not None else set(),
                              "epochs": kw["epochs"]})
            return real_fit(arch, x_train, y_train, x_val, y_val, **kw)

        train.fit = spy
        try:
            cls.results = cv.run(["flatten", "gap"], cls.x, cls.y, cls.rows, seeds=[0, 1], max_epochs=3,
                                 in_channels=1, jitter=False, train_kw={"batch_size": 8}, log=lambda *_: None)
        finally:
            train.fit = real_fit

    def test_number_of_trainings(self):
        # per arch and fold: 2 seeds x (2 inner + 1 final) = 6; 2 archs x 3 folds -> 36
        self.assertEqual(len(self.calls), 36)

    def test_test_fold_never_used_for_training_or_validation(self):
        # cv.run calls train.fit in a fixed order: for arch, for test fold k:
        # 2 seeds x 2 inner runs, then 2 final runs -> calls 6k .. 6k+5 (per arch) belong to fold k
        folds = np.array([r["fold"] for r in self.rows])
        for j, c in enumerate(self.calls):
            k = (j // 6) % 3
            test_ids = set(np.flatnonzero(folds == k).tolist())
            self.assertFalse(test_ids & (c["train"] | c["val"]), f"call {j} used test fold {k}")
            self.assertFalse(c["train"] & c["val"], "training and validation images overlap")
            if c["val"]:  # inner run: train and validation are two different training folds
                self.assertEqual(len(c["train"]) + len(c["val"]), int((folds != k).sum()))
            else:         # final run: all training folds
                self.assertEqual(c["train"], set(np.flatnonzero(folds != k).tolist()))
        self.assertEqual([r["test_fold"] for r in self.results], [0, 1, 2, 0, 1, 2])

    def test_predictions_cover_each_image_once_per_arch_and_seed(self):
        preds = [p for r in self.results for p in r["predictions"]]
        self.assertEqual(len(preds), 2 * 2 * len(self.rows))
        for arch in ("flatten", "gap"):
            for seed in (0, 1):
                ids = [p["image_id"] for p in preds if p["arch"] == arch and p["seed"] == seed]
                self.assertEqual(sorted(ids), sorted(r["image_id"] for r in self.rows))
        for p in preds:  # each image is predicted by the model of its own fold
            self.assertEqual(p["test_fold"], next(r["fold"] for r in self.rows if r["image_id"] == p["image_id"]))
            self.assertAlmostEqual(sum(p[f"p_{c}"] for c in CLASSES), 1.0, places=4)

    def test_final_runs_use_the_chosen_epochs(self):
        finals = [c for c in self.calls if not c["val"]]
        self.assertEqual(len(finals), 12)
        chosen = sorted(r["chosen_epochs"] for r in self.results for _ in range(2))
        self.assertEqual(sorted(c["epochs"] for c in finals), chosen)

    def test_save_report_and_figures(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            cv.save(self.results, out, {"name": "synthetic", "variant": "gray", "seeds": [0, 1],
                                        "max_epochs": 3, "provisional": True,
                                        "labels": {"images": 36, "human_verified": 0}})
            for f in ("summary.json", "predictions.csv", "histories.json"):
                self.assertTrue((out / f).is_file(), f)
            self.assertEqual(len(list((out / "models").glob("*.pt"))), 12)
            text = report.markdown(out)
            self.assertIn("PROVISIONAL", text)
            self.assertIn("Paired comparison", text)
            self.assertIn("mask_ok = True images only", text)
            hist = json.loads((out / "histories.json").read_text(encoding="utf-8"))
            plots.learning_curves(hist[0], out / "fig" / "lc.png")
            preds = report.load_predictions(out / "predictions.csv")
            plots.arch_comparison(report.fold_seed_scores(preds), out / "fig" / "cmp.png")
            plots.confusion_matrix(report.pooled_cm(preds, "gap"), CLASSES, out / "fig" / "cm.png")
            for name in ("lc.png", "cmp.png", "cm.png"):
                self.assertGreater((out / "fig" / name).stat().st_size, 1000)


class ReportTests(unittest.TestCase):
    def preds(self):
        """2 archs x 2 folds x 1 seed; hand-checkable scores."""
        out = []
        def add(arch, fold, pairs):
            for i, (t, p) in enumerate(pairs):
                out.append({"arch": arch, "seed": "0", "test_fold": str(fold), "image_id": f"{arch}{fold}{i}",
                            "species_folder": f"s{t}", "species": f"s{t}", "true": t, "pred": p, "mask_ok": "True"})
        O, L, C = CLASSES
        add("flatten", 0, [(O, O), (L, O), (C, C)])          # recalls 1, 0, 1 -> 2/3
        add("flatten", 1, [(O, O), (L, L), (C, O)])          # 1, 1, 0 -> 2/3
        add("gap", 0, [(O, O), (L, L), (C, C)])              # 1
        add("gap", 1, [(O, L), (L, L), (C, C)])              # 0, 1, 1 -> 2/3
        return out

    def test_scores_summary_and_paired_difference(self):
        s = report.fold_seed_scores(self.preds())
        self.assertAlmostEqual(s[("flatten", 0, 0)]["bal_acc"], 2 / 3)
        self.assertAlmostEqual(s[("gap", 0, 0)]["bal_acc"], 1.0)
        summ = report.arch_summary(s)
        self.assertAlmostEqual(summ["gap"]["bal_acc"]["mean"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(summ["flatten"]["bal_acc"]["std_over_folds"], 0.0)
        d = report.paired_difference(s, "flatten", "gap")
        self.assertEqual((d["pairs"], d["b_better"], d["a_better"], d["ties"]), (2, 1, 0, 1))
        self.assertAlmostEqual(d["mean"], (1 / 3 + 0) / 2)

    def test_pooled_cm_and_species_table(self):
        p = self.preds()
        cm = report.pooled_cm(p, "flatten")
        self.assertEqual(cm.sum(), 6)
        self.assertEqual(cm[1, 0], 1)  # one Lanceolate predicted Ovate
        table = report.species_table(p, "gap")
        self.assertEqual(sum(r["images"] for r in table), 6)


class PlotTests(unittest.TestCase):
    def test_image_plots_write_files(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            plots.first_layer_filters(np.random.default_rng(0).normal(size=(16, 3, 3, 3)), d / "f3.png")
            plots.first_layer_filters(np.random.default_rng(0).normal(size=(16, 1, 3, 3)), d / "f1.png")
            img = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype(np.uint8)
            maps = [np.random.default_rng(i).random((16 * 2 ** i, 16 // 2 ** i, 16 // 2 ** i)) for i in range(4)]
            plots.feature_maps(img, maps, d / "fm.png")
            plots.gallery([(img, "a -> b (0.90)")] * 3, d / "g.png")
            for f in ("f3.png", "f1.png", "fm.png", "g.png"):
                self.assertGreater((d / f).stat().st_size, 1000)


class LabelStatusTests(unittest.TestCase):
    def test_counts_verified_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "idx.csv"
            with p.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "human_verified"])
                w.writerows([["a", "True"], ["b", "False"], ["c", "True"]])
            s = cv.label_status([{"image_id": "a"}, {"image_id": "b"}], p)
            self.assertEqual((s["images"], s["human_verified"], s["all_verified"]), (2, 1, False))


if __name__ == "__main__":
    unittest.main()
