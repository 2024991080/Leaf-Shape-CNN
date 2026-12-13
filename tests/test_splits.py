"""Tests for species-grouped folds: no species may appear in two folds.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import csv
import unittest

from src.data import splits


def row(iid, species, shape):
    return {"image_id": iid, "species_folder": species, "species": species, "final_shape": shape,
            "confidence_level": "High", "mask_ok": "True", "proposed_include": "True"}


class AssignmentRuleTests(unittest.TestCase):
    def test_missing_species_is_rejected(self):
        with self.assertRaises(ValueError):
            splits.check_assignment([row("a", "unknown_species", "Ovate")])

    def test_fold_without_a_class_is_rejected(self):
        rows = [row("a", "s1", "Ovate"), row("b", "s2", "Lanceolate"), row("c", "s3", "Cordate"),
                row("d", "s4", "Ovate")]
        with self.assertRaises(ValueError):
            splits.check_assignment(rows, {"s1": 0, "s2": 0, "s3": 0, "s4": 1}, k=2)

    def test_outer_and_inner_splits_are_species_disjoint(self):
        folds = [{"image_id": str(i), "species_folder": f"s{i % 6}", "final_shape": "Ovate", "fold": i % 3}
                 for i in range(30)]
        for k in range(3):
            train, test = splits.outer_split(folds, k)
            self.assertFalse({r["species_folder"] for r in train} & {r["species_folder"] for r in test})
            for tr, va in splits.inner_splits(train):
                self.assertFalse({r["species_folder"] for r in tr} & {r["species_folder"] for r in va})
                self.assertFalse({r["species_folder"] for r in va} & {r["species_folder"] for r in test})


@unittest.skipUnless(splits.FOLDS_CSV.exists() and splits.INDEX_CSV.exists(), "split files missing")
class FoldFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with splits.FOLDS_CSV.open(encoding="utf-8", newline="") as f:
            cls.folds = list(csv.DictReader(f))
        cls.eligible = splits.eligible_rows()

    def test_every_eligible_image_is_assigned_once(self):
        self.assertEqual(sorted(r["image_id"] for r in self.folds),
                         sorted(r["image_id"] for r in self.eligible))

    def test_each_species_in_exactly_one_fold(self):
        seen = {}
        for r in self.folds:
            seen.setdefault(r["species_folder"], set()).add(r["fold"])
        self.assertTrue(all(len(v) == 1 for v in seen.values()), seen)

    def test_each_fold_holds_out_one_lanceolate_and_one_strong_cordate_species(self):
        for k in range(splits.K):
            rows = [r for r in self.folds if int(r["fold"]) == k]
            lanc = {r["species_folder"] for r in rows if r["final_shape"] == "Lanceolate"}
            strong_cordate = {r["species_folder"] for r in rows if r["final_shape"] == "Cordate"} & {
                "85_lipstic", "106_indian_tulip", "9_mandaram"}
            self.assertEqual(len(lanc), 1, (k, lanc))
            self.assertEqual(len(strong_cordate), 1, (k, strong_cordate))

    def test_only_target_classes(self):
        self.assertEqual({r["final_shape"] for r in self.folds}, set(splits.CLASSES))


if __name__ == "__main__":
    unittest.main()
