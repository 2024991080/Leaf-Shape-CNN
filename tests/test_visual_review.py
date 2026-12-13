"""Consistency tests for the reviewed label index and its confidence rules.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v

The index tests skip when the local review files are missing (for example in a
fresh clone without the dataset).
"""
import csv
import unittest
from pathlib import Path

from src.data import catalogue
from src.data import visual_review as vr


class ConfidenceRuleTests(unittest.TestCase):
    def test_agreement_raises_and_conflict_lowers(self):
        call = vr.Call("Cordate", "", "M", "")
        agree, _ = vr.confidence(call, "Cordate", "end notch", 1.3, True)
        conflict, _ = vr.confidence(call, "Lanceolate", "aspect ratio 4", 4.0, True)
        self.assertGreater(agree, vr.CLARITY_BASE["M"])
        self.assertLess(conflict, vr.CLARITY_BASE["M"])

    def test_bad_mask_ignores_measurement(self):
        call = vr.Call("Ovate", "", "H", "")
        a, _ = vr.confidence(call, "Lanceolate", "aspect ratio 4", 1.5, False)
        b, _ = vr.confidence(call, "Egg-shaped", "widest", 1.5, False)
        self.assertEqual(a, b)

    def test_unclear_outline_is_always_low(self):
        call = vr.Call("Other", "unclear", "H", "")
        score, _ = vr.confidence(call, "Other", "elliptic-like", 2.0, True)
        self.assertEqual(vr.level(score), "Low")

    def test_score_bounds_and_levels(self):
        self.assertEqual(vr.level(0.80), "High")
        self.assertEqual(vr.level(0.65), "Medium")
        self.assertEqual(vr.level(0.64), "Low")
        call = vr.Call("Lanceolate", "", "L", "")
        score, _ = vr.confidence(call, "Cordate", "end notch", 3.0, True)
        self.assertGreaterEqual(score, 0.30)


@unittest.skipUnless(vr.INDEX_CSV.exists() and vr.REVIEW_CSV.exists(), "local review files missing")
class IndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with vr.INDEX_CSV.open(encoding="utf-8", newline="") as f:
            cls.rows = list(csv.DictReader(f))
        cls.catalogue = catalogue.load_images()

    def test_one_row_per_image_in_catalogue_order(self):
        self.assertEqual([r["image_id"] for r in self.rows], [r["image_id"] for r in self.catalogue])
        self.assertEqual(len({r["image_id"] for r in self.rows}), len(self.rows))

    def test_phase2_images_were_each_judged_individually(self):
        phase2 = [r for r in self.rows if r["batch"] == "phase2"]
        self.assertEqual(len(phase2), 66)
        self.assertTrue(all(r["decision_source"] == "individual image review" for r in phase2))
        self.assertEqual(set(vr.INDIVIDUAL_CALLS), {r["image_id"] for r in phase2})

    def test_phase2_species_not_labelled_wholesale(self):
        for folder in vr.PHASE2_FOLDERS:
            labels = {(r["final_shape"], r["shape_detail"]) for r in self.rows if r["species_folder"] == folder}
            self.assertGreater(len(labels), 1, folder)

    def test_borderline_lanceolate_never_proposed(self):
        for iid, call in vr.INDIVIDUAL_CALLS.items():
            if call.clarity == "L":
                row = next(r for r in self.rows if r["image_id"] == iid)
                self.assertEqual(row["proposed_include"], "False", iid)

    def test_labels_and_levels_are_valid(self):
        for r in self.rows:
            self.assertIn(r["final_shape"], {"Ovate", "Lanceolate", "Cordate", "Other"})
            self.assertIn(r["confidence_level"], {"High", "Medium", "Low"})
            self.assertTrue(0.30 <= float(r["confidence"]) <= 0.97)

    def test_nothing_is_marked_human_verified(self):
        self.assertTrue(all(r["human_verified"] == "False" for r in self.rows))

    def test_proposed_rows_follow_the_inclusion_rule(self):
        for r in self.rows:
            expected = (r["final_shape"] in vr.TARGET_CLASSES and r["is_quarantined"] == "False"
                        and r["confidence_level"] != "Low")
            self.assertEqual(r["proposed_include"] == "True", expected, r["image_id"])

    def test_quarantined_species_never_proposed(self):
        for r in self.rows:
            if r["is_quarantined"] == "True":
                self.assertEqual(r["proposed_include"], "False")

    def test_every_image_file_exists(self):
        missing = [r["image_path"] for r in self.rows if not Path(r["image_path"]).exists()]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
