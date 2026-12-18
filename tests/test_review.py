"""Tests for the label-review tools: the review page and the apply step.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest tests.test_review -v
"""
import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

from src.data import apply_review, review_page, splits


def index_row(iid, shape, include="True", quarantined="False", folder="sp1"):
    return {"image_id": iid, "image_path": f"dataset/raw/x/{iid}.jpg", "species": folder, "species_folder": folder,
            "final_shape": shape, "shape_detail": "", "confidence_level": "High", "mask_ok": "True",
            "check_reasons": "", "visual_note": "", "is_quarantined": quarantined, "proposed_include": include,
            "decision_source": "species-level visual", "reviewer": "Claude (AI)", "human_verified": "False"}


def review_row(iid, ai, human, reviewer="PB"):
    decision = "unsure" if human == "Unsure" else ("agree" if human == ai else "changed")
    return {"image_id": iid, "ai_label": ai, "human_label": human, "decision": decision, "method": "individual",
            "note": "", "reviewer": reviewer, "decided_at": "2026-12-18T10:00:00Z"}


class ApplyReviewTests(unittest.TestCase):
    def setUp(self):
        self.index = [index_row("a", "Ovate"), index_row("b", "Cordate"), index_row("c", "Lanceolate"),
                      index_row("d", "Ovate"), index_row("e", "Other", include="False"),
                      index_row("q", "Cordate", include="False", quarantined="True")]

    def test_agree_change_unsure_and_unreviewed(self):
        review = [review_row("a", "Ovate", "Ovate"), review_row("b", "Cordate", "Ovate"),
                  review_row("c", "Lanceolate", "Other"), review_row("d", "Ovate", "Unsure")]
        out = {r["image_id"]: r for r in apply_review.apply(self.index, review)}
        self.assertEqual((out["a"]["final_shape"], out["a"]["human_verified"], out["a"]["proposed_include"]),
                         ("Ovate", "True", "True"))
        self.assertEqual((out["b"]["final_shape"], out["b"]["ai_final_shape"], out["b"]["proposed_include"]),
                         ("Ovate", "Cordate", "True"))
        self.assertEqual((out["c"]["final_shape"], out["c"]["proposed_include"]), ("Other", "False"))
        self.assertEqual((out["d"]["final_shape"], out["d"]["human_verified"], out["d"]["proposed_include"]),
                         ("Ovate", "False", "False"))
        # not reviewed: untouched AI values
        self.assertEqual((out["e"]["human_verified"], out["e"]["human_label"], out["e"]["reviewer"]),
                         ("False", "", "Claude (AI)"))
        self.assertIn("PB", out["a"]["reviewer"])

    def test_quarantined_species_stays_excluded(self):
        out = apply_review.apply(self.index, [review_row("q", "Cordate", "Cordate")])
        q = next(r for r in out if r["image_id"] == "q")
        self.assertEqual((q["human_verified"], q["proposed_include"]), ("True", "False"))

    def test_input_is_not_modified(self):
        before = json.dumps(self.index, sort_keys=True)
        apply_review.apply(self.index, [review_row("b", "Cordate", "Ovate")])
        self.assertEqual(json.dumps(self.index, sort_keys=True), before)

    def test_invalid_reviews_are_rejected(self):
        bad = [
            [review_row("zz", "Ovate", "Ovate")],                                 # unknown id
            [review_row("a", "Ovate", "Ovate"), review_row("a", "Ovate", "Ovate")],  # duplicate
            [review_row("a", "Ovate", "Round")],                                  # invalid label
            [review_row("a", "Cordate", "Ovate")],                                # stale AI label
            [review_row("a", "Ovate", "Ovate", reviewer=" ")],                    # no reviewer
        ]
        for review in bad:
            with self.subTest(review=review[0]), self.assertRaises(ValueError):
                apply_review.apply(self.index, review)

    def test_summary_lists_changes_and_unreviewed(self):
        out = apply_review.apply(self.index, [review_row("b", "Cordate", "Ovate")])
        text = apply_review.summary(out)
        self.assertIn("changed b", text)
        self.assertIn("NOT YET REVIEWED but included: 3", text)


class LabelsFileTests(unittest.TestCase):
    def test_splits_use_final_labels_when_present(self):
        original = splits.FINAL_CSV
        try:
            splits.FINAL_CSV = Path("does/not/exist.csv")
            self.assertEqual(splits.labels_csv(), splits.INDEX_CSV)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "final.csv"
                p.write_text("image_id,proposed_include\nx,True\ny,False\n", encoding="utf-8")
                splits.FINAL_CSV = p
                self.assertEqual(splits.labels_csv(), p)
                self.assertEqual([r["image_id"] for r in splits.eligible_rows()], ["x"])
        finally:
            splits.FINAL_CSV = original


class ReviewPageTests(unittest.TestCase):
    def test_page_lists_only_included_images_with_relative_paths(self):
        with tempfile.TemporaryDirectory() as d:
            idx = Path(d) / "idx.csv"
            rows = [index_row("a", "Ovate"), index_row("e", "Other", include="False"),
                    index_row("b", "Cordate", folder="sp0")]
            with idx.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            out = Path(d) / "page" / "review.html"
            self.assertEqual(review_page.build(idx, out), 2)
            html = out.read_text(encoding="utf-8")
            data = json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", html).group(1).replace("<\\/", "</"))
            self.assertEqual([x["image_id"] for x in data], ["b", "a"])  # sorted by species
            for x in data:  # every link leads to the photo of that row
                src = x["src"]
                target = (Path(src.removeprefix("file:///")) if src.startswith("file:///")
                          else (out.parent / src)).resolve()
                self.assertEqual(target, Path(f"dataset/raw/x/{x['image_id']}.jpg").resolve())
            self.assertNotIn("__ITEMS__", html)


if __name__ == "__main__":
    unittest.main()
