"""Integrity of the local raw images, manifests and catalogue.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v

Skipped when the local dataset is missing (for example in a fresh clone).
"""
import csv
import hashlib
import re
import unittest
from pathlib import Path

from src.data import catalogue

# SHA-256 of files that must never change, recorded on 2026-12-12.
ORIGINAL_MANIFEST_SHA256 = "2eb8094f68d1ba2911ca0ba68fee91752154ba8f2637e9392bdeb0af6b83cd27"
REVIEW_SHEET_SHA256 = "35b2d3b6ffc49043b1d16fb21ba2383459ff63fb8d05a746a69f1bf109b7d205"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


HAVE_DATA = catalogue.MANIFEST_ORIGINAL.exists() and catalogue.MANIFEST_PHASE2.exists()


@unittest.skipUnless(HAVE_DATA, "local dataset missing")
class RawDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = read(catalogue.MANIFEST_ORIGINAL)
        cls.phase2 = read(catalogue.MANIFEST_PHASE2)

    def test_protected_files_unchanged(self):
        self.assertEqual(sha256(catalogue.MANIFEST_ORIGINAL), ORIGINAL_MANIFEST_SHA256)
        self.assertEqual(sha256(catalogue.REVIEW_CSV), REVIEW_SHEET_SHA256)

    def test_original_825_images_unchanged(self):
        self.assertEqual(len(self.original), 825)
        changed = [r["path"] for r in self.original
                   if sha256(catalogue.RAW_DIR / r["path"]) != r["sha256"]]
        self.assertEqual(changed, [])

    def test_phase2_images_match_manifest(self):
        self.assertEqual(len(self.phase2), 66)
        counts = {f: sum(r["folder"] == f for r in self.phase2) for f in ("41_mango", "67_golden_trumphet")}
        self.assertEqual(counts, {"41_mango": 34, "67_golden_trumphet": 32})
        for r in self.phase2:
            path = catalogue.RAW_DIR / r["path"]
            self.assertEqual(sha256(path), r["sha256"], r["path"])
            self.assertEqual(path.stat().st_size, int(r["bytes"]))
            self.assertTrue(r["source_url"].endswith(r["path"]))
            self.assertEqual(r["format"], "JPEG")

    def test_no_duplicate_images(self):
        hashes = [r["sha256"] for r in self.original + self.phase2]
        self.assertEqual(len(hashes), len(set(hashes)))

    def test_no_stray_files_on_disk(self):
        listed = {r["path"] for r in self.original + self.phase2}
        on_disk = {p.relative_to(catalogue.RAW_DIR).as_posix()
                   for p in catalogue.RAW_DIR.rglob("*") if p.is_file()}
        self.assertEqual(on_disk - listed, set(), "files on disk that no manifest lists (.part files?)")
        self.assertEqual(listed - on_disk, set(), "manifest rows without a file")

    def test_combined_manifest_keeps_every_record(self):
        if not catalogue.MANIFEST_ALL.exists():
            self.skipTest("combined manifest not built")
        combined = read(catalogue.MANIFEST_ALL)
        self.assertEqual(len(combined), 891)
        for old, new in zip(self.original, combined[:825]):
            self.assertEqual({k: new[k] for k in old}, old)
            self.assertEqual(new["batch"], "stage1a")
        self.assertEqual([r["sha256"] for r in combined[825:]], [r["sha256"] for r in self.phase2])


@unittest.skipUnless(HAVE_DATA and catalogue.REVIEW_CSV.exists(), "local dataset missing")
class CatalogueTests(unittest.TestCase):
    def test_catalogue_lists_every_image_once(self):
        rows = catalogue.load_images()
        self.assertEqual(len(rows), 891)
        self.assertEqual(len({r["image_id"] for r in rows}), 891)
        self.assertTrue(all(Path(r["image_path"]).is_file() for r in rows))

    def test_ids_follow_the_folder_and_sort_order(self):
        rows = [r for r in catalogue.load_images() if r["batch"] == "phase2"]
        for folder in ("41_mango", "67_golden_trumphet"):
            items = [r for r in rows if r["species_folder"] == folder]
            names = [Path(r["image_path"]).name for r in items]
            self.assertEqual(names, sorted(names))
            for k, r in enumerate(items, 1):
                self.assertEqual(r["image_id"], f"IL{int(folder.split('_')[0]):03d}-{k:02d}")
                self.assertRegex(r["image_id"], r"^IL\d{3}-\d{2}$")

    def test_source_url_keeps_quarantined_folder_name(self):
        url = catalogue.source_url("dataset/raw/indic_leaf/_quarantine/51_snoutbean/level_0/x.jpg")
        self.assertTrue(url.endswith("indic_leaf_dataset/51_snoutbean/level_0/x.jpg"))
        self.assertNotIn("_quarantine", url)


if __name__ == "__main__":
    unittest.main()
