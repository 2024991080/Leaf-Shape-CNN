"""Tests for aspect-preserving preprocessing, on synthetic images.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.data.preprocess import cut_square, letterbox, load_image, process, square_box

PAPER = (225, 228, 230)   # BGR
LEAF = (40, 120, 50)      # BGR, saturated green


def synthetic_photo(w=1024, h=768, leaf_w=600, leaf_h=120, angle=0.0) -> np.ndarray:
    img = np.full((h, w, 3), PAPER, np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (leaf_w // 2, leaf_h // 2), angle, 0, 360, LEAF, -1)
    return img


def leaf_extent(binary: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(binary)
    return xs.max() - xs.min() + 1, ys.max() - ys.min() + 1


class LetterboxTests(unittest.TestCase):
    def test_output_is_square_and_keeps_proportions(self):
        img = np.zeros((100, 400), np.uint8)
        img[40:60, 50:350] = 255                      # 300 x 20 bar: aspect 15
        out = letterbox(img, 128, 0)
        self.assertEqual(out.shape, (128, 128))
        w, h = leaf_extent(out > 127)
        self.assertAlmostEqual(w / h, 15, delta=2.0)

    def test_square_box_and_cut_square(self):
        self.assertEqual(square_box((10, 20, 110, 40)), (10, -20, 110, 80))
        img = np.arange(100, dtype=np.uint8).reshape(10, 10)
        sq = cut_square(img, (-2, 0, 8, 10), 7)
        self.assertEqual(sq.shape, (10, 10))
        self.assertTrue((sq[:, :2] == 7).all())
        self.assertTrue((sq[:, 2:] == img[:, :8]).all())

    def test_mirrored_fill_has_no_flat_band(self):
        img = np.tile(np.arange(10, dtype=np.uint8), (10, 1))   # horizontal gradient
        sq = cut_square(img, (-3, 0, 7, 10))
        self.assertEqual(list(sq[0, :4]), [3, 2, 1, 0])          # mirrored, not a constant


class ProcessTests(unittest.TestCase):
    def test_narrow_leaf_keeps_its_aspect_ratio(self):
        out = process(synthetic_photo(leaf_w=600, leaf_h=120), 128)
        w, h = leaf_extent(out["silhouette"] > 0)
        self.assertAlmostEqual(w / h, 5.0, delta=0.6)

    def test_round_leaf_stays_round(self):
        out = process(synthetic_photo(leaf_w=300, leaf_h=300), 128)
        w, h = leaf_extent(out["silhouette"] > 0)
        self.assertAlmostEqual(w / h, 1.0, delta=0.1)

    def test_variants_shapes_and_values(self):
        out = process(synthetic_photo(), 96)
        self.assertEqual(out["color"].shape, (96, 96, 3))
        self.assertEqual(out["gray"].shape, (96, 96))
        self.assertEqual(set(np.unique(out["silhouette"])) <= {0, 255}, True)

    def test_leaf_fills_most_of_the_frame_after_cropping(self):
        # A small leaf in a big photo is enlarged: the long side covers roughly 1/(1 + 2*margin).
        out = process(synthetic_photo(leaf_w=200, leaf_h=60), 128)
        w, _ = leaf_extent(out["silhouette"] > 0)
        self.assertGreater(w, 0.6 * 128)

    def test_no_seam_in_colour_variant_for_wide_leaf(self):
        # Leaf spanning most of the frame width forces the square past the photo edge.
        out = process(synthetic_photo(leaf_w=900, leaf_h=80), 128)["color"]
        top_row = out[0].astype(int)
        self.assertLess(np.abs(top_row - np.array(PAPER)).max(), 25)


class OrientationTests(unittest.TestCase):
    def test_exif_rotation_is_applied_when_loading(self):
        img = Image.new("RGB", (40, 20), "white")
        exif = Image.Exif()
        exif[0x0112] = 6                       # "rotate 90 degrees clockwise to display"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rot.jpg"
            img.save(path, exif=exif.tobytes())
            loaded = load_image(path)
        self.assertEqual(loaded.shape[:2], (40, 20))   # upright: taller than wide


if __name__ == "__main__":
    unittest.main()
