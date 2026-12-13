"""Tests for leaf measurements and the rule-based shape suggestion, on synthetic masks.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import math
import unittest

import cv2
import numpy as np

from src.data.morphometrics import measure_leaf, rule_based_shape

SIZE = 512


def polygon_mask(points: np.ndarray, angle_deg: float = 0.0) -> np.ndarray:
    """Fill a polygon (centred at the origin) into a SIZE x SIZE mask, rotated by angle_deg."""
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    pts = points @ rot.T + SIZE / 2
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def profile_leaf(length: float, half_width, n: int = 400) -> np.ndarray:
    """Outline of a leaf along the x axis; half_width(t) for t in [-1, 1] gives the blade width."""
    t = np.linspace(-1, 1, n)
    w = np.array([half_width(v) for v in t])
    x = t * length / 2
    top = np.stack([x, w], 1)
    bottom = np.stack([x[::-1], -w[::-1]], 1)
    return np.vstack([top, bottom])


def ellipse(aspect: float, length: float = 400):
    return profile_leaf(length, lambda t: (length / aspect / 2) * math.sqrt(max(0.0, 1 - t * t)))


def egg(length: float = 360, aspect: float = 1.6):
    # Width peaks well off-centre: an ovate or obovate outline.
    half = length / aspect / 2
    return profile_leaf(length, lambda t: half * math.sqrt(max(0.0, 1 - t * t)) * (1 + 0.45 * t) / 1.2)


def heart_mask(angle_deg: float = 0.0) -> np.ndarray:
    """Two overlapping lobes plus a pointed apex: a cordate outline with a clear sinus."""
    mask = np.zeros((SIZE, SIZE), np.uint8)
    c = SIZE // 2
    cv2.circle(mask, (c - 55, c - 40), 80, 255, -1)
    cv2.circle(mask, (c + 55, c - 40), 80, 255, -1)
    tri = np.array([[c - 128, c - 10], [c + 128, c - 10], [c, c + 190]], np.int32)
    cv2.fillPoly(mask, [tri], 255)
    # Carve the basal sinus between the lobes.
    sinus = np.array([[c - 22, c - 125], [c + 22, c - 125], [c, c - 70]], np.int32)
    cv2.fillPoly(mask, [sinus], 0)
    if angle_deg:
        m = cv2.getRotationMatrix2D((c, c), angle_deg, 1.0)
        mask = cv2.warpAffine(mask, m, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    return mask


class MeasurementTests(unittest.TestCase):
    def test_empty_mask_gives_no_measurement(self):
        self.assertIsNone(measure_leaf(np.zeros((SIZE, SIZE), np.uint8)))
        self.assertEqual(rule_based_shape(None)[0], "Uncertain")

    def test_aspect_ratio_of_ellipse(self):
        for aspect in (1.5, 2.5, 4.0):
            m = measure_leaf(polygon_mask(ellipse(aspect)))
            self.assertAlmostEqual(m.aspect_ratio, aspect, delta=0.25 * aspect)

    def test_measurements_do_not_depend_on_rotation(self):
        base = measure_leaf(polygon_mask(egg(), 0))
        for angle in (30, 90, 145, 260):
            m = measure_leaf(polygon_mask(egg(), angle))
            self.assertAlmostEqual(m.aspect_ratio, base.aspect_ratio, delta=0.15)
            self.assertAlmostEqual(m.widest_offset, base.widest_offset, delta=0.05)

    def test_ellipse_is_widest_in_the_middle(self):
        m = measure_leaf(polygon_mask(ellipse(2.0)))
        self.assertLess(m.widest_offset, 0.07)

    def test_egg_is_widest_off_centre(self):
        m = measure_leaf(polygon_mask(egg()))
        self.assertGreaterEqual(m.widest_offset, 0.07)

    def test_convex_shapes_have_high_solidity(self):
        m = measure_leaf(polygon_mask(ellipse(2.0)))
        self.assertGreater(m.solidity, 0.97)


class RuleTests(unittest.TestCase):
    def shape(self, mask):
        return rule_based_shape(measure_leaf(mask))[0]

    def test_broad_ellipse_is_other(self):
        self.assertEqual(self.shape(polygon_mask(ellipse(1.8))), "Other")

    def test_narrow_leaf_is_lanceolate(self):
        self.assertEqual(self.shape(polygon_mask(ellipse(4.5))), "Lanceolate")

    def test_very_narrow_leaf_is_linear_other(self):
        shape, reason = rule_based_shape(measure_leaf(polygon_mask(ellipse(11.0, length=480))))
        self.assertEqual(shape, "Other")
        self.assertTrue(reason.startswith("linear"))

    def test_egg_outline_is_egg_shaped(self):
        self.assertEqual(self.shape(polygon_mask(egg())), "Egg-shaped")

    def test_heart_is_cordate_at_any_rotation(self):
        for angle in (0, 90, 180, 237):
            self.assertEqual(self.shape(heart_mask(angle)), "Cordate", f"angle {angle}")


if __name__ == "__main__":
    unittest.main()
