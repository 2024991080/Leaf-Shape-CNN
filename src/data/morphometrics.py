"""Orientation-free leaf-shape measurements from a binary leaf mask.

Why orientation-free: in these photos the base can point anywhere, and the thin, brownish petiole
is often not captured by the colour-based mask. Without a reliable base, measurements cannot tell
ovate (widest near the base) from obovate (widest near the apex). Those decisions come from
visual review. The measurements below are what a mask *can* support reliably:

1. Blade: thin parts (stalk, fine tips) are removed by morphological opening with a disc 12 % of
   the leaf width, so they do not inflate the length.
2. Principal axis: PCA of the blade pixels gives the long axis (length) and the short axis (width).
3. Aspect ratio = length / maximum width (lanceolate leaves are long and narrow).
4. Width profile: 100 slices along the long axis. `widest_offset` = distance of the widest slice
   from the middle (0 = widest exactly at the middle, as in an ellipse; 0.5 = at an end).
5. End notch: the deepest inward dent of the outline close to the axis near either end, as a
   fraction of the width. A cordate leaf has one at the base (the sinus between two basal lobes).
6. Solidity = area / convex-hull area; low values mean lobes, tears or a poor mask.

These numbers support a preliminary, rule-based suggestion only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .leaf_mask import largest_contour

N_SLICES = 100
THIN_FRACTION = 0.12          # opening disc diameter, as a fraction of leaf width


@dataclass
class LeafMeasurements:
    length_px: float
    max_width_px: float
    aspect_ratio: float
    widest_offset: float          # |widest position - 0.5|, 0..0.5
    end_notch_ratio: float        # deepest near-axis dent at either end / max width
    notch_end_taper: float        # width 10 % in from the notched end / max width (lobes => high)
    solidity: float
    deep_side_defects: int        # deep dents away from the ends (lobes, tears, folds)

    def as_dict(self) -> dict:
        return asdict(self)


def principal_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, unit long axis and unit short axis of a set of (x, y) points."""
    mean = points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((points - mean).T))
    major = vectors[:, np.argmax(values)]
    minor = np.array([-major[1], major[0]])
    return mean, major, minor


def blade_only(mask: np.ndarray) -> np.ndarray:
    """Remove parts thinner than 12 % of the leaf width (opening never adds pixels or fills dents)."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    mean, _major, minor = principal_axes(pts)
    width = np.ptp((pts - mean) @ minor)
    diameter = max(3, int(round(THIN_FRACTION * width)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    blade = np.zeros_like(mask)
    contour = largest_contour(opened)
    if contour is not None:
        cv2.drawContours(blade, [contour], -1, 255, thickness=cv2.FILLED)
    return blade


def measure_leaf(mask: np.ndarray) -> LeafMeasurements | None:
    """Return measurements, or None if the mask is empty or degenerate."""
    if np.count_nonzero(mask) < 200:
        return None
    blade = blade_only(mask)
    ys, xs = np.nonzero(blade)
    if len(xs) < 100:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float64)
    mean, major, minor = principal_axes(pts)
    a, b = (pts - mean) @ major, (pts - mean) @ minor
    a_min, length = a.min(), np.ptp(a)
    if length <= 0:
        return None

    idx = np.clip(((a - a_min) / length * N_SLICES).astype(int), 0, N_SLICES - 1)
    width = np.zeros(N_SLICES)
    for i in range(N_SLICES):
        sel = b[idx == i]
        if sel.size:
            width[i] = np.ptp(sel)
    max_width = width.max()
    smooth = np.convolve(width, np.ones(5) / 5, mode="same")
    widest = (int(np.argmax(smooth)) + 0.5) / N_SLICES

    notch = {"start": 0.0, "end": 0.0}
    deep_side, solidity = 0, 1.0
    contour = largest_contour(blade)
    if contour is not None and len(contour) >= 5:
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = float(cv2.contourArea(contour) / hull_area) if hull_area > 0 else 1.0
        try:
            defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
        except cv2.error:
            defects = None
        if defects is not None:
            for _s, _e, f, depth in defects.reshape(-1, 4):   # (N,1,4) in OpenCV 4, (N,4) in 5
                d = depth / 256.0 / max_width
                if d < 0.02:
                    continue
                p = contour[f].reshape(2).astype(np.float64)
                pa, pb = (p - mean) @ major, (p - mean) @ minor
                rel = (pa - a_min) / length
                if abs(pb) < 0.2 * max_width and rel <= 0.25:
                    notch["start"] = max(notch["start"], d)
                elif abs(pb) < 0.2 * max_width and rel >= 0.75:
                    notch["end"] = max(notch["end"], d)
                elif d >= 0.12:
                    deep_side += 1
    notch_end = max(notch, key=notch.get)
    taper_slice = 10 if notch_end == "start" else N_SLICES - 11

    return LeafMeasurements(
        length_px=float(length),
        max_width_px=float(max_width),
        aspect_ratio=float(length / max_width) if max_width > 0 else float("nan"),
        widest_offset=float(abs(widest - 0.5)),
        end_notch_ratio=float(notch[notch_end]),
        notch_end_taper=float(width[taper_slice] / max_width) if max_width > 0 else 0.0,
        solidity=solidity,
        deep_side_defects=int(deep_side),
    )


def rule_based_shape(m: LeafMeasurements | None) -> tuple[str, str]:
    """Preliminary suggestion with a reason. Ovate and obovate cannot be separated without a base."""
    if m is None:
        return "Uncertain", "no usable mask"
    if m.deep_side_defects >= 2 or m.solidity < 0.80:
        return "Uncertain", f"irregular outline (solidity {m.solidity:.2f}, {m.deep_side_defects} deep dents)"
    # Linear first: on a leaf 10x longer than wide, a tiny dent at the tip is
    # "large" relative to the width and would otherwise read as a heart notch.
    if m.aspect_ratio >= 8.0:
        return "Other", f"linear (aspect ratio {m.aspect_ratio:.1f})"
    if m.end_notch_ratio >= 0.05 and m.notch_end_taper >= 0.45:
        return "Cordate", f"end notch {m.end_notch_ratio:.2f} of width with broad lobes ({m.notch_end_taper:.2f})"
    if m.aspect_ratio >= 3.0:
        return "Lanceolate", f"aspect ratio {m.aspect_ratio:.1f}"
    if m.widest_offset < 0.07:
        return "Other", f"elliptic-like (widest {m.widest_offset:.2f} from middle)"
    return "Egg-shaped", f"widest {m.widest_offset:.2f} from middle; ovate or obovate needs the base"
