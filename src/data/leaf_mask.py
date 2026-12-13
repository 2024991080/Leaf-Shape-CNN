"""Separate a single leaf from the plain paper background of an Indic-Leaf Level-0 photo.

Why this works: the paper is bright and almost colourless (low saturation), while the leaf is
green, yellow or red (higher saturation) and usually darker. Shadows on paper are darker but
still colourless, so saturation is the main cue and darkness is only a helper.

The original image is never modified; every function returns new arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MaskResult:
    mask: np.ndarray          # uint8, 255 = leaf, 0 = background, at working resolution
    scale: float              # working size / original size
    area_fraction: float      # leaf pixels / all pixels
    touches_border: bool      # leaf outline reaches the image edge (may be cut off)
    components: int           # number of sizeable foreground blobs before keeping the largest
    threshold: float          # Otsu threshold used on the leafness score


def resize_max_side(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Shrink so the longer side is max_side pixels, keeping the aspect ratio."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1.0:
        return image.copy(), 1.0
    size = (round(w * scale), round(h * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def leafness(image_bgr: np.ndarray) -> np.ndarray:
    """Per-pixel score: high for leaf, low for paper. Saturation plus a little darkness."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[..., 1].astype(np.float32)
    darkness = 255.0 - hsv[..., 2].astype(np.float32)
    score = 0.8 * saturation + 0.2 * darkness
    return cv2.GaussianBlur(score, (5, 5), 0)


def segment_leaf(image_bgr: np.ndarray, max_side: int = 512) -> MaskResult:
    """Return a filled mask of the largest leaf-like region."""
    if image_bgr is None or image_bgr.ndim != 3:
        raise ValueError("expected a colour image (H x W x 3)")
    small, scale = resize_max_side(image_bgr, max_side)
    score = leafness(small)
    score_u8 = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    threshold, binary = cv2.threshold(score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, small_kernel, iterations=1)  # keep thin petioles

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = np.zeros(binary.shape, np.uint8)
    if not contours:
        return MaskResult(mask, scale, 0.0, False, 0, float(threshold))
    min_area = 0.002 * binary.size
    big = [c for c in contours if cv2.contourArea(c) >= min_area]
    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)   # also fills holes

    h, w = mask.shape
    x, y, bw, bh = cv2.boundingRect(largest)
    touches = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
    return MaskResult(mask, scale, float(mask.mean() / 255.0), bool(touches), len(big), float(threshold))


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea) if contours else None
