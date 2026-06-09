from __future__ import annotations

from typing import Iterable, Optional

import cv2
import numpy as np


def landmark_person_mask(
    frame_shape,
    landmarks,
    min_visibility: float = 0.20,
    dilation_pixels: int = 25,
) -> np.ndarray:
    """Create an approximate person mask from visible pose landmarks.

    The mask is based on the convex hull of visible landmarks and is dilated to
    include limbs near the hull boundary. It is not a semantic-segmentation mask,
    but it is substantially safer than selecting contours from the entire scene.
    """
    height, width = frame_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    if landmarks is None:
        return mask

    points = []
    for landmark in landmarks:
        visibility = float(getattr(landmark, "visibility", 1.0))
        if visibility < min_visibility:
            continue
        x = int(np.clip(landmark.x, 0.0, 1.0) * (width - 1))
        y = int(np.clip(landmark.y, 0.0, 1.0) * (height - 1))
        points.append([x, y])

    if len(points) < 3:
        return mask

    hull = cv2.convexHull(np.asarray(points, dtype=np.int32))
    cv2.fillConvexPoly(mask, hull, 255)

    if dilation_pixels > 0:
        kernel_size = max(3, dilation_pixels | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.dilate(mask, kernel, iterations=1)

    return mask


def largest_external_contour(binary_image: np.ndarray):
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def clean_binary_mask(
    binary_mask: np.ndarray,
    kernel_size: int = 5,
    opening_iterations: int = 1,
    closing_iterations: int = 2,
) -> np.ndarray:
    """Remove isolated noise and connect small gaps using morphology."""
    kernel_size = max(3, kernel_size | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(
        binary_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=max(0, opening_iterations),
    )
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=max(0, closing_iterations),
    )
    return cleaned
