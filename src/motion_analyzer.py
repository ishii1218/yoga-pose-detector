from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.cv_utils import landmark_person_mask


@dataclass
class MotionMetrics:
    mean_magnitude: float = 0.0
    p90_magnitude: float = 0.0
    moving_pixel_ratio: float = 0.0
    stability_score: float = 100.0
    camera_motion_x: float = 0.0
    camera_motion_y: float = 0.0

    def as_dict(self):
        return {
            "mean_magnitude": float(self.mean_magnitude),
            "p90_magnitude": float(self.p90_magnitude),
            "moving_pixel_ratio": float(self.moving_pixel_ratio),
            "stability_score": float(self.stability_score),
            "camera_motion_x": float(self.camera_motion_x),
            "camera_motion_y": float(self.camera_motion_y),
        }


class DenseOpticalFlowAnalyzer:
    """Dense Farneback optical flow for motion and stability analysis.

    Optical flow is computed for the whole image, but statistics are calculated only
    inside a landmark-guided person mask. A global median-flow vector is subtracted
    before measuring body motion, which partially compensates for small camera shake.
    """

    def __init__(
        self,
        moving_threshold_px: float = 0.75,
        stability_decay_px: float = 2.5,
    ):
        self.previous_gray: Optional[np.ndarray] = None
        self.moving_threshold_px = float(moving_threshold_px)
        self.stability_decay_px = max(float(stability_decay_px), 1e-6)

    def reset(self) -> None:
        self.previous_gray = None

    @staticmethod
    def _prepare_gray(frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def update(self, frame_bgr: np.ndarray, landmarks=None) -> Tuple[MotionMetrics, Optional[np.ndarray], np.ndarray]:
        gray = self._prepare_gray(frame_bgr)
        mask = landmark_person_mask(frame_bgr.shape, landmarks, min_visibility=0.15, dilation_pixels=31)

        if self.previous_gray is None or self.previous_gray.shape != gray.shape:
            self.previous_gray = gray
            return MotionMetrics(), None, mask

        flow = cv2.calcOpticalFlowFarneback(
            self.previous_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=21,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        self.previous_gray = gray

        # Median global flow approximates small camera translation. Subtracting it
        # makes the reported motion more representative of the user's body motion.
        camera_dx = float(np.median(flow[..., 0]))
        camera_dy = float(np.median(flow[..., 1]))
        residual = flow.copy()
        residual[..., 0] -= camera_dx
        residual[..., 1] -= camera_dy
        magnitude = np.linalg.norm(residual, axis=2)

        valid = mask > 0
        if not np.any(valid):
            # If landmarks are temporarily unavailable, avoid using the background
            # as a body-motion measurement.
            return MotionMetrics(camera_motion_x=camera_dx, camera_motion_y=camera_dy), residual, mask

        values = magnitude[valid]
        mean_mag = float(np.mean(values))
        p90_mag = float(np.percentile(values, 90))
        moving_ratio = float(np.mean(values > self.moving_threshold_px))

        # A smooth heuristic score: 100 when still, decaying exponentially as
        # average pixel displacement increases. It is a stability index, not a
        # medically validated score.
        stability = float(np.clip(100.0 * np.exp(-mean_mag / self.stability_decay_px), 0.0, 100.0))

        metrics = MotionMetrics(
            mean_magnitude=mean_mag,
            p90_magnitude=p90_mag,
            moving_pixel_ratio=moving_ratio,
            stability_score=stability,
            camera_motion_x=camera_dx,
            camera_motion_y=camera_dy,
        )
        return metrics, residual, mask


def draw_optical_flow_vectors(
    frame_bgr: np.ndarray,
    flow: Optional[np.ndarray],
    mask: Optional[np.ndarray],
    step: int = 32,
    min_magnitude: float = 0.7,
) -> np.ndarray:
    """Draw a sparse arrow field for the dense optical-flow result."""
    output = frame_bgr.copy()
    if flow is None:
        return output

    height, width = output.shape[:2]
    step = max(12, int(step))
    for y in range(step // 2, height, step):
        for x in range(step // 2, width, step):
            if mask is not None and mask[y, x] == 0:
                continue
            dx, dy = flow[y, x]
            magnitude = float(np.hypot(dx, dy))
            if magnitude < min_magnitude:
                continue
            end = (int(round(x + dx * 3.0)), int(round(y + dy * 3.0)))
            cv2.arrowedLine(output, (x, y), end, (0, 255, 255), 1, tipLength=0.3)
    return output
