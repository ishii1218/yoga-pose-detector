from __future__ import annotations

import cv2
import numpy as np


def _get_mp_pose():
    from mediapipe.python.solutions import pose

    return pose


def improve_lighting_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """Improve luminance using CLAHE in YCrCb without strongly altering colour."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    y_channel, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_enhanced = clahe.apply(y_channel)
    merged = cv2.merge((y_enhanced, cr, cb))
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


def resize_with_aspect_ratio(frame_bgr: np.ndarray, max_width: int = 960) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    if width <= max_width:
        return frame_bgr
    scale = max_width / float(width)
    new_size = (max_width, int(round(height * scale)))
    return cv2.resize(frame_bgr, new_size, interpolation=cv2.INTER_AREA)


def create_pose_detector(
    static_image_mode: bool,
    model_complexity: int = 1,
    smooth_landmarks: bool = True,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
):
    mp_pose = _get_mp_pose()
    return mp_pose.Pose(
        static_image_mode=static_image_mode,
        model_complexity=model_complexity,
        smooth_landmarks=smooth_landmarks,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )


def detect_pose(frame_bgr: np.ndarray, pose_detector, enhance_lighting: bool = False):
    """Resize, optionally enhance, convert BGR->RGB, and run MediaPipe Pose."""
    processed = resize_with_aspect_ratio(frame_bgr)
    if enhance_lighting:
        processed = improve_lighting_bgr(processed)

    rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = pose_detector.process(rgb)
    rgb.flags.writeable = True
    return processed, results
