from __future__ import annotations

from typing import Iterable, List, Optional

import cv2
import numpy as np


def _get_landmarks():
    from mediapipe.python.solutions import pose

    return pose


def _get_drawing_helpers():
    from mediapipe.python.solutions import drawing_styles, drawing_utils, pose

    return drawing_utils, drawing_styles, pose


def _get_landmark_name_map():
    mp_pose = _get_landmarks()
    return {
        "left_shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
        "right_shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER,
        "left_elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
        "right_elbow": mp_pose.PoseLandmark.RIGHT_ELBOW,
        "left_wrist": mp_pose.PoseLandmark.LEFT_WRIST,
        "right_wrist": mp_pose.PoseLandmark.RIGHT_WRIST,
        "left_hip": mp_pose.PoseLandmark.LEFT_HIP,
        "right_hip": mp_pose.PoseLandmark.RIGHT_HIP,
        "left_knee": mp_pose.PoseLandmark.LEFT_KNEE,
        "right_knee": mp_pose.PoseLandmark.RIGHT_KNEE,
        "left_ankle": mp_pose.PoseLandmark.LEFT_ANKLE,
        "right_ankle": mp_pose.PoseLandmark.RIGHT_ANKLE,
    }


LANDMARK_NAME_MAP = None


def draw_pose_landmarks(frame_bgr: np.ndarray, results) -> np.ndarray:
    output = frame_bgr.copy()
    if results is not None and results.pose_landmarks:
        drawing_utils, drawing_styles, mp_pose = _get_drawing_helpers()
        drawing_utils.draw_landmarks(
            output,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
        )
    return output


def highlight_landmarks(
    frame_bgr: np.ndarray,
    landmarks,
    names: Iterable[str],
    color=(0, 0, 255),
) -> np.ndarray:
    global LANDMARK_NAME_MAP
    if LANDMARK_NAME_MAP is None:
        LANDMARK_NAME_MAP = _get_landmark_name_map()

    output = frame_bgr.copy()
    if landmarks is None:
        return output

    height, width = output.shape[:2]
    for name in set(names):
        landmark_enum = LANDMARK_NAME_MAP.get(name)
        if landmark_enum is None:
            continue
        point = landmarks.landmark[landmark_enum.value]
        cx, cy = int(point.x * width), int(point.y * height)
        cv2.circle(output, (cx, cy), 12, color, thickness=-1)
        cv2.circle(output, (cx, cy), 16, (255, 255, 255), thickness=2)
    return output


def draw_label_box(
    frame_bgr: np.ndarray,
    pose_name: str,
    confidence: float,
    feedback: List[str],
    fps: Optional[float] = None,
    quality_score: Optional[float] = None,
    stability_score: Optional[float] = None,
    hold_seconds: Optional[float] = None,
    motion_magnitude: Optional[float] = None,
) -> np.ndarray:
    output = frame_bgr.copy()
    height, width = output.shape[:2]

    lines = [f"Pose: {pose_name}", f"Confidence: {confidence:.1f}%"]
    metrics = []
    if quality_score is not None:
        metrics.append(f"Quality: {quality_score:.0f}/100")
    if stability_score is not None:
        metrics.append(f"Stability: {stability_score:.0f}/100")
    if metrics:
        lines.append(" | ".join(metrics))

    runtime_metrics = []
    if fps is not None:
        runtime_metrics.append(f"FPS: {fps:.1f}")
    if hold_seconds is not None:
        runtime_metrics.append(f"Hold: {hold_seconds:.1f}s")
    if motion_magnitude is not None:
        runtime_metrics.append(f"Flow: {motion_magnitude:.2f}px")
    if runtime_metrics:
        lines.append(" | ".join(runtime_metrics))

    lines.extend(feedback[:2])

    line_height = 27
    box_height = 18 + line_height * len(lines)
    box_width = min(485, max(360, width - 20))
    x_start = max(10, width - box_width - 10)
    y_start = max(10, height - box_height - 10)
    x_end = width - 10
    y_end = height - 10

    overlay = output.copy()
    cv2.rectangle(overlay, (x_start, y_start), (x_end, y_end), (0, 0, 0), thickness=-1)
    cv2.addWeighted(overlay, 0.78, output, 0.22, 0, output)

    for index, text in enumerate(lines):
        y = y_start + 26 + index * line_height
        font_scale = 0.68 if index < 4 else 0.57
        thickness = 2 if index < 2 else 1
        cv2.putText(
            output,
            text,
            (x_start + 12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return output


def draw_no_pose_message(frame_bgr: np.ndarray, message: Optional[str] = None) -> np.ndarray:
    output = frame_bgr.copy()
    message = message or "No full body pose detected. Step back and face the camera."
    box_width = min(output.shape[1] - 20, 690)
    cv2.rectangle(output, (10, 10), (10 + box_width, 82), (0, 0, 0), thickness=-1)
    cv2.putText(
        output,
        message[:95],
        (22, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return output
