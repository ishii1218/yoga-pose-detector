from __future__ import annotations

from typing import Iterable, List, Optional

import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

LANDMARK_NAME_MAP = {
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


def draw_pose_landmarks(frame_bgr: np.ndarray, results) -> np.ndarray:
    output = frame_bgr.copy()
    if results is not None and results.pose_landmarks:
        mp_drawing.draw_landmarks(
            output,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
        )
    return output


def highlight_landmarks(
    frame_bgr: np.ndarray,
    landmarks,
    names: Iterable[str],
    color=(0, 0, 255),
) -> np.ndarray:
    output = frame_bgr.copy()
    if landmarks is None:
        return output

    h, w = output.shape[:2]
    for name in set(names):
        landmark_enum = LANDMARK_NAME_MAP.get(name)
        if landmark_enum is None:
            continue
        point = landmarks.landmark[landmark_enum.value]
        cx, cy = int(point.x * w), int(point.y * h)
        cv2.circle(output, (cx, cy), 12, color, thickness=-1)
        cv2.circle(output, (cx, cy), 16, (255, 255, 255), thickness=2)
    return output


def draw_label_box(
    frame_bgr: np.ndarray,
    pose_name: str,
    confidence: float,
    feedback: List[str],
    fps: Optional[float] = None,
) -> np.ndarray:
    output = frame_bgr.copy()
    h, w = output.shape[:2]

    lines = [f"Pose: {pose_name}", f"Confidence: {confidence:.1f}%"]
    if fps is not None:
        lines.append(f"FPS: {fps:.1f}")
    lines.extend(feedback[:3])

    line_height = 28
    box_height = 20 + line_height * len(lines)
    cv2.rectangle(output, (10, 10), (min(w - 10, 620), box_height), (0, 0, 0), thickness=-1)

    for i, text in enumerate(lines):
        y = 38 + i * line_height
        font_scale = 0.72 if i < 3 else 0.62
        thickness = 2 if i < 3 else 1
        cv2.putText(output, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    return output


def draw_no_pose_message(frame_bgr: np.ndarray) -> np.ndarray:
    output = frame_bgr.copy()
    cv2.rectangle(output, (10, 10), (560, 80), (0, 0, 0), thickness=-1)
    cv2.putText(
        output,
        "No full body pose detected. Step back and face the camera.",
        (22, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    return output
