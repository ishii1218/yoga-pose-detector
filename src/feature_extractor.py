
from __future__ import annotations
import cv2


from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.config import FEATURE_NAMES

def _get_mp_pose():
    from mediapipe.python.solutions import pose
    return pose

Point3D = Sequence[float]


def _safe_norm(vector: np.ndarray, eps: float = 1e-8) -> float:
    value = float(np.linalg.norm(vector))
    return value if value > eps else eps


def calculate_3d_angle(a: Point3D, b: Point3D, c: Point3D) -> float:
    """Return the angle ABC in degrees using 3D landmark coordinates."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)

    ba = a_arr - b_arr
    bc = c_arr - b_arr

    cosine = float(np.dot(ba, bc) / (_safe_norm(ba) * _safe_norm(bc)))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def euclidean_distance(a: Point3D, b: Point3D) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def landmark_to_point(landmark) -> List[float]:
    return [float(landmark.x), float(landmark.y), float(landmark.z)]


def get_landmark_point(landmarks, landmark_enum) -> List[float]:
    return landmark_to_point(landmarks[landmark_enum.value])


def get_landmark_visibility(landmarks, landmark_enum) -> float:
    return float(getattr(landmarks[landmark_enum.value], "visibility", 1.0))


def landmarks_are_visible(
    landmarks,
    required_landmarks: Optional[Iterable] = None,
    min_visibility: float = 0.35,
) -> bool:
    """Reject frames/images where important joints are not confidently visible."""
    if required_landmarks is None:
        mp_pose = _get_mp_pose()
        lm = mp_pose.PoseLandmark
        required_landmarks = [
            lm.LEFT_SHOULDER,
            lm.RIGHT_SHOULDER,
            lm.LEFT_ELBOW,
            lm.RIGHT_ELBOW,
            lm.LEFT_WRIST,
            lm.RIGHT_WRIST,
            lm.LEFT_HIP,
            lm.RIGHT_HIP,
            lm.LEFT_KNEE,
            lm.RIGHT_KNEE,
            lm.LEFT_ANKLE,
            lm.RIGHT_ANKLE,
        ]

    return all(get_landmark_visibility(landmarks, item) >= min_visibility for item in required_landmarks)


def extract_cv_features(frame_bgr: np.ndarray) -> List[float]:
    """Extract classic CV features: Silhouette Area, Perimeter, and Compactness."""
    # 1. Image Enhancement (CLAHE)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced_gray = clahe.apply(gray)

    # 2. Noise Reduction
    blurred = cv2.GaussianBlur(enhanced_gray, (5, 5), 0)

    # 3. Edge Detection (Canny)
    edges = cv2.Canny(blurred, 50, 150)

    # 4. Silhouette Analysis via Contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cv_features = [0.0, 0.0, 0.0] # Default Area, Perimeter, Compactness
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        compactness = (perimeter ** 2) / area if area > 0 else 0.0
        cv_features = [area / 1000.0, perimeter / 100.0, compactness]

    return cv_features

# Update the definition to accept cv_features
def construct_feature_vector(landmarks, cv_features: List[float], min_visibility: float = 0.20) -> Optional[List[float]]:
    """
    Convert MediaPipe landmarks into geometric model features.

    Features are mostly 3D joint angles and scale-normalized distances. The distance
    normalization makes the model more robust when the user is closer/farther from
    the webcam.
    """
    if landmarks is None:
        return None

    mp_pose = _get_mp_pose()
    lm = mp_pose.PoseLandmark

    # For real-world webcam use, do not be too strict. Some joints can have lower
    # visibility for a few frames, but the classifier can still work.
    if not landmarks_are_visible(landmarks, min_visibility=min_visibility):
        return None

    ls = get_landmark_point(landmarks, lm.LEFT_SHOULDER)
    rs = get_landmark_point(landmarks, lm.RIGHT_SHOULDER)
    le = get_landmark_point(landmarks, lm.LEFT_ELBOW)
    re = get_landmark_point(landmarks, lm.RIGHT_ELBOW)
    lw = get_landmark_point(landmarks, lm.LEFT_WRIST)
    rw = get_landmark_point(landmarks, lm.RIGHT_WRIST)
    lh = get_landmark_point(landmarks, lm.LEFT_HIP)
    rh = get_landmark_point(landmarks, lm.RIGHT_HIP)
    lk = get_landmark_point(landmarks, lm.LEFT_KNEE)
    rk = get_landmark_point(landmarks, lm.RIGHT_KNEE)
    la = get_landmark_point(landmarks, lm.LEFT_ANKLE)
    ra = get_landmark_point(landmarks, lm.RIGHT_ANKLE)

    left_elbow_angle = calculate_3d_angle(ls, le, lw)
    right_elbow_angle = calculate_3d_angle(rs, re, rw)
    left_shoulder_angle = calculate_3d_angle(le, ls, lh)
    right_shoulder_angle = calculate_3d_angle(re, rs, rh)
    left_hip_angle = calculate_3d_angle(ls, lh, lk)
    right_hip_angle = calculate_3d_angle(rs, rh, rk)
    left_knee_angle = calculate_3d_angle(lh, lk, la)
    right_knee_angle = calculate_3d_angle(rh, rk, ra)

    shoulder_width = euclidean_distance(ls, rs)
    hip_width = euclidean_distance(lh, rh)
    scale = max(shoulder_width, hip_width, 1e-6)

    stance_width_norm = euclidean_distance(la, ra) / scale
    left_hip_knee_dist_norm = euclidean_distance(lh, lk) / scale
    right_hip_knee_dist_norm = euclidean_distance(rh, rk) / scale
    left_heel_right_knee_dist_norm = euclidean_distance(la, rk) / scale
    right_heel_left_knee_dist_norm = euclidean_distance(ra, lk) / scale

    return [
        left_elbow_angle,
        right_elbow_angle,
        left_shoulder_angle,
        right_shoulder_angle,
        left_hip_angle,
        right_hip_angle,
        left_knee_angle,
        right_knee_angle,
        stance_width_norm,
        left_hip_knee_dist_norm,
        right_hip_knee_dist_norm,
        left_heel_right_knee_dist_norm,
        right_heel_left_knee_dist_norm,
    ] + cv_features

def feature_vector_to_dict(features: Sequence[float]) -> Dict[str, float]:
    return {name: float(value) for name, value in zip(FEATURE_NAMES, features)}
