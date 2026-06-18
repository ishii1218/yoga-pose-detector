from __future__ import annotations

from typing import Dict, Iterable, List, MutableMapping, Optional, Sequence

import cv2
import numpy as np

from src.config import FEATURE_NAMES
from src.cv_utils import (
    clean_binary_mask,
    landmark_person_masks,
    largest_external_contour,
    visible_landmark_hull,
)


def _get_mp_pose():
    from mediapipe.python.solutions import pose

    return pose


Point3D = Sequence[float]


def _safe_norm(vector: np.ndarray, eps: float = 1e-8) -> float:
    value = float(np.linalg.norm(vector))
    return value if value > eps else eps


def calculate_3d_angle(a: Point3D, b: Point3D, c: Point3D) -> float:
    """Return angle ABC in degrees using MediaPipe x, y and relative-z values."""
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
    """Reject samples where important joints are not sufficiently visible."""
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


def extract_cv_features(
    frame_bgr: np.ndarray,
    landmarks=None,
    debug_images: Optional[MutableMapping[str, np.ndarray]] = None,
) -> List[float]:
    """Extract resolution-normalized classical-CV shape features.

    Pipeline:
      1. Grayscale conversion.
      2. CLAHE local contrast enhancement.
      3. Gaussian denoising.
      4. Canny edge detection.
      5. Landmark-guided person-region masking.
      6. Morphological opening/closing.
      7. Largest-contour area, perimeter and compactness.

    The person mask reduces the chance that furniture or wall boundaries become the
    selected contour. The returned area and perimeter are normalized by frame size,
    so training and inference are less sensitive to resolution.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return [0.0, 0.0, 0.0]

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    hull_mask, person_mask = landmark_person_masks(
        frame_bgr.shape,
        landmarks,
        min_visibility=0.15,
        dilation_pixels=35,
    )
    masked_edges = edges.copy()
    if np.any(person_mask):
        masked_edges = cv2.bitwise_and(masked_edges, person_mask)

    # Connect fragmented body edges and suppress isolated noise.
    cleaned_edges = clean_binary_mask(
        masked_edges,
        kernel_size=5,
        opening_iterations=1,
        closing_iterations=2,
    )
    contour = largest_external_contour(cleaned_edges)

    # Fallback: use the landmark-guided region itself when body texture produces
    # too few reliable Canny edges (for example, plain clothing or low contrast).
    used_mask_fallback = False
    if contour is None and np.any(person_mask):
        contour = largest_external_contour(person_mask)
        used_mask_fallback = contour is not None

    if debug_images is not None:
        debug_images["05_grayscale"] = gray
        debug_images["06_clahe"] = enhanced
        debug_images["07_gaussian_blur"] = blurred
        debug_images["08_canny_edges"] = edges

        hull_image = frame_bgr.copy()
        hull = visible_landmark_hull(frame_bgr.shape, landmarks, min_visibility=0.15)
        if hull is not None:
            hull_fill = frame_bgr.copy()
            cv2.fillConvexPoly(hull_fill, hull, (255, 120, 0))
            hull_image = cv2.addWeighted(hull_fill, 0.30, hull_image, 0.70, 0)
            cv2.drawContours(hull_image, [hull], -1, (255, 0, 0), 3)
        debug_images["09_convex_hull_overlay"] = hull_image
        debug_images["10_convex_hull_mask_before_dilation"] = hull_mask
        debug_images["11_dilated_person_mask_25px"] = person_mask
        debug_images["12_edges_inside_dilated_mask"] = masked_edges
        debug_images["13_morphology_cleaned_edges"] = cleaned_edges

        contour_image = frame_bgr.copy()
        if contour is not None:
            color = (0, 165, 255) if used_mask_fallback else (0, 255, 0)
            cv2.drawContours(contour_image, [contour], -1, color, 2)
        debug_images["14_selected_contour"] = contour_image

    if contour is None:
        return [0.0, 0.0, 0.0]

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    height, width = frame_bgr.shape[:2]
    frame_area = max(float(height * width), 1.0)
    diagonal = max(float(np.hypot(height, width)), 1.0)

    area_norm = area / frame_area
    perimeter_norm = perimeter / diagonal
    # Isoperimetric compactness: 1.0 for a circle, larger for elongated/irregular shapes.
    compactness = (perimeter * perimeter) / (4.0 * np.pi * area) if area > 1e-8 else 0.0
    return [area_norm, perimeter_norm, compactness]


def construct_feature_vector(
    landmarks,
    cv_features: List[float],
    min_visibility: float = 0.20,
) -> Optional[List[float]]:
    """Create the 16-value Random-Forest input vector."""
    if landmarks is None:
        return None

    mp_pose = _get_mp_pose()
    lm = mp_pose.PoseLandmark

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

    angles = [
        calculate_3d_angle(ls, le, lw),
        calculate_3d_angle(rs, re, rw),
        calculate_3d_angle(le, ls, lh),
        calculate_3d_angle(re, rs, rh),
        calculate_3d_angle(ls, lh, lk),
        calculate_3d_angle(rs, rh, rk),
        calculate_3d_angle(lh, lk, la),
        calculate_3d_angle(rh, rk, ra),
    ]

    shoulder_width = euclidean_distance(ls, rs)
    hip_width = euclidean_distance(lh, rh)
    scale = max(shoulder_width, hip_width, 1e-6)

    normalized_distances = [
        euclidean_distance(la, ra) / scale,
        euclidean_distance(lh, lk) / scale,
        euclidean_distance(rh, rk) / scale,
        euclidean_distance(la, rk) / scale,
        euclidean_distance(ra, lk) / scale,
    ]

    features = angles + normalized_distances + [float(v) for v in cv_features]
    if len(features) != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} features, received {len(features)}")
    return features


def feature_vector_to_dict(features: Sequence[float]) -> Dict[str, float]:
    return {name: float(value) for name, value in zip(FEATURE_NAMES, features)}
