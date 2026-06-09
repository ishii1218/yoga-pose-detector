from __future__ import annotations

from typing import Dict, List, Tuple

from src.feature_extractor import feature_vector_to_dict

FeedbackResult = Tuple[List[str], List[str]]


def _good() -> FeedbackResult:
    return ["Good posture! Hold steady."], []


def _append_or_good(messages: List[str], bad_joints: List[str]) -> FeedbackResult:
    if not messages:
        return _good()
    return messages, bad_joints


def warrior2_feedback(a: Dict[str, float]) -> FeedbackResult:
    messages: List[str] = []
    bad: List[str] = []

    left_knee = a["left_knee_angle"]
    right_knee = a["right_knee_angle"]
    front_side = "left" if left_knee < right_knee else "right"
    front_knee = min(left_knee, right_knee)
    back_knee = max(left_knee, right_knee)

    if front_knee > 120:
        messages.append(f"Bend your front knee more (current angle: {front_knee:.0f}°; target: 80–120°).")
        bad.append(f"{front_side}_knee")
    elif front_knee < 80:
        messages.append(f"Ease out of the front knee bend slightly (current angle: {front_knee:.0f}°).")
        bad.append(f"{front_side}_knee")

    if back_knee < 160:
        messages.append(f"Straighten your back leg (current angle: {back_knee:.0f}°; target: at least 160°).")
        bad.append("left_knee" if left_knee > right_knee else "right_knee")

    if a["left_elbow_angle"] < 150 or a["right_elbow_angle"] < 150:
        messages.append("Stretch both arms and keep them active.")
        bad.extend(["left_elbow", "right_elbow"])

    return _append_or_good(messages, bad)


def tree_feedback(a: Dict[str, float]) -> FeedbackResult:
    messages: List[str] = []
    bad: List[str] = []

    # The standing leg is usually the straighter leg.
    if max(a["left_knee_angle"], a["right_knee_angle"]) < 165:
        messages.append("Straighten your standing leg.")
        bad.extend(["left_knee", "right_knee"])

    # Safety check: if one ankle is too close to the opposite knee, warn the user.
    if min(a["left_heel_right_knee_dist_norm"], a["right_heel_left_knee_dist_norm"]) < 0.35:
        messages.append("Safety: move your foot away from the knee joint.")
        bad.extend(["left_ankle", "right_ankle", "left_knee", "right_knee"])

    return _append_or_good(messages, bad)


def plank_feedback(a: Dict[str, float]) -> FeedbackResult:
    messages: List[str] = []
    bad: List[str] = []

    avg_hip = (a["left_hip_angle"] + a["right_hip_angle"]) / 2.0
    avg_knee = (a["left_knee_angle"] + a["right_knee_angle"]) / 2.0
    avg_elbow = (a["left_elbow_angle"] + a["right_elbow_angle"]) / 2.0

    if avg_hip < 160:
        messages.append(
            f"Align your hips with your shoulders and legs (hip angle: {avg_hip:.0f}°; target: near 180°)."
        )
        bad.extend(["left_hip", "right_hip"])

    if avg_knee < 160:
        messages.append(f"Keep both legs straight (average knee angle: {avg_knee:.0f}°).")
        bad.extend(["left_knee", "right_knee"])

    if avg_elbow < 150:
        messages.append(f"Keep your arms strong and straighter (average elbow angle: {avg_elbow:.0f}°).")
        bad.extend(["left_elbow", "right_elbow"])

    return _append_or_good(messages, bad)


def downdog_feedback(a: Dict[str, float]) -> FeedbackResult:
    messages: List[str] = []
    bad: List[str] = []

    avg_hip = (a["left_hip_angle"] + a["right_hip_angle"]) / 2.0
    avg_elbow = (a["left_elbow_angle"] + a["right_elbow_angle"]) / 2.0

    if avg_hip < 50:
        messages.append("Open your hip angle more and lengthen the spine.")
        bad.extend(["left_hip", "right_hip"])
    elif avg_hip > 115:
        messages.append("Push your hips back to create a clearer inverted V shape.")
        bad.extend(["left_hip", "right_hip"])

    if avg_elbow < 150:
        messages.append("Straighten your arms and press the floor away.")
        bad.extend(["left_elbow", "right_elbow"])

    return _append_or_good(messages, bad)


def goddess_feedback(a: Dict[str, float]) -> FeedbackResult:
    messages: List[str] = []
    bad: List[str] = []

    avg_knee = (a["left_knee_angle"] + a["right_knee_angle"]) / 2.0
    if avg_knee > 140:
        messages.append("Bend both knees more for a deeper Goddess pose.")
        bad.extend(["left_knee", "right_knee"])
    elif avg_knee < 70:
        messages.append("Ease out slightly; avoid going too deep.")
        bad.extend(["left_knee", "right_knee"])

    if a["stance_width_norm"] < 2.0:
        messages.append("Widen your stance slightly.")
        bad.extend(["left_ankle", "right_ankle"])

    return _append_or_good(messages, bad)


def generic_feedback(_: Dict[str, float]) -> FeedbackResult:
    return ["Pose detected. Keep your body visible inside the camera frame."], []


def get_feedback(pose_name: str, features, confidence: float = 100.0) -> FeedbackResult:
    if confidence < 45:
        return ["Low confidence. Move fully into the pose and keep your whole body visible."], []

    angles = feature_vector_to_dict(features)
    normalized_pose = pose_name.strip().lower().replace("_", " ").replace("-", " ")

    if "warrior" in normalized_pose:
        return warrior2_feedback(angles)
    if "tree" in normalized_pose:
        return tree_feedback(angles)
    if "plank" in normalized_pose:
        return plank_feedback(angles)
    if "down" in normalized_pose or "downdog" in normalized_pose:
        return downdog_feedback(angles)
    if "goddess" in normalized_pose:
        return goddess_feedback(angles)

    return generic_feedback(angles)
