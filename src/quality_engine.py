from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np

from src.feature_extractor import feature_vector_to_dict


@dataclass
class PoseQualityResult:
    overall_score: float
    component_scores: Dict[str, float]
    explanation: str

    def as_dict(self):
        return {
            "overall_score": float(self.overall_score),
            "component_scores": {key: float(value) for key, value in self.component_scores.items()},
            "explanation": self.explanation,
        }


def _range_score(value: float, low: float, high: float, tolerance: float) -> float:
    """100 inside [low, high], then linearly decrease outside the range."""
    if low <= value <= high:
        return 100.0
    distance = low - value if value < low else value - high
    return float(np.clip(100.0 * (1.0 - distance / max(tolerance, 1e-6)), 0.0, 100.0))


def _minimum_score(value: float, minimum: float, tolerance: float) -> float:
    if value >= minimum:
        return 100.0
    return float(np.clip(100.0 * (1.0 - (minimum - value) / max(tolerance, 1e-6)), 0.0, 100.0))


def _weighted_average(scores: Mapping[str, float], weights: Mapping[str, float]) -> float:
    total_weight = float(sum(weights.get(name, 0.0) for name in scores))
    if total_weight <= 0:
        return float(np.mean(list(scores.values()))) if scores else 0.0
    return float(sum(scores[name] * weights.get(name, 0.0) for name in scores) / total_weight)


def evaluate_pose_quality(pose_name: str, features: Sequence[float]) -> PoseQualityResult:
    """Return a heuristic alignment score for the currently classified pose.

    This score is intentionally separate from Random-Forest confidence. Confidence
    measures class belief; quality estimates alignment against engineering rules.
    The thresholds are educational heuristics and should not be treated as clinical
    or physiotherapy advice.
    """
    a = feature_vector_to_dict(features)
    pose = pose_name.strip().lower().replace("_", " ").replace("-", " ")

    left_knee = a["left_knee_angle"]
    right_knee = a["right_knee_angle"]
    avg_knee = (left_knee + right_knee) / 2.0
    avg_hip = (a["left_hip_angle"] + a["right_hip_angle"]) / 2.0
    avg_elbow = (a["left_elbow_angle"] + a["right_elbow_angle"]) / 2.0
    avg_shoulder = (a["left_shoulder_angle"] + a["right_shoulder_angle"]) / 2.0

    if "warrior" in pose:
        front_knee = min(left_knee, right_knee)
        back_knee = max(left_knee, right_knee)
        scores = {
            "Front knee bend": _range_score(front_knee, 80.0, 120.0, 35.0),
            "Back leg extension": _minimum_score(back_knee, 160.0, 30.0),
            "Arm straightness": _minimum_score(avg_elbow, 150.0, 45.0),
            "Arm elevation": _range_score(avg_shoulder, 65.0, 115.0, 45.0),
        }
        weights = {
            "Front knee bend": 0.35,
            "Back leg extension": 0.25,
            "Arm straightness": 0.20,
            "Arm elevation": 0.20,
        }
        explanation = "Warrior II score emphasizes front-knee flexion, rear-leg extension and horizontal arm alignment."

    elif "tree" in pose:
        standing_knee = max(left_knee, right_knee)
        foot_knee_distance = min(
            a["left_heel_right_knee_dist_norm"],
            a["right_heel_left_knee_dist_norm"],
        )
        safety_score = 100.0 if foot_knee_distance >= 0.35 else max(0.0, foot_knee_distance / 0.35 * 100.0)
        scores = {
            "Standing leg": _minimum_score(standing_knee, 165.0, 35.0),
            "Foot-knee safety": safety_score,
            "Torso openness": _range_score(avg_hip, 110.0, 180.0, 55.0),
            "Upper-body alignment": _range_score(avg_shoulder, 20.0, 170.0, 50.0),
        }
        weights = {
            "Standing leg": 0.35,
            "Foot-knee safety": 0.35,
            "Torso openness": 0.20,
            "Upper-body alignment": 0.10,
        }
        explanation = "Tree score prioritizes the straight supporting leg and avoiding pressure directly on the knee joint."

    elif "plank" in pose:
        scores = {
            "Hip alignment": _range_score(avg_hip, 155.0, 178.0, 35.0),
            "Leg straightness": _minimum_score(avg_knee, 160.0, 35.0),
            "Arm support": _minimum_score(avg_elbow, 150.0, 45.0),
            "Body elongation": _range_score(
                (a["left_hip_knee_dist_norm"] + a["right_hip_knee_dist_norm"]) / 2.0,
                0.8,
                2.5,
                1.0,
            ),
        }
        weights = {
            "Hip alignment": 0.40,
            "Leg straightness": 0.25,
            "Arm support": 0.25,
            "Body elongation": 0.10,
        }
        explanation = "Plank score emphasizes a straight shoulder-hip-leg chain with extended knees and stable arm support."

    elif "down" in pose or "downdog" in pose:
        scores = {
            "Inverted-V hip angle": _range_score(avg_hip, 50.0, 115.0, 45.0),
            "Arm straightness": _minimum_score(avg_elbow, 150.0, 45.0),
            "Leg extension": _minimum_score(avg_knee, 145.0, 50.0),
            "Silhouette shape": _range_score(a["silhouette_compactness"], 1.0, 12.0, 12.0),
        }
        weights = {
            "Inverted-V hip angle": 0.40,
            "Arm straightness": 0.25,
            "Leg extension": 0.20,
            "Silhouette shape": 0.15,
        }
        explanation = "Downward Dog score evaluates the inverted-V hip geometry, arm extension and leg elongation."

    elif "goddess" in pose:
        scores = {
            "Knee depth": _range_score(avg_knee, 70.0, 140.0, 45.0),
            "Stance width": _minimum_score(a["stance_width_norm"], 2.0, 1.2),
            "Hip opening": _range_score(avg_hip, 60.0, 145.0, 55.0),
            "Left-right symmetry": float(np.clip(100.0 - abs(left_knee - right_knee) * 2.0, 0.0, 100.0)),
        }
        weights = {
            "Knee depth": 0.35,
            "Stance width": 0.25,
            "Hip opening": 0.20,
            "Left-right symmetry": 0.20,
        }
        explanation = "Goddess score evaluates squat depth, wide stance, hip opening and knee symmetry."

    else:
        scores = {
            "Joint visibility and geometry": 70.0,
        }
        weights = {"Joint visibility and geometry": 1.0}
        explanation = "A generic quality score is used because the pose has no dedicated rule set."

    overall = _weighted_average(scores, weights)
    return PoseQualityResult(overall_score=overall, component_scores=scores, explanation=explanation)
