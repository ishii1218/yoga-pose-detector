from __future__ import annotations

import time
from collections import Counter
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.config import (
    FEATURE_EMA_ALPHA,
    FEEDBACK_CLEAR_FRAMES,
    FEEDBACK_PERSIST_FRAMES,
    MIN_POSE_CONFIDENCE,
    MIN_PROBABILITY_MARGIN,
    PREDICTION_SMOOTH_WINDOW,
)
from src.drawing_utils import (
    draw_label_box,
    draw_no_pose_message,
    draw_pose_landmarks,
    highlight_landmarks,
)
from src.feature_extractor import construct_feature_vector, extract_cv_features
from src.feedback_engine import get_feedback
from src.motion_analyzer import DenseOpticalFlowAnalyzer, MotionMetrics, draw_optical_flow_vectors
from src.pose_detector import create_pose_detector, detect_pose
from src.quality_engine import evaluate_pose_quality
from src.session_analytics import PoseSessionTracker
from src.temporal import FeatureEMAFilter, FeedbackPersistence, ProbabilitySmoother


class RealTimePoseAnalyzer:
    """Shared frame processor for uploaded images, videos, and webcam streams."""

    def __init__(
        self,
        predictor,
        static_image_mode: bool = False,
        enhance_lighting: bool = False,
        smooth_window: int = PREDICTION_SMOOTH_WINDOW,
        enable_feature_smoothing: bool = True,
        enable_feedback_persistence: bool = True,
        enable_optical_flow: bool = True,
        show_optical_flow: bool = False,
    ):
        self.predictor = predictor
        self.static_image_mode = bool(static_image_mode)
        self.pose_detector = create_pose_detector(static_image_mode=self.static_image_mode)
        self.enhance_lighting = bool(enhance_lighting)
        self.enable_feature_smoothing = enable_feature_smoothing and not self.static_image_mode
        self.enable_feedback_persistence = enable_feedback_persistence and not self.static_image_mode
        self.enable_optical_flow = enable_optical_flow and not self.static_image_mode
        self.show_optical_flow = show_optical_flow and self.enable_optical_flow

        self.feature_filter = FeatureEMAFilter(alpha=FEATURE_EMA_ALPHA)
        self.probability_smoother = ProbabilitySmoother(window_size=max(1, smooth_window))
        self.feedback_persistence = FeedbackPersistence(
            persist_frames=FEEDBACK_PERSIST_FRAMES,
            clear_frames=FEEDBACK_CLEAR_FRAMES,
        )
        self.motion_analyzer = DenseOpticalFlowAnalyzer()
        self.session_tracker = PoseSessionTracker()
        self.previous_time: Optional[float] = None

    def close(self):
        self.pose_detector.close()

    def _calculate_fps(self) -> float:
        now = time.monotonic()
        if self.previous_time is None:
            self.previous_time = now
            return 0.0
        elapsed = max(now - self.previous_time, 1e-6)
        self.previous_time = now
        return 1.0 / elapsed

    @staticmethod
    def _probability_margin(probabilities: Dict[str, float]) -> float:
        values = sorted((float(v) for v in probabilities.values()), reverse=True)
        if not values:
            return 0.0
        if len(values) == 1:
            return values[0]
        return values[0] - values[1]

    def _unknown_result(
        self,
        processed_frame: np.ndarray,
        results,
        confidence: float,
        probabilities: Dict[str, float],
        fps: float,
        reason: str,
        motion: MotionMetrics,
        flow,
        flow_mask,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        annotated = processed_frame
        if self.show_optical_flow:
            annotated = draw_optical_flow_vectors(annotated, flow, flow_mask)
        annotated = draw_pose_landmarks(annotated, results)
        annotated = draw_no_pose_message(annotated, reason)
        snapshot = self.session_tracker.update(None, 0.0, motion.stability_score, confidence)
        return annotated, {
            "pose": None,
            "display_pose": "Unknown / unsupported",
            "confidence": confidence,
            "feedback": [reason],
            "fps": fps,
            "probabilities": probabilities,
            "quality_score": 0.0,
            "quality_components": {},
            "stability_score": motion.stability_score,
            "motion": motion.as_dict(),
            "hold_seconds": snapshot.current_hold_seconds,
            "probability_margin": self._probability_margin(probabilities),
        }

    def process_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        fps = self._calculate_fps()
        processed_frame, results = detect_pose(
            frame_bgr,
            self.pose_detector,
            enhance_lighting=self.enhance_lighting,
        )

        landmarks = results.pose_landmarks.landmark if results.pose_landmarks else None
        if self.enable_optical_flow:
            motion, flow, flow_mask = self.motion_analyzer.update(processed_frame, landmarks)
        else:
            motion, flow, flow_mask = MotionMetrics(), None, None

        if not results.pose_landmarks:
            annotated = draw_no_pose_message(processed_frame)
            self.session_tracker.update(None, 0.0, motion.stability_score, 0.0)
            return annotated, {
                "pose": None,
                "display_pose": "Not detected",
                "confidence": 0.0,
                "feedback": ["No full body pose detected."],
                "fps": fps,
                "probabilities": {},
                "quality_score": 0.0,
                "quality_components": {},
                "stability_score": motion.stability_score,
                "motion": motion.as_dict(),
                "hold_seconds": 0.0,
                "probability_margin": 0.0,
            }

        cv_features = extract_cv_features(processed_frame, landmarks)
        features = construct_feature_vector(landmarks, cv_features)

        annotated = processed_frame
        if self.show_optical_flow:
            annotated = draw_optical_flow_vectors(annotated, flow, flow_mask)
        annotated = draw_pose_landmarks(annotated, results)

        if features is None:
            annotated = draw_no_pose_message(
                annotated,
                "Important body joints are unclear. Face the camera and show the full body.",
            )
            self.session_tracker.update(None, 0.0, motion.stability_score, 0.0)
            return annotated, {
                "pose": None,
                "display_pose": "Not detected",
                "confidence": 0.0,
                "feedback": ["Important body joints are not clearly visible."],
                "fps": fps,
                "probabilities": {},
                "quality_score": 0.0,
                "quality_components": {},
                "stability_score": motion.stability_score,
                "motion": motion.as_dict(),
                "hold_seconds": 0.0,
                "probability_margin": 0.0,
            }

        if self.enable_feature_smoothing:
            features = self.feature_filter.update(features)

        current_pose, current_confidence, current_probabilities = self.predictor.predict(features)
        if self.static_image_mode:
            pose_name = current_pose
            confidence = current_confidence
            probabilities = current_probabilities
        else:
            pose_name, confidence, probabilities = self.probability_smoother.update(current_probabilities)

        margin = self._probability_margin(probabilities)
        if confidence < MIN_POSE_CONFIDENCE:
            return self._unknown_result(
                processed_frame,
                results,
                confidence,
                probabilities,
                fps,
                f"Low confidence ({confidence:.1f}%). Hold a supported pose clearly.",
                motion,
                flow,
                flow_mask,
            )
        if margin < MIN_PROBABILITY_MARGIN:
            return self._unknown_result(
                processed_frame,
                results,
                confidence,
                probabilities,
                fps,
                f"Ambiguous pose (top-class margin {margin:.1f}%). Adjust your camera view.",
                motion,
                flow,
                flow_mask,
            )

        quality = evaluate_pose_quality(pose_name, features)
        raw_feedback, bad_joints = get_feedback(pose_name, features, confidence)

        if self.enable_feedback_persistence:
            error_messages = [message for message in raw_feedback if not message.lower().startswith("good posture")]
            stable_errors = self.feedback_persistence.update(error_messages)
            if stable_errors:
                feedback = stable_errors
            elif error_messages:
                feedback = ["Hold steady while alignment is being confirmed."]
                bad_joints = []
            else:
                feedback = ["Good posture! Hold steady."]
                bad_joints = []
        else:
            feedback = raw_feedback

        snapshot = self.session_tracker.update(
            pose_name,
            quality.overall_score,
            motion.stability_score,
            confidence,
        )

        annotated = highlight_landmarks(annotated, results.pose_landmarks, bad_joints)
        annotated = draw_label_box(
            annotated,
            pose_name,
            confidence,
            feedback,
            fps=fps,
            quality_score=quality.overall_score,
            stability_score=motion.stability_score if self.enable_optical_flow else None,
            hold_seconds=snapshot.current_hold_seconds if not self.static_image_mode else None,
            motion_magnitude=motion.mean_magnitude if self.enable_optical_flow else None,
        )

        return annotated, {
            "pose": pose_name,
            "display_pose": pose_name,
            "confidence": confidence,
            "feedback": feedback,
            "fps": fps,
            "probabilities": probabilities,
            "quality_score": quality.overall_score,
            "quality_components": quality.component_scores,
            "quality_explanation": quality.explanation,
            "stability_score": motion.stability_score,
            "motion": motion.as_dict(),
            "hold_seconds": snapshot.current_hold_seconds,
            "longest_hold_seconds": snapshot.longest_hold_seconds,
            "probability_margin": margin,
        }

    def session_summary(self) -> Dict[str, Any]:
        return self.session_tracker.summary()


def process_video_file(
    input_path: str,
    output_path: str,
    predictor,
    enhance_lighting: bool = False,
    enable_optical_flow: bool = True,
    show_optical_flow: bool = False,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, source_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    analyzer = RealTimePoseAnalyzer(
        predictor,
        static_image_mode=False,
        enhance_lighting=enhance_lighting,
        enable_optical_flow=enable_optical_flow,
        show_optical_flow=show_optical_flow,
    )
    pose_counts: Counter[str] = Counter()
    processed_count = 0
    quality_values = []
    stability_values = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, info = analyzer.process_frame(frame)
            if annotated.shape[1] != width or annotated.shape[0] != height:
                annotated = cv2.resize(annotated, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(annotated)

            if info.get("pose"):
                pose_counts[info["pose"]] += 1
                quality_values.append(float(info.get("quality_score", 0.0)))
                stability_values.append(float(info.get("stability_score", 0.0)))
            processed_count += 1
    finally:
        session_summary = analyzer.session_summary()
        analyzer.close()
        cap.release()
        writer.release()

    dominant_pose = pose_counts.most_common(1)[0][0] if pose_counts else None
    return {
        "output_path": output_path,
        "total_frames": total_frames,
        "processed_frames": processed_count,
        "dominant_pose": dominant_pose,
        "pose_counts": dict(pose_counts),
        "average_quality": float(np.mean(quality_values)) if quality_values else 0.0,
        "average_stability": float(np.mean(stability_values)) if stability_values else 0.0,
        **session_summary,
    }
