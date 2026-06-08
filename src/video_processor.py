from __future__ import annotations
from src.feature_extractor import construct_feature_vector, extract_cv_features

import time
from collections import Counter, deque
from typing import Any, Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from src.drawing_utils import (
    draw_label_box,
    draw_no_pose_message,
    draw_pose_landmarks,
    highlight_landmarks,
)
from src.feature_extractor import construct_feature_vector
from src.feedback_engine import get_feedback
from src.pose_detector import create_pose_detector, detect_pose


class RealTimePoseAnalyzer:
    """Reusable frame processor for image upload, video upload, and webcam mode."""

    def __init__(
        self,
        predictor,
        static_image_mode: bool = False,
        enhance_lighting: bool = False,
        smooth_window: int = 5,
    ):
        self.predictor = predictor
        self.pose_detector = create_pose_detector(static_image_mode=static_image_mode)
        self.enhance_lighting = enhance_lighting
        self.prediction_window: Deque[str] = deque(maxlen=max(1, smooth_window))
        self.confidence_window: Deque[float] = deque(maxlen=max(1, smooth_window))
        self.previous_time: Optional[float] = None

    def close(self):
        self.pose_detector.close()

    def _smooth_prediction(self, pose_name: str, confidence: float) -> Tuple[str, float]:
        self.prediction_window.append(pose_name)
        self.confidence_window.append(confidence)
        most_common_pose = Counter(self.prediction_window).most_common(1)[0][0]
        avg_confidence = float(sum(self.confidence_window) / len(self.confidence_window))
        return most_common_pose, avg_confidence

    def _calculate_fps(self) -> float:
        now = time.time()
        if self.previous_time is None:
            self.previous_time = now
            return 0.0
        elapsed = max(now - self.previous_time, 1e-6)
        self.previous_time = now
        return 1.0 / elapsed

    def process_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        fps = self._calculate_fps()
        processed_frame, results = detect_pose(
            frame_bgr,
            self.pose_detector,
            enhance_lighting=self.enhance_lighting,
        )

        if not results.pose_landmarks:
            annotated = draw_no_pose_message(processed_frame)
            return annotated, {
                "pose": None,
                "confidence": 0.0,
                "feedback": ["No full body pose detected."],
                "fps": fps,
                "probabilities": {},
            }

        # 1. Extract the new Computer Vision features (Area, Perimeter, Compactness)
        cv_features = extract_cv_features(processed_frame)
        
        # 2. Combine them with the MediaPipe landmarks (This replaces the old broken line)
        features = construct_feature_vector(results.pose_landmarks.landmark, cv_features)

        annotated = draw_pose_landmarks(processed_frame, results)

        if features is None:
            annotated = draw_no_pose_message(annotated)
            return annotated, {
                "pose": None,
                "confidence": 0.0,
                "feedback": ["Important body joints are not clearly visible."],
                "fps": fps,
                "probabilities": {},
            }

        pose_name, confidence, probabilities = self.predictor.predict(features)
        pose_name, confidence = self._smooth_prediction(pose_name, confidence)
        
        # Only show prediction if confidence is above 50%
        MIN_CONFIDENCE_THRESHOLD = 40.0
        if confidence < MIN_CONFIDENCE_THRESHOLD:
            annotated = draw_pose_landmarks(processed_frame, results)
            annotated = draw_no_pose_message(annotated)
            return annotated, {
                "pose": None,
                "confidence": confidence,
                "feedback": [f"Low confidence ({confidence:.1f}%). Please hold the pose clearly."],
                "fps": fps,
                "probabilities": probabilities,
            }
        
        feedback, bad_joints = get_feedback(pose_name, features, confidence)

        annotated = highlight_landmarks(annotated, results.pose_landmarks, bad_joints)
        annotated = draw_label_box(annotated, pose_name, confidence, feedback, fps=fps)

        return annotated, {
            "pose": pose_name,
            "confidence": confidence,
            "feedback": feedback,
            "fps": fps,
            "probabilities": probabilities,
        }


def process_video_file(input_path: str, output_path: str, predictor, enhance_lighting: bool = False) -> Dict[str, Any]:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    analyzer = RealTimePoseAnalyzer(predictor, static_image_mode=False, enhance_lighting=enhance_lighting)
    pose_counts: Counter[str] = Counter()
    processed_count = 0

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
            processed_count += 1
    finally:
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
    }
