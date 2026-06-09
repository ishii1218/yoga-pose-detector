from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Optional

from src.config import MIN_HOLD_QUALITY, MIN_HOLD_STABILITY


@dataclass
class SessionSnapshot:
    current_hold_seconds: float = 0.0
    longest_hold_seconds: float = 0.0
    current_pose: Optional[str] = None
    total_detected_seconds: float = 0.0
    average_quality: float = 0.0
    average_stability: float = 0.0

    def as_dict(self):
        return {
            "current_hold_seconds": float(self.current_hold_seconds),
            "longest_hold_seconds": float(self.longest_hold_seconds),
            "current_pose": self.current_pose,
            "total_detected_seconds": float(self.total_detected_seconds),
            "average_quality": float(self.average_quality),
            "average_stability": float(self.average_stability),
        }


class PoseSessionTracker:
    """Track hold duration and aggregate quality/stability statistics."""

    def __init__(self):
        self.last_time: Optional[float] = None
        self.current_pose: Optional[str] = None
        self.current_hold = 0.0
        self.longest_hold = 0.0
        self.total_detected = 0.0
        self.pose_durations: Dict[str, float] = defaultdict(float)
        self.quality_sum = 0.0
        self.stability_sum = 0.0
        self.valid_samples = 0

    def reset(self) -> None:
        self.__init__()

    def update(
        self,
        pose_name: Optional[str],
        quality_score: float,
        stability_score: float,
        confidence: float,
        now: Optional[float] = None,
    ) -> SessionSnapshot:
        now = time.monotonic() if now is None else float(now)
        if self.last_time is None:
            dt = 0.0
        else:
            # Clamp long gaps caused by paused tabs or delayed processing.
            dt = min(max(now - self.last_time, 0.0), 1.0)
        self.last_time = now

        if pose_name:
            self.total_detected += dt
            self.pose_durations[pose_name] += dt
            self.quality_sum += float(quality_score)
            self.stability_sum += float(stability_score)
            self.valid_samples += 1

        valid_hold = (
            pose_name is not None
            and confidence >= 45.0
            and quality_score >= MIN_HOLD_QUALITY
            and stability_score >= MIN_HOLD_STABILITY
        )

        if valid_hold and pose_name == self.current_pose:
            self.current_hold += dt
        elif valid_hold:
            self.current_pose = pose_name
            self.current_hold = 0.0
        else:
            self.current_pose = pose_name
            self.current_hold = 0.0

        self.longest_hold = max(self.longest_hold, self.current_hold)
        avg_quality = self.quality_sum / self.valid_samples if self.valid_samples else 0.0
        avg_stability = self.stability_sum / self.valid_samples if self.valid_samples else 0.0

        return SessionSnapshot(
            current_hold_seconds=self.current_hold,
            longest_hold_seconds=self.longest_hold,
            current_pose=self.current_pose,
            total_detected_seconds=self.total_detected,
            average_quality=avg_quality,
            average_stability=avg_stability,
        )

    def summary(self) -> Dict:
        avg_quality = self.quality_sum / self.valid_samples if self.valid_samples else 0.0
        avg_stability = self.stability_sum / self.valid_samples if self.valid_samples else 0.0
        return {
            "longest_hold_seconds": float(self.longest_hold),
            "total_detected_seconds": float(self.total_detected),
            "average_quality": float(avg_quality),
            "average_stability": float(avg_stability),
            "pose_durations": {key: float(value) for key, value in self.pose_durations.items()},
        }
