from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class FeatureEMAFilter:
    """Exponential moving average for the numeric feature vector."""

    def __init__(self, alpha: float = 0.35):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = float(alpha)
        self.previous: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.previous = None

    def update(self, values: Sequence[float]) -> List[float]:
        current = np.asarray(values, dtype=np.float64)
        if self.previous is None or self.previous.shape != current.shape:
            self.previous = current.copy()
        else:
            self.previous = self.alpha * current + (1.0 - self.alpha) * self.previous
        return self.previous.astype(float).tolist()


class ProbabilitySmoother:
    """Average class probabilities over a short temporal window."""

    def __init__(self, window_size: int = 5):
        self.window: Deque[Dict[str, float]] = deque(maxlen=max(1, int(window_size)))

    def reset(self) -> None:
        self.window.clear()

    def update(self, probabilities: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
        self.window.append(dict(probabilities))
        labels = sorted({label for item in self.window for label in item})
        averaged = {
            label: float(sum(item.get(label, 0.0) for item in self.window) / len(self.window))
            for label in labels
        }
        if not averaged:
            return "Unknown", 0.0, {}
        pose = max(averaged, key=averaged.get)
        return pose, averaged[pose], averaged


class FeedbackPersistence:
    """Suppress one-frame feedback flicker using persistence and clear hysteresis."""

    def __init__(self, persist_frames: int = 4, clear_frames: int = 3):
        self.persist_frames = max(1, int(persist_frames))
        self.clear_frames = max(1, int(clear_frames))
        self.counts: Dict[str, int] = {}
        self.active_messages: List[str] = []
        self.missing_counts: Dict[str, int] = {}

    def reset(self) -> None:
        self.counts.clear()
        self.active_messages.clear()
        self.missing_counts.clear()

    def update(self, current_messages: Iterable[str]) -> List[str]:
        current = list(dict.fromkeys(current_messages))
        current_set = set(current)

        for message in current:
            self.counts[message] = self.counts.get(message, 0) + 1
            self.missing_counts[message] = 0
            if self.counts[message] >= self.persist_frames and message not in self.active_messages:
                self.active_messages.append(message)

        for message in list(self.counts):
            if message not in current_set:
                self.counts[message] = 0
                self.missing_counts[message] = self.missing_counts.get(message, 0) + 1

        retained = []
        for message in self.active_messages:
            if message in current_set:
                retained.append(message)
            elif self.missing_counts.get(message, 0) < self.clear_frames:
                retained.append(message)

        self.active_messages = retained
        return list(self.active_messages)
