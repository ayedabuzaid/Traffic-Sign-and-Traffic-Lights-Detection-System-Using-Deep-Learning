"""
DetectionTracker
================
Reduces false positives by requiring TRACK_HITS consecutive detections
of the same class before raising an alert.

Also prevents re-alerting for the same sign until a *different* sign
has been detected (or the scene goes blank for NO_DET_RESET frames).
"""

import threading
from config import TRACK_HITS, NO_DET_RESET


class DetectionTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}
        self._last_alerted: str | None = None
        self._blank_frames: int = 0

    # ── Public ─────────────────────────────────────────────────────────────
    def update(self, class_name: str | None) -> str | None:
        """
        Feed one detection result.
        Returns the class name when an alert should fire, else None.
        """
        with self._lock:
            if not class_name:
                self._counts.clear()
                self._blank_frames += 1
                if self._blank_frames >= NO_DET_RESET:
                    self._last_alerted = None
                    self._blank_frames = 0
                return None

            self._blank_frames = 0

            # Keep only the current class counter
            for k in list(self._counts):
                if k != class_name:
                    del self._counts[k]

            self._counts[class_name] = self._counts.get(class_name, 0) + 1

            if self._counts[class_name] >= TRACK_HITS:
                if class_name != self._last_alerted:
                    self._last_alerted = class_name
                    return class_name

            return None

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
            self._last_alerted = None
            self._blank_frames = 0
