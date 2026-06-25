"""
DetectionEngine
===============
Manages two YOLO worker threads (sign + light) that run in parallel.
Each worker reads from its own bounded queue so slow inference never
blocks the camera feed.

Usage
-----
    engine = DetectionEngine(callback)
    engine.load_models()          # call from a background thread
    engine.start()
    engine.push_frame(frame, detect_signs=True, detect_lights=True)
    engine.stop()
"""

import queue
import threading
from typing import Callable, Optional

import numpy as np

from config import (
    SIGN_MODEL_PATH, LIGHT_MODEL_PATH,
    SIGN_IMGSZ, LIGHT_IMGSZ, CONF,
)

# ── Class-name normalisation ───────────────────────────────────────────────
# YOLO class name  →  database key
_NAME_MAP: dict[str, str] = {
    "warning-speed-bump": "warning-road-bump",
}
# Classes that should NEVER trigger an alert
_IGNORED: frozenset[str] = frozenset({"traffic-light-off"})


class DetectionEngine:
    """Two-model parallel YOLO inference engine."""

    def __init__(self, result_cb: Callable[[str, Optional[str]], None]) -> None:
        """
        result_cb(source, class_name)
            source     : "sign" | "light"
            class_name : detected DB key, or None when nothing found
        """
        self._cb = result_cb
        self._sign_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._light_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._running = False
        self._sign_model = None
        self._light_model = None
        self.is_loaded = False

    # ── Life-cycle ──────────────────────────────────────────────────────────
    def load_models(self) -> None:
        """Load YOLO models — blocking, call from a background thread."""
        from ultralytics import YOLO   # import here so startup is fast
        self._sign_model  = YOLO(SIGN_MODEL_PATH)
        self._light_model = YOLO(LIGHT_MODEL_PATH)
        self.is_loaded = True

    def start(self) -> None:
        if not self.is_loaded:
            raise RuntimeError("Models not loaded yet.")
        self._running = True
        threading.Thread(target=self._sign_worker,  daemon=True, name="SignWorker").start()
        threading.Thread(target=self._light_worker, daemon=True, name="LightWorker").start()

    def stop(self) -> None:
        self._running = False
        self._drain(self._sign_q)
        self._drain(self._light_q)

    # ── Frame ingestion ─────────────────────────────────────────────────────
    def push_frame(
        self,
        frame: np.ndarray,
        detect_signs: bool,
        detect_lights: bool,
    ) -> None:
        """Non-blocking push; drops frame if worker is busy."""
        if detect_signs and not self._sign_q.full():
            try:
                self._sign_q.put_nowait(frame.copy())
            except queue.Full:
                pass
        if detect_lights and not self._light_q.full():
            try:
                self._light_q.put_nowait(frame.copy())
            except queue.Full:
                pass

    # ── Workers ─────────────────────────────────────────────────────────────
    def _sign_worker(self) -> None:
        while self._running:
            try:
                frame = self._sign_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                results = self._sign_model.predict(
                    frame, imgsz=SIGN_IMGSZ, conf=CONF, verbose=False
                )
                cls = self._best_class(results)
                cls = self._normalise(cls)
                self._cb("sign", cls)
            except Exception:
                pass

    def _light_worker(self) -> None:
        while self._running:
            try:
                frame = self._light_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                results = self._light_model.predict(
                    frame, imgsz=LIGHT_IMGSZ, conf=CONF, verbose=False
                )
                cls = self._best_class(results)
                cls = self._normalise(cls)
                self._cb("light", cls)
            except Exception:
                pass

    # ── Helpers ─────────────────────────────────────────────────────────────
    @staticmethod
    def _best_class(results) -> Optional[str]:
        """Return class name with highest confidence across all detections."""
        best_cls, best_conf = None, 0.0
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                c = float(box.conf[0])
                if c > best_conf:
                    best_conf = c
                    best_cls = r.names[int(box.cls[0])]
        return best_cls

    @staticmethod
    def _normalise(cls: Optional[str]) -> Optional[str]:
        if cls is None:
            return None
        cls = _NAME_MAP.get(cls, cls)
        return None if cls in _IGNORED else cls

    @staticmethod
    def _drain(q: queue.Queue) -> None:
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
