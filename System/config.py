"""
Central configuration — all path constants and global tuning values live here.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
ASSETS_DIR  = os.path.join(BASE_DIR, "assets")
SIGNS_DIR   = os.path.join(ASSETS_DIR, "signs")
SS_DIR      = os.path.join(BASE_DIR, "screenshots")

SIGN_MODEL_PATH  = os.path.join(MODELS_DIR, "traffic_sign_model_YOLO11s.pt")
LIGHT_MODEL_PATH = os.path.join(MODELS_DIR, "traffic_light_model_YOLO11s.pt")

# ── Detection tuning ───────────────────────────────────────────────────────
SIGN_IMGSZ  = 640            # reduced from 920 → faster inference, same accuracy
LIGHT_IMGSZ = 640            # reduced from 1280 → major speed boost
CONF        = 0.10           # raised from 0.45 → fewer false positives
FRAME_SKIP  = 5              # process 1 out of every N frames (was 3 → less CPU load)
TRACK_HITS  = 3              # consecutive detections before alert fires (was 5 → faster alert)
NO_DET_RESET = 30            # frames without detection before last-alert resets

# ── Alert timing ───────────────────────────────────────────────────────────
ALERT_DURATION_MS = 10_000   # 10 seconds
GLOW_DURATION_MS  = 3_000    # glow stays on for exactly 3 seconds (NEW)
GLOW_INTERVAL_MS  = 300      # glow pulse interval

# ── Display ────────────────────────────────────────────────────────────────
CAMERA_FPS_MS = 30           # ms between display refreshes (~33 fps)
ALERT_POLL_MS = 50           # ms between alert-queue polls (was 100 → faster alert response)
