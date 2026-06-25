"""
Singleton settings manager.
Reads/writes settings.json at the project root.
"""

import json
import os
import threading

_SETTINGS_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "settings.json")

DEFAULTS: dict = {
    "mode":                  "dark",
    "sound_alerts":          True,
    "detect_traffic_signs":  True,
    "detect_traffic_lights": True,
    "language":              "en",
}


class SettingsManager:
    """Thread-safe singleton settings store."""

    _instance: "SettingsManager | None" = None
    _lock = threading.Lock()

    def __new__(cls) -> "SettingsManager":
        with cls._lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._data: dict = {}
                inst._rw_lock = threading.Lock()
                inst._load()
                cls._instance = inst
        return cls._instance

    # ── Private helpers ────────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            with open(_SETTINGS_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self._data = {**DEFAULTS, **loaded}
        except (FileNotFoundError, json.JSONDecodeError):
            self._data = DEFAULTS.copy()

    def _save(self) -> None:
        try:
            with open(_SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2)
        except OSError:
            pass

    # ── Public API ─────────────────────────────────────────────────────────
    def get(self, key: str):
        with self._rw_lock:
            return self._data.get(key, DEFAULTS.get(key))

    def set(self, key: str, value) -> None:
        with self._rw_lock:
            self._data[key] = value
        self._save()
