"""
Screenshot manager
==================
Captures the full application window and saves it as a timestamped PNG
inside the screenshots/ folder at the project root.
"""

import os
from datetime import datetime

from config import SS_DIR


def take_screenshot(window) -> str | None:
    """
    Capture *window* and save to screenshots/.
    Returns the saved file path, or None on failure.
    """
    try:
        from PIL import ImageGrab
        os.makedirs(SS_DIR, exist_ok=True)

        # Get window bounds
        window.update_idletasks()
        x  = window.winfo_rootx()
        y  = window.winfo_rooty()
        w  = window.winfo_width()
        h  = window.winfo_height()

        img = ImageGrab.grab(bbox=(x, y, x + w, y + h))

        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(SS_DIR, f"screenshot_{ts}.png")
        img.save(path)
        print(f"[Screenshot] Saved → {path}")
        return path

    except Exception as exc:
        print(f"[Screenshot] Failed: {exc}")
        return None
