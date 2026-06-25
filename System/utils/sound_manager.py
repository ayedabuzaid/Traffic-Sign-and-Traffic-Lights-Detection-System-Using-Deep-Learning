"""
Sound manager
=============
Plays a short alert tone without blocking the main thread.
Tries three backends in order: winsound (Windows), afplay (macOS),
paplay/aplay (Linux).  Fails silently if none are available.
"""

import platform
import threading


def play_alert_sound() -> None:
    """Fire-and-forget alert sound in a daemon thread."""
    threading.Thread(target=_play, daemon=True, name="AlertSound").start()


def _play() -> None:
    sys = platform.system()
    try:
        if sys == "Windows":
            import winsound
            winsound.Beep(880, 250)
            winsound.Beep(1100, 250)

        elif sys == "Darwin":
            import subprocess
            subprocess.run(
                ["afplay", "/System/Library/Sounds/Ping.aiff"],
                capture_output=True, timeout=3,
            )

        else:  # Linux
            import subprocess
            # try PulseAudio first, then ALSA
            for cmd in [
                ["paplay", "/usr/share/sounds/freedesktop/stereo/bell.oga"],
                ["aplay", "/usr/share/sounds/alsa/Front_Center.wav"],
            ]:
                result = subprocess.run(cmd, capture_output=True, timeout=3)
                if result.returncode == 0:
                    break
    except Exception:
        pass
