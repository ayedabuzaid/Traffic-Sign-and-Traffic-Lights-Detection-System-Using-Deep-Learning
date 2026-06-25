"""
Traffic Detection System
========================
Entry point.  Run with:

    python main.py
"""

import sys
import os

# Make sure imports resolve relative to this file's directory
sys.path.insert(0, os.path.dirname(__file__))

import customtkinter as ctk
from core.settings_manager import SettingsManager
from ui.main_window import MainWindow


def main() -> None:
    settings = SettingsManager()

    # Apply saved appearance mode before the window is created
    mode = settings.get("mode")
    ctk.set_appearance_mode(mode.capitalize())
    ctk.set_default_color_theme("blue")

    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
