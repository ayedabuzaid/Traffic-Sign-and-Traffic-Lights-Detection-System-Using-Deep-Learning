"""
Settings window
===============
Modal CTkToplevel with toggle-style button pairs for each setting.
Applies theme / mode changes immediately; calls parent.refresh_ui() on close.
"""

from __future__ import annotations

import customtkinter as ctk

from core.settings_manager import SettingsManager
from ui.translations import TRANSLATIONS


class SettingsWindow(ctk.CTkToplevel):
    def __init__(self, parent: ctk.CTk) -> None:
        super().__init__(parent)
        self._parent = parent
        self._settings = SettingsManager()

        lang = self._settings.get("language")
        self._tr = TRANSLATIONS.get(lang, TRANSLATIONS["en"])

        self.title(self._tr["settings_title"])
        self.resizable(False, False)
        self.attributes("-topmost", True)

        self._build_ui()
        self._center_on_parent()

    # ── Layout ──────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        self.geometry("620x480")

        outer = ctk.CTkFrame(self, corner_radius=16)
        outer.pack(fill="both", expand=True, padx=18, pady=18)

        # ── Header ───────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(outer, fg_color="transparent")
        hdr.pack(fill="x", padx=24, pady=(22, 28))
        ctk.CTkLabel(hdr, text="⚙", font=ctk.CTkFont(size=26)).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(
            hdr, text=self._tr["settings_title"],
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(side="left")

        # ── Setting rows ─────────────────────────────────────────────────
        rows = [
            ("mode",                 self._tr["mode"],
             [self._tr["dark_mode"], self._tr["light_mode"]], ["dark", "light"]),
            ("sound_alerts",         self._tr["sound_alerts"],
             [self._tr["on"], self._tr["off"]], [True, False]),
            ("detect_traffic_signs", self._tr["detect_signs"],
             [self._tr["on"], self._tr["off"]], [True, False]),
            ("detect_traffic_lights",self._tr["detect_lights"],
             [self._tr["on"], self._tr["off"]], [True, False]),
            ("language",             self._tr["language"],
             [self._tr["english"], self._tr["arabic"]], ["en", "ar"]),
        ]
        for key, label, opts, vals in rows:
            self._add_row(outer, key, label, opts, vals)

        # ── Close button ─────────────────────────────────────────────────
        ctk.CTkButton(
            outer,
            text=self._tr["save_close"],
            font=ctk.CTkFont(size=13, weight="bold"),
            height=40,
            corner_radius=10,
            command=self._on_close,
        ).pack(pady=(22, 18))

    def _add_row(
        self,
        parent: ctk.CTkFrame,
        key: str,
        label: str,
        options: list[str],
        values: list,
    ) -> None:
        current = self._settings.get(key)

        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=24, pady=7)

        ctk.CTkLabel(
            row, text=label,
            font=ctk.CTkFont(size=14, weight="bold"),
            width=210, anchor="w",
        ).pack(side="left")

        btn_pair: list[ctk.CTkButton] = []

        def make_cmd(k: str, v, idx: int):
            def _cmd():
                self._settings.set(k, v)
                for i, b in enumerate(btn_pair):
                    b.configure(**(_active_style() if i == idx else _inactive_style()))
                if k == "mode":
                    ctk.set_appearance_mode(v.capitalize())
            return _cmd

        for i, (opt, val) in enumerate(zip(options, values)):
            style = _active_style() if current == val else _inactive_style()
            btn = ctk.CTkButton(
                row, text=opt,
                width=110, height=36,
                font=ctk.CTkFont(size=13),
                corner_radius=8,
                **style,
            )
            btn.pack(side="left", padx=4)
            btn_pair.append(btn)

        # Assign commands after list is complete
        for i, (opt, val) in enumerate(zip(options, values)):
            btn_pair[i].configure(command=make_cmd(key, val, i))

    # ── Helpers ─────────────────────────────────────────────────────────────
    def _center_on_parent(self) -> None:
        self.update_idletasks()
        px = self._parent.winfo_x() + self._parent.winfo_width()  // 2 - 310
        py = self._parent.winfo_y() + self._parent.winfo_height() // 2 - 240
        self.geometry(f"620x480+{px}+{py}")

    def _on_close(self) -> None:
        self._parent.refresh_ui()
        self.destroy()


# ── Button style helpers ─────────────────────────────────────────────────────
def _active_style() -> dict:
    return {
        "fg_color":   ("black",   "#EBEBEB"),
        "text_color": ("white",   "#111111"),
        "hover_color":("#222222", "#CCCCCC"),
        "border_width": 0,
    }

def _inactive_style() -> dict:
    return {
        "fg_color":   ("white",   "#2b2b2b"),
        "text_color": ("black",   "white"),
        "hover_color":("gray85",  "gray35"),
        "border_width": 1,
        "border_color": "gray50",
    }
