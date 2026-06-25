"""
MainWindow
==========
Primary application window.

Layout
------
  Row 0 ── TopBar      (buttons: screenshot / settings / start-stop)
  Row 1 ── CameraFrame (live feed + status badge + red-glow border)
  Row 2 ── AlertFrame  (sign image + name + tips for 10 s)
"""

from __future__ import annotations

import os
import queue
import threading
import time
from typing import Optional

import cv2
import customtkinter as ctk
from PIL import Image

from config import (
    ALERT_DURATION_MS, CAMERA_FPS_MS, ALERT_POLL_MS,
    GLOW_INTERVAL_MS, GLOW_DURATION_MS, FRAME_SKIP, BASE_DIR,
)
from core.detector      import DetectionEngine
from core.settings_manager import SettingsManager
from core.tracker       import DetectionTracker
from database           import DATABASE, get_localized
from ui.translations    import TRANSLATIONS
from utils.screenshot_manager import take_screenshot
from utils.sound_manager      import play_alert_sound


class MainWindow(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        self._settings = SettingsManager()
        self._apply_appearance()

        self.title("Traffic Detection System")
        self.minsize(960, 660)
        self.geometry("1280x800")

        # ── Runtime state ─────────────────────────────────────────────────
        self.is_running       = False
        self._models_loading  = False
        self._stop_event      = threading.Event()
        self._camera_thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

        # Shared latest frame (camera thread writes, display loop reads)
        self._latest_frame: Optional[object] = None

        # Alert pipeline
        self._alert_queue: queue.Queue[str] = queue.Queue()
        self._alert_after_id: Optional[str] = None
        self._glow_after_id:  Optional[str] = None
        self._glow_stop_after_id: Optional[str] = None   # stops glow after 3 s
        self._glow_active     = False
        self._glow_state      = False

        # One tracker per model
        self._sign_tracker  = DetectionTracker()
        self._light_tracker = DetectionTracker()

        # Detection engine (created once, reused)
        self._detector: Optional[DetectionEngine] = None

        # ── Build UI ──────────────────────────────────────────────────────
        self._build_ui()
        self._poll_alerts()
        self._display_loop()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ═══════════════════════════════════════════════════════════════════════
    # UI construction
    # ═══════════════════════════════════════════════════════════════════════

    def _build_ui(self) -> None:
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=0)
        self.grid_columnconfigure(0, weight=1)

        self._build_topbar()
        self._build_camera_panel()
        self._build_alert_panel()

    # ── Top bar ─────────────────────────────────────────────────────────────
    def _build_topbar(self) -> None:
        bar = ctk.CTkFrame(self, height=58, corner_radius=0)
        bar.grid(row=0, column=0, sticky="ew")
        bar.grid_propagate(False)
        bar.grid_columnconfigure(1, weight=1)
        self._topbar = bar

        self._btn_ss = ctk.CTkButton(
            bar, text=f"📷  {self._tr('screenshot')}",
            width=140, height=36, corner_radius=8,
            font=ctk.CTkFont(size=13),
            command=self._take_screenshot,
        )
        self._btn_ss.grid(row=0, column=0, padx=(16, 6), pady=11)

        self._btn_settings = ctk.CTkButton(
            bar, text=f"⚙  {self._tr('settings')}",
            width=130, height=36, corner_radius=8,
            font=ctk.CTkFont(size=13),
            command=self._open_settings,
        )
        self._btn_settings.grid(row=0, column=1, padx=6, pady=11, sticky="w")

        self._btn_start = ctk.CTkButton(
            bar,
            text=f"▶  {self._tr('start')}",
            width=145, height=36, corner_radius=8,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#16a34a", hover_color="#15803d",
            command=self._toggle_system,
        )
        self._btn_start.grid(row=0, column=2, padx=(6, 16), pady=11, sticky="e")

    # ── Camera panel ────────────────────────────────────────────────────────
    def _build_camera_panel(self) -> None:
        self._cam_container = ctk.CTkFrame(
            self, corner_radius=14,
            border_width=2, border_color="gray30",
        )
        self._cam_container.grid(row=1, column=0, sticky="nsew", padx=14, pady=(10, 6))
        self._cam_container.grid_rowconfigure(0, weight=1)
        self._cam_container.grid_columnconfigure(0, weight=1)

        # Camera display label
        self._cam_label = ctk.CTkLabel(
            self._cam_container,
            text=self._tr("camera_live"),
            font=ctk.CTkFont(size=24, weight="bold"),
        )
        self._cam_label.grid(row=0, column=0, sticky="nsew", padx=3, pady=3)

        # Status badge overlaid at bottom-right
        self._status_lbl = ctk.CTkLabel(
            self._cam_container,
            text=f"● {self._tr('stopped')}",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#ef4444",
        )
        self._status_lbl.place(relx=1.0, rely=1.0, anchor="se", x=-12, y=-10)

    # ── Alert panel ─────────────────────────────────────────────────────────
    def _build_alert_panel(self) -> None:
        self._alert_outer = ctk.CTkFrame(
            self, corner_radius=14, height=210,
        )
        self._alert_outer.grid(row=2, column=0, sticky="ew", padx=14, pady=(6, 14))
        self._alert_outer.grid_propagate(False)
        self._alert_outer.grid_columnconfigure(1, weight=1)
        self._alert_outer.grid_rowconfigure(0, weight=1)

        # ── Empty state ────────────────────────────────────────────────
        self._alert_placeholder = ctk.CTkLabel(
            self._alert_outer,
            text=self._tr("no_alert"),
            font=ctk.CTkFont(size=18),
            text_color="gray50",
        )
        self._alert_placeholder.place(relx=0.5, rely=0.5, anchor="center")

        # ── Accent bar (left edge, colored per sign) ───────────────────
        # width/height MUST be passed to constructor in customtkinter, not to place()
        self._accent_bar = ctk.CTkFrame(
            self._alert_outer, width=8, height=160, corner_radius=4,
        )
        # shown only during alert

        # ── Sign image ─────────────────────────────────────────────────
        self._alert_img_lbl = ctk.CTkLabel(self._alert_outer, text="")
        self._alert_img_lbl.grid(row=0, column=0, padx=(28, 14), pady=18)
        self._alert_img_lbl.grid_remove()

        # ── Text block ────────────────────────────────────────────────
        self._alert_text_frame = ctk.CTkFrame(
            self._alert_outer, fg_color="transparent",
        )
        self._alert_text_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 24), pady=14)
        self._alert_text_frame.grid_remove()

        # Sign name — large and bold
        self._alert_name = ctk.CTkLabel(
            self._alert_text_frame, text="",
            font=ctk.CTkFont(size=24, weight="bold"), anchor="w",
        )
        self._alert_name.pack(anchor="w", pady=(4, 0))

        # Category — medium, muted
        self._alert_cat = ctk.CTkLabel(
            self._alert_text_frame, text="",
            font=ctk.CTkFont(size=14), anchor="w", text_color="gray55",
        )
        self._alert_cat.pack(anchor="w", pady=(2, 0))

        # Separator line
        self._alert_sep = ctk.CTkFrame(
            self._alert_text_frame, height=2, corner_radius=1, fg_color="gray30",
        )
        self._alert_sep.pack(fill="x", pady=(6, 4))

        # Description — clear and readable
        self._alert_desc = ctk.CTkLabel(
            self._alert_text_frame, text="",
            font=ctk.CTkFont(size=15), anchor="w", text_color="gray85",
            wraplength=700,
        )
        self._alert_desc.pack(anchor="w", pady=(0, 4))

        # Tips — slightly smaller, indented
        self._alert_tips = ctk.CTkLabel(
            self._alert_text_frame, text="",
            font=ctk.CTkFont(size=14), anchor="w", justify="left",
            text_color="gray70",
            wraplength=700,
        )
        self._alert_tips.pack(anchor="w", pady=(2, 0))

        # keep CTkImage reference alive
        self._current_sign_img: Optional[ctk.CTkImage] = None
        # keep camera frame image reference alive
        self._current_cam_img: Optional[ctk.CTkImage] = None

    # ═══════════════════════════════════════════════════════════════════════
    # System control
    # ═══════════════════════════════════════════════════════════════════════

    def _toggle_system(self) -> None:
        if self._models_loading:
            return
        if self.is_running:
            self._stop_system()
        else:
            self._start_system()

    def _start_system(self) -> None:
        self._models_loading = True
        self._btn_start.configure(
            text=f"⏳  {self._tr('loading')}", state="disabled",
        )

        def _bg() -> None:
            if self._detector is None:
                self._detector = DetectionEngine(self._on_detection)
            if not self._detector.is_loaded:
                self._detector.load_models()
            self.after(0, self._finish_start)

        threading.Thread(target=_bg, daemon=True, name="ModelLoader").start()

    def _finish_start(self) -> None:
        self._models_loading = False
        self.is_running      = True

        self._btn_start.configure(
            text=f"⏹  {self._tr('stop')}",
            state="normal",
            fg_color="#dc2626", hover_color="#b91c1c",
        )
        self._update_status(running=True)

        # Reset trackers
        self._sign_tracker.reset()
        self._light_tracker.reset()

        # Open camera
        self._cap = cv2.VideoCapture(0)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

        # Start workers
        self._detector.start()

        # Start camera thread
        self._stop_event.clear()
        self._camera_thread = threading.Thread(
            target=self._camera_loop, daemon=True, name="CameraCapture",
        )
        self._camera_thread.start()

    def _stop_system(self) -> None:
        self.is_running = False
        self._stop_event.set()
        self._current_cam_img = None   # release GC ref first

        if self._detector:
            self._detector.stop()

        if self._cap:
            self._cap.release()
            self._cap = None

        try:
            self._btn_start.configure(
                text=f"▶  {self._tr('start')}",
                state="normal",
                fg_color="#16a34a", hover_color="#15803d",
            )
            self._update_status(running=False)
            self._cam_label.configure(image=None, text=self._tr("camera_live"))
        except Exception:
            pass
        self._cancel_alert()

    def _update_status(self, running: bool) -> None:
        if running:
            self._status_lbl.configure(
                text=f"● {self._tr('started')}", text_color="#16a34a",
            )
        else:
            self._status_lbl.configure(
                text=f"● {self._tr('stopped')}", text_color="#ef4444",
            )

    # ═══════════════════════════════════════════════════════════════════════
    # Camera loop (background thread)
    # ═══════════════════════════════════════════════════════════════════════

    def _camera_loop(self) -> None:
        frame_idx = 0
        while not self._stop_event.is_set():
            if self._cap is None:
                break

            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Store latest frame for the display loop (RGB copy)
            self._latest_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Every FRAME_SKIP-th frame → send to inference
            frame_idx += 1
            if frame_idx % FRAME_SKIP == 0 and self._detector:
                ds = self._settings.get("detect_traffic_signs")
                dl = self._settings.get("detect_traffic_lights")
                if ds or dl:
                    self._detector.push_frame(frame, ds, dl)

    # ═══════════════════════════════════════════════════════════════════════
    # Display loop (main thread, ~30 fps)
    # ═══════════════════════════════════════════════════════════════════════

    def _display_loop(self) -> None:
        if self.is_running and self._latest_frame is not None:
            frame = self._latest_frame
            self._latest_frame = None
            self._render_frame(frame)
        self.after(CAMERA_FPS_MS, self._display_loop)

    def _render_frame(self, frame_rgb) -> None:
        if not self.is_running:
            return
        w = self._cam_label.winfo_width()
        h = self._cam_label.winfo_height()
        if w < 10 or h < 10:
            return

        fh, fw = frame_rgb.shape[:2]
        scale  = min(w / fw, h / fh)
        nw, nh = int(fw * scale), int(fh * scale)

        resized  = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pil_img  = Image.fromarray(resized)
        ctk_img  = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(nw, nh))
        # Store reference BEFORE configuring — prevents GC race on Python 3.13
        self._current_cam_img = ctk_img
        try:
            self._cam_label.configure(image=ctk_img, text="")
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════════════════════
    # Detection callback (called from worker threads)
    # ═══════════════════════════════════════════════════════════════════════

    def _on_detection(self, source: str, class_name: Optional[str]) -> None:
        tracker = self._sign_tracker if source == "sign" else self._light_tracker
        triggered = tracker.update(class_name)
        if triggered:
            self._alert_queue.put(triggered)

    # ═══════════════════════════════════════════════════════════════════════
    # Alert system
    # ═══════════════════════════════════════════════════════════════════════

    def _poll_alerts(self) -> None:
        # Drain the entire queue so every detection fires immediately
        try:
            while True:
                cls = self._alert_queue.get_nowait()
                self._show_alert(cls)
        except queue.Empty:
            pass
        self.after(ALERT_POLL_MS, self._poll_alerts)

    def _show_alert(self, class_name: str) -> None:
        lang = self._settings.get("language")
        info = get_localized(class_name, lang)
        if not info:
            return

        # Sound
        if self._settings.get("sound_alerts"):
            play_alert_sound()

        # Glow
        self._start_glow()

        # ── Text direction (RTL for Arabic) ──────────────────────────────
        is_ar = (lang == "ar")
        anchor    = "e" if is_ar else "w"
        justify   = "right" if is_ar else "left"

        # ── Populate alert panel ─────────────────────────────────────────
        self._alert_placeholder.place_forget()
        self._alert_img_lbl.grid()
        self._alert_text_frame.grid()

        # Accent bar color
        color = info.get("color", "#3b82f6")
        self._accent_bar.configure(fg_color=color)
        self._accent_bar.place(relx=0, rely=0.5, anchor="w", x=8)

        # Sign image — bigger (130x130)
        img_path = os.path.join(BASE_DIR, info.get("image", ""))
        if os.path.exists(img_path):
            pil = Image.open(img_path).resize((130, 130), Image.LANCZOS)
            ctk_img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(130, 130))
            self._alert_img_lbl.configure(image=ctk_img)
            self._current_sign_img = ctk_img

        # Text — use localized values, adjust alignment for Arabic
        self._alert_name.configure(text=info["name"], text_color=color, anchor=anchor, justify=justify)
        self._alert_cat.configure(text=info.get("category", ""), anchor=anchor, justify=justify)
        self._alert_desc.configure(text=info.get("description", ""), anchor=anchor, justify=justify)

        tips     = info.get("tips", [])
        tips_label = self._tr("tips_label")
        tips_str = f"{tips_label}\n" + "\n".join(f"  • {t}" for t in tips)
        self._alert_tips.configure(text=tips_str, anchor=anchor, justify=justify)

        # Auto-hide timer
        if self._alert_after_id:
            self.after_cancel(self._alert_after_id)
        self._alert_after_id = self.after(ALERT_DURATION_MS, self._hide_alert)

    def _hide_alert(self) -> None:
        self._alert_img_lbl.grid_remove()
        self._alert_text_frame.grid_remove()
        self._accent_bar.place_forget()
        self._alert_placeholder.place(relx=0.5, rely=0.5, anchor="center")
        self._alert_after_id = None
        self._stop_glow()

    def _cancel_alert(self) -> None:
        if self._alert_after_id:
            self.after_cancel(self._alert_after_id)
            self._alert_after_id = None
        self._hide_alert()

    # ── Glow effect ─────────────────────────────────────────────────────────
    def _start_glow(self) -> None:
        # Cancel any pending auto-stop from a previous glow
        if self._glow_stop_after_id:
            self.after_cancel(self._glow_stop_after_id)
            self._glow_stop_after_id = None

        self._glow_active = True
        self._glow_state  = False
        self._animate_glow()

        # Schedule automatic stop after GLOW_DURATION_MS (3 seconds)
        self._glow_stop_after_id = self.after(GLOW_DURATION_MS, self._stop_glow)

    def _stop_glow(self) -> None:
        self._glow_active = False
        if self._glow_after_id:
            self.after_cancel(self._glow_after_id)
            self._glow_after_id = None
        if self._glow_stop_after_id:
            self.after_cancel(self._glow_stop_after_id)
            self._glow_stop_after_id = None
        self._cam_container.configure(border_color="gray30", border_width=2)

    def _animate_glow(self) -> None:
        if not self._glow_active:
            return
        self._glow_state = not self._glow_state
        if self._glow_state:
            self._cam_container.configure(border_color="#ef4444", border_width=7)
        else:
            self._cam_container.configure(border_color="#b91c1c", border_width=3)
        self._glow_after_id = self.after(GLOW_INTERVAL_MS, self._animate_glow)

    # ═══════════════════════════════════════════════════════════════════════
    # Button handlers
    # ═══════════════════════════════════════════════════════════════════════

    def _take_screenshot(self) -> None:
        take_screenshot(self)

    def _open_settings(self) -> None:
        from ui.settings_window import SettingsWindow
        win = SettingsWindow(self)
        win.grab_set()

    # ═══════════════════════════════════════════════════════════════════════
    # Public – called by SettingsWindow on close
    # ═══════════════════════════════════════════════════════════════════════

    def refresh_ui(self) -> None:
        """Apply theme + language changes from the settings window."""
        self._apply_appearance()

        # Update all translatable texts
        self._btn_ss.configure(text=f"📷  {self._tr('screenshot')}")
        self._btn_settings.configure(text=f"⚙  {self._tr('settings')}")

        if self.is_running:
            self._btn_start.configure(text=f"⏹  {self._tr('stop')}")
            self._update_status(running=True)
        else:
            self._btn_start.configure(text=f"▶  {self._tr('start')}")
            self._update_status(running=False)
            self._cam_label.configure(text=self._tr("camera_live"))

        self._alert_placeholder.configure(text=self._tr("no_alert"))

    # ═══════════════════════════════════════════════════════════════════════
    # Helpers
    # ═══════════════════════════════════════════════════════════════════════

    def _tr(self, key: str) -> str:
        lang = self._settings.get("language")
        return TRANSLATIONS.get(lang, TRANSLATIONS["en"]).get(key, key)

    def _apply_appearance(self) -> None:
        mode = self._settings.get("mode")
        ctk.set_appearance_mode(mode.capitalize())

    def _on_close(self) -> None:
        self._stop_system()
        time.sleep(0.3)
        self.destroy()
