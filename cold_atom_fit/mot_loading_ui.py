# -*- coding: utf-8 -*-
"""Interactive MOT Fluorescence Loading & Lifetime GUI (Bilingual EN/中文 UI + English Times New Roman plots).

Features:
- Default English UI with 1-click live toggle between EN and 中文 without losing cached fits.
- Instant frame-step Δt recalculation from cached 2D Gaussian fit records.
- 7 scientific plot views rendered strictly in English Times New Roman + STIX math font.
- Multi-Δt comparison queue with raw, normalized, or side-by-side layout and CSV/PNG/PDF/SVG export.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cold_atom_fit.camera_guard import CAMERA_PRESETS, validate_capture_timing
from cold_atom_fit.i18n import SUPPORTED_LANGS, tr
from cold_atom_fit.mot_loading_core import (
    DEFAULT_BORDER_WIDTH,
    DEFAULT_DT_SECONDS,
    DEFAULT_MIN_R2_FOR_CLOUD,
    DEFAULT_ROI_HALF_SIZE,
    _ascii_safe,
    analyze_single_frame,
    fit_time_curve,
    load_images,
    select_roi_bounds,
)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.labelsize"] = 11.5
plt.rcParams["axes.titlesize"] = 12.5
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10


MODE_KEYS = ("loading", "decay", "auto", "none")
MODE_I18N_KEYS = {
    "loading": "mot_mode_loading",
    "decay": "mot_mode_decay",
    "auto": "mot_mode_auto",
    "none": "mot_mode_none",
}

METRIC_KEYS = ("roi_net_sum", "gaussian_flux")
METRIC_I18N_KEYS = {
    "roi_net_sum": "mot_metric_sum",
    "gaussian_flux": "mot_metric_flux",
}

VIEW_KEYS = (
    ("overview", "mot_view_overview"),
    ("loading", "mot_view_loading"),
    ("intensity", "mot_view_intensity"),
    ("size", "mot_view_size"),
    ("centroid", "mot_view_centroid"),
    ("gaussian", "mot_view_gaussian"),
    ("compare", "mot_view_compare"),
)


class FluorescenceAnalyzerApp(tk.Tk):
    def __init__(self, lang: str = "en", initial_dir: str = ""):
        super().__init__()
        self._lang = lang if lang in SUPPORTED_LANGS else "en"
        self.geometry("1360x860")
        self.minsize(1100, 720)

        # Cached single-dataset state (allows millisecond Δt refit without reloading images)
        self._folder = None
        self._files = []
        self._frames = []
        self._roi_bounds = None
        self._ref_center = None
        self._records = []
        self._t = np.array([], dtype=np.float64)
        self._y_main = np.array([], dtype=np.float64)
        self._fit_info = {}

        # Canonical internal keys preserved across EN <-> 中文 switches
        self._fit_mode_key = "loading"
        self._metric_key = "roi_net_sum"

        self._compare_datasets = []
        self._last_save_dir = None
        self._worker_queue = queue.Queue()
        self._analyzing = False
        self._poll_job = None

        self._build_variables(initial_dir)
        self._build_layout()
        self.set_language(self._lang)
        self._poll_job = self.after(80, self._poll_worker)

    def destroy(self):
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except tk.TclError:
                pass
            self._poll_job = None
        super().destroy()

    def _t_str(self, key: str, **kwargs) -> str:
        return tr(self._lang, key, **kwargs)

    def _build_variables(self, initial_dir: str):
        default_dir = initial_dir.strip() if initial_dir else ""
        self.dir_var = tk.StringVar(value=default_dir)
        self.dt_var = tk.StringVar(value=str(DEFAULT_DT_SECONDS))
        self.cam_preset_var = tk.StringVar(value="MV-UB31GC")
        self.cam_fps_var = tk.StringVar(value="108")
        self.cam_exp_us_var = tk.StringVar(value="200")
        self.cam_min_gap_ms_var = tk.StringVar(value="50")
        self.warning_var = tk.StringVar(value="")
        self.mode_var = tk.StringVar(value="")
        self.metric_var = tk.StringVar(value="")
        self.delay_var = tk.BooleanVar(value=True)

        self.auto_roi_var = tk.BooleanVar(value=True)
        self.roi_half_var = tk.StringVar(value=str(DEFAULT_ROI_HALF_SIZE))
        self.manual_roi_var = tk.StringVar(value="200, 400, 120, 320")

        self.view_var = tk.StringVar(value="loading")
        self.legend_label_var = tk.StringVar(value=f"dt = {DEFAULT_DT_SECONDS:g} s")
        self.compare_norm_var = tk.StringVar(value="both")

        self.status_var = tk.StringVar(value="")
        self.summary_var = tk.StringVar(value="")
        self.export_path_var = tk.StringVar(value="")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.frame_slider_var = tk.IntVar(value=0)
        self.frame_info_var = tk.StringVar(value="Frame: -")

    def _build_layout(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        left_outer = ttk.Frame(self, width=365, padding=(8, 6, 4, 6))
        left_outer.pack(side=tk.LEFT, fill=tk.Y)
        left_outer.pack_propagate(False)

        self._left_canvas = tk.Canvas(left_outer, highlightthickness=0, width=342)
        left_scroll = ttk.Scrollbar(left_outer, orient=tk.VERTICAL, command=self._left_canvas.yview)
        left = ttk.Frame(self._left_canvas, padding=(2, 2, 4, 6))
        left.bind("<Configure>", lambda _e: self._left_canvas.configure(scrollregion=self._left_canvas.bbox("all")))
        self._left_canvas.create_window((0, 0), window=left, anchor="nw", width=342)
        self._left_canvas.configure(yscrollcommand=left_scroll.set)
        self._left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        def _on_mousewheel(event):
            if self._left_canvas.winfo_exists():
                self._left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self._left_canvas.bind("<Enter>", lambda _e: self._left_canvas.bind_all("<MouseWheel>", _on_mousewheel))
        self._left_canvas.bind("<Leave>", lambda _e: self._left_canvas.unbind_all("<MouseWheel>"))

        right = ttk.Frame(self, padding=(4, 8, 10, 8))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ==================== Card 1: Folder & Δt ====================
        self.card_load = ttk.LabelFrame(left, padding=(8, 6))
        self.card_load.pack(fill=tk.X, pady=(0, 7))

        self.lbl_dir = ttk.Label(self.card_load)
        self.lbl_dir.pack(anchor=tk.W)
        dir_row = ttk.Frame(self.card_load)
        dir_row.pack(fill=tk.X, pady=(2, 5))
        dir_entry = ttk.Entry(dir_row, textvariable=self.dir_var)
        dir_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        dir_entry.bind("<Return>", lambda _e: self.start_analysis())
        self.btn_browse = ttk.Button(dir_row, width=9, command=self._choose_input_dir)
        self.btn_browse.pack(side=tk.LEFT)

        dt_row = ttk.Frame(self.card_load)
        dt_row.pack(fill=tk.X, pady=(0, 5))
        self.lbl_dt = ttk.Label(dt_row)
        self.lbl_dt.pack(side=tk.LEFT)
        dt_entry = ttk.Entry(dt_row, textvariable=self.dt_var, width=8)
        dt_entry.pack(side=tk.LEFT, padx=(4, 6))
        dt_entry.bind("<Return>", lambda _e: self._on_dt_updated())
        self.refit_btn = ttk.Button(dt_row, command=self._on_dt_updated, state=tk.DISABLED)
        self.refit_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)

        cam_row1 = ttk.Frame(self.card_load)
        cam_row1.pack(fill=tk.X, pady=(0, 3))
        self.lbl_cam = ttk.Label(cam_row1)
        self.lbl_cam.pack(side=tk.LEFT)
        self.cam_box = ttk.Combobox(
            cam_row1, textvariable=self.cam_preset_var, values=list(CAMERA_PRESETS.keys()), state="readonly", width=11
        )
        self.cam_box.pack(side=tk.LEFT, padx=(4, 6))
        self.cam_box.bind("<<ComboboxSelected>>", self._on_camera_preset_selected)
        self.lbl_fps = ttk.Label(cam_row1)
        self.lbl_fps.pack(side=tk.LEFT)
        fps_entry = ttk.Entry(cam_row1, textvariable=self.cam_fps_var, width=5)
        fps_entry.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        fps_entry.bind("<Return>", lambda _e: self._check_camera_timing_warning())

        cam_row2 = ttk.Frame(self.card_load)
        cam_row2.pack(fill=tk.X, pady=(0, 5))
        self.lbl_exp_us = ttk.Label(cam_row2)
        self.lbl_exp_us.pack(side=tk.LEFT)
        exp_entry = ttk.Entry(cam_row2, textvariable=self.cam_exp_us_var, width=6)
        exp_entry.pack(side=tk.LEFT, padx=(3, 6))
        exp_entry.bind("<Return>", lambda _e: self._check_camera_timing_warning())
        self.lbl_mintrig = ttk.Label(cam_row2)
        self.lbl_mintrig.pack(side=tk.LEFT)
        mintrig_entry = ttk.Entry(cam_row2, textvariable=self.cam_min_gap_ms_var, width=5)
        mintrig_entry.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        mintrig_entry.bind("<Return>", lambda _e: self._check_camera_timing_warning())

        mode_row = ttk.Frame(self.card_load)
        mode_row.pack(fill=tk.X, pady=(0, 4))
        self.lbl_model = ttk.Label(mode_row)
        self.lbl_model.pack(side=tk.LEFT)
        self.mode_box = ttk.Combobox(mode_row, textvariable=self.mode_var, state="readonly")
        self.mode_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.mode_box.bind("<<ComboboxSelected>>", self._on_mode_selected)

        metric_row = ttk.Frame(self.card_load)
        metric_row.pack(fill=tk.X, pady=(0, 4))
        self.lbl_metric = ttk.Label(metric_row)
        self.lbl_metric.pack(side=tk.LEFT)
        self.metric_box = ttk.Combobox(metric_row, textvariable=self.metric_var, state="readonly")
        self.metric_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.metric_box.bind("<<ComboboxSelected>>", self._on_metric_selected)

        self.chk_delay = ttk.Checkbutton(self.card_load, variable=self.delay_var, command=self.refit_time_only)
        self.chk_delay.pack(anchor=tk.W, pady=(0, 3))

        roi_chk_row = ttk.Frame(self.card_load)
        roi_chk_row.pack(fill=tk.X, pady=(0, 3))
        self.chk_autoroi = ttk.Checkbutton(roi_chk_row, variable=self.auto_roi_var, command=self._toggle_roi_inputs)
        self.chk_autoroi.pack(side=tk.LEFT)
        self.lbl_half = ttk.Label(roi_chk_row)
        self.lbl_half.pack(side=tk.LEFT, padx=(8, 2))
        self.roi_half_entry = ttk.Entry(roi_chk_row, textvariable=self.roi_half_var, width=5)
        self.roi_half_entry.pack(side=tk.LEFT)

        manual_row = ttk.Frame(self.card_load)
        manual_row.pack(fill=tk.X, pady=(0, 6))
        self.lbl_manroi = ttk.Label(manual_row)
        self.lbl_manroi.pack(side=tk.LEFT)
        self.manual_roi_entry = ttk.Entry(manual_row, textvariable=self.manual_roi_var, state=tk.DISABLED)
        self.manual_roi_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        self.run_btn = ttk.Button(self.card_load, command=self.start_analysis)
        self.run_btn.pack(fill=tk.X, pady=(0, 4))
        self.progress = ttk.Progressbar(self.card_load, variable=self.progress_var, maximum=100.0)
        self.progress.pack(fill=tk.X)

        # ==================== Card 2: Scientific Views ====================
        self.card_view = ttk.LabelFrame(left, padding=(8, 5))
        self.card_view.pack(fill=tk.X, pady=(0, 7))
        self._view_radios = {}
        for key, i18n_key in VIEW_KEYS:
            rb = ttk.Radiobutton(
                self.card_view, value=key, variable=self.view_var, command=self._refresh_current_view
            )
            rb.pack(anchor=tk.W, pady=1)
            self._view_radios[key] = (rb, i18n_key)

        # ==================== Card 3: Multi-Δt Comparison ====================
        self.card_cmp = ttk.LabelFrame(left, padding=(8, 5))
        self.card_cmp.pack(fill=tk.BOTH, expand=True, pady=(0, 7))

        lbl_row = ttk.Frame(self.card_cmp)
        lbl_row.pack(fill=tk.X, pady=(0, 4))
        self.lbl_legend = ttk.Label(lbl_row)
        self.lbl_legend.pack(side=tk.LEFT)
        ttk.Entry(lbl_row, textvariable=self.legend_label_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 4))
        self.add_cmp_btn = ttk.Button(lbl_row, width=9, command=self.add_current_to_compare, state=tk.DISABLED)
        self.add_cmp_btn.pack(side=tk.LEFT)

        self.cmp_listbox = tk.Listbox(self.card_cmp, height=4, activestyle="dotbox")
        self.cmp_listbox.pack(fill=tk.BOTH, expand=True, pady=(0, 4))

        cmp_opt_row = ttk.Frame(self.card_cmp)
        cmp_opt_row.pack(fill=tk.X, pady=(0, 3))
        self.rad_both = ttk.Radiobutton(
            cmp_opt_row, value="both", variable=self.compare_norm_var, command=self._refresh_current_view
        )
        self.rad_both.pack(side=tk.LEFT, padx=(0, 6))
        self.rad_norm = ttk.Radiobutton(
            cmp_opt_row, value="norm", variable=self.compare_norm_var, command=self._refresh_current_view
        )
        self.rad_norm.pack(side=tk.LEFT, padx=(0, 6))
        self.rad_raw = ttk.Radiobutton(
            cmp_opt_row, value="raw", variable=self.compare_norm_var, command=self._refresh_current_view
        )
        self.rad_raw.pack(side=tk.LEFT)

        cmp_btn_row = ttk.Frame(self.card_cmp)
        cmp_btn_row.pack(fill=tk.X)
        self.btn_rm_cmp = ttk.Button(cmp_btn_row, command=self.remove_selected_compare)
        self.btn_rm_cmp.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.btn_clr_cmp = ttk.Button(cmp_btn_row, command=self.clear_compare_list)
        self.btn_clr_cmp.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # ==================== Card 4: Export ====================
        self.card_save = ttk.LabelFrame(left, padding=(8, 6))
        self.card_save.pack(fill=tk.X)

        self.save_img_btn = ttk.Button(self.card_save, command=self.save_current_figure, state=tk.DISABLED)
        self.save_img_btn.pack(fill=tk.X, pady=(0, 4))
        self.save_csv_btn = ttk.Button(self.card_save, command=self.save_csv_file, state=tk.DISABLED)
        self.save_csv_btn.pack(fill=tk.X, pady=(0, 4))
        self.save_all_btn = ttk.Button(self.card_save, command=self.export_all_to_folder, state=tk.DISABLED)
        self.save_all_btn.pack(fill=tk.X)

        # ==================== Right Pane ====================
        self.info_frame = ttk.LabelFrame(right, padding=(8, 5))
        self.info_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        status_line = ttk.Frame(self.info_frame)
        status_line.pack(fill=tk.X, pady=(0, 3))
        ttk.Label(status_line, textvariable=self.status_var, foreground="#1f4e79").pack(side=tk.LEFT)
        self.lang_btn = ttk.Button(status_line, width=16, command=self.toggle_language)
        self.lang_btn.pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Label(status_line, textvariable=self.export_path_var, foreground="#2e7d32").pack(side=tk.RIGHT)

        summary_entry = ttk.Entry(self.info_frame, textvariable=self.summary_var, state="readonly")
        summary_entry.pack(fill=tk.X)
        self.warn_label = ttk.Label(self.info_frame, textvariable=self.warning_var, foreground="#c01c28", wraplength=920)
        self.warn_label.pack(anchor=tk.W, pady=(2, 0))

        self.slider_bar = ttk.Frame(right, padding=(6, 2))
        self.slider_bar.pack(side=tk.TOP, fill=tk.X)
        self.lbl_slider = ttk.Label(self.slider_bar)
        self.lbl_slider.pack(side=tk.LEFT)
        self.frame_scale = tk.Scale(
            self.slider_bar,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            showvalue=False,
            variable=self.frame_slider_var,
            command=self._on_slider_changed,
            state=tk.DISABLED,
        )
        self.frame_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        ttk.Label(self.slider_bar, textvariable=self.frame_info_var, width=42).pack(side=tk.RIGHT)

        canvas_box = ttk.Frame(right)
        canvas_box.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(9.6, 6.6), dpi=105, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_box)
        toolbar = NavigationToolbar2Tk(self.canvas, canvas_box)
        toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._draw_placeholder("Select an image folder on the left and click 'Load Images & Run Fit'")

    def toggle_language(self):
        self.set_language("zh" if self._lang == "en" else "en")

    def set_language(self, lang: str):
        self._lang = lang if lang in SUPPORTED_LANGS else "en"
        self.title(self._t_str("mot_win_title"))
        self.lang_btn.configure(text=self._t_str("lang_toggle_btn"))

        self.card_load.configure(text=self._t_str("mot_card_load"))
        self.lbl_dir.configure(text=self._t_str("mot_lbl_dir"))
        self.btn_browse.configure(text=self._t_str("mot_btn_browse"))
        self.lbl_dt.configure(text=self._t_str("mot_lbl_dt"))
        self.refit_btn.configure(text=self._t_str("mot_btn_update_dt"))
        self.lbl_cam.configure(text=self._t_str("mot_lbl_cam"))
        self.lbl_fps.configure(text=self._t_str("mot_lbl_fps"))
        self.lbl_exp_us.configure(text=self._t_str("mot_lbl_exp_us"))
        self.lbl_mintrig.configure(text=self._t_str("mot_lbl_mintrig"))
        self.lbl_model.configure(text=self._t_str("mot_lbl_model"))
        self.lbl_metric.configure(text=self._t_str("mot_lbl_metric"))
        self.chk_delay.configure(text=self._t_str("mot_chk_delay"))
        self.chk_autoroi.configure(text=self._t_str("mot_chk_autoroi"))
        self.lbl_half.configure(text=self._t_str("mot_lbl_half"))
        self.lbl_manroi.configure(text=self._t_str("mot_lbl_manroi"))
        self.run_btn.configure(text=self._t_str("mot_btn_run"))

        mode_values = [self._t_str(MODE_I18N_KEYS[k]) for k in MODE_KEYS]
        self.mode_box.configure(values=mode_values)
        self.mode_var.set(self._t_str(MODE_I18N_KEYS[self._fit_mode_key]))

        metric_values = [self._t_str(METRIC_I18N_KEYS[k]) for k in METRIC_KEYS]
        self.metric_box.configure(values=metric_values)
        self.metric_var.set(self._t_str(METRIC_I18N_KEYS[self._metric_key]))

        self.card_view.configure(text=self._t_str("mot_card_views"))
        for _k, (rb, i18n_key) in self._view_radios.items():
            rb.configure(text=self._t_str(i18n_key))

        self.card_cmp.configure(text=self._t_str("mot_card_cmp"))
        self.lbl_legend.configure(text=self._t_str("mot_lbl_legend"))
        self.add_cmp_btn.configure(text=self._t_str("mot_btn_add_cmp"))
        self.rad_both.configure(text=self._t_str("mot_rad_both"))
        self.rad_norm.configure(text=self._t_str("mot_rad_norm"))
        self.rad_raw.configure(text=self._t_str("mot_rad_raw"))
        self.btn_rm_cmp.configure(text=self._t_str("mot_btn_rm_cmp"))
        self.btn_clr_cmp.configure(text=self._t_str("mot_btn_clr_cmp"))

        self.card_save.configure(text=self._t_str("mot_card_export"))
        self.save_img_btn.configure(text=self._t_str("mot_btn_save_img"))
        self.save_csv_btn.configure(text=self._t_str("mot_btn_save_csv"))
        self.save_all_btn.configure(text=self._t_str("mot_btn_save_all"))

        self.info_frame.configure(text=self._t_str("mot_info_frame"))
        self.lbl_slider.configure(text=self._t_str("mot_lbl_slider"))

        if not self._records:
            self.status_var.set(self._t_str("mot_status_init"))
            self.summary_var.set(self._t_str("mot_summary_init"))
            self.export_path_var.set(self._t_str("mot_export_init"))
        else:
            self._update_status_and_summary()
        self._check_camera_timing_warning()

    def _on_camera_preset_selected(self, _event=None):
        preset = CAMERA_PRESETS.get(self.cam_preset_var.get())
        if preset:
            self.cam_fps_var.set(f"{preset['max_fps']:g}")
            self.cam_min_gap_ms_var.set(f"{preset['default_min_trigger_ms']:g}")
        self._check_camera_timing_warning()

    def _check_camera_timing_warning(self):
        try:
            dt_ms = float(self.dt_var.get().strip()) * 1000.0
            fps = float(self.cam_fps_var.get().strip() or "108")
            exp_us = float(self.cam_exp_us_var.get().strip() or "200")
            min_gap_ms = float(self.cam_min_gap_ms_var.get().strip() or "50")
            res = validate_capture_timing(
                interval_ms=dt_ms,
                exposure_us=exp_us,
                max_fps=fps,
                min_trigger_ms=min_gap_ms,
                mode="continuous_frame",
            )
            if not res["ok"]:
                self.warning_var.set(res["message_zh"] if self._lang == "zh" else res["message_en"])
            else:
                self.warning_var.set("")
            return res
        except Exception:
            self.warning_var.set("")
            return None

    def _on_mode_selected(self, _event=None):
        idx = self.mode_box.current()
        if 0 <= idx < len(MODE_KEYS):
            self._fit_mode_key = MODE_KEYS[idx]
        self.refit_time_only()

    def _on_metric_selected(self, _event=None):
        idx = self.metric_box.current()
        if 0 <= idx < len(METRIC_KEYS):
            self._metric_key = METRIC_KEYS[idx]
        self.refit_time_only()

    def _draw_placeholder(self, msg: str):
        self.fig.clear()
        ax = self.fig.add_subplot(1, 1, 1)
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=13, color="#666666", family="Times New Roman")
        ax.set_axis_off()
        self.canvas.draw_idle()

    def _toggle_roi_inputs(self):
        if self.auto_roi_var.get():
            self.roi_half_entry.configure(state=tk.NORMAL)
            self.manual_roi_entry.configure(state=tk.DISABLED)
        else:
            self.roi_half_entry.configure(state=tk.DISABLED)
            self.manual_roi_entry.configure(state=tk.NORMAL)

    def _choose_input_dir(self):
        current = self.dir_var.get().strip().strip('"')
        init_dir = current if current and Path(current).is_dir() else str(Path.cwd())
        chosen = filedialog.askdirectory(title=self._t_str("mot_dlg_pick_dir"), initialdir=init_dir)
        if chosen:
            self.dir_var.set(chosen)

    def _parse_dt(self) -> float:
        dt = float(self.dt_var.get().strip())
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(self._t_str("mot_err_dt"))
        return dt

    def _parse_roi_options(self):
        if self.auto_roi_var.get():
            half = int(self.roi_half_var.get().strip())
            if half < 8:
                raise ValueError(self._t_str("mot_err_roi_half"))
            return half, None
        parts = [int(p.strip()) for p in self.manual_roi_var.get().replace("，", ",").split(",") if p.strip()]
        if len(parts) != 4:
            raise ValueError(self._t_str("mot_err_roi_manual"))
        return DEFAULT_ROI_HALF_SIZE, tuple(parts)

    def _on_dt_updated(self):
        try:
            dt = self._parse_dt()
            if self.legend_label_var.get().startswith("dt ="):
                self.legend_label_var.set(f"dt = {dt:g} s")
        except Exception:
            pass
        self.refit_time_only()

    def start_analysis(self):
        if self._analyzing:
            return
        raw_dir = self.dir_var.get().strip().strip('"').strip("'")
        if not raw_dir:
            messagebox.showwarning(self._t_str("mot_warn_title"), self._t_str("mot_err_no_dir"))
            return
        folder = Path(raw_dir)
        if not folder.is_dir():
            messagebox.showerror(self._t_str("mot_err_title"), self._t_str("mot_err_missing_dir", folder=folder))
            return
        try:
            dt = self._parse_dt()
            roi_half, manual_roi = self._parse_roi_options()
        except Exception as exc:
            messagebox.showerror(self._t_str("mot_err_title"), str(exc))
            return

        self.legend_label_var.set(f"dt = {dt:g} s")
        self._analyzing = True
        self.run_btn.configure(state=tk.DISABLED)
        self.refit_btn.configure(state=tk.DISABLED)
        self.progress_var.set(0.0)
        self.status_var.set(self._t_str("mot_status_loading_imgs"))

        threading.Thread(
            target=self._background_analyze,
            args=(folder, roi_half, manual_roi),
            daemon=True,
        ).start()

    def _background_analyze(self, folder: Path, roi_half: int, manual_roi):
        try:
            files, frames = load_images(folder)
            total = len(frames)
            self._worker_queue.put(("progress", 8.0, self._t_str("mot_status_selecting_roi", total=total)))
            roi_bounds, ref_center = select_roi_bounds(frames, roi_half_size=roi_half, manual_roi=manual_roi)

            records = []
            for idx, frame in enumerate(frames):
                rec = analyze_single_frame(
                    frame, roi_bounds, border_width=DEFAULT_BORDER_WIDTH, min_r2=DEFAULT_MIN_R2_FOR_CLOUD
                )
                records.append(rec)
                if idx % max(1, total // 25) == 0 or idx + 1 == total:
                    pct = 10.0 + 88.0 * (idx + 1) / total
                    self._worker_queue.put(
                        ("progress", pct, self._t_str("mot_status_fitting_frame", done=idx + 1, total=total))
                    )

            self._worker_queue.put(("done", (folder, files, frames, roi_bounds, ref_center, records)))
        except Exception as exc:
            self._worker_queue.put(("error", str(exc)))

    def _poll_worker(self):
        try:
            while True:
                item = self._worker_queue.get_nowait()
                kind = item[0]
                if kind == "progress":
                    _, pct, msg = item
                    self.progress_var.set(pct)
                    self.status_var.set(msg)
                elif kind == "error":
                    self._analyzing = False
                    self.run_btn.configure(state=tk.NORMAL)
                    self.progress_var.set(0.0)
                    self.status_var.set(self._t_str("mot_err_title"))
                    messagebox.showerror(self._t_str("mot_err_title"), item[1])
                elif kind == "done":
                    self._analyzing = False
                    self.run_btn.configure(state=tk.NORMAL)
                    self.refit_btn.configure(state=tk.NORMAL)
                    self.add_cmp_btn.configure(state=tk.NORMAL)
                    self.save_img_btn.configure(state=tk.NORMAL)
                    self.save_csv_btn.configure(state=tk.NORMAL)
                    self.save_all_btn.configure(state=tk.NORMAL)

                    folder, files, frames, roi_bounds, ref_center, records = item[1]
                    self._folder = folder
                    self._files = files
                    self._frames = frames
                    self._roi_bounds = roi_bounds
                    self._ref_center = ref_center
                    self._records = records

                    peak_idx = int(np.argmax([r["roi_net_sum"] for r in records]))
                    self.frame_scale.configure(from_=0, to=max(0, len(frames) - 1))
                    self.frame_slider_var.set(peak_idx)
                    self.progress_var.set(100.0)
                    if self.view_var.get() == "compare" and not self._compare_datasets:
                        self.view_var.set("loading")
                    self.refit_time_only()
        except queue.Empty:
            pass
        finally:
            if self.winfo_exists():
                self._poll_job = self.after(60, self._poll_worker)

    def _update_status_and_summary(self):
        if not self._records or not self._folder:
            return
        dt = float(self.dt_var.get().strip())
        x0, x1, y0, y1 = self._roi_bounds
        self.status_var.set(
            self._t_str(
                "mot_status_loaded",
                name=self._folder.name,
                count=len(self._frames),
                dt=dt,
                x0=x0,
                x1=x1,
                y0=y0,
                y1=y1,
            )
        )
        if self._fit_info.get("success"):
            fi = self._fit_info
            self.summary_var.set(
                f"tau = {fi['tau_s']:.4f} +/- {fi['tau_err_s']:.4f} s  |  1/tau = {fi['rate_per_s']:.3f} s^-1  |  "
                f"t0 = {fi['t0_s']:.2f} s  |  R^2 = {fi['r2']:.4f}"
            )
        elif self._fit_info.get("mode") == "none":
            fi = self._fit_info
            self.summary_var.set(
                self._t_str("mot_summary_none", mean=fi["mean"], std=fi["std"], cv=fi["cv"])
            )
        else:
            self.summary_var.set(
                self._t_str("mot_summary_fail", err=self._fit_info.get("error", "unknown"))
            )

    def refit_time_only(self):
        """Recalculate exponential time fit in milliseconds from cached 2D Gaussian records."""
        if not self._records:
            return
        try:
            dt = self._parse_dt()
        except Exception as exc:
            messagebox.showerror(self._t_str("mot_err_title"), str(exc))
            return

        allow_t0 = bool(self.delay_var.get())
        self._t = np.arange(len(self._records), dtype=np.float64) * dt
        self._y_main = np.array([r[self._metric_key] for r in self._records], dtype=np.float64)
        self._fit_info = fit_time_curve(self._t, self._y_main, mode=self._fit_mode_key, allow_delay_t0=allow_t0)

        self._update_status_and_summary()
        self._check_camera_timing_warning()
        self._refresh_current_view()

    def add_current_to_compare(self):
        if not self._records:
            return
        dt = self._parse_dt()
        raw_label = self.legend_label_var.get().strip()
        label = _ascii_safe(raw_label, fallback=f"dt = {dt:g} s")

        entry = {
            "label": label,
            "folder": str(self._folder),
            "dt": dt,
            "t": self._t.copy(),
            "y": self._y_main.copy(),
            "fit_info": dict(self._fit_info),
            "metric": self._metric_key,
        }
        self._compare_datasets.append(entry)
        tau_str = f"tau={self._fit_info['tau_s']:.3f}s" if self._fit_info.get("success") else "no-fit"
        self.cmp_listbox.insert(tk.END, f"{label} ({self._folder.name}, {tau_str})")
        self.save_img_btn.configure(state=tk.NORMAL)
        self.save_csv_btn.configure(state=tk.NORMAL)
        self.view_var.set("compare")
        self._refresh_current_view()

    def remove_selected_compare(self):
        sel = self.cmp_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        self.cmp_listbox.delete(idx)
        del self._compare_datasets[idx]
        self._refresh_current_view()

    def clear_compare_list(self):
        self.cmp_listbox.delete(0, tk.END)
        self._compare_datasets.clear()
        self._refresh_current_view()

    def _on_slider_changed(self, _val=None):
        if self.view_var.get() == "gaussian" and self._records:
            self._refresh_current_view()

    def _refresh_current_view(self):
        view = self.view_var.get()
        if view == "gaussian" and self._records:
            self.frame_scale.configure(state=tk.NORMAL)
        else:
            self.frame_scale.configure(state=tk.DISABLED)

        if view == "compare":
            if not self._compare_datasets:
                self._draw_placeholder("No datasets in comparison list yet.\nAnalyze a folder and click '+ Add'.")
                return
            self.fig.clear()
            self._plot_multi_dt_comparison(self.fig)
            self.canvas.draw_idle()
            return

        if not self._records:
            self._draw_placeholder("Select an image folder on the left and click 'Load Images & Run Fit'")
            return

        self.fig.clear()
        if view == "overview":
            self._plot_overview_2x2(self.fig)
        elif view == "loading":
            ax = self.fig.add_subplot(1, 1, 1)
            self._draw_panel_loading(ax)
        elif view == "intensity":
            ax = self.fig.add_subplot(1, 1, 1)
            self._draw_panel_intensity(ax)
        elif view == "size":
            ax = self.fig.add_subplot(1, 1, 1)
            self._draw_panel_size(ax)
        elif view == "centroid":
            self._plot_centroid_detail(self.fig)
        elif view == "gaussian":
            self._plot_gaussian_check(self.fig, int(self.frame_slider_var.get()))
        self.canvas.draw_idle()

    def _metric_ylabel(self) -> str:
        if self._metric_key == "roi_net_sum":
            return "Integrated Fluorescence (arb. units)"
        return r"2D Gaussian Flux $2\pi A \sigma_x \sigma_y$ (arb. units)"

    def _draw_panel_loading(self, ax, compact=False):
        t, y = self._t, self._y_main
        fi = self._fit_info
        ax.plot(t, y, "o", color="#1f77b4", markersize=5.2 if not compact else 4.2, alpha=0.88, label="Experimental Data")
        if fi.get("success"):
            mode_title = "MOT Loading Fit" if fi["mode"] == "loading" else "Trap Lifetime Decay Fit"
            fit_lbl = (
                f"{'Loading' if fi['mode'] == 'loading' else 'Decay'} Fit: "
                f"$\\tau = {fi['tau_s']:.3f} \\pm {fi['tau_err_s']:.3f}$ s, "
                f"$R^2 = {fi['r2']:.4f}$"
            )
            ax.plot(fi["t_dense"], fi["y_dense"], "-", color="#d62728", linewidth=2.2, label=fit_lbl)
        else:
            mode_title = "Fluorescence Time Evolution"
            mv = float(np.mean(y))
            sv = float(np.std(y))
            cv = 100.0 * sv / abs(mv) if abs(mv) > 1e-12 else np.nan
            ax.axhline(
                mv,
                color="#d62728",
                linestyle="--",
                linewidth=1.8,
                label=f"Mean $= {mv:.2e}$ ($\\mathrm{{CV}} = {cv:.2f}\\%$)",
            )

        ax.set_title("(a) Total Fluorescence Evolution" if compact else mode_title)
        ax.set_xlabel("Time $t$ (s)")
        ax.set_ylabel(self._metric_ylabel())
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", frameon=True)

    def _draw_panel_intensity(self, ax, compact=False):
        t = self._t
        amps = np.array([r["amp"] for r in self._records], dtype=np.float64)
        bgs = np.array([r["bg_edge"] for r in self._records], dtype=np.float64)
        ax.plot(
            t,
            amps,
            "s-",
            color="#ff7f0e",
            markersize=4.5 if not compact else 3.6,
            linewidth=1.4,
            label="Gaussian Peak Amplitude $A$",
        )
        ax.plot(
            t,
            bgs,
            "^--",
            color="#555555",
            markersize=4.0 if not compact else 3.2,
            linewidth=1.2,
            label="Edge Background $B$",
        )
        ax.set_title("(b) Peak & Background Intensity" if compact else "Peak & Background Intensity Variation")
        ax.set_xlabel("Time $t$ (s)")
        ax.set_ylabel("Pixel Intensity (ADU)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", frameon=True)

    def _draw_panel_size(self, ax, compact=False):
        t = self._t
        sx = np.array([r["sigma_x_px"] for r in self._records], dtype=np.float64)
        sy = np.array([r["sigma_y_px"] for r in self._records], dtype=np.float64)
        s_mean = np.sqrt(sx * sy)
        ax.plot(
            t,
            sx,
            "o-",
            color="#2ca02c",
            markersize=4.5 if not compact else 3.6,
            linewidth=1.4,
            label=r"Horizontal Width $\sigma_x$",
        )
        ax.plot(
            t,
            sy,
            "d-",
            color="#9467bd",
            markersize=4.5 if not compact else 3.6,
            linewidth=1.4,
            label=r"Vertical Width $\sigma_y$",
        )
        if not compact:
            ax.plot(
                t,
                s_mean,
                "--",
                color="#1f77b4",
                linewidth=1.5,
                label=r"Geometric Mean $\sqrt{\sigma_x \sigma_y}$",
            )
        ax.set_title(r"(c) Cloud Size ($1\sigma$)" if compact else r"Atom Cloud Size ($1\sigma$) Evolution")
        ax.set_xlabel("Time $t$ (s)")
        ax.set_ylabel(r"Cloud Radius $\sigma$ (pixels)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", frameon=True)

    def _draw_panel_centroid_time(self, ax, compact=False):
        t = self._t
        x0 = np.array([r["x0_px"] for r in self._records], dtype=np.float64)
        y0 = np.array([r["y0_px"] for r in self._records], dtype=np.float64)
        if np.any(np.isfinite(x0)):
            xm = float(np.nanmedian(x0))
            ym = float(np.nanmedian(y0))
            ax.plot(
                t,
                x0 - xm,
                "o-",
                color="#17becf",
                markersize=4.5 if not compact else 3.6,
                linewidth=1.4,
                label=f"$\\Delta x_0$ ($x_{{\\mathrm{{ref}}}}={xm:.1f}$ px)",
            )
            ax.plot(
                t,
                y0 - ym,
                "s-",
                color="#e377c2",
                markersize=4.5 if not compact else 3.6,
                linewidth=1.4,
                label=f"$\\Delta y_0$ ($y_{{\\mathrm{{ref}}}}={ym:.1f}$ px)",
            )
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.1, label="Zero Drift")
        ax.set_title("(d) Centroid Drift" if compact else "Centroid Drift vs. Time")
        ax.set_xlabel("Time $t$ (s)")
        ax.set_ylabel("Centroid Shift (pixels)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", frameon=True)

    def _plot_overview_2x2(self, fig: Figure):
        dt = self._parse_dt()
        axes = fig.subplots(2, 2)
        fig.suptitle(f"Atom Cloud State Evolution ($\\Delta t = {dt:g}$ s, $N = {len(self._frames)}$)", fontsize=13.5)
        self._draw_panel_loading(axes[0, 0], compact=True)
        self._draw_panel_intensity(axes[0, 1], compact=True)
        self._draw_panel_size(axes[1, 0], compact=True)
        self._draw_panel_centroid_time(axes[1, 1], compact=True)

    def _plot_centroid_detail(self, fig: Figure):
        ax_t, ax_xy = fig.subplots(1, 2)
        self._draw_panel_centroid_time(ax_t, compact=False)

        x0 = np.array([r["x0_px"] for r in self._records], dtype=np.float64)
        y0 = np.array([r["y0_px"] for r in self._records], dtype=np.float64)
        valid = np.isfinite(x0) & np.isfinite(y0)
        if np.any(valid):
            xm, ym = float(np.nanmedian(x0)), float(np.nanmedian(y0))
            dx, dy, tv = x0[valid] - xm, y0[valid] - ym, self._t[valid]
            ax_xy.plot(dx, dy, "-", color="#bbbbbb", linewidth=1.0, zorder=1)
            sc = ax_xy.scatter(dx, dy, c=tv, cmap="viridis", s=34, zorder=2, label="Trajectory")
            ax_xy.plot(dx[0], dy[0], "^", color="#2ca02c", markersize=8, label="Start")
            ax_xy.plot(dx[-1], dy[-1], "s", color="#d62728", markersize=7.5, label="End")
            fig.colorbar(sc, ax=ax_xy, shrink=0.84, label="Time $t$ (s)")
            ax_xy.legend(loc="best", frameon=True)
        ax_xy.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax_xy.axvline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax_xy.set_title("2D Centroid Trajectory")
        ax_xy.set_xlabel(r"Horizontal Shift $\Delta x_0$ (pixels)")
        ax_xy.set_ylabel(r"Vertical Shift $\Delta y_0$ (pixels)")
        ax_xy.grid(True, alpha=0.3)

    def _plot_gaussian_check(self, fig: Figure, idx: int):
        idx = int(np.clip(idx, 0, len(self._frames) - 1))
        rec = self._records[idx]
        t_cur = float(self._t[idx])
        self.frame_info_var.set(f"Frame #{idx}/{len(self._frames) - 1} | t = {t_cur:.2f} s | R^2 = {rec['r2']:.3f}")

        ax_img, ax_x, ax_y = fig.subplots(1, 3)
        x0_roi, x1_roi, y0_roi, y1_roi = self._roi_bounds
        roi_img = self._frames[idx][y0_roi:y1_roi, x0_roi:x1_roi]
        h, w = roi_img.shape
        amp, cx, cy, sx_i, sy_i, bg_fit = rec["popt_local"]

        im = ax_img.imshow(roi_img, cmap="gray", origin="upper")
        if rec["cloud_valid"] and np.isfinite(sx_i) and np.isfinite(sy_i):
            ax_img.plot(cx, cy, "r+", markersize=11, markeredgewidth=2.0, label="Centroid")
            ell = Ellipse(
                (cx, cy),
                width=4.0 * sx_i,
                height=4.0 * sy_i,
                fill=False,
                edgecolor="#ff3333",
                linewidth=1.6,
                linestyle="--",
                label=r"$2\sigma$ Contour",
            )
            ax_img.add_patch(ell)
            ax_img.legend(loc="upper right", frameon=True)
        ax_img.set_title(f"ROI Image ($t = {t_cur:.2f}$ s, $R^2 = {rec['r2']:.3f}$)")
        ax_img.set_xlabel(f"ROI $x$ (+{x0_roi} px)")
        ax_img.set_ylabel(f"ROI $y$ (+{y0_roi} px)")
        fig.colorbar(im, ax=ax_img, shrink=0.82, label="Intensity (ADU)")

        row_cut = int(np.clip(round(cy), 0, h - 1))
        col_cut = int(np.clip(round(cx), 0, w - 1))
        xs = np.arange(w, dtype=np.float64)
        ys = np.arange(h, dtype=np.float64)

        ax_x.plot(xs, roi_img[row_cut, :], "o", markersize=3.5, color="#1f77b4", alpha=0.8, label="Horizontal Data")
        if np.isfinite(sx_i) and sx_i > 0:
            fx = amp * np.exp(-((xs - cx) ** 2) / (2.0 * sx_i ** 2)) + bg_fit
            ax_x.plot(xs, fx, "-", color="#d62728", linewidth=2.0, label=f"Gaussian Fit ($\\sigma_x={sx_i:.1f}$ px)")
        ax_x.set_title(f"Horizontal Cross-Section ($y = {row_cut}$ px)")
        ax_x.set_xlabel("ROI $x$ (pixels)")
        ax_x.set_ylabel("Intensity (ADU)")
        ax_x.grid(True, alpha=0.3)
        ax_x.legend(loc="best", frameon=True)

        ax_y.plot(ys, roi_img[:, col_cut], "o", markersize=3.5, color="#2ca02c", alpha=0.8, label="Vertical Data")
        if np.isfinite(sy_i) and sy_i > 0:
            fy = amp * np.exp(-((ys - cy) ** 2) / (2.0 * sy_i ** 2)) + bg_fit
            ax_y.plot(ys, fy, "-", color="#d62728", linewidth=2.0, label=f"Gaussian Fit ($\\sigma_y={sy_i:.1f}$ px)")
        ax_y.set_title(f"Vertical Cross-Section ($x = {col_cut}$ px)")
        ax_y.set_xlabel("ROI $y$ (pixels)")
        ax_y.set_ylabel("Intensity (ADU)")
        ax_y.grid(True, alpha=0.3)
        ax_y.legend(loc="best", frameon=True)

    def _plot_multi_dt_comparison(self, fig: Figure):
        style_mode = self.compare_norm_var.get()
        if style_mode == "both":
            ax_raw, ax_norm = fig.subplots(1, 2)
            axes_to_draw = [("raw", ax_raw), ("norm", ax_norm)]
        elif style_mode == "norm":
            ax_norm = fig.add_subplot(1, 1, 1)
            axes_to_draw = [("norm", ax_norm)]
        else:
            ax_raw = fig.add_subplot(1, 1, 1)
            axes_to_draw = [("raw", ax_raw)]

        palette = plt.rcParams["axes.prop_cycle"].by_key().get(
            "color", ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
        )

        for idx, item in enumerate(self._compare_datasets):
            color = palette[idx % len(palette)]
            t, y, fi = item["t"], item["y"], item["fit_info"]
            lbl = item["label"]
            leg_text = f"{lbl}, $\\tau = {fi['tau_s']:.3f}$ s" if fi.get("success") else lbl

            base = fi.get("baseline", float(np.min(y))) if fi.get("success") else float(np.min(y))
            amp = fi.get("amplitude", float(np.max(y) - base)) if fi.get("success") else float(np.max(y) - base)
            scale = amp if abs(amp) > 1e-9 else 1.0

            for kind, ax in axes_to_draw:
                if kind == "raw":
                    ax.plot(t, y, "o", color=color, markersize=4.5, alpha=0.82, label=None if fi.get("success") else leg_text)
                    if fi.get("success"):
                        ax.plot(fi["t_dense"], fi["y_dense"], "-", color=color, linewidth=2.1)
                        ax.plot([], [], "o-", color=color, markersize=4.5, linewidth=2.0, label=leg_text)
                else:
                    ax.plot(
                        t,
                        (y - base) / scale,
                        "o",
                        color=color,
                        markersize=4.5,
                        alpha=0.82,
                        label=None if fi.get("success") else leg_text,
                    )
                    if fi.get("success"):
                        ax.plot(fi["t_dense"], (fi["y_dense"] - base) / scale, "-", color=color, linewidth=2.1)
                        ax.plot([], [], "o-", color=color, markersize=4.5, linewidth=2.0, label=leg_text)

        for kind, ax in axes_to_draw:
            if kind == "raw":
                ax.set_title(r"Multi-$\Delta t$ Raw Signal Comparison")
                ax.set_ylabel("Fluorescence Signal (arb. units)")
            else:
                ax.set_title(r"Multi-$\Delta t$ Normalized Comparison")
                ax.set_ylabel("Normalized Fluorescence")
            ax.set_xlabel("Time $t$ (s)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", frameon=True)

    def _default_save_dir(self) -> str:
        if self._last_save_dir and Path(self._last_save_dir).is_dir():
            return str(self._last_save_dir)
        if self._folder and self._folder.is_dir():
            return str(self._folder)
        return str(Path.cwd())

    def save_current_figure(self):
        view = self.view_var.get()
        if view == "compare" and not self._compare_datasets:
            return
        if view != "compare" and not self._records:
            return

        dt_str = self.dt_var.get().strip()
        prefix = _ascii_safe(self._folder.name, "dataset") if self._folder else "comparison"
        default_name = f"{prefix}_{view}_dt_{dt_str}s.png" if view != "compare" else "multi_dt_comparison.png"

        path = filedialog.asksaveasfilename(
            title=self._t_str("mot_dlg_save_fig"),
            initialdir=self._default_save_dir(),
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[
                ("PNG Publication Image (300 DPI)", "*.png"),
                ("PDF Vector Figure", "*.pdf"),
                ("SVG Vector Figure", "*.svg"),
            ],
        )
        if not path:
            return
        dest = Path(path)
        self._last_save_dir = dest.parent
        self.fig.savefig(dest, dpi=300, bbox_inches="tight")
        self.export_path_var.set(self._t_str("mot_saved_fig", dest=dest))

    def _write_single_csv(self, csv_path: Path):
        fields = [
            "frame_index",
            "time_s",
            "filename",
            "roi_net_sum",
            "gaussian_flux",
            "amp",
            "bg_edge",
            "bg_fit",
            "x0_px",
            "y0_px",
            "sigma_x_px",
            "sigma_y_px",
            "r2",
            "cloud_valid",
        ]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for idx, (fp, rec) in enumerate(zip(self._files, self._records)):
                row = {"frame_index": idx, "time_s": float(self._t[idx]), "filename": fp.name}
                for k in fields[3:]:
                    row[k] = rec[k]
                writer.writerow(row)

    def _write_compare_csv(self, csv_path: Path):
        fields = [
            "dataset_label",
            "source_folder",
            "dt_s",
            "tau_fit_s",
            "r2_fit",
            "frame_index",
            "time_s",
            "signal_raw",
            "signal_normalized",
        ]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for item in self._compare_datasets:
                fi = item["fit_info"]
                tau_v = fi.get("tau_s", np.nan) if fi.get("success") else np.nan
                r2_v = fi.get("r2", np.nan) if fi.get("success") else np.nan
                y = item["y"]
                base = fi.get("baseline", float(np.min(y))) if fi.get("success") else float(np.min(y))
                amp = fi.get("amplitude", float(np.max(y) - base)) if fi.get("success") else float(np.max(y) - base)
                scale = amp if abs(amp) > 1e-9 else 1.0
                for idx, (tv, yv) in enumerate(zip(item["t"], y)):
                    writer.writerow({
                        "dataset_label": item["label"],
                        "source_folder": item["folder"],
                        "dt_s": item["dt"],
                        "tau_fit_s": tau_v,
                        "r2_fit": r2_v,
                        "frame_index": idx,
                        "time_s": float(tv),
                        "signal_raw": float(yv),
                        "signal_normalized": float((yv - base) / scale),
                    })

    def save_csv_file(self):
        is_cmp = self.view_var.get() == "compare" and bool(self._compare_datasets)
        if not is_cmp and not self._records:
            return

        dt_str = self.dt_var.get().strip()
        default_name = (
            "multi_dt_comparison_data.csv"
            if is_cmp
            else f"{_ascii_safe(self._folder.name, 'dataset')}_metrics_dt_{dt_str}s.csv"
        )
        path = filedialog.asksaveasfilename(
            title=self._t_str("mot_dlg_save_csv"),
            initialdir=self._default_save_dir(),
            initialfile=default_name,
            defaultextension=".csv",
            filetypes=[("CSV Spreadsheet", "*.csv")],
        )
        if not path:
            return
        dest = Path(path)
        self._last_save_dir = dest.parent
        if is_cmp:
            self._write_compare_csv(dest)
        else:
            self._write_single_csv(dest)
        self.export_path_var.set(self._t_str("mot_saved_csv", dest=dest))

    def export_all_to_folder(self):
        if not self._records:
            return
        chosen = filedialog.askdirectory(title=self._t_str("mot_dlg_save_all"), initialdir=self._default_save_dir())
        if not chosen:
            return
        dest_dir = Path(chosen)
        self._last_save_dir = dest_dir
        dt_str = self.dt_var.get().strip()
        stamp = datetime.now().strftime("%H%M%S")
        prefix = f"{_ascii_safe(self._folder.name, 'dataset')}_dt_{dt_str}s_{stamp}"

        saved_files = []
        export_views = [
            ("overview", (11.5, 7.8), self._plot_overview_2x2),
            ("loading_fit", (7.2, 5.0), lambda f: self._draw_panel_loading(f.add_subplot(1, 1, 1))),
            ("intensity", (7.2, 5.0), lambda f: self._draw_panel_intensity(f.add_subplot(1, 1, 1))),
            ("cloud_size", (7.2, 5.0), lambda f: self._draw_panel_size(f.add_subplot(1, 1, 1))),
            ("centroid_drift", (10.5, 4.6), self._plot_centroid_detail),
            ("gaussian_check", (11.5, 4.2), lambda f: self._plot_gaussian_check(f, int(self.frame_slider_var.get()))),
        ]
        for suffix, size, renderer in export_views:
            temp_fig = Figure(figsize=size, dpi=240, constrained_layout=True)
            renderer(temp_fig)
            out_p = dest_dir / f"{prefix}_{suffix}.png"
            temp_fig.savefig(out_p, dpi=300, bbox_inches="tight")
            saved_files.append(out_p.name)

        if self._compare_datasets:
            cmp_fig = Figure(figsize=(11.0, 4.8), dpi=240, constrained_layout=True)
            self._plot_multi_dt_comparison(cmp_fig)
            cmp_p = dest_dir / f"{prefix}_multi_dt_compare.png"
            cmp_fig.savefig(cmp_p, dpi=300, bbox_inches="tight")
            saved_files.append(cmp_p.name)
            cmp_csv = dest_dir / f"{prefix}_multi_dt_compare.csv"
            self._write_compare_csv(cmp_csv)
            saved_files.append(cmp_csv.name)

        csv_path = dest_dir / f"{prefix}_metrics.csv"
        self._write_single_csv(csv_path)
        saved_files.append(csv_path.name)

        json_path = dest_dir / f"{prefix}_summary.json"
        summary = {
            "source_folder": str(self._folder.resolve()),
            "frame_count": len(self._frames),
            "dt_seconds": float(self._parse_dt()),
            "roi_bounds_xy": list(self._roi_bounds),
            "fit": {k: v for k, v in self._fit_info.items() if k not in ("t_dense", "y_dense")},
        }
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        saved_files.append(json_path.name)

        self.export_path_var.set(self._t_str("mot_saved_all", count=len(saved_files), dest=dest_dir))


def main(argv=None):
    parser = argparse.ArgumentParser(description="MOT Fluorescence Loading & Lifetime GUI")
    parser.add_argument("--lang", choices=SUPPORTED_LANGS, default="en", help="Initial UI language (en or zh)")
    parser.add_argument("--dir", default="", help="Optional initial image folder path")
    args = parser.parse_args(argv)
    app = FluorescenceAnalyzerApp(lang=args.lang, initial_dir=args.dir)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
