# -*- coding: utf-8 -*-
"""Interactive Absorption Imaging & TOF Thermometry GUI (Bilingual EN/中文 UI + English Times New Roman plots).

Features:
- Default English UI with 1-click live toggle between EN and 中文 without losing cached fits.
- Supports 3-frame single-shot absorption, 3-frame/point absorption TOF, and 1-frame/point fluorescence TOF.
- Cached pixel-space 2D Gaussian records allow instant recalculation when changing species, magnification,
  polarization cross-section, detuning, or TOF time list.
- 5 scientific plot views rendered strictly in English Times New Roman + STIX math font.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import queue
import sys
import threading
import time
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

from cold_atom_fit.absorption_tof_core import (
    ATOM_SPECIES,
    IMAGE_EXTENSIONS,
    analyze_absorption_tof_folder,
    analyze_single_absorption_triplet,
    analyze_single_frame_tof_folder,
    auto_assign_three_files,
    evaluate_records_physics,
    export_records_csv,
    fit_signal_frame,
    fit_tof_expansion,
    fit_triplet_from_paths,
    group_absorption_triplets,
    load_image_gray,
    locate_frame_roi,
    parse_tof_times_ms,
)
from cold_atom_fit.camera_guard import CAMERA_PRESETS, validate_capture_timing
from cold_atom_fit.frequency_scan_core import (
    FREQ_UNITS,
    aggregate_frequency_scan,
    analyze_frequency_scan_folder,
    assign_frequency_for_index,
    discover_frequency_scan_triplets,
    export_frequency_scan_summary_csv,
    fit_lorentzian_spectrum,
    parse_frequency_values,
)
from cold_atom_fit.i18n import SUPPORTED_LANGS, tr
from cold_atom_fit.live_watcher import FolderTripletWatcher

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.labelsize"] = 11.5
plt.rcParams["axes.titlesize"] = 12.5
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10


POL_KEYS = ("isotropic", "cycling")
POL_I18N_KEYS = {"isotropic": "tof_pol_iso", "cycling": "tof_pol_cyc"}

LAYOUT_KEYS = ("flat_consecutive", "flat_interleaved", "subfolders")
LAYOUT_I18N_KEYS = {
    "flat_consecutive": "tof_layout_consec",
    "flat_interleaved": "tof_layout_inter",
    "subfolders": "tof_layout_sub",
}

SCAN_Y_KEYS = ("dual", "atom_number_gauss", "mean_od", "sigma_x_um", "sigma_y_um")
SCAN_Y_I18N_KEYS = {
    "dual": "tof_scany_dual",
    "atom_number_gauss": "tof_scany_n",
    "mean_od": "tof_scany_od",
    "sigma_x_um": "tof_scany_sx",
    "sigma_y_um": "tof_scany_sy",
}

VIEW_KEYS = (
    ("overview", "tof_view_overview"),
    ("od_analysis", "tof_view_od"),
    ("frame_detail", "tof_view_detail"),
    ("tof_temp", "tof_view_temp"),
    ("tof_atoms", "tof_view_atoms"),
    ("gravity", "tof_view_gravity"),
    ("freq_scan", "tof_view_freq"),
)


def _ascii_safe(text: str, fallback: str = "Dataset") -> str:
    cleaned = "".join(ch for ch in str(text) if 32 <= ord(ch) <= 126).strip()
    return cleaned if cleaned else fallback


class AbsorptionTofAnalyzerApp(tk.Tk):
    def __init__(self, lang: str = "en"):
        super().__init__()
        self._lang = lang if lang in SUPPORTED_LANGS else "en"
        self.geometry("1400x880")
        self.minsize(1140, 720)

        self._loaded_mode = None
        self._dataset_name = "Experiment"
        self._signal_maps = []
        self._atoms_frames = []
        self._light_frames = []
        self._dark_frames = []
        self._pixel_records = []
        self._physics_records = []
        self._times_ms = []
        self._frequencies = []
        self._tof_fit = {}
        self._scan_agg_n = {}
        self._scan_agg_od = {}
        self._scan_agg_active = {}
        self._scan_lorentz_n = {}
        self._scan_lorentz_od = {}
        self._scan_lorentz_active = {}
        self._excluded_indices = set()

        # Canonical keys preserved across EN <-> 中文 switches
        self._pol_key = "isotropic"
        self._layout_key = "flat_consecutive"
        self._scan_y_key = "dual"

        self._last_save_dir = None
        self._worker_queue = queue.Queue()
        self._analyzing = False
        self._live_monitoring = False
        self._live_stop_event = None
        self._live_thread = None
        self._last_stream_redraw = 0.0
        self._poll_job = None

        self._build_variables()
        self._build_layout()
        self._on_work_mode_changed()
        self.set_language(self._lang)
        self._poll_job = self.after(80, self._poll_worker)

    def destroy(self):
        self.stop_live_monitor(silent=True)
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except tk.TclError:
                pass
            self._poll_job = None
        super().destroy()

    def _t_str(self, key: str, **kwargs) -> str:
        return tr(self._lang, key, **kwargs)

    def _build_variables(self):
        self.work_mode_var = tk.StringVar(value="single")

        self.atoms_path_var = tk.StringVar(value="")
        self.light_path_var = tk.StringVar(value="")
        self.dark_path_var = tk.StringVar(value="")

        self.folder_var = tk.StringVar(value="")
        self.bg_path_var = tk.StringVar(value="")
        self.time_mode_var = tk.StringVar(value="step")
        self.t0_ms_var = tk.StringVar(value="2.0")
        self.dt_ms_var = tk.StringVar(value="2.0")
        self.custom_times_var = tk.StringVar(value="2, 4, 6, 8, 10, 12, 14")

        # Frequency Scan / Multiple variables
        self.scan_layout_var = tk.StringVar(value="")
        self.freq_mode_var = tk.StringVar(value="step")
        self.f0_var = tk.StringVar(value="-18.0")
        self.df_var = tk.StringVar(value="3.0")
        self.custom_freqs_var = tk.StringVar(value="-18, -15, -12, -9, -6, -3, 0")
        self.freq_unit_var = tk.StringVar(value="MHz")
        self.repeats_var = tk.StringVar(value="3")
        self.errbar_var = tk.StringVar(value="SEM")
        self.scan_y_var = tk.StringVar(value="")
        self.lorentz_fit_var = tk.BooleanVar(value=False)

        self.auto_roi_var = tk.BooleanVar(value=True)
        self.roi_half_var = tk.StringVar(value="130")
        self.manual_roi_var = tk.StringVar(value="160, 480, 80, 400")

        self.species_var = tk.StringVar(value="87Rb")
        self.pol_var = tk.StringVar(value="")
        self.mag_var = tk.StringVar(value="0.88")
        self.pixel_um_var = tk.StringVar(value="6.0")
        self.detuning_mhz_var = tk.StringVar(value="0.0")
        self.s0_var = tk.StringVar(value="0.0")
        self.exposure_var = tk.StringVar(value="200")
        self.gain_var = tk.StringVar(value="1.0")
        self.fluo_alpha_var = tk.StringVar(value="")
        self.cam_preset_var = tk.StringVar(value="MV-UB31GC")
        self.cam_fps_var = tk.StringVar(value="108")
        self.cam_min_trig_var = tk.StringVar(value="50")
        self.cam_trig_gap_var = tk.StringVar(value="1500")
        self.isat_adu_var = tk.StringVar(value="0")

        self.view_var = tk.StringVar(value="overview")
        self.frame_slider_var = tk.IntVar(value=0)
        self.frame_info_var = tk.StringVar(value="Frame: -")
        self.status_var = tk.StringVar(value="")
        self.summary_var = tk.StringVar(value="")
        self.warning_var = tk.StringVar(value="")
        self.export_path_var = tk.StringVar(value="")
        self.progress_var = tk.DoubleVar(value=0.0)

    def _build_layout(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        left_outer = ttk.Frame(self, width=385, padding=(6, 6, 2, 6))
        left_outer.pack(side=tk.LEFT, fill=tk.Y)
        left_outer.pack_propagate(False)

        self._left_canvas = tk.Canvas(left_outer, highlightthickness=0, width=360)
        left_scroll = ttk.Scrollbar(left_outer, orient=tk.VERTICAL, command=self._left_canvas.yview)
        self.left_panel = ttk.Frame(self._left_canvas, padding=(4, 2, 6, 8))
        self.left_panel.bind(
            "<Configure>",
            lambda _e: self._left_canvas.configure(scrollregion=self._left_canvas.bbox("all")),
        )
        self._left_window = self._left_canvas.create_window((0, 0), window=self.left_panel, anchor="nw", width=360)
        self._left_canvas.configure(yscrollcommand=left_scroll.set)
        self._left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        def _on_mousewheel(event):
            if self._left_canvas.winfo_exists():
                self._left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self._left_canvas.bind("<Enter>", lambda _e: self._left_canvas.bind_all("<MouseWheel>", _on_mousewheel))
        self._left_canvas.bind("<Leave>", lambda _e: self._left_canvas.unbind_all("<MouseWheel>"))

        right = ttk.Frame(self, padding=(6, 8, 10, 8))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ==================== Card 1: Measurement Mode & Image Input ====================
        self.card_mode = ttk.LabelFrame(self.left_panel, padding=(8, 6))
        self.card_mode.pack(fill=tk.X, pady=(0, 7))

        self._mode_radios = {}
        for val, i18n_key in (
            ("single", "tof_rad_single"),
            ("abs_tof", "tof_rad_abs_tof"),
            ("fluo_tof", "tof_rad_fluo_tof"),
            ("freq_scan", "tof_rad_freq_scan"),
        ):
            rb = ttk.Radiobutton(
                self.card_mode, value=val, variable=self.work_mode_var, command=self._on_work_mode_changed
            )
            rb.pack(anchor=tk.W, pady=1)
            self._mode_radios[val] = (rb, i18n_key)

        ttk.Separator(self.card_mode, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)

        self.single_frame_box = ttk.Frame(self.card_mode)
        quick_row = ttk.Frame(self.single_frame_box)
        quick_row.pack(fill=tk.X, pady=(0, 4))
        self.btn_pick_triplet = ttk.Button(quick_row, command=self._pick_three_from_folder)
        self.btn_pick_triplet.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.btn_swap = ttk.Button(quick_row, width=14, command=self._swap_atoms_light)
        self.btn_swap.pack(side=tk.LEFT)

        self._triplet_labels = []
        self._triplet_btns = []
        for i18n_key, var in (
            ("tof_lbl_atoms", self.atoms_path_var),
            ("tof_lbl_light", self.light_path_var),
            ("tof_lbl_dark", self.dark_path_var),
        ):
            row = ttk.Frame(self.single_frame_box)
            row.pack(fill=tk.X, pady=2)
            lbl = ttk.Label(row, width=13)
            lbl.pack(side=tk.LEFT)
            ttk.Entry(row, textvariable=var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 4))
            btn = ttk.Button(row, width=6, command=lambda v=var: self._pick_single_image(v))
            btn.pack(side=tk.LEFT)
            self._triplet_labels.append((lbl, i18n_key))
            self._triplet_btns.append(btn)

        self.tof_frame_box = ttk.Frame(self.card_mode)
        self.lbl_folder = ttk.Label(self.tof_frame_box)
        self.lbl_folder.pack(anchor=tk.W)
        f_row = ttk.Frame(self.tof_frame_box)
        f_row.pack(fill=tk.X, pady=(2, 4))
        f_entry = ttk.Entry(f_row, textvariable=self.folder_var)
        f_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        f_entry.bind("<Return>", lambda _e: self.start_analysis())
        self.btn_browse_tof = ttk.Button(f_row, width=8, command=self._pick_tof_folder)
        self.btn_browse_tof.pack(side=tk.LEFT)

        self.bg_row = ttk.Frame(self.tof_frame_box)
        self.lbl_bg = ttk.Label(self.bg_row)
        self.lbl_bg.pack(side=tk.LEFT)
        ttk.Entry(self.bg_row, textvariable=self.bg_path_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 4))
        self.btn_pick_bg = ttk.Button(self.bg_row, width=6, command=lambda: self._pick_single_image(self.bg_path_var))
        self.btn_pick_bg.pack(side=tk.LEFT)

        t_step_row = ttk.Frame(self.tof_frame_box)
        t_step_row.pack(fill=tk.X, pady=(2, 2))
        self.rad_step = ttk.Radiobutton(
            t_step_row, value="step", variable=self.time_mode_var, command=self.recompute_physics_only
        )
        self.rad_step.pack(side=tk.LEFT)
        ttk.Label(t_step_row, text="t0=").pack(side=tk.LEFT, padx=(4, 1))
        e_t0 = ttk.Entry(t_step_row, textvariable=self.t0_ms_var, width=5)
        e_t0.pack(side=tk.LEFT)
        e_t0.bind("<Return>", lambda _e: self.recompute_physics_only())
        ttk.Label(t_step_row, text="dt=").pack(side=tk.LEFT, padx=(6, 1))
        e_dt = ttk.Entry(t_step_row, textvariable=self.dt_ms_var, width=5)
        e_dt.pack(side=tk.LEFT)
        e_dt.bind("<Return>", lambda _e: self.recompute_physics_only())

        t_cus_row = ttk.Frame(self.tof_frame_box)
        t_cus_row.pack(fill=tk.X, pady=(2, 2))
        self.rad_custom = ttk.Radiobutton(
            t_cus_row, value="custom", variable=self.time_mode_var, command=self.recompute_physics_only
        )
        self.rad_custom.pack(side=tk.LEFT)
        e_cus = ttk.Entry(t_cus_row, textvariable=self.custom_times_var)
        e_cus.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        e_cus.bind("<Return>", lambda _e: self.recompute_physics_only())

        # Frequency Scan / Multiple input panel (shown when work_mode == 'freq_scan')
        self.freq_frame_box = ttk.Frame(self.card_mode)
        self.lbl_scan_folder = ttk.Label(self.freq_frame_box)
        self.lbl_scan_folder.pack(anchor=tk.W)
        sf_row = ttk.Frame(self.freq_frame_box)
        sf_row.pack(fill=tk.X, pady=(2, 4))
        sf_entry = ttk.Entry(sf_row, textvariable=self.folder_var)
        sf_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        sf_entry.bind("<Return>", lambda _e: self.start_analysis())
        self.btn_browse_scan = ttk.Button(sf_row, width=8, command=self._pick_tof_folder)
        self.btn_browse_scan.pack(side=tk.LEFT)

        lay_row = ttk.Frame(self.freq_frame_box)
        lay_row.pack(fill=tk.X, pady=(1, 3))
        self.lbl_scan_layout = ttk.Label(lay_row)
        self.lbl_scan_layout.pack(side=tk.LEFT)
        self.layout_box = ttk.Combobox(lay_row, textvariable=self.scan_layout_var, state="readonly")
        self.layout_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.layout_box.bind("<<ComboboxSelected>>", self._on_layout_selected)

        fstep_row = ttk.Frame(self.freq_frame_box)
        fstep_row.pack(fill=tk.X, pady=(1, 2))
        self.rad_fstep = ttk.Radiobutton(
            fstep_row, value="step", variable=self.freq_mode_var, command=self.recompute_physics_only
        )
        self.rad_fstep.pack(side=tk.LEFT)
        ttk.Label(fstep_row, text="f0=").pack(side=tk.LEFT, padx=(3, 1))
        e_f0 = ttk.Entry(fstep_row, textvariable=self.f0_var, width=5)
        e_f0.pack(side=tk.LEFT)
        e_f0.bind("<Return>", lambda _e: self.recompute_physics_only())
        ttk.Label(fstep_row, text="df=").pack(side=tk.LEFT, padx=(4, 1))
        e_df = ttk.Entry(fstep_row, textvariable=self.df_var, width=4)
        e_df.pack(side=tk.LEFT)
        e_df.bind("<Return>", lambda _e: self.recompute_physics_only())
        unit_box = ttk.Combobox(
            fstep_row, textvariable=self.freq_unit_var, values=list(FREQ_UNITS), state="readonly", width=4
        )
        unit_box.pack(side=tk.LEFT, padx=(4, 0))
        unit_box.bind("<<ComboboxSelected>>", lambda _e: self.recompute_physics_only())

        fcus_row = ttk.Frame(self.freq_frame_box)
        fcus_row.pack(fill=tk.X, pady=(1, 3))
        self.rad_fcustom = ttk.Radiobutton(
            fcus_row, value="custom", variable=self.freq_mode_var, command=self.recompute_physics_only
        )
        self.rad_fcustom.pack(side=tk.LEFT)
        e_fcus = ttk.Entry(fcus_row, textvariable=self.custom_freqs_var)
        e_fcus.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        e_fcus.bind("<Return>", lambda _e: self.recompute_physics_only())

        rep_row = ttk.Frame(self.freq_frame_box)
        rep_row.pack(fill=tk.X, pady=(1, 3))
        self.lbl_repeats = ttk.Label(rep_row)
        self.lbl_repeats.pack(side=tk.LEFT)
        e_rep = ttk.Entry(rep_row, textvariable=self.repeats_var, width=4)
        e_rep.pack(side=tk.LEFT, padx=(3, 8))
        e_rep.bind("<Return>", lambda _e: self.recompute_physics_only())
        self.lbl_errbar = ttk.Label(rep_row)
        self.lbl_errbar.pack(side=tk.LEFT)
        err_box = ttk.Combobox(rep_row, textvariable=self.errbar_var, values=("SEM", "SD"), state="readonly", width=5)
        err_box.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        err_box.bind("<<ComboboxSelected>>", lambda _e: self.recompute_physics_only())

        sy_row = ttk.Frame(self.freq_frame_box)
        sy_row.pack(fill=tk.X, pady=(1, 2))
        self.lbl_scan_y = ttk.Label(sy_row)
        self.lbl_scan_y.pack(side=tk.LEFT)
        self.scan_y_box = ttk.Combobox(sy_row, textvariable=self.scan_y_var, state="readonly")
        self.scan_y_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.scan_y_box.bind("<<ComboboxSelected>>", self._on_scan_y_selected)

        self.chk_lorentz = ttk.Checkbutton(
            self.freq_frame_box, variable=self.lorentz_fit_var, command=self.recompute_physics_only
        )
        self.chk_lorentz.pack(anchor=tk.W, pady=(1, 2))

        ttk.Separator(self.card_mode, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)
        roi_row1 = ttk.Frame(self.card_mode)
        roi_row1.pack(fill=tk.X, pady=(0, 2))
        self.chk_autoroi = ttk.Checkbutton(roi_row1, variable=self.auto_roi_var, command=self._toggle_roi_state)
        self.chk_autoroi.pack(side=tk.LEFT)
        self.lbl_half = ttk.Label(roi_row1)
        self.lbl_half.pack(side=tk.LEFT, padx=(8, 2))
        self.roi_half_entry = ttk.Entry(roi_row1, textvariable=self.roi_half_var, width=5)
        self.roi_half_entry.pack(side=tk.LEFT)

        roi_row2 = ttk.Frame(self.card_mode)
        roi_row2.pack(fill=tk.X, pady=(0, 5))
        self.lbl_manroi = ttk.Label(roi_row2)
        self.lbl_manroi.pack(side=tk.LEFT)
        self.manual_roi_entry = ttk.Entry(roi_row2, textvariable=self.manual_roi_var, state=tk.DISABLED)
        self.manual_roi_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        action_row = ttk.Frame(self.card_mode)
        action_row.pack(fill=tk.X, pady=(0, 4))
        self.run_btn = ttk.Button(action_row, command=self.start_analysis)
        self.run_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.live_btn = ttk.Button(action_row, command=self.toggle_live_monitor)
        self.live_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.progress = ttk.Progressbar(self.card_mode, variable=self.progress_var, maximum=100.0)
        self.progress.pack(fill=tk.X)

        # ==================== Card 2: Physics & Camera Conditions ====================
        self.card_phys = ttk.LabelFrame(self.left_panel, padding=(8, 6))
        self.card_phys.pack(fill=tk.X, pady=(0, 7))

        sp_row = ttk.Frame(self.card_phys)
        sp_row.pack(fill=tk.X, pady=2)
        self.lbl_species = ttk.Label(sp_row, width=12)
        self.lbl_species.pack(side=tk.LEFT)
        sp_box = ttk.Combobox(
            sp_row, textvariable=self.species_var, values=list(ATOM_SPECIES.keys()), state="readonly", width=7
        )
        sp_box.pack(side=tk.LEFT, padx=(2, 8))
        sp_box.bind("<<ComboboxSelected>>", lambda _e: self.recompute_physics_only())
        self.lbl_mag = ttk.Label(sp_row)
        self.lbl_mag.pack(side=tk.LEFT)
        mag_entry = ttk.Entry(sp_row, textvariable=self.mag_var, width=7)
        mag_entry.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        mag_entry.bind("<Return>", lambda _e: self.recompute_physics_only())

        pol_row = ttk.Frame(self.card_phys)
        pol_row.pack(fill=tk.X, pady=2)
        self.lbl_pol = ttk.Label(pol_row, width=12)
        self.lbl_pol.pack(side=tk.LEFT)
        self.pol_box = ttk.Combobox(pol_row, textvariable=self.pol_var, state="readonly")
        self.pol_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
        self.pol_box.bind("<<ComboboxSelected>>", self._on_pol_selected)

        opt_row = ttk.Frame(self.card_phys)
        opt_row.pack(fill=tk.X, pady=2)
        self.lbl_pixel = ttk.Label(opt_row, width=12)
        self.lbl_pixel.pack(side=tk.LEFT)
        px_entry = ttk.Entry(opt_row, textvariable=self.pixel_um_var, width=6)
        px_entry.pack(side=tk.LEFT, padx=(2, 8))
        px_entry.bind("<Return>", lambda _e: self.recompute_physics_only())
        self.lbl_detuning = ttk.Label(opt_row)
        self.lbl_detuning.pack(side=tk.LEFT)
        det_entry = ttk.Entry(opt_row, textvariable=self.detuning_mhz_var, width=6)
        det_entry.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        det_entry.bind("<Return>", lambda _e: self.recompute_physics_only())

        cam_row1 = ttk.Frame(self.card_phys)
        cam_row1.pack(fill=tk.X, pady=2)
        self.lbl_exp = ttk.Label(cam_row1, width=12)
        self.lbl_exp.pack(side=tk.LEFT)
        exp_entry = ttk.Entry(cam_row1, textvariable=self.exposure_var, width=7)
        exp_entry.pack(side=tk.LEFT, padx=(2, 8))
        exp_entry.bind("<Return>", lambda _e: self.recompute_physics_only())
        self.lbl_gain = ttk.Label(cam_row1)
        self.lbl_gain.pack(side=tk.LEFT)
        gain_entry = ttk.Entry(cam_row1, textvariable=self.gain_var, width=6)
        gain_entry.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        gain_entry.bind("<Return>", lambda _e: self.recompute_physics_only())

        cam_row2 = ttk.Frame(self.card_phys)
        cam_row2.pack(fill=tk.X, pady=2)
        self.lbl_s0 = ttk.Label(cam_row2, width=12)
        self.lbl_s0.pack(side=tk.LEFT)
        s0_entry = ttk.Entry(cam_row2, textvariable=self.s0_var, width=7)
        s0_entry.pack(side=tk.LEFT, padx=(2, 8))
        s0_entry.bind("<Return>", lambda _e: self.recompute_physics_only())
        self.lbl_alpha = ttk.Label(cam_row2)
        self.lbl_alpha.pack(side=tk.LEFT)
        alpha_entry = ttk.Entry(cam_row2, textvariable=self.fluo_alpha_var, width=6)
        alpha_entry.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        alpha_entry.bind("<Return>", lambda _e: self.recompute_physics_only())

        ttk.Separator(self.card_phys, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        guard_row1 = ttk.Frame(self.card_phys)
        guard_row1.pack(fill=tk.X, pady=2)
        self.lbl_cam_preset = ttk.Label(guard_row1, width=12)
        self.lbl_cam_preset.pack(side=tk.LEFT)
        cam_box = ttk.Combobox(
            guard_row1, textvariable=self.cam_preset_var, values=list(CAMERA_PRESETS.keys()), state="readonly", width=10
        )
        cam_box.pack(side=tk.LEFT, padx=(2, 6))
        cam_box.bind("<<ComboboxSelected>>", self._on_camera_preset_selected)
        self.lbl_cam_fps = ttk.Label(guard_row1)
        self.lbl_cam_fps.pack(side=tk.LEFT)
        fps_e = ttk.Entry(guard_row1, textvariable=self.cam_fps_var, width=5)
        fps_e.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        fps_e.bind("<Return>", lambda _e: self._check_camera_timing_only())

        guard_row2 = ttk.Frame(self.card_phys)
        guard_row2.pack(fill=tk.X, pady=2)
        self.lbl_cam_mintrig = ttk.Label(guard_row2, width=12)
        self.lbl_cam_mintrig.pack(side=tk.LEFT)
        min_e = ttk.Entry(guard_row2, textvariable=self.cam_min_trig_var, width=6)
        min_e.pack(side=tk.LEFT, padx=(2, 6))
        min_e.bind("<Return>", lambda _e: self._check_camera_timing_only())
        self.lbl_cam_gap = ttk.Label(guard_row2)
        self.lbl_cam_gap.pack(side=tk.LEFT)
        gap_e = ttk.Entry(guard_row2, textvariable=self.cam_trig_gap_var, width=6)
        gap_e.pack(side=tk.LEFT, padx=(3, 0), fill=tk.X, expand=True)
        gap_e.bind("<Return>", lambda _e: self._check_camera_timing_only())

        guard_row3 = ttk.Frame(self.card_phys)
        guard_row3.pack(fill=tk.X, pady=2)
        self.lbl_isat_adu = ttk.Label(guard_row3, width=12)
        self.lbl_isat_adu.pack(side=tk.LEFT)
        isat_e = ttk.Entry(guard_row3, textvariable=self.isat_adu_var, width=8)
        isat_e.pack(side=tk.LEFT, padx=(2, 0), fill=tk.X, expand=True)
        isat_e.bind("<Return>", lambda _e: self.recompute_physics_only())

        self.recalc_btn = ttk.Button(self.card_phys, command=self.recompute_physics_only, state=tk.DISABLED)
        self.recalc_btn.pack(fill=tk.X, pady=(4, 0))

        # ==================== Card 3: Scientific Views & Outlier Exclusion ====================
        self.card_view = ttk.LabelFrame(self.left_panel, padding=(8, 5))
        self.card_view.pack(fill=tk.X, pady=(0, 7))

        self._view_radios = {}
        for key, i18n_key in VIEW_KEYS:
            rb = ttk.Radiobutton(
                self.card_view, value=key, variable=self.view_var, command=self._refresh_current_view
            )
            rb.pack(anchor=tk.W, pady=1)
            self._view_radios[key] = (rb, i18n_key)

        self.lbl_pts = ttk.Label(self.card_view)
        self.lbl_pts.pack(anchor=tk.W, pady=(5, 2))
        self.points_listbox = tk.Listbox(self.card_view, height=5, activestyle="dotbox")
        self.points_listbox.pack(fill=tk.X, pady=(0, 3))
        self.points_listbox.bind("<Double-Button-1>", lambda _e: self._toggle_selected_point())

        pt_btn_row = ttk.Frame(self.card_view)
        pt_btn_row.pack(fill=tk.X)
        self.btn_toggle_pt = ttk.Button(pt_btn_row, command=self._toggle_selected_point)
        self.btn_toggle_pt.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.btn_restore_pts = ttk.Button(pt_btn_row, command=self._restore_all_points)
        self.btn_restore_pts.pack(side=tk.LEFT)

        # ==================== Card 4: Export ====================
        self.card_exp = ttk.LabelFrame(self.left_panel, padding=(8, 6))
        self.card_exp.pack(fill=tk.X)

        self.save_fig_btn = ttk.Button(self.card_exp, command=self.save_current_figure, state=tk.DISABLED)
        self.save_fig_btn.pack(fill=tk.X, pady=(0, 4))
        self.save_csv_btn = ttk.Button(self.card_exp, command=self.save_csv_dialog, state=tk.DISABLED)
        self.save_csv_btn.pack(fill=tk.X, pady=(0, 4))
        self.save_all_btn = ttk.Button(self.card_exp, command=self.export_bundle_dialog, state=tk.DISABLED)
        self.save_all_btn.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(self.card_exp, textvariable=self.export_path_var, foreground="#1a5fb4", wraplength=325).pack(anchor=tk.W)

        # ==================== Right Pane ====================
        self.info_card = ttk.LabelFrame(right, padding=(10, 6))
        self.info_card.pack(fill=tk.X, pady=(0, 6))

        top_status_row = ttk.Frame(self.info_card)
        top_status_row.pack(fill=tk.X)
        ttk.Label(top_status_row, textvariable=self.status_var, foreground="#1a5fb4").pack(side=tk.LEFT)
        self.lang_btn = ttk.Button(top_status_row, width=16, command=self.toggle_language)
        self.lang_btn.pack(side=tk.RIGHT, padx=(8, 0))

        ttk.Label(
            self.info_card,
            textvariable=self.summary_var,
            font=("Microsoft YaHei UI", 10, "bold"),
            wraplength=960,
        ).pack(anchor=tk.W, pady=(2, 0))
        self.warn_label = ttk.Label(self.info_card, textvariable=self.warning_var, foreground="#c01c28", wraplength=960)
        self.warn_label.pack(anchor=tk.W)

        self.slider_bar = ttk.Frame(right)
        self.slider_bar.pack(fill=tk.X, pady=(0, 4))
        self.lbl_slider = ttk.Label(self.slider_bar)
        self.lbl_slider.pack(side=tk.LEFT)
        self.frame_slider = ttk.Scale(
            self.slider_bar, from_=0, to=0, orient=tk.HORIZONTAL, command=self._on_slider_moved
        )
        self.frame_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.frame_slider.configure(state=tk.DISABLED)
        ttk.Label(self.slider_bar, textvariable=self.frame_info_var, width=36).pack(side=tk.LEFT)

        canvas_box = ttk.Frame(right)
        canvas_box.pack(fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(9.8, 6.8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_box)
        self.toolbar = NavigationToolbar2Tk(self.canvas, canvas_box, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.TOP, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._draw_welcome_canvas()

    def toggle_language(self):
        self.set_language("zh" if self._lang == "en" else "en")

    def set_language(self, lang: str):
        self._lang = lang if lang in SUPPORTED_LANGS else "en"
        self.title(self._t_str("tof_win_title"))
        self.lang_btn.configure(text=self._t_str("lang_toggle_btn"))

        self.card_mode.configure(text=self._t_str("tof_card_mode"))
        for _val, (rb, i18n_key) in self._mode_radios.items():
            rb.configure(text=self._t_str(i18n_key))

        self.btn_pick_triplet.configure(text=self._t_str("tof_btn_pick_triplet"))
        self.btn_swap.configure(text=self._t_str("tof_btn_swap"))
        for lbl, i18n_key in self._triplet_labels:
            lbl.configure(text=self._t_str(i18n_key))
        for btn in self._triplet_btns:
            btn.configure(text=self._t_str("tof_btn_pick_file"))

        self.lbl_folder.configure(text=self._t_str("tof_lbl_folder"))
        self.btn_browse_tof.configure(text=self._t_str("mot_btn_browse"))
        self.lbl_bg.configure(text=self._t_str("tof_lbl_bg"))
        self.btn_pick_bg.configure(text=self._t_str("tof_btn_pick_file"))
        self.rad_step.configure(text=self._t_str("tof_rad_step"))
        self.rad_custom.configure(text=self._t_str("tof_rad_custom"))

        self.lbl_scan_folder.configure(text=self._t_str("tof_lbl_folder"))
        self.btn_browse_scan.configure(text=self._t_str("mot_btn_browse"))
        self.lbl_scan_layout.configure(text=self._t_str("tof_lbl_scan_layout"))
        lay_values = [self._t_str(LAYOUT_I18N_KEYS[k]) for k in LAYOUT_KEYS]
        self.layout_box.configure(values=lay_values)
        self.scan_layout_var.set(self._t_str(LAYOUT_I18N_KEYS[self._layout_key]))
        self.rad_fstep.configure(text=self._t_str("tof_rad_fstep"))
        self.rad_fcustom.configure(text=self._t_str("tof_rad_fcustom"))
        self.lbl_repeats.configure(text=self._t_str("tof_lbl_repeats"))
        self.lbl_errbar.configure(text=self._t_str("tof_lbl_errbar"))
        self.lbl_scan_y.configure(text=self._t_str("tof_lbl_scan_y"))
        sy_values = [self._t_str(SCAN_Y_I18N_KEYS[k]) for k in SCAN_Y_KEYS]
        self.scan_y_box.configure(values=sy_values)
        self.scan_y_var.set(self._t_str(SCAN_Y_I18N_KEYS[self._scan_y_key]))
        self.chk_lorentz.configure(text=self._t_str("tof_chk_lorentz"))

        self.chk_autoroi.configure(text=self._t_str("tof_chk_autoroi"))
        self.lbl_half.configure(text=self._t_str("tof_lbl_half"))
        self.lbl_manroi.configure(text=self._t_str("tof_lbl_manroi"))
        self.run_btn.configure(text=self._t_str("tof_btn_run"))
        self.live_btn.configure(
            text=self._t_str("tof_btn_live_stop" if self._live_monitoring else "tof_btn_live_start")
        )

        self.card_phys.configure(text=self._t_str("tof_card_phys"))
        self.lbl_species.configure(text=self._t_str("tof_lbl_species"))
        self.lbl_mag.configure(text=self._t_str("tof_lbl_mag"))
        self.lbl_pol.configure(text=self._t_str("tof_lbl_pol"))
        self.lbl_pixel.configure(text=self._t_str("tof_lbl_pixel"))
        self.lbl_detuning.configure(text=self._t_str("tof_lbl_detuning"))
        self.lbl_exp.configure(text=self._t_str("tof_lbl_exp"))
        self.lbl_gain.configure(text=self._t_str("tof_lbl_gain"))
        self.lbl_s0.configure(text=self._t_str("tof_lbl_s0"))
        self.lbl_alpha.configure(text=self._t_str("tof_lbl_alpha"))
        self.lbl_cam_preset.configure(text=self._t_str("tof_lbl_cam_preset"))
        self.lbl_cam_fps.configure(text=self._t_str("tof_lbl_cam_fps"))
        self.lbl_cam_mintrig.configure(text=self._t_str("tof_lbl_cam_mintrig"))
        self.lbl_cam_gap.configure(text=self._t_str("tof_lbl_cam_gap"))
        self.lbl_isat_adu.configure(text=self._t_str("tof_lbl_isat_adu"))
        self.recalc_btn.configure(text=self._t_str("tof_btn_recalc"))

        pol_values = [self._t_str(POL_I18N_KEYS[k]) for k in POL_KEYS]
        self.pol_box.configure(values=pol_values)
        self.pol_var.set(self._t_str(POL_I18N_KEYS[self._pol_key]))

        self.card_view.configure(text=self._t_str("tof_card_views"))
        for _k, (rb, i18n_key) in self._view_radios.items():
            rb.configure(text=self._t_str(i18n_key))
        self.lbl_pts.configure(text=self._t_str("tof_lbl_pts"))
        self.btn_toggle_pt.configure(text=self._t_str("tof_btn_toggle_pt"))
        self.btn_restore_pts.configure(text=self._t_str("tof_btn_restore_pts"))

        self.card_exp.configure(text=self._t_str("tof_card_export"))
        self.save_fig_btn.configure(text=self._t_str("tof_btn_save_fig"))
        self.save_csv_btn.configure(text=self._t_str("tof_btn_save_csv"))
        self.save_all_btn.configure(text=self._t_str("tof_btn_save_all"))

        self.info_card.configure(text=self._t_str("tof_info_frame"))
        self.lbl_slider.configure(text=self._t_str("tof_lbl_slider"))

        if not self._physics_records:
            self.status_var.set(self._t_str("tof_status_init"))
            self.summary_var.set(self._t_str("tof_summary_init"))
            self.export_path_var.set(self._t_str("tof_export_init"))
            self._check_camera_timing_only()
        else:
            meta = self._read_physics_metadata()
            self._refresh_points_listbox()
            self._update_summary_banner(meta)

    def _on_pol_selected(self, _event=None):
        idx = self.pol_box.current()
        if 0 <= idx < len(POL_KEYS):
            self._pol_key = POL_KEYS[idx]
        self.recompute_physics_only()

    def _on_layout_selected(self, _event=None):
        idx = self.layout_box.current()
        if 0 <= idx < len(LAYOUT_KEYS):
            self._layout_key = LAYOUT_KEYS[idx]
        if self._loaded_mode == "freq_scan" and self._pixel_records:
            self.recompute_physics_only()

    def _on_scan_y_selected(self, _event=None):
        idx = self.scan_y_box.current()
        if 0 <= idx < len(SCAN_Y_KEYS):
            self._scan_y_key = SCAN_Y_KEYS[idx]
        if self._loaded_mode == "freq_scan" and self._pixel_records:
            self.recompute_physics_only()

    def _on_camera_preset_selected(self, _event=None):
        preset = CAMERA_PRESETS.get(self.cam_preset_var.get())
        if preset:
            self.cam_fps_var.set(f"{preset['max_fps']:g}")
            self.cam_min_trig_var.set(f"{preset['default_min_trigger_ms']:g}")
            self.pixel_um_var.set(f"{preset['pixel_um']:g}")
        if self._pixel_records:
            self.recompute_physics_only()
        else:
            self._check_camera_timing_only()

    def _validate_camera_timing(self):
        try:
            gap_ms = float(self.cam_trig_gap_var.get().strip() or "1500")
            exp_us = float(self.exposure_var.get().strip() or "200")
            max_fps = float(self.cam_fps_var.get().strip() or "108")
            min_trig_ms = float(self.cam_min_trig_var.get().strip() or "50")
            return validate_capture_timing(
                interval_ms=gap_ms,
                exposure_us=exp_us,
                max_fps=max_fps,
                min_trigger_ms=min_trig_ms,
                mode="three_frame_trigger",
            )
        except Exception:
            return None

    def _check_camera_timing_only(self):
        if self._pixel_records:
            self.recompute_physics_only()
            return
        res = self._validate_camera_timing()
        if res is not None and not res["ok"]:
            self.warning_var.set(res["message_zh"] if self._lang == "zh" else res["message_en"])
        else:
            self.warning_var.set("")

    def _draw_welcome_canvas(self):
        self.fig.clear()
        ax = self.fig.add_subplot(1, 1, 1)
        ax.axis("off")
        ax.text(
            0.5,
            0.52,
            "Cold-Atom Absorption Imaging, Mean OD, Frequency Scan & TOF Suite\n"
            "(Select a mode on the left to load images or start Live Folder Monitor)",
            ha="center",
            va="center",
            fontsize=13,
            color="#555555",
        )
        self.canvas.draw_idle()

    def _on_work_mode_changed(self):
        mode = self.work_mode_var.get()
        self.single_frame_box.pack_forget()
        self.tof_frame_box.pack_forget()
        self.freq_frame_box.pack_forget()
        if mode == "single":
            self.single_frame_box.pack(fill=tk.X)
            self.live_btn.configure(state=tk.DISABLED)
        elif mode == "freq_scan":
            self.freq_frame_box.pack(fill=tk.X)
            if not self._analyzing:
                self.live_btn.configure(state=tk.NORMAL)
        else:
            self.tof_frame_box.pack(fill=tk.X)
            if mode == "fluo_tof":
                self.bg_row.pack(fill=tk.X, pady=(0, 4))
            else:
                self.bg_row.pack_forget()
            if not self._analyzing:
                self.live_btn.configure(state=tk.NORMAL)

    def _toggle_roi_state(self):
        if self.auto_roi_var.get():
            self.roi_half_entry.configure(state=tk.NORMAL)
            self.manual_roi_entry.configure(state=tk.DISABLED)
        else:
            self.roi_half_entry.configure(state=tk.DISABLED)
            self.manual_roi_entry.configure(state=tk.NORMAL)

    def _pick_single_image(self, target_var: tk.StringVar):
        chosen = filedialog.askopenfilename(
            title=self._t_str("tof_dlg_pick_img"),
            filetypes=[("Image files", "*.bmp *.png *.tif *.tiff *.jpg *.jpeg"), ("All files", "*.*")],
        )
        if chosen:
            target_var.set(chosen)

    def _pick_three_from_folder(self):
        chosen = filedialog.askdirectory(title=self._t_str("tof_dlg_pick_3"))
        if not chosen:
            return
        folder = Path(chosen)
        files = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
        if len(files) < 3:
            messagebox.showwarning(self._t_str("mot_warn_title"), f"Found {len(files)} images; need at least 3.")
            return
        assigned = auto_assign_three_files(files[:3])
        self.atoms_path_var.set(str(assigned["atoms"]))
        self.light_path_var.set(str(assigned["light"]))
        self.dark_path_var.set(str(assigned["dark"]))
        self.status_var.set(
            self._t_str(
                "tof_paired_msg",
                a=assigned["atoms"].name,
                l=assigned["light"].name,
                d=assigned["dark"].name,
            )
        )

    def _swap_atoms_light(self):
        a, l = self.atoms_path_var.get(), self.light_path_var.get()
        self.atoms_path_var.set(l)
        self.light_path_var.set(a)

    def _pick_tof_folder(self):
        init_dir = self.folder_var.get() if Path(self.folder_var.get()).is_dir() else str(Path.cwd())
        chosen = filedialog.askdirectory(title=self._t_str("tof_dlg_pick_tof"), initialdir=init_dir)
        if chosen:
            self.folder_var.set(chosen)

    def _read_roi_arguments(self):
        if self.auto_roi_var.get():
            half = int(float(self.roi_half_var.get().strip()))
            if half < 12:
                raise ValueError(self._t_str("tof_err_roihalf"))
            return half, None
        parts = [int(v.strip()) for v in self.manual_roi_var.get().replace("，", ",").split(",") if v.strip()]
        if len(parts) != 4:
            raise ValueError(self._t_str("tof_err_roiman"))
        return 130, tuple(parts)

    def _read_physics_metadata(self):
        species = self.species_var.get()
        pol = self._pol_key
        mag = float(self.mag_var.get().strip())
        pixel_um = float(self.pixel_um_var.get().strip())
        detuning_mhz = float(self.detuning_mhz_var.get().strip() or "0")
        s0 = float(self.s0_var.get().strip() or "0")
        exposure_us = self.exposure_var.get().strip()
        gain_str = self.gain_var.get().strip()
        alpha_txt = self.fluo_alpha_var.get().strip()
        fluo_alpha = float(alpha_txt) if alpha_txt else None
        isat_txt = self.isat_adu_var.get().strip()
        i_sat_counts = max(0.0, float(isat_txt)) if isat_txt else 0.0
        if mag <= 0 or pixel_um <= 0:
            raise ValueError(self._t_str("tof_err_mag"))
        return {
            "species": species,
            "polarization": pol,
            "magnification": mag,
            "pixel_size_um": pixel_um,
            "detuning_mhz": detuning_mhz,
            "saturation_s0": s0,
            "exposure_us": exposure_us,
            "gain": gain_str,
            "fluo_alpha": fluo_alpha,
            "i_sat_counts": i_sat_counts,
            "camera_preset": self.cam_preset_var.get(),
            "max_fps": float(self.cam_fps_var.get().strip() or "108"),
            "min_trigger_ms": float(self.cam_min_trig_var.get().strip() or "50"),
            "trigger_gap_ms": float(self.cam_trig_gap_var.get().strip() or "1500"),
            "freq_unit": self.freq_unit_var.get(),
            "error_bar_mode": self.errbar_var.get(),
        }

    def _read_scan_arguments(self):
        return {
            "layout": self._layout_key,
            "freq_mode": self.freq_mode_var.get(),
            "f0": float(self.f0_var.get().strip() or "-18.0"),
            "df": float(self.df_var.get().strip() or "3.0"),
            "custom_freqs": self.custom_freqs_var.get().strip(),
            "repeats": max(1, int(float(self.repeats_var.get().strip() or "3"))),
        }

    def _reset_session_buffers(self, mode: str, dataset_name: str):
        self._loaded_mode = mode
        self._dataset_name = dataset_name
        self._signal_maps = []
        self._atoms_frames = []
        self._light_frames = []
        self._dark_frames = []
        self._pixel_records = []
        self._physics_records = []
        self._times_ms = []
        self._frequencies = []
        self._tof_fit = {}
        self._scan_agg_n = {}
        self._scan_agg_od = {}
        self._scan_agg_active = {}
        self._scan_lorentz_n = {}
        self._scan_lorentz_od = {}
        self._scan_lorentz_active = {}
        self._excluded_indices.clear()
        self._last_stream_redraw = 0.0

        if mode == "freq_scan":
            self.view_var.set("freq_scan")
        elif mode in ("abs_tof", "fluo_tof"):
            if self.view_var.get() in ("overview", "freq_scan"):
                self.view_var.set("tof_temp")
        elif mode == "single":
            if self.view_var.get() in ("tof_temp", "tof_atoms", "gravity", "freq_scan"):
                self.view_var.set("od_analysis")

    def start_analysis(self):
        if self._analyzing or self._live_monitoring:
            return
        try:
            mode = self.work_mode_var.get()
            roi_half, manual_roi = self._read_roi_arguments()
            meta = self._read_physics_metadata()
            if mode == "single":
                paths = (
                    Path(self.atoms_path_var.get().strip()),
                    Path(self.light_path_var.get().strip()),
                    Path(self.dark_path_var.get().strip()),
                )
                if any(not str(p) or str(p) == "." for p in paths):
                    raise ValueError(self._t_str("tof_err_need3"))
                task_args = {"mode": "single", "paths": paths, "roi_half": roi_half, "manual_roi": manual_roi, "meta": meta}
            elif mode == "freq_scan":
                folder = Path(self.folder_var.get().strip())
                if not folder.is_dir():
                    raise FileNotFoundError(self._t_str("tof_err_nodir", folder=folder))
                scan_args = self._read_scan_arguments()
                task_args = {
                    "mode": "freq_scan",
                    "folder": folder,
                    "scan_args": scan_args,
                    "roi_half": roi_half,
                    "manual_roi": manual_roi,
                    "meta": meta,
                }
            else:
                folder = Path(self.folder_var.get().strip())
                if not folder.is_dir():
                    raise FileNotFoundError(self._t_str("tof_err_nodir", folder=folder))
                bg_str = self.bg_path_var.get().strip()
                bg_path = Path(bg_str) if (mode == "fluo_tof" and bg_str) else None
                t_mode = self.time_mode_var.get()
                t0_ms = float(self.t0_ms_var.get().strip() or "2.0")
                dt_ms = float(self.dt_ms_var.get().strip() or "2.0")
                custom_txt = self.custom_times_var.get().strip()
                task_args = {
                    "mode": mode,
                    "folder": folder,
                    "bg_path": bg_path,
                    "t_mode": t_mode,
                    "t0_ms": t0_ms,
                    "dt_ms": dt_ms,
                    "custom_txt": custom_txt,
                    "roi_half": roi_half,
                    "manual_roi": manual_roi,
                    "meta": meta,
                }
        except Exception as exc:
            messagebox.showerror(self._t_str("tof_err_param"), str(exc))
            return

        self._analyzing = True
        self.run_btn.configure(state=tk.DISABLED)
        self.live_btn.configure(state=tk.DISABLED)
        self.progress_var.set(4.0)
        self.status_var.set(self._t_str("tof_status_fitting"))

        ds_name = (
            task_args["paths"][0].parent.name or task_args["paths"][0].stem
            if mode == "single"
            else task_args["folder"].name
        )
        self._reset_session_buffers(mode, ds_name)
        threading.Thread(target=self._worker_entry, args=(task_args,), daemon=True).start()

    def toggle_live_monitor(self):
        if self._live_monitoring:
            self.stop_live_monitor()
        else:
            self.start_live_monitor()

    def start_live_monitor(self):
        if self._analyzing or self._live_monitoring:
            return
        mode = self.work_mode_var.get()
        if mode == "single":
            messagebox.showwarning(self._t_str("mot_warn_title"), self._t_str("tof_err_live_mode"))
            return
        try:
            folder = Path(self.folder_var.get().strip())
            if not folder.is_dir():
                raise FileNotFoundError(self._t_str("tof_err_nodir", folder=folder))
            roi_half, manual_roi = self._read_roi_arguments()
            meta = self._read_physics_metadata()
            bg_str = self.bg_path_var.get().strip()
            bg_path = Path(bg_str) if (mode == "fluo_tof" and bg_str) else None
            scan_args = self._read_scan_arguments() if mode == "freq_scan" else {}
            tof_args = {
                "t_mode": self.time_mode_var.get(),
                "t0_ms": float(self.t0_ms_var.get().strip() or "2.0"),
                "dt_ms": float(self.dt_ms_var.get().strip() or "2.0"),
                "custom_txt": self.custom_times_var.get().strip(),
            }
        except Exception as exc:
            messagebox.showerror(self._t_str("tof_err_param"), str(exc))
            return

        self._live_monitoring = True
        self._live_stop_event = threading.Event()
        self.run_btn.configure(state=tk.DISABLED)
        self.live_btn.configure(state=tk.NORMAL, text=self._t_str("tof_btn_live_stop"))
        self._reset_session_buffers(mode, folder.name)
        self.status_var.set(self._t_str("tof_status_live_wait", name=folder.name, count=0))
        self._check_camera_timing_only()

        watch_cfg = {
            "mode": mode,
            "folder": folder,
            "bg_path": bg_path,
            "roi_half": roi_half,
            "manual_roi": manual_roi,
            "meta": meta,
            "scan_args": scan_args,
            "tof_args": tof_args,
        }
        self._live_thread = threading.Thread(
            target=self._live_watch_loop, args=(watch_cfg, self._live_stop_event), daemon=True
        )
        self._live_thread.start()

    def stop_live_monitor(self, silent: bool = False):
        if not self._live_monitoring:
            return
        self._live_monitoring = False
        if self._live_stop_event is not None:
            self._live_stop_event.set()
        if not silent and self.winfo_exists():
            self.run_btn.configure(state=tk.NORMAL)
            self.live_btn.configure(
                state=tk.DISABLED if self.work_mode_var.get() == "single" else tk.NORMAL,
                text=self._t_str("tof_btn_live_start"),
            )
            self.status_var.set(self._t_str("tof_status_live_stopped", count=len(self._pixel_records)))

    def _live_watch_loop(self, cfg, stop_event: threading.Event):
        try:
            mode = cfg["mode"]
            folder = cfg["folder"]
            meta = cfg["meta"]
            roi_half = cfg["roi_half"]
            manual_roi = cfg["manual_roi"]

            if mode == "fluo_tof":
                watch_mode = "single_frame"
            elif mode == "freq_scan" and cfg["scan_args"].get("layout") == "subfolders":
                watch_mode = "freq_subfolders"
            else:
                watch_mode = "abs_triplet"

            watcher = FolderTripletWatcher(
                folder,
                mode=watch_mode,
                background_path=cfg["bg_path"],
                stability_polls=2,
            )
            bg_frame = load_image_gray(cfg["bg_path"])[0] if cfg["bg_path"] else None
            prev_center = None
            shot_idx = 0

            while not stop_event.is_set():
                new_items = watcher.poll_new()
                for item in new_items:
                    if stop_event.is_set():
                        break
                    if mode == "fluo_tof":
                        arr, sat_auto = load_image_gray(item["frame"])
                        sig = (arr - bg_frame) if bg_frame is not None else arr
                        roi_bounds = locate_frame_roi(
                            sig,
                            roi_half_size=roi_half,
                            manual_roi=manual_roi,
                            search_center=prev_center,
                            search_radius=max(120, int(roi_half * 1.6)) if prev_center is not None else None,
                        )
                        px_rec = fit_signal_frame(sig, roi_bounds, is_absorption=False, raw_atoms=arr, saturation_limit=sat_auto)
                        px_rec["index"] = shot_idx
                        px_rec["label"] = item["label"]
                        px_rec["files"] = {"frame": str(item["frame"]), "background": str(cfg["bg_path"] or "")}
                        if px_rec["cloud_valid"]:
                            prev_center = (px_rec["x0_px"], px_rec["y0_px"])
                        ta = cfg["tof_args"]
                        if ta["t_mode"] == "custom":
                            c_vals = parse_tof_times_ms(mode="custom", custom_text=ta["custom_txt"], count=0)
                            t_ms = c_vals[shot_idx] if shot_idx < len(c_vals) else (c_vals[-1] + (shot_idx - len(c_vals) + 1) * ta["dt_ms"])
                        else:
                            t_ms = ta["t0_ms"] + shot_idx * ta["dt_ms"]
                        self._worker_queue.put(("live_record", mode, shot_idx, px_rec, sig, None, t_ms, None))
                    else:
                        px_rec, od_map, raw_frames = fit_triplet_from_paths(
                            item["atoms"],
                            item["light"],
                            item["dark"],
                            roi_half_size=roi_half,
                            manual_roi=manual_roi,
                            search_center=prev_center,
                            search_radius=max(120, int(roi_half * 1.6)) if prev_center is not None else None,
                            i_sat_counts=meta["i_sat_counts"],
                            label=item["label"],
                        )
                        px_rec["index"] = shot_idx
                        if px_rec["cloud_valid"]:
                            prev_center = (px_rec["x0_px"], px_rec["y0_px"])

                        if mode == "freq_scan":
                            if "frequency" in item:
                                freq_val = float(item["frequency"])
                                rep_idx = int(item.get("repeat_index", 1))
                            else:
                                sa = cfg["scan_args"]
                                n_hint = None
                                if sa["layout"] == "flat_interleaved" and sa["freq_mode"] == "step":
                                    n_hint = max(1, len(parse_frequency_values(mode="custom", custom_text=sa["custom_freqs"], count=0)) if sa["custom_freqs"] else 7)
                                freq_val, rep_idx = assign_frequency_for_index(
                                    shot_idx,
                                    layout=sa["layout"],
                                    freq_mode=sa["freq_mode"],
                                    f0=sa["f0"],
                                    df=sa["df"],
                                    custom_freqs=sa["custom_freqs"],
                                    repeats=sa["repeats"],
                                    n_freqs_hint=n_hint,
                                )
                            px_rec["frequency"] = freq_val
                            px_rec["repeat_index"] = rep_idx
                            px_rec["label"] = f"{freq_val:g} (r{rep_idx}) {item['label']}"
                            self._worker_queue.put(("live_record", mode, shot_idx, px_rec, od_map, raw_frames, None, freq_val))
                        else:
                            ta = cfg["tof_args"]
                            if ta["t_mode"] == "custom":
                                c_vals = parse_tof_times_ms(mode="custom", custom_text=ta["custom_txt"], count=0)
                                t_ms = c_vals[shot_idx] if shot_idx < len(c_vals) else (c_vals[-1] + (shot_idx - len(c_vals) + 1) * ta["dt_ms"])
                            else:
                                t_ms = ta["t0_ms"] + shot_idx * ta["dt_ms"]
                            self._worker_queue.put(("live_record", mode, shot_idx, px_rec, od_map, raw_frames, t_ms, None))
                    shot_idx += 1

                stop_event.wait(0.25)
        except Exception as exc:
            self._worker_queue.put(("live_error", str(exc)))

    def _worker_entry(self, task_args):
        try:
            mode = task_args["mode"]
            meta = task_args["meta"]

            def _on_prog(done, total):
                self._worker_queue.put(("progress", done, total))

            if mode == "single":
                a_p, l_p, d_p = task_args["paths"]
                res = analyze_single_absorption_triplet(
                    a_p,
                    l_p,
                    d_p,
                    species=meta["species"],
                    polarization=meta["polarization"],
                    detuning_mhz=meta["detuning_mhz"],
                    saturation_s0=meta["saturation_s0"],
                    pixel_size_um=meta["pixel_size_um"],
                    magnification=meta["magnification"],
                    roi_half_size=task_args["roi_half"],
                    manual_roi=task_args["manual_roi"],
                    i_sat_counts=meta["i_sat_counts"],
                )
                payload = {
                    "mode": "single",
                    "dataset_name": a_p.parent.name or a_p.stem,
                    "signal_maps": [res["od_map"]],
                    "atoms_frames": [res["atoms_frame"]],
                    "light_frames": [res["light_frame"]],
                    "dark_frames": [res["dark_frame"]],
                    "pixel_records": [res["pixel_record"]],
                    "times_ms": [],
                    "frequencies": [],
                }
            elif mode == "abs_tof":
                cnt = len(group_absorption_triplets(task_args["folder"]))
                times_ms = parse_tof_times_ms(
                    mode=task_args["t_mode"],
                    t0_ms=task_args["t0_ms"],
                    dt_ms=task_args["dt_ms"],
                    custom_text=task_args["custom_txt"],
                    count=cnt,
                )

                def _on_tof_rec(idx, total, px_rec, od_map, raw_frames):
                    self._worker_queue.put(
                        ("stream_record", "abs_tof", idx, total, px_rec, od_map, raw_frames, times_ms[idx], None)
                    )

                summary = analyze_absorption_tof_folder(
                    task_args["folder"],
                    times_ms=times_ms,
                    species=meta["species"],
                    polarization=meta["polarization"],
                    detuning_mhz=meta["detuning_mhz"],
                    saturation_s0=meta["saturation_s0"],
                    pixel_size_um=meta["pixel_size_um"],
                    magnification=meta["magnification"],
                    roi_half_size=task_args["roi_half"],
                    manual_roi=task_args["manual_roi"],
                    i_sat_counts=meta["i_sat_counts"],
                    progress_callback=_on_prog,
                    on_record=_on_tof_rec,
                )
                payload = {
                    "mode": "abs_tof",
                    "dataset_name": task_args["folder"].name,
                    "signal_maps": summary["signal_maps"],
                    "atoms_frames": summary["atoms_frames"],
                    "light_frames": summary["light_frames"],
                    "dark_frames": summary["dark_frames"],
                    "pixel_records": summary["pixel_records"],
                    "times_ms": summary["times_ms"],
                    "frequencies": [],
                }
            elif mode == "freq_scan":
                sa = task_args["scan_args"]

                def _on_scan_rec(idx, total, px_rec, od_map, raw_frames):
                    self._worker_queue.put(
                        ("stream_record", "freq_scan", idx, total, px_rec, od_map, raw_frames, None, px_rec["frequency"])
                    )

                summary = analyze_frequency_scan_folder(
                    task_args["folder"],
                    layout=sa["layout"],
                    freq_mode=sa["freq_mode"],
                    f0=sa["f0"],
                    df=sa["df"],
                    custom_freqs=sa["custom_freqs"],
                    repeats=sa["repeats"],
                    species=meta["species"],
                    polarization=meta["polarization"],
                    detuning_mhz=meta["detuning_mhz"],
                    saturation_s0=meta["saturation_s0"],
                    pixel_size_um=meta["pixel_size_um"],
                    magnification=meta["magnification"],
                    roi_half_size=task_args["roi_half"],
                    manual_roi=task_args["manual_roi"],
                    i_sat_counts=meta["i_sat_counts"],
                    progress_callback=_on_prog,
                    on_record=_on_scan_rec,
                )
                payload = {
                    "mode": "freq_scan",
                    "dataset_name": task_args["folder"].name,
                    "signal_maps": summary["signal_maps"],
                    "atoms_frames": summary["atoms_frames"],
                    "light_frames": summary["light_frames"],
                    "dark_frames": summary["dark_frames"],
                    "pixel_records": summary["pixel_records"],
                    "times_ms": [],
                    "frequencies": summary["frequencies"],
                }
            else:
                bg_res = task_args["bg_path"].resolve() if task_args["bg_path"] else None
                cnt = len([
                    p
                    for p in task_args["folder"].iterdir()
                    if p.is_file()
                    and p.suffix.lower() in IMAGE_EXTENSIONS
                    and (bg_res is None or p.resolve() != bg_res)
                ])
                times_ms = parse_tof_times_ms(
                    mode=task_args["t_mode"],
                    t0_ms=task_args["t0_ms"],
                    dt_ms=task_args["dt_ms"],
                    custom_text=task_args["custom_txt"],
                    count=cnt,
                )

                def _on_fluo_rec(idx, total, px_rec, sig_map, _raw):
                    self._worker_queue.put(
                        ("stream_record", "fluo_tof", idx, total, px_rec, sig_map, None, times_ms[idx], None)
                    )

                summary = analyze_single_frame_tof_folder(
                    task_args["folder"],
                    times_ms=times_ms,
                    background_path=task_args["bg_path"],
                    species=meta["species"],
                    polarization=meta["polarization"],
                    detuning_mhz=meta["detuning_mhz"],
                    saturation_s0=meta["saturation_s0"],
                    pixel_size_um=meta["pixel_size_um"],
                    magnification=meta["magnification"],
                    roi_half_size=task_args["roi_half"],
                    manual_roi=task_args["manual_roi"],
                    fluo_alpha_atoms_per_adu=meta["fluo_alpha"],
                    progress_callback=_on_prog,
                    on_record=_on_fluo_rec,
                )
                payload = {
                    "mode": "fluo_tof",
                    "dataset_name": task_args["folder"].name,
                    "signal_maps": summary["signal_maps"],
                    "atoms_frames": [],
                    "light_frames": [],
                    "dark_frames": [],
                    "pixel_records": summary["pixel_records"],
                    "times_ms": summary["times_ms"],
                    "frequencies": [],
                }

            self._worker_queue.put(("done", payload))
        except Exception as exc:
            self._worker_queue.put(("error", str(exc)))

    def _append_incremental_record(self, px_rec, sig_map, raw_frames, t_ms, freq_val, force_redraw: bool = False):
        self._pixel_records.append(px_rec)
        self._signal_maps.append(sig_map)
        if raw_frames is not None:
            a, l, d = raw_frames
            self._atoms_frames.append(a)
            self._light_frames.append(l)
            self._dark_frames.append(d)
        if t_ms is not None:
            self._times_ms.append(float(t_ms))
        if freq_val is not None:
            self._frequencies.append(float(freq_val))

        n_frames = len(self._pixel_records)
        self.recalc_btn.configure(state=tk.NORMAL)
        self.save_fig_btn.configure(state=tk.NORMAL)
        self.save_csv_btn.configure(state=tk.NORMAL)
        self.save_all_btn.configure(state=tk.NORMAL)
        if n_frames > 1:
            self.frame_slider.configure(state=tk.NORMAL, from_=0, to=n_frames - 1)
        self.frame_slider_var.set(n_frames - 1)
        if n_frames > 1:
            self.frame_slider.set(n_frames - 1)

        now = time.monotonic()
        do_redraw = force_redraw or (n_frames <= 3) or ((now - self._last_stream_redraw) >= 0.16)
        self._recompute_loaded_state(reparse_axes=False, redraw=do_redraw)
        if do_redraw:
            self._last_stream_redraw = now

    def _poll_worker(self):
        try:
            while True:
                msg = self._worker_queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, done, total = msg
                    self.progress_var.set(100.0 * done / max(1, total))
                    self.status_var.set(self._t_str("tof_status_prog", done=done, total=total))
                elif kind == "stream_record":
                    _, _mode, idx, total, px_rec, sig_map, raw_frames, t_ms, freq_val = msg
                    self._append_incremental_record(
                        px_rec, sig_map, raw_frames, t_ms, freq_val, force_redraw=(idx + 1 >= total)
                    )
                elif kind == "live_record":
                    if not self._live_monitoring:
                        continue
                    _, _mode, _idx, px_rec, sig_map, raw_frames, t_ms, freq_val = msg
                    self._append_incremental_record(
                        px_rec, sig_map, raw_frames, t_ms, freq_val, force_redraw=True
                    )
                    self.status_var.set(
                        self._t_str("tof_status_live_wait", name=self._dataset_name, count=len(self._pixel_records))
                    )
                elif kind == "live_error":
                    self.stop_live_monitor()
                    messagebox.showerror(self._t_str("tof_err_analysis"), msg[1])
                elif kind == "done":
                    payload = msg[1]
                    self._analyzing = False
                    self.run_btn.configure(state=tk.NORMAL)
                    if self.work_mode_var.get() != "single":
                        self.live_btn.configure(state=tk.NORMAL)
                    self.recalc_btn.configure(state=tk.NORMAL)
                    self.save_fig_btn.configure(state=tk.NORMAL)
                    self.save_csv_btn.configure(state=tk.NORMAL)
                    self.save_all_btn.configure(state=tk.NORMAL)
                    self.progress_var.set(100.0)
                    self._apply_loaded_payload(payload)
                elif kind == "error":
                    self._analyzing = False
                    self.run_btn.configure(state=tk.NORMAL)
                    if self.work_mode_var.get() != "single":
                        self.live_btn.configure(state=tk.NORMAL)
                    self.progress_var.set(0.0)
                    self.status_var.set(f"{self._t_str('tof_err_analysis')}: {msg[1]}")
                    messagebox.showerror(self._t_str("tof_err_analysis"), msg[1])
        except queue.Empty:
            pass
        finally:
            if self.winfo_exists():
                self._poll_job = self.after(60, self._poll_worker)

    def _apply_loaded_payload(self, payload):
        self._loaded_mode = payload["mode"]
        self._dataset_name = payload["dataset_name"]
        self._signal_maps = payload["signal_maps"]
        self._atoms_frames = payload["atoms_frames"]
        self._light_frames = payload["light_frames"]
        self._dark_frames = payload["dark_frames"]
        self._pixel_records = payload["pixel_records"]
        self._times_ms = payload["times_ms"]
        self._frequencies = payload.get("frequencies", [])
        self._excluded_indices.clear()

        n_frames = len(self._pixel_records)
        if n_frames > 1:
            self.frame_slider.configure(state=tk.NORMAL, from_=0, to=n_frames - 1)
            self.frame_slider.set(0)
            self.frame_slider_var.set(0)
            if self._loaded_mode == "freq_scan":
                self.view_var.set("freq_scan")
            elif self.view_var.get() in ("overview", "freq_scan"):
                self.view_var.set("tof_temp")
        else:
            self.frame_slider.configure(state=tk.DISABLED, from_=0, to=0)
            self.frame_slider_var.set(0)
            if self.view_var.get() in ("tof_temp", "tof_atoms", "gravity", "freq_scan"):
                self.view_var.set("od_analysis")

        self.recompute_physics_only()

    def _recompute_loaded_state(self, reparse_axes: bool = True, redraw: bool = True):
        if not self._pixel_records:
            return
        meta = self._read_physics_metadata()
        if reparse_axes:
            if self._loaded_mode in ("abs_tof", "fluo_tof"):
                self._times_ms = parse_tof_times_ms(
                    mode=self.time_mode_var.get(),
                    t0_ms=float(self.t0_ms_var.get().strip() or "2.0"),
                    dt_ms=float(self.dt_ms_var.get().strip() or "2.0"),
                    custom_text=self.custom_times_var.get().strip(),
                    count=len(self._pixel_records),
                )
            elif self._loaded_mode == "freq_scan" and self._layout_key != "subfolders":
                sa = self._read_scan_arguments()
                total = len(self._pixel_records)
                n_hint = max(1, int(np.ceil(total / sa["repeats"]))) if (sa["layout"] == "flat_interleaved" and sa["freq_mode"] == "step") else None
                new_freqs = []
                for idx, rec in enumerate(self._pixel_records):
                    fv, rep_i = assign_frequency_for_index(
                        idx,
                        layout=sa["layout"],
                        freq_mode=sa["freq_mode"],
                        f0=sa["f0"],
                        df=sa["df"],
                        custom_freqs=sa["custom_freqs"],
                        repeats=sa["repeats"],
                        n_freqs_hint=n_hint,
                    )
                    rec["frequency"] = fv
                    rec["repeat_index"] = rep_i
                    new_freqs.append(fv)
                self._frequencies = new_freqs

        self._physics_records = evaluate_records_physics(
            self._pixel_records,
            species=meta["species"],
            polarization=meta["polarization"],
            detuning_mhz=meta["detuning_mhz"],
            saturation_s0=meta["saturation_s0"],
            pixel_size_um=meta["pixel_size_um"],
            magnification=meta["magnification"],
            fluo_alpha_atoms_per_adu=meta["fluo_alpha"],
        )

        if self._loaded_mode in ("abs_tof", "fluo_tof") and len(self._times_ms) == len(self._physics_records):
            self._tof_fit = fit_tof_expansion(
                self._physics_records,
                self._times_ms,
                species=meta["species"],
                pixel_size_um=meta["pixel_size_um"],
                excluded_indices=self._excluded_indices,
            )
            self._scan_agg_n = {}
            self._scan_agg_od = {}
            self._scan_agg_active = {}
        elif self._loaded_mode == "freq_scan" and len(self._frequencies) == len(self._physics_records):
            self._tof_fit = {}
            self._scan_agg_n = aggregate_frequency_scan(
                self._physics_records,
                self._frequencies,
                metric_key="atom_number_gauss",
                excluded_indices=self._excluded_indices,
                prefer_max=True,
            )
            self._scan_agg_od = aggregate_frequency_scan(
                self._physics_records,
                self._frequencies,
                metric_key="mean_od",
                excluded_indices=self._excluded_indices,
                prefer_max=True,
            )
            active_metric = "atom_number_gauss" if self._scan_y_key == "dual" else self._scan_y_key
            prefer_max = active_metric not in ("sigma_x_um", "sigma_y_um")
            self._scan_agg_active = aggregate_frequency_scan(
                self._physics_records,
                self._frequencies,
                metric_key=active_metric,
                excluded_indices=self._excluded_indices,
                prefer_max=prefer_max,
            )
            if self.lorentz_fit_var.get():
                err_key = "sems" if self.errbar_var.get() == "SEM" else "sds"
                self._scan_lorentz_n = fit_lorentzian_spectrum(
                    self._scan_agg_n["frequencies"], self._scan_agg_n["means"], self._scan_agg_n[err_key]
                )
                self._scan_lorentz_od = fit_lorentzian_spectrum(
                    self._scan_agg_od["frequencies"], self._scan_agg_od["means"], self._scan_agg_od[err_key]
                )
                self._scan_lorentz_active = fit_lorentzian_spectrum(
                    self._scan_agg_active["frequencies"], self._scan_agg_active["means"], self._scan_agg_active[err_key]
                )
            else:
                self._scan_lorentz_n = {}
                self._scan_lorentz_od = {}
                self._scan_lorentz_active = {}
        else:
            self._tof_fit = {}
            self._scan_agg_n = {}
            self._scan_agg_od = {}
            self._scan_agg_active = {}

        self._refresh_points_listbox()
        self._update_summary_banner(meta)
        if redraw:
            self._refresh_current_view()

    def recompute_physics_only(self):
        """Instant recalculation of Mean OD, N, TOF T, or Frequency-Scan error bars without reloading images."""
        if not self._pixel_records:
            self._check_camera_timing_only()
            return
        try:
            self._recompute_loaded_state(reparse_axes=True, redraw=True)
        except Exception as exc:
            messagebox.showerror(self._t_str("tof_err_param"), str(exc))

    def _refresh_points_listbox(self):
        self.points_listbox.delete(0, tk.END)
        unit = self.freq_unit_var.get()
        for i, rec in enumerate(self._physics_records):
            tag = self._t_str("tof_pt_excluded") if i in self._excluded_indices else self._t_str("tof_pt_included")
            warn_mark = " [!]" if rec.get("triplet_warnings") else ""
            if self._loaded_mode == "freq_scan" and i < len(self._frequencies):
                axis_txt = f"f={self._frequencies[i]:g}{unit}"
            elif i < len(self._times_ms):
                axis_txt = f"t={self._times_ms[i]:g}ms"
            else:
                axis_txt = "Single"
            if rec["is_absorption"] and np.isfinite(rec.get("mean_od", np.nan)):
                val_txt = f"MeanOD={rec['mean_od']:.3f}, N={rec['atom_number_gauss']:.2e}"
            else:
                val_txt = f"Amp={rec['amp']:.1f}, sx={rec['sigma_x_um']:.0f}um"
            self.points_listbox.insert(tk.END, f"{tag}{warn_mark} #{i + 1} ({axis_txt}): {val_txt}")

    def _toggle_selected_point(self):
        sel = self.points_listbox.curselection()
        if not sel or self._loaded_mode == "single":
            return
        idx = int(sel[0])
        if idx in self._excluded_indices:
            self._excluded_indices.remove(idx)
        else:
            self._excluded_indices.add(idx)
        self.recompute_physics_only()
        self.points_listbox.selection_set(idx)

    def _restore_all_points(self):
        if self._excluded_indices:
            self._excluded_indices.clear()
            self.recompute_physics_only()

    def _update_summary_banner(self, meta):
        sp = meta["species"]
        mag = meta["magnification"]
        exp_txt = f"{meta['exposure_us']} us" if meta["exposure_us"] else "-"
        gain_txt = meta["gain"] if meta["gain"] else "-"
        self.status_var.set(
            self._t_str(
                "tof_status_cond",
                species=sp,
                pol=meta["polarization"],
                mag=mag,
                px=meta["pixel_size_um"],
                exp=exp_txt,
                gain=gain_txt,
                det=meta["detuning_mhz"],
            )
        )

        sat_frames = [i + 1 for i, r in enumerate(self._physics_records) if r["saturated_warning"]]
        bad_triplets = [i + 1 for i, r in enumerate(self._physics_records) if r.get("triplet_warnings")]
        warnings = []
        cam_check = self._validate_camera_timing()
        if cam_check is not None and not cam_check["ok"]:
            warnings.append(cam_check["message_zh"] if self._lang == "zh" else cam_check["message_en"])
        if bad_triplets:
            warnings.append(self._t_str("tof_warn_triplet", frames=bad_triplets))
        if sat_frames:
            warnings.append(self._t_str("tof_warn_sat", frames=sat_frames))

        if self._loaded_mode == "single":
            r = self._physics_records[0]
            self.summary_var.set(
                f"Mean OD = {r['mean_od']:.4f}  |  N_gauss = {r['atom_number_gauss']:.3e} "
                f"(N_sum = {r['atom_number_sum']:.3e})  |  "
                f"sigma_x = {r['sigma_x_um']:.1f} um, sigma_y = {r['sigma_y_um']:.1f} um  |  R^2 = {r['r2']:.4f}"
            )
        elif self._loaded_mode == "freq_scan":
            unit = self.freq_unit_var.get()
            err_mode = self.errbar_var.get()
            an = self._scan_agg_n
            aod = self._scan_agg_od
            if an and np.isfinite(an.get("best_frequency", np.nan)):
                err_n = an["best_sem"] if err_mode == "SEM" else an["best_sd"]
                err_od = aod["best_sem"] if err_mode == "SEM" else aod["best_sd"]
                lor_part = ""
                if self.lorentz_fit_var.get() and self._scan_lorentz_n.get("success"):
                    lf = self._scan_lorentz_n
                    lor_part = f"  |  Lorentz f0 = {lf['center']:.3g} {unit}, FWHM = {lf['fwhm']:.3g} {unit}"
                self.summary_var.set(
                    f"Best N @ {an['best_frequency']:g} {unit}: {an['best_value']:.3e} +/- {err_n:.2e} ({err_mode})  |  "
                    f"Best Mean OD @ {aod['best_frequency']:g} {unit}: {aod['best_value']:.4f} +/- {err_od:.4f}{lor_part}"
                )
            else:
                self.summary_var.set(f"Frequency Scan: {len(self._physics_records)} shots processed...")
        else:
            tf = self._tof_fit
            if tf.get("success"):
                tx_str = (
                    f"{tf['tx_uk']:.2f} +/- {tf['tx_err_uk']:.2f} uK"
                    if np.isfinite(tf["tx_err_uk"])
                    else f"{tf['tx_uk']:.2f} uK"
                )
                ty_str = (
                    f"{tf['ty_uk']:.2f} +/- {tf['ty_err_uk']:.2f} uK"
                    if np.isfinite(tf["ty_err_uk"])
                    else f"{tf['ty_uk']:.2f} uK"
                )
                valid_n = [
                    r["atom_number_gauss"]
                    for i, r in enumerate(self._physics_records)
                    if i not in self._excluded_indices and np.isfinite(r["atom_number_gauss"])
                ]
                valid_od = [
                    r["mean_od"]
                    for i, r in enumerate(self._physics_records)
                    if i not in self._excluded_indices and np.isfinite(r.get("mean_od", np.nan))
                ]
                n_part = f"  |  Mean N = {float(np.mean(valid_n)):.3e}" if valid_n else ""
                od_part = f"  |  Mean OD = {float(np.mean(valid_od)):.3f}" if valid_od else ""
                self.summary_var.set(
                    f"Tx = {tx_str} (R^2={tf['r2_x']:.4f})  |  "
                    f"Ty = {ty_str} (R^2={tf['r2_y']:.4f})  |  "
                    f"T_avg = {tf['t_avg_uk']:.2f} uK{n_part}{od_part}"
                )
                g_mag = tf.get("gravity_magnification", np.nan)
                if np.isfinite(g_mag) and tf.get("gravity_r2", 0.0) >= 0.92 and g_mag > 0.05:
                    if abs(g_mag - mag) / mag > 0.18:
                        warnings.append(
                            self._t_str("tof_warn_grav", g_mag=g_mag, g_r2=tf["gravity_r2"], mag=mag)
                        )
            else:
                self.summary_var.set(tf.get("message", "Collecting frames for TOF fit..."))

        self.warning_var.set("  |  ".join(warnings))

    def _on_slider_moved(self, val):
        if not self._physics_records:
            return
        idx = max(0, min(len(self._physics_records) - 1, int(round(float(val)))))
        if idx != self.frame_slider_var.get():
            self.frame_slider_var.set(idx)
            if self.view_var.get() in ("overview", "od_analysis", "frame_detail"):
                self._refresh_current_view()
            else:
                self._update_frame_info_label(idx)

    def _update_frame_info_label(self, idx):
        if not self._physics_records:
            self.frame_info_var.set("Frame: -")
            return
        rec = self._physics_records[idx]
        if self._loaded_mode == "freq_scan" and idx < len(self._frequencies):
            extra = f", f = {self._frequencies[idx]:g} {self.freq_unit_var.get()}"
        elif idx < len(self._times_ms):
            extra = f", t = {self._times_ms[idx]:g} ms"
        else:
            extra = ""
        self.frame_info_var.set(f"Shot #{idx + 1}/{len(self._physics_records)} ({rec['label']}{extra})")

    def _current_condition_tag(self) -> str:
        sp = _ascii_safe(self.species_var.get(), "Atom")
        mag = _ascii_safe(self.mag_var.get(), "1.0")
        exp_us = _ascii_safe(self.exposure_var.get(), "")
        gain = _ascii_safe(self.gain_var.get(), "")
        parts = [sp, f"M = {mag}"]
        if exp_us:
            parts.append(f"Exp = {exp_us} us")
        if gain:
            parts.append(f"Gain = {gain}")
        return ", ".join(parts)

    def _refresh_current_view(self):
        if not self._physics_records:
            return
        idx = max(0, min(len(self._physics_records) - 1, int(self.frame_slider_var.get())))
        self._update_frame_info_label(idx)
        view = self.view_var.get()

        self.fig.clear()
        if view == "overview":
            self._draw_overview(idx)
        elif view == "od_analysis":
            self._draw_mean_od_analysis(idx)
        elif view == "frame_detail":
            self._draw_frame_detail(idx)
        elif view == "tof_temp":
            self._draw_tof_temperature()
        elif view == "tof_atoms":
            self._draw_tof_atoms_and_od()
        elif view == "gravity":
            self._draw_gravity_drop()
        elif view == "freq_scan":
            self._draw_frequency_scan()
        self.canvas.draw_idle()

    def _draw_mean_od_analysis(self, idx):
        """Dedicated Atom Cloud Mean OD diagnostic view (2x2 English Times New Roman layout)."""
        rec = self._physics_records[idx]
        sig_map = self._signal_maps[idx]
        x0_roi, x1_roi, y0_roi, y1_roi = rec["roi_bounds"]
        roi = sig_map[y0_roi:y1_roi, x0_roi:x1_roi]
        amp, cx, cy, sx, sy, bg = rec["popt_local"]
        cond = self._current_condition_tag()

        axes = self.fig.subplots(2, 2)
        self.fig.subplots_adjust(left=0.08, right=0.95, top=0.90, bottom=0.09, wspace=0.28, hspace=0.36)
        self.fig.suptitle(f"Atom Cloud Mean OD Analysis ({cond})", fontsize=13.5, fontweight="bold")

        ax0 = axes[0, 0]
        im = ax0.imshow(
            roi,
            cmap="inferno" if rec["is_absorption"] else "viridis",
            origin="upper",
            aspect="auto",
            extent=[x0_roi, x1_roi, y1_roi, y0_roi],
        )
        if rec["cloud_valid"]:
            gx, gy = x0_roi + cx, y0_roi + cy
            ax0.plot(gx, gy, "w+", markersize=10, markeredgewidth=1.8, label="Cloud Center")
            ell = Ellipse(
                (gx, gy),
                width=4.0 * sx,
                height=4.0 * sy,
                fill=False,
                edgecolor="#00f5d4",
                linewidth=2.0,
                linestyle="--",
                label=r"$2\sigma$ Mean-OD Region",
            )
            ax0.add_patch(ell)
            ax0.legend(loc="upper right", framealpha=0.85)
        od_title = f"Mean OD = {rec['mean_od']:.4f}" if np.isfinite(rec.get("mean_od", np.nan)) else "Fluorescence Signal"
        ax0.set_title(f"(a) 2D Optical Depth Map ({od_title})", fontsize=11.5)
        ax0.set_xlabel("x (pixel)")
        ax0.set_ylabel("y (pixel)")
        self.fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04, label="Optical Depth (OD)" if rec["is_absorption"] else "Signal (ADU)")

        h, w = roi.shape
        ix = int(np.clip(round(cx), 0, w - 1))
        iy = int(np.clip(round(cy), 0, h - 1))

        # (b) Horizontal X slice
        ax_x = axes[0, 1]
        x_vec = np.arange(w, dtype=np.float64)
        ax_x.plot(x_vec, roi[iy, :], "o", color="#1f77b4", markersize=3.5, alpha=0.75, label="Measured X Profile")
        if rec["cloud_valid"]:
            xd = np.linspace(0, w - 1, 240)
            ax_x.plot(
                xd,
                bg + amp * np.exp(-((xd - cx) ** 2) / (2.0 * sx ** 2)),
                "-",
                color="#1f77b4",
                linewidth=2.1,
                label=rf"Gaussian Fit ($\sigma_x = {rec['sigma_x_um']:.1f}\ \mu$m)",
            )
            if np.isfinite(rec.get("mean_od", np.nan)):
                ax_x.axhline(bg + rec["mean_od"], color="#26a269", linestyle="--", linewidth=1.6, label=f"Mean OD = {rec['mean_od']:.3f}")
        ax_x.set_title("(b) Horizontal OD Cross-Section", fontsize=11.5)
        ax_x.set_xlabel("ROI x (pixel)")
        ax_x.set_ylabel("Optical Depth (OD)" if rec["is_absorption"] else "Signal (ADU)")
        ax_x.grid(True, linestyle=":", alpha=0.5)
        ax_x.legend(loc="best", framealpha=0.88)

        # (c) Vertical Y slice
        ax_y = axes[1, 0]
        y_vec = np.arange(h, dtype=np.float64)
        ax_y.plot(y_vec, roi[:, ix], "s", color="#d62728", markersize=3.5, alpha=0.75, label="Measured Y Profile")
        if rec["cloud_valid"]:
            yd = np.linspace(0, h - 1, 240)
            ax_y.plot(
                yd,
                bg + amp * np.exp(-((yd - cy) ** 2) / (2.0 * sy ** 2)),
                "-",
                color="#d62728",
                linewidth=2.1,
                label=rf"Gaussian Fit ($\sigma_y = {rec['sigma_y_um']:.1f}\ \mu$m)",
            )
            if np.isfinite(rec.get("mean_od", np.nan)):
                ax_y.axhline(bg + rec["mean_od"], color="#26a269", linestyle="--", linewidth=1.6, label=f"Mean OD = {rec['mean_od']:.3f}")
        ax_y.set_title("(c) Vertical OD Cross-Section", fontsize=11.5)
        ax_y.set_xlabel("ROI y (pixel)")
        ax_y.set_ylabel("Optical Depth (OD)" if rec["is_absorption"] else "Signal (ADU)")
        ax_y.grid(True, linestyle=":", alpha=0.5)
        ax_y.legend(loc="best", framealpha=0.88)

        # (d) Concise Diagnostic Readout Panel
        ax_info = axes[1, 1]
        ax_info.axis("off")
        mean_od_txt = f"{rec['mean_od']:.4f}" if np.isfinite(rec.get("mean_od", np.nan)) else "N/A (Fluo)"
        n_gauss_txt = f"{rec['atom_number_gauss']:.3e}" if np.isfinite(rec["atom_number_gauss"]) else "N/A"
        n_sum_txt = f"{rec['atom_number_sum']:.3e}" if np.isfinite(rec["atom_number_sum"]) else "N/A"
        sat_txt = f"Light {rec['roi_light_sat_fraction']*100:.2f}%, Atoms {rec['roi_atoms_sat_fraction']*100:.2f}%"
        oc_txt = f"{rec.get('opaque_core_fraction', 0.0)*100:.2f}%"
        trig_codes = rec.get("triplet_warnings", [])
        trig_txt = "PASS (Clean 3-frame triplet)" if not trig_codes else "WARN: " + ", ".join(trig_codes)
        isat_c = rec.get("i_sat_counts", 0.0)
        bl_mode = f"Modified Beer-Lambert (Isat={isat_c:g} ADU)" if isat_c > 0 else "Standard Beer-Lambert"

        lines = [
            f"Shot: {rec['label']}",
            "-" * 44,
            f"Atom Cloud Mean OD (2-sigma):   {mean_od_txt}",
            f"Atom Number N (Gauss Fit):      {n_gauss_txt}",
            f"Atom Number N (ROI Direct Sum): {n_sum_txt}",
            f"Cloud Radius (sigma_x, sigma_y): ({rec['sigma_x_um']:.1f}, {rec['sigma_y_um']:.1f}) um",
            f"2D Gaussian Fit Quality R^2:    {rec['r2']:.4f}",
            "-" * 44,
            f"Optical Model:    {bl_mode}",
            f"ROI Saturation:   {sat_txt}",
            f"Opaque Core Area: {oc_txt}",
            f"3-Frame Check:    {trig_txt}",
        ]
        ax_info.set_title("(d) Mean OD & Acquisition Diagnostics", fontsize=11.5)
        ax_info.text(
            0.03,
            0.94,
            "\n".join(lines),
            transform=ax_info.transAxes,
            va="top",
            ha="left",
            fontsize=10.2,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8f9fa", edgecolor="#c0c7d0", linewidth=1.1),
        )

    def _draw_frequency_scan(self):
        """Plot Multiple / Frequency Scan averaged observables +/- SD/SEM error bars vs Frequency."""
        cond = self._current_condition_tag()
        unit = _ascii_safe(self.freq_unit_var.get(), "MHz")
        err_mode = self.errbar_var.get()
        err_key = "sems" if err_mode == "SEM" else "sds"

        if self._loaded_mode != "freq_scan" or not self._scan_agg_n or not self._scan_agg_n.get("frequencies"):
            ax = self.fig.add_subplot(1, 1, 1)
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "Frequency Scan / Multiple View\n"
                "(Switch to 'Frequency Scan / Multiple' mode on the left and load a scan folder or start Live Monitor)",
                ha="center",
                va="center",
                fontsize=12.5,
                color="#555555",
            )
            return

        def _plot_panel(ax, agg, lor_fit, ylabel, title, color, scale=1.0, show_xlabel=True):
            freqs = np.asarray(agg["frequencies"], dtype=np.float64)
            means = np.asarray(agg["means"], dtype=np.float64) * scale
            errs = np.asarray(agg[err_key], dtype=np.float64) * scale

            # Faint individual repeat scatter points
            raw_x, raw_y = [], []
            for f_val, grp in zip(agg["frequencies"], agg["raw_groups"]):
                for v in grp:
                    raw_x.append(f_val)
                    raw_y.append(v * scale)
            if raw_x:
                ax.scatter(
                    raw_x,
                    raw_y,
                    s=24,
                    color=color,
                    alpha=0.35,
                    edgecolors="none",
                    zorder=2,
                    label="Individual Repeats",
                )

            valid = np.isfinite(means)
            if np.any(valid):
                ax.errorbar(
                    freqs[valid],
                    means[valid],
                    yerr=errs[valid],
                    fmt="o-",
                    color=color,
                    linewidth=2.0,
                    markersize=6.2,
                    capsize=4.5,
                    capthick=1.5,
                    elinewidth=1.5,
                    zorder=4,
                    label=f"Mean +/- {err_mode}",
                )

            best_f = agg.get("best_frequency", np.nan)
            best_v = agg.get("best_value", np.nan) * scale
            if np.isfinite(best_f) and np.isfinite(best_v):
                ax.axvline(
                    best_f,
                    color="#26a269",
                    linestyle="--",
                    linewidth=1.6,
                    alpha=0.9,
                    zorder=3,
                    label=rf"Optimal $f_{{\mathrm{{opt}}}} = {best_f:g}\ \mathrm{{{unit}}}$",
                )

            if self.lorentz_fit_var.get() and lor_fit and lor_fit.get("success"):
                ax.plot(
                    lor_fit["f_dense"],
                    lor_fit["y_dense"] * scale,
                    "-",
                    color="#111111",
                    linewidth=1.8,
                    alpha=0.85,
                    zorder=5,
                    label=(
                        rf"Lorentzian ($f_0={lor_fit['center']:.2f}\ \mathrm{{{unit}}}, "
                        rf"\Gamma={lor_fit['fwhm']:.2f}, R^2={lor_fit['r2']:.3f}$)"
                    ),
                )

            ax.set_title(title, fontsize=12)
            ax.set_ylabel(ylabel)
            if show_xlabel:
                ax.set_xlabel(f"Frequency ({unit})")
            ax.grid(True, linestyle=":", alpha=0.55)
            ax.legend(loc="best", framealpha=0.90)

        live_tag = " [LIVE]" if self._live_monitoring else ""
        if self._scan_y_key == "dual":
            axes = self.fig.subplots(2, 1, sharex=True)
            self.fig.subplots_adjust(left=0.11, right=0.95, top=0.90, bottom=0.10, hspace=0.22)
            self.fig.suptitle(
                f"Frequency Scan Optimization: Atom Number & Mean OD ({cond}){live_tag}",
                fontsize=13.5,
                fontweight="bold",
            )
            _plot_panel(
                axes[0],
                self._scan_agg_n,
                self._scan_lorentz_n,
                ylabel=r"Atom Number $N$ ($\times 10^6$)",
                title=f"(a) Atom Number vs Frequency (Mean +/- {err_mode})",
                color="#1a5fb4",
                scale=1e-6,
                show_xlabel=False,
            )
            _plot_panel(
                axes[1],
                self._scan_agg_od,
                self._scan_lorentz_od,
                ylabel="Mean Optical Depth (OD)",
                title=f"(b) Atom Cloud Mean OD vs Frequency (Mean +/- {err_mode})",
                color="#c01c28",
                scale=1.0,
                show_xlabel=True,
            )
        else:
            ax = self.fig.add_subplot(1, 1, 1)
            self.fig.subplots_adjust(left=0.11, right=0.95, top=0.89, bottom=0.13)
            metric_styles = {
                "atom_number_gauss": (r"Atom Number $N$ ($\times 10^6$)", "Atom Number vs Frequency", "#1a5fb4", 1e-6),
                "mean_od": ("Mean Optical Depth (OD)", "Atom Cloud Mean OD vs Frequency", "#c01c28", 1.0),
                "sigma_x_um": (r"Cloud Size $\sigma_x$ ($\mu\mathrm{m}$)", "Horizontal Cloud Size vs Frequency", "#1f77b4", 1.0),
                "sigma_y_um": (r"Cloud Size $\sigma_y$ ($\mu\mathrm{m}$)", "Vertical Cloud Size vs Frequency", "#984ea3", 1.0),
            }
            ylabel, title, color, scale = metric_styles.get(
                self._scan_y_key, ("Observable", "Frequency Scan", "#1a5fb4", 1.0)
            )
            _plot_panel(
                ax,
                self._scan_agg_active,
                self._scan_lorentz_active,
                ylabel=ylabel,
                title=f"{title} ({cond}, Mean +/- {err_mode}){live_tag}",
                color=color,
                scale=scale,
                show_xlabel=True,
            )

    def _draw_overview(self, idx):
        rec = self._physics_records[idx]
        sig_map = self._signal_maps[idx]
        x0_roi, x1_roi, y0_roi, y1_roi = rec["roi_bounds"]
        roi = sig_map[y0_roi:y1_roi, x0_roi:x1_roi]
        amp, cx, cy, sx, sy, bg = rec["popt_local"]
        cond = self._current_condition_tag()

        axes = self.fig.subplots(2, 2)
        self.fig.subplots_adjust(left=0.08, right=0.95, top=0.90, bottom=0.09, wspace=0.28, hspace=0.34)
        self.fig.suptitle(f"Cold-Atom Imaging Overview ({cond})", fontsize=13.5, fontweight="bold")

        ax0 = axes[0, 0]
        if idx < len(self._atoms_frames):
            im0 = ax0.imshow(self._atoms_frames[idx], cmap="gray", origin="upper", aspect="auto")
            ax0.set_title("(a) Raw Atoms Frame", fontsize=11.5)
            self.fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="Intensity (ADU)")
        else:
            im0 = ax0.imshow(sig_map, cmap="viridis", origin="upper", aspect="auto")
            ax0.set_title("(a) Full Fluorescence Frame", fontsize=11.5)
            self.fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="Signal (ADU)")
        ax0.set_xlabel("x (pixel)")
        ax0.set_ylabel("y (pixel)")

        ax1 = axes[0, 1]
        if idx < len(self._light_frames):
            im1 = ax1.imshow(self._light_frames[idx], cmap="gray", origin="upper", aspect="auto")
            ax1.set_title("(b) Reference Probe Frame", fontsize=11.5)
            self.fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="Intensity (ADU)")
        else:
            im1 = ax1.imshow(roi, cmap="magma", origin="upper", aspect="auto")
            ax1.set_title("(b) Cropped Cloud ROI", fontsize=11.5)
            self.fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="Signal (ADU)")
        ax1.set_xlabel("x (pixel)")
        ax1.set_ylabel("y (pixel)")

        ax2 = axes[1, 0]
        unit_lbl = "Optical Depth (OD)" if rec["is_absorption"] else "Net Signal (ADU)"
        im2 = ax2.imshow(
            roi,
            cmap="inferno" if rec["is_absorption"] else "viridis",
            origin="upper",
            aspect="auto",
            extent=[x0_roi, x1_roi, y1_roi, y0_roi],
        )
        if rec["cloud_valid"]:
            gx, gy = x0_roi + cx, y0_roi + cy
            ax2.plot(gx, gy, "w+", markersize=10, markeredgewidth=1.8, label="Fit Center")
            ell = Ellipse(
                (gx, gy),
                width=4.0 * sx,
                height=4.0 * sy,
                fill=False,
                edgecolor="#00f5d4",
                linewidth=1.8,
                linestyle="--",
                label=r"$2\sigma$ Contour",
            )
            ax2.add_patch(ell)
            ax2.legend(loc="upper right", framealpha=0.82)
        n_title = f", $N = {rec['atom_number_gauss']:.2e}$" if np.isfinite(rec["atom_number_gauss"]) else ""
        ax2.set_title(f"(c) ROI Fit ($R^2 = {rec['r2']:.4f}${n_title})", fontsize=11.5)
        ax2.set_xlabel("x (pixel)")
        ax2.set_ylabel("y (pixel)")
        self.fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label=unit_lbl)

        self._plot_1d_profiles_on_axis(axes[1, 1], roi, rec, title="(d) 1D Gaussian Cross-Sections")

    def _draw_frame_detail(self, idx):
        rec = self._physics_records[idx]
        sig_map = self._signal_maps[idx]
        x0_roi, x1_roi, y0_roi, y1_roi = rec["roi_bounds"]
        roi = sig_map[y0_roi:y1_roi, x0_roi:x1_roi]
        amp, cx, cy, sx, sy, _ = rec["popt_local"]
        cond = self._current_condition_tag()
        t_lbl = f", TOF = {self._times_ms[idx]:g} ms" if idx < len(self._times_ms) else ""

        axes = self.fig.subplots(1, 2)
        self.fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.12, wspace=0.28)
        self.fig.suptitle(f"2D Cloud Profile & 1D Gaussian Slices ({cond}{t_lbl})", fontsize=13.5, fontweight="bold")

        ax_map = axes[0]
        unit_lbl = "Optical Depth (OD)" if rec["is_absorption"] else "Signal (ADU)"
        im = ax_map.imshow(
            roi,
            cmap="inferno" if rec["is_absorption"] else "viridis",
            origin="upper",
            aspect="equal",
            extent=[x0_roi, x1_roi, y1_roi, y0_roi],
        )
        if rec["cloud_valid"]:
            gx, gy = x0_roi + cx, y0_roi + cy
            ax_map.plot(gx, gy, "w+", markersize=11, markeredgewidth=2.0, label="Centroid")
            ell = Ellipse(
                (gx, gy),
                width=4.0 * sx,
                height=4.0 * sy,
                fill=False,
                edgecolor="#00f5d4",
                linewidth=2.0,
                label=rf"$2\sigma$ ($\sigma_x={rec['sigma_x_um']:.0f}\ \mu$m, $\sigma_y={rec['sigma_y_um']:.0f}\ \mu$m)",
            )
            ax_map.add_patch(ell)
            ax_map.legend(loc="upper right", framealpha=0.85)
        peak_str = f"Peak OD = {rec['amp']:.3f}" if rec["is_absorption"] else f"Peak Amp = {rec['amp']:.1f}"
        ax_map.set_title(f"(a) {unit_lbl} ({peak_str})", fontsize=12)
        ax_map.set_xlabel("x (pixel)")
        ax_map.set_ylabel("y (pixel)")
        self.fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04, label=unit_lbl)

        self._plot_1d_profiles_on_axis(axes[1], roi, rec, title="(b) Horizontal & Vertical Slices")

    def _plot_1d_profiles_on_axis(self, ax, roi, rec, title="1D Slices"):
        h, w = roi.shape
        amp, cx, cy, sx, sy, bg = rec["popt_local"]
        ix = int(np.clip(round(cx), 0, w - 1))
        iy = int(np.clip(round(cy), 0, h - 1))

        x_vec = np.arange(w, dtype=np.float64)
        y_vec = np.arange(h, dtype=np.float64)
        ax.plot(x_vec, roi[iy, :], "o", color="#1f77b4", markersize=3.5, alpha=0.72, label="X Slice Data")
        ax.plot(y_vec, roi[:, ix], "s", color="#d62728", markersize=3.5, alpha=0.72, label="Y Slice Data")

        if rec["cloud_valid"]:
            x_dense = np.linspace(0, w - 1, 250)
            y_dense = np.linspace(0, h - 1, 250)
            ax.plot(
                x_dense,
                bg + amp * np.exp(-((x_dense - cx) ** 2) / (2.0 * sx ** 2)),
                "-",
                color="#1f77b4",
                linewidth=2.0,
                label=rf"X Fit ($\sigma_x = {rec['sigma_x_um']:.1f}\ \mu$m)",
            )
            ax.plot(
                y_dense,
                bg + amp * np.exp(-((y_dense - cy) ** 2) / (2.0 * sy ** 2)),
                "--",
                color="#d62728",
                linewidth=2.0,
                label=rf"Y Fit ($\sigma_y = {rec['sigma_y_um']:.1f}\ \mu$m)",
            )
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("ROI Coordinate (pixel)")
        ax.set_ylabel("Optical Depth (OD)" if rec["is_absorption"] else "Signal (ADU)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="best", framealpha=0.88)

    def _draw_tof_temperature(self):
        ax = self.fig.add_subplot(1, 1, 1)
        self.fig.subplots_adjust(left=0.11, right=0.95, top=0.89, bottom=0.13)
        cond = self._current_condition_tag()

        if self._loaded_mode == "single" or len(self._physics_records) < 2:
            ax.text(
                0.5,
                0.5,
                "TOF Thermometry requires a multi-frame TOF folder\n(Switch mode on the left to load a TOF sequence)",
                ha="center",
                va="center",
                fontsize=12.5,
                transform=ax.transAxes,
            )
            ax.set_title(f"Time-of-Flight Expansion ({cond})")
            return

        t2_ms2 = np.array([(t ** 2) for t in self._times_ms], dtype=np.float64)
        sx2_mm2 = np.array([(r["sigma_x_m"] * 1e3) ** 2 for r in self._physics_records], dtype=np.float64)
        sy2_mm2 = np.array([(r["sigma_y_m"] * 1e3) ** 2 for r in self._physics_records], dtype=np.float64)

        inc_mask = np.array(
            [(i not in self._excluded_indices) and r["cloud_valid"] for i, r in enumerate(self._physics_records)],
            dtype=bool,
        )
        exc_mask = ~inc_mask

        ax.plot(t2_ms2[inc_mask], sx2_mm2[inc_mask], "o", color="#1f77b4", markersize=6.5, label=r"$\sigma_x^2$ Data")
        ax.plot(t2_ms2[inc_mask], sy2_mm2[inc_mask], "s", color="#d62728", markersize=6.5, label=r"$\sigma_y^2$ Data")
        if np.any(exc_mask):
            ax.plot(t2_ms2[exc_mask], sx2_mm2[exc_mask], "x", color="#888888", markersize=7, label="Excluded Points")
            ax.plot(t2_ms2[exc_mask], sy2_mm2[exc_mask], "x", color="#888888", markersize=7)

        tf = self._tof_fit
        if tf.get("success"):
            t2_dense_ms2 = tf["t2_dense_s2"] * 1e6
            sx2_fit_mm2 = tf["sx2_dense_m2"] * 1e6
            sy2_fit_mm2 = tf["sy2_dense_m2"] * 1e6
            tx_err = f" \\pm {tf['tx_err_uk']:.1f}" if np.isfinite(tf["tx_err_uk"]) else ""
            ty_err = f" \\pm {tf['ty_err_uk']:.1f}" if np.isfinite(tf["ty_err_uk"]) else ""
            ax.plot(
                t2_dense_ms2,
                sx2_fit_mm2,
                "-",
                color="#1f77b4",
                linewidth=2.2,
                label=rf"X Fit: $T_x = {tf['tx_uk']:.1f}{tx_err}\ \mu\mathrm{{K}}$ ($R^2 = {tf['r2_x']:.4f}$)",
            )
            ax.plot(
                t2_dense_ms2,
                sy2_fit_mm2,
                "--",
                color="#d62728",
                linewidth=2.2,
                label=rf"Y Fit: $T_y = {tf['ty_uk']:.1f}{ty_err}\ \mu\mathrm{{K}}$ ($R^2 = {tf['r2_y']:.4f}$)",
            )

        ax.set_title(f"Time-of-Flight Thermometry ({cond})", fontsize=13.5, fontweight="bold")
        ax.set_xlabel(r"Squared Time of Flight $t^2$ ($\mathrm{ms}^2$)")
        ax.set_ylabel(r"Squared Cloud Radius $\sigma^2$ ($\mathrm{mm}^2$)")
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="upper left", framealpha=0.9)

    def _draw_tof_atoms_and_od(self):
        axes = self.fig.subplots(1, 2)
        self.fig.subplots_adjust(left=0.09, right=0.95, top=0.88, bottom=0.13, wspace=0.28)
        cond = self._current_condition_tag()
        self.fig.suptitle(f"Atom Number & Peak Signal Evolution ({cond})", fontsize=13.5, fontweight="bold")

        t_arr = np.array(self._times_ms if self._times_ms else [0.0], dtype=np.float64)
        peaks = np.array([r["amp"] for r in self._physics_records], dtype=np.float64)
        n_gauss = np.array([r["atom_number_gauss"] for r in self._physics_records], dtype=np.float64)
        n_sum = np.array([r["atom_number_sum"] for r in self._physics_records], dtype=np.float64)
        is_abs = self._physics_records[0]["is_absorption"]

        ax0, ax1 = axes[0], axes[1]
        if np.any(np.isfinite(n_gauss)):
            ax0.plot(t_arr, n_gauss / 1e6, "o-", color="#1a5fb4", linewidth=2.0, markersize=6, label="2D Gaussian Integral")
            ax0.plot(t_arr, n_sum / 1e6, "s--", color="#26a269", linewidth=1.8, markersize=5.5, label="ROI Direct Sum")
            mean_n = float(np.nanmean(n_gauss)) / 1e6
            ax0.axhline(mean_n, color="#555555", linestyle=":", label=f"Mean = {mean_n:.2f}e6")
            ax0.set_ylabel(r"Atom Number $N$ ($\times 10^6$)")
            ax0.legend(loc="best", framealpha=0.88)
        else:
            flux = np.array([r["gaussian_integral_px2"] for r in self._physics_records], dtype=np.float64)
            ax0.plot(t_arr, flux, "o-", color="#1a5fb4", linewidth=2.0, markersize=6, label="2D Gaussian Flux")
            ax0.set_ylabel("Integrated Fluorescence (arb. units)")
            ax0.legend(loc="best", framealpha=0.88)
        ax0.set_title("(a) Atom Number Conservation", fontsize=12)
        ax0.set_xlabel("Time of Flight $t$ (ms)")
        ax0.grid(True, linestyle=":", alpha=0.55)

        ax1.plot(
            t_arr,
            np.array([r["mean_od"] for r in self._physics_records], dtype=np.float64) if is_abs else peaks,
            "D-",
            color="#c01c28",
            linewidth=2.0,
            markersize=6,
            label="Mean OD (2-sigma)" if is_abs else "Gaussian Peak",
        )
        ax1.set_title("(b) Atom Cloud Mean OD" if is_abs else "(b) Peak Amplitude", fontsize=12)
        ax1.set_xlabel("Time of Flight $t$ (ms)")
        ax1.set_ylabel("Mean Optical Depth (OD)" if is_abs else "Peak Amplitude (ADU)")
        ax1.grid(True, linestyle=":", alpha=0.55)
        ax1.legend(loc="best", framealpha=0.88)

    def _draw_gravity_drop(self):
        ax = self.fig.add_subplot(1, 1, 1)
        self.fig.subplots_adjust(left=0.11, right=0.95, top=0.89, bottom=0.13)
        cond = self._current_condition_tag()

        if not self._times_ms or len(self._physics_records) < 2:
            r = self._physics_records[0]
            ax.plot([0], [r["x0_px"]], "o", label="Centroid X (px)")
            ax.plot([0], [r["y0_px"]], "s", label="Centroid Y (px)")
            ax.set_title(f"Cloud Centroid Coordinates ({cond})")
            ax.legend()
            return

        t_ms = np.array(self._times_ms, dtype=np.float64)
        x_px = np.array([r["x0_px"] for r in self._physics_records], dtype=np.float64)
        y_px = np.array([r["y0_px"] for r in self._physics_records], dtype=np.float64)
        p_eff_um = self._physics_records[0]["effective_pixel_um"]

        dx_mm = (x_px - x_px[0]) * p_eff_um * 1e-3
        dy_mm = (y_px - y_px[0]) * p_eff_um * 1e-3

        ax.plot(t_ms, dx_mm, "o--", color="#1f77b4", markersize=6, linewidth=1.6, label=r"Horizontal Drift $\Delta x(t)$")
        ax.plot(t_ms, dy_mm, "s", color="#d62728", markersize=6.5, label=r"Vertical Drop $\Delta y(t)$")

        tf = self._tof_fit
        if tf.get("gravity_poly_px") is not None:
            c0, c1, c2 = tf["gravity_poly_px"]
            t_dense_ms = np.linspace(float(np.min(t_ms)), float(np.max(t_ms)), 200)
            t_dense_s = t_dense_ms * 1e-3
            y_fit_px = c2 * (t_dense_s ** 2) + c1 * t_dense_s + c0
            dy_fit_mm = (y_fit_px - y_px[0]) * p_eff_um * 1e-3
            g_mag = tf.get("gravity_magnification", np.nan)
            g_lbl = (
                rf"Quadratic Fit ($M_{{\mathrm{{grav}}}} \approx {g_mag:.3f}, R^2 = {tf['gravity_r2']:.3f}$)"
                if np.isfinite(g_mag)
                else "Quadratic Fit"
            )
            ax.plot(t_dense_ms, dy_fit_mm, "-", color="#d62728", linewidth=2.2, label=g_lbl)

        ax.set_title(f"Centroid Trajectory & Free-Fall Gravity Check ({cond})", fontsize=13.5, fontweight="bold")
        ax.set_xlabel("Time of Flight $t$ (ms)")
        ax.set_ylabel("Centroid Displacement (mm)")
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="best", framealpha=0.9)

    def save_current_figure(self):
        if not self._physics_records:
            return
        default_name = f"{_ascii_safe(self._dataset_name, 'result')}_{self.view_var.get()}.png"
        chosen = filedialog.asksaveasfilename(
            title=self._t_str("tof_dlg_save_fig"),
            initialdir=self._last_save_dir,
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[
                ("PNG High-Res Image (300 DPI)", "*.png"),
                ("PDF Vector Figure", "*.pdf"),
                ("SVG Vector Figure", "*.svg"),
            ],
        )
        if not chosen:
            return
        out_path = Path(chosen)
        self._last_save_dir = str(out_path.parent)
        self.fig.savefig(out_path, dpi=300, bbox_inches="tight")
        self.export_path_var.set(self._t_str("tof_saved_fig", path=out_path))

    def _export_csv_to_path(self, csv_path: Path):
        meta = self._read_physics_metadata()
        if self._loaded_mode == "freq_scan" and self._frequencies:
            export_frequency_scan_summary_csv(
                csv_path,
                self._physics_records,
                self._frequencies,
                freq_unit=self.freq_unit_var.get(),
                excluded_indices=self._excluded_indices,
                metadata=meta,
            )
        else:
            export_records_csv(
                csv_path,
                self._physics_records,
                times_ms=self._times_ms if self._times_ms else None,
                excluded_indices=self._excluded_indices,
                metadata=meta,
                tof_fit=self._tof_fit,
            )

    def save_csv_dialog(self):
        if not self._physics_records:
            return
        suffix = "freq_summary.csv" if self._loaded_mode == "freq_scan" else "metrics.csv"
        default_name = f"{_ascii_safe(self._dataset_name, 'result')}_{suffix}"
        chosen = filedialog.asksaveasfilename(
            title=self._t_str("tof_dlg_save_csv"),
            initialdir=self._last_save_dir,
            initialfile=default_name,
            defaultextension=".csv",
            filetypes=[("CSV Spreadsheet", "*.csv")],
        )
        if not chosen:
            return
        out_path = Path(chosen)
        self._last_save_dir = str(out_path.parent)
        self._export_csv_to_path(out_path)
        self.export_path_var.set(self._t_str("tof_saved_csv", path=out_path))

    def export_bundle_dialog(self):
        if not self._physics_records:
            return
        chosen = filedialog.askdirectory(title=self._t_str("tof_dlg_save_all"), initialdir=self._last_save_dir)
        if not chosen:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(chosen) / f"abs_tof_export_{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self._last_save_dir = str(out_dir)

        prev_view = self.view_var.get()
        if self._loaded_mode == "single":
            views_to_save = ("overview", "od_analysis", "frame_detail")
        elif self._loaded_mode == "freq_scan":
            views_to_save = ("freq_scan", "od_analysis", "overview", "frame_detail")
        else:
            views_to_save = ("overview", "od_analysis", "frame_detail", "tof_temp", "tof_atoms", "gravity")

        for v_key in views_to_save:
            self.view_var.set(v_key)
            self._refresh_current_view()
            self.fig.savefig(out_dir / f"{v_key}.png", dpi=300, bbox_inches="tight")

        self.view_var.set(prev_view)
        self._refresh_current_view()

        meta = self._read_physics_metadata()
        export_records_csv(
            out_dir / "frame_metrics_raw.csv",
            self._physics_records,
            times_ms=self._times_ms if self._times_ms else None,
            excluded_indices=self._excluded_indices,
            metadata=meta,
            tof_fit=self._tof_fit,
        )
        if self._loaded_mode == "freq_scan" and self._frequencies:
            export_frequency_scan_summary_csv(
                out_dir / "frequency_scan_summary.csv",
                self._physics_records,
                self._frequencies,
                freq_unit=self.freq_unit_var.get(),
                excluded_indices=self._excluded_indices,
                metadata=meta,
            )

        summary_doc = {
            "exported_at": stamp,
            "mode": self._loaded_mode,
            "conditions": meta,
            "tof_fit": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self._tof_fit.items()
            } if self._tof_fit else None,
            "frequency_scan": {
                "unit": self.freq_unit_var.get(),
                "error_bar": self.errbar_var.get(),
                "atom_number": self._scan_agg_n,
                "mean_od": self._scan_agg_od,
            } if self._loaded_mode == "freq_scan" else None,
        }
        (out_dir / "fit_summary.json").write_text(
            json.dumps(summary_doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.export_path_var.set(self._t_str("tof_saved_all", path=out_dir))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Absorption Imaging & TOF Thermometry GUI")
    parser.add_argument("--lang", choices=SUPPORTED_LANGS, default="en", help="Initial UI language (en or zh)")
    args = parser.parse_args(argv)
    app = AbsorptionTofAnalyzerApp(lang=args.lang)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
