# -*- coding: utf-8 -*-
"""Fit for Cold Atom System — Optical imaging and dynamical fitting suite for cold-atom physics."""

__version__ = "1.1.0"

from .absorption_tof_core import (
    ATOM_SPECIES,
    GRAVITY_G,
    K_BOLTZMANN,
    analyze_absorption_tof_folder,
    analyze_single_absorption_triplet,
    analyze_single_frame_tof_folder,
    auto_assign_three_files,
    compute_od_from_triplet,
    effective_cross_section,
    evaluate_records_physics,
    export_records_csv,
    fit_signal_frame,
    fit_tof_expansion,
    fit_triplet_from_paths,
    group_absorption_triplets,
    parse_tof_times_ms,
)
from .camera_guard import (
    CAMERA_PRESETS,
    diagnose_absorption_triplet,
    validate_capture_timing,
)
from .frequency_scan_core import (
    FREQ_UNITS,
    aggregate_frequency_scan,
    analyze_frequency_scan_folder,
    discover_frequency_scan_triplets,
    export_frequency_scan_summary_csv,
    fit_lorentzian_spectrum,
    parse_frequency_from_name,
    parse_frequency_values,
)
from .live_watcher import FolderTripletWatcher
from .mot_loading_core import (
    analyze_folder,
    analyze_single_frame,
    fit_time_curve,
    load_images,
    select_roi_bounds,
)

__all__ = [
    "__version__",
    "ATOM_SPECIES",
    "CAMERA_PRESETS",
    "FREQ_UNITS",
    "FolderTripletWatcher",
    "GRAVITY_G",
    "K_BOLTZMANN",
    "aggregate_frequency_scan",
    "analyze_absorption_tof_folder",
    "analyze_folder",
    "analyze_frequency_scan_folder",
    "analyze_single_absorption_triplet",
    "analyze_single_frame",
    "analyze_single_frame_tof_folder",
    "auto_assign_three_files",
    "compute_od_from_triplet",
    "diagnose_absorption_triplet",
    "discover_frequency_scan_triplets",
    "effective_cross_section",
    "evaluate_records_physics",
    "export_frequency_scan_summary_csv",
    "export_records_csv",
    "fit_lorentzian_spectrum",
    "fit_signal_frame",
    "fit_time_curve",
    "fit_tof_expansion",
    "fit_triplet_from_paths",
    "group_absorption_triplets",
    "load_images",
    "parse_frequency_from_name",
    "parse_frequency_values",
    "parse_tof_times_ms",
    "select_roi_bounds",
    "validate_capture_timing",
]
