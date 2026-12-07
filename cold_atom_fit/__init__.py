# -*- coding: utf-8 -*-
"""Fit for Cold Atom System — Optical imaging and dynamical fitting suite for cold-atom physics."""

__version__ = "1.0.0"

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
    group_absorption_triplets,
    parse_tof_times_ms,
)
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
    "GRAVITY_G",
    "K_BOLTZMANN",
    "analyze_absorption_tof_folder",
    "analyze_folder",
    "analyze_single_absorption_triplet",
    "analyze_single_frame",
    "analyze_single_frame_tof_folder",
    "auto_assign_three_files",
    "compute_od_from_triplet",
    "effective_cross_section",
    "evaluate_records_physics",
    "export_records_csv",
    "fit_signal_frame",
    "fit_time_curve",
    "fit_tof_expansion",
    "group_absorption_triplets",
    "load_images",
    "parse_tof_times_ms",
    "select_roi_bounds",
]
