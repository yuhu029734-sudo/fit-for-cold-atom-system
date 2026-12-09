# -*- coding: utf-8 -*-
"""Core physics & 2D Gaussian/TOF fitting engine for 3-frame absorption imaging and TOF thermometry.

Features:
1. Built-in alkali D2 atomic constants for 87Rb (780.24 nm), 85Rb (780.24 nm), and 133Cs (852.35 nm),
   supporting both isotropic polarization and cycling (sigma+/-) cross-sections with probe detuning
   Delta (MHz) and saturation I / I_sat corrections.
2. Three-frame Beer-Lambert optical depth (OD) calculation:
   - Double-precision evaluation OD = -ln((I_atoms - I_dark) / (I_light - I_dark)).
   - Automatic saturation percentage diagnostics and 8-bit opaque-core wing masking so optically
     dense clouds recover accurate peak OD and atom number N.
3. Multi-frame TOF thermometry supporting both 3-frame-per-step absorption TOF and 1-frame-per-step
   fluorescence TOF sequences, with gravity free-fall magnification self-checking (M_grav) and
   cached pixel-space fits for millisecond physics recalculation.
"""

import argparse
import csv
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit

from cold_atom_fit.camera_guard import diagnose_absorption_triplet


K_BOLTZMANN = 1.380649e-23
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
AMU_KG = 1.66053906660e-27
GRAVITY_G = 9.80665

IMAGE_EXTENSIONS = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}

ATOM_SPECIES = {
    "87Rb": {
        "label": "87Rb (780.24 nm D2)",
        "mass_kg": 86.90918053 * AMU_KG,
        "wavelength_m": 780.241209686e-9,
        "gamma_mhz": 6.065,
        "gamma_rad_s": 38.117e6,
        "isat_isotropic_w_m2": 35.771,
        "isat_cycling_w_m2": 16.693,
    },
    "133Cs": {
        "label": "133Cs (852.35 nm D2)",
        "mass_kg": 132.90545196 * AMU_KG,
        "wavelength_m": 852.34727582e-9,
        "gamma_mhz": 5.2227,
        "gamma_rad_s": 2.0 * math.pi * 5.2227e6,
        "isat_isotropic_w_m2": 27.059,
        "isat_cycling_w_m2": 11.023,
    },
    "85Rb": {
        "label": "85Rb (780.24 nm D2)",
        "mass_kg": 84.91178974 * AMU_KG,
        "wavelength_m": 780.241209686e-9,
        "gamma_mhz": 6.065,
        "gamma_rad_s": 38.117e6,
        "isat_isotropic_w_m2": 38.950,
        "isat_cycling_w_m2": 16.693,
    },
}


def effective_cross_section(
    species="87Rb",
    polarization="isotropic",
    detuning_mhz=0.0,
    saturation_s0=0.0,
):
    """Compute effective absorption cross-section sigma_eff (m^2).

    sigma_eff = sigma_0 / (1 + s0 + 4 * (Delta / Gamma)^2)
    """
    if species not in ATOM_SPECIES:
        raise ValueError(f"Unsupported species: {species} (available: {list(ATOM_SPECIES)})")
    spec = ATOM_SPECIES[species]
    lam = spec["wavelength_m"]
    gamma_mhz = spec["gamma_mhz"]

    if polarization == "cycling":
        sigma_0 = 3.0 * (lam ** 2) / (2.0 * math.pi)
    elif polarization == "isotropic":
        photon_energy = H_PLANCK * C_LIGHT / lam
        sigma_0 = photon_energy * spec["gamma_rad_s"] / (2.0 * spec["isat_isotropic_w_m2"])
    else:
        raise ValueError(f"Unknown polarization mode: {polarization} (use 'isotropic' or 'cycling')")

    s0 = max(0.0, float(saturation_s0))
    delta_ratio = float(detuning_mhz) / gamma_mhz
    denom = 1.0 + s0 + 4.0 * (delta_ratio ** 2)
    return float(sigma_0 / denom)


def _natural_key(path: Path):
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def load_image_gray(path: Path):
    """Load an image file as a 2D float64 array and auto-detect its saturation limit."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    with Image.open(path) as img:
        raw = np.asarray(img)

    if raw.dtype == np.uint8:
        sat_limit = 255.0
    elif raw.dtype == np.uint16:
        max_val = int(np.max(raw)) if raw.size else 65535
        sat_limit = 4095.0 if max_val <= 4095 else 65535.0
    else:
        max_val = float(np.nanmax(raw)) if raw.size else 255.0
        sat_limit = 255.0 if max_val <= 255.0 else max_val

    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        else:
            arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Unsupported image dimensions {arr.shape}: {path}")
    return arr, sat_limit


def _classify_triplet_role(stem: str):
    lower = stem.lower()
    patterns = [
        ("atoms", r"(?:^|[_\-\s\.])(atoms?|sig|signal)(?:$|[_\-\s\.])"),
        ("light", r"(?:^|[_\-\s\.])(light|ref|reference|probe|bright|beam)(?:$|[_\-\s\.])"),
        ("dark", r"(?:^|[_\-\s\.])(dark|bg|back|background|noise)(?:$|[_\-\s\.])"),
    ]
    for role, pat in patterns:
        match = re.search(pat, lower)
        if match:
            prefix = (lower[: match.start()] + "_" + lower[match.end() :]).strip("_- .")
            return role, prefix
    return None, lower


def auto_assign_three_files(paths):
    """Assign 3 image file paths into dict(atoms=..., light=..., dark=...)."""
    files = sorted([Path(p) for p in paths], key=_natural_key)
    if len(files) != 3:
        raise ValueError(f"Single absorption imaging requires exactly 3 images; got {len(files)}.")

    assigned = {}
    for f in files:
        role, _ = _classify_triplet_role(f.stem)
        if role and role not in assigned:
            assigned[role] = f
    if set(assigned) == {"atoms", "light", "dark"}:
        return assigned
    return {"atoms": files[0], "light": files[1], "dark": files[2]}


def group_absorption_triplets(folder: Path):
    """Group images inside a folder into ordered absorption triplets [atoms, light, dark]."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    files = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=_natural_key,
    )
    if len(files) < 3:
        raise ValueError(f"At least 3 images required; found {len(files)} in {folder}")

    grouped = {}
    group_order = []
    all_tagged = True
    for f in files:
        role, key = _classify_triplet_role(f.stem)
        if role is None:
            all_tagged = False
            break
        if key not in grouped:
            grouped[key] = {}
            group_order.append(key)
        grouped[key][role] = f

    if all_tagged and grouped and all(set(g) == {"atoms", "light", "dark"} for g in grouped.values()):
        return [
            {
                "label": key if key else f"shot_{idx + 1:02d}",
                "atoms": grouped[key]["atoms"],
                "light": grouped[key]["light"],
                "dark": grouped[key]["dark"],
            }
            for idx, key in enumerate(group_order)
        ]

    if len(files) % 3 != 0:
        raise ValueError(
            f"Found {len(files)} images in {folder}: cannot pair via keywords (atoms/light/dark) and count is not divisible by 3."
        )
    triplets = []
    for i in range(0, len(files), 3):
        idx = i // 3 + 1
        triplets.append(
            {
                "label": f"group_{idx:02d}",
                "atoms": files[i],
                "light": files[i + 1],
                "dark": files[i + 2],
            }
        )
    return triplets


def compute_od_from_triplet(atoms, light, dark, saturation_limit=255.0, i_sat_counts=0.0):
    """Compute 2D optical depth OD = -ln((atoms - dark) / (light - dark)) with wing-fit mask.

    When i_sat_counts > 0, adds the Modified Beer-Lambert high-intensity correction
    (light - atoms) / i_sat_counts. Also runs 3-frame integrity diagnostics.
    """
    atoms = np.asarray(atoms, dtype=np.float64)
    light = np.asarray(light, dtype=np.float64)
    dark = np.asarray(dark, dtype=np.float64)
    if not (atoms.shape == light.shape == dark.shape) or atoms.ndim != 2:
        raise ValueError(f"All 3 frames must share identical 2D shape: {atoms.shape}, {light.shape}, {dark.shape}")

    diag = diagnose_absorption_triplet(atoms, light, dark, saturation_limit=saturation_limit)
    isat_c = max(0.0, float(i_sat_counts or 0.0))

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        trans = atoms - dark
        ref = light - dark
        valid = np.isfinite(trans) & np.isfinite(ref) & (trans > 0.0) & (ref > 0.0)
        opaque_core = np.isfinite(trans) & np.isfinite(ref) & (ref > 5.0) & (trans <= 0.75)
        od_raw = np.full(atoms.shape, np.nan, dtype=np.float64)
        od_raw[valid] = -np.log(trans[valid] / ref[valid])
        if isat_c > 0.0:
            od_raw[valid] = od_raw[valid] + (light[valid] - atoms[valid]) / isat_c

    finite_mask = np.isfinite(od_raw)
    if not np.any(finite_mask) and not np.any(opaque_core):
        raise ValueError("No positive valid pixels after dark subtraction; check frame ordering (Atoms / Light / Dark).")

    fill_val = float(np.median(od_raw[finite_mask])) if np.any(finite_mask) else 0.0
    od_clean = np.where(finite_mask, od_raw, fill_val)
    if np.any(opaque_core):
        od_floor = np.log(np.maximum(ref[opaque_core], 1.0) / 0.5)
        if isat_c > 0.0:
            od_floor = od_floor + np.maximum(0.0, light[opaque_core] - atoms[opaque_core]) / isat_c
        od_clean[opaque_core] = np.maximum(od_clean[opaque_core], od_floor)

    fit_mask = (finite_mask | (ref > 0.0)) & (~opaque_core)
    sat_thresh = 0.992 * float(saturation_limit)
    return {
        "od_map": od_clean,
        "valid_mask": finite_mask,
        "fit_mask": fit_mask,
        "opaque_core_mask": opaque_core,
        "valid_fraction": float(np.mean(finite_mask)),
        "light_sat_fraction": float(np.mean(light >= sat_thresh)),
        "atoms_sat_fraction": float(np.mean(atoms >= sat_thresh)),
        "saturation_limit": float(saturation_limit),
        "i_sat_counts": isat_c,
        "triplet_diag": diag,
        "triplet_warnings": list(diag["codes"]),
    }


def _gaussian_2d_flat(coords, amp, x0, y0, sigma_x, sigma_y, offset):
    x, y = coords
    g = amp * np.exp(-((x - x0) ** 2 / (2.0 * sigma_x ** 2) + (y - y0) ** 2 / (2.0 * sigma_y ** 2))) + offset
    return g.ravel()


def _edge_background(roi, border=8):
    h, w = roi.shape
    b = max(1, min(int(border), h // 4, w // 4))
    mask = np.zeros((h, w), dtype=bool)
    mask[:b, :] = True
    mask[-b:, :] = True
    mask[:, :b] = True
    mask[:, -b:] = True
    edge_pixels = roi[mask]
    return float(np.median(edge_pixels)), float(np.std(edge_pixels))


def locate_frame_roi(signal_map, roi_half_size=130, manual_roi=None, search_center=None, search_radius=None):
    """Locate atom cloud ROI (x0, x1, y0, y1), optionally tracking gravity drop from previous frame."""
    height, width = signal_map.shape
    if manual_roi is not None:
        x0, x1, y0, y1 = [int(v) for v in manual_roi]
        x0, x1 = max(0, x0), min(width, x1)
        y0, y1 = max(0, y0), min(height, y1)
        if x1 <= x0 + 6 or y1 <= y0 + 6:
            raise ValueError(f"Invalid manual ROI bounds: {manual_roi}")
        return (x0, x1, y0, y1)

    sm = gaussian_filter(signal_map, sigma=2.5)
    if search_center is not None and search_radius is not None:
        cx_ref, cy_ref = search_center
        rad = int(search_radius)
        sx0, sx1 = max(0, int(cx_ref) - rad), min(width, int(cx_ref) + rad)
        sy0, sy1 = max(0, int(cy_ref) - rad), min(height, int(cy_ref) + rad)
        sub = sm[sy0:sy1, sx0:sx1]
        local_r, local_c = np.unravel_index(np.argmax(sub), sub.shape)
        peak_col, peak_row = sx0 + int(local_c), sy0 + int(local_r)
    else:
        pad_y = min(4, height // 10)
        pad_x = min(4, width // 10)
        inner = sm[pad_y : height - pad_y, pad_x : width - pad_x]
        local_r, local_c = np.unravel_index(np.argmax(inner), inner.shape)
        peak_col, peak_row = pad_x + int(local_c), pad_y + int(local_r)

    half = max(12, int(roi_half_size))
    return (
        max(0, peak_col - half),
        min(width, peak_col + half),
        max(0, peak_row - half),
        min(height, peak_row + half),
    )


def fit_signal_frame(
    signal_map,
    roi_bounds,
    border_width=8,
    min_r2=0.18,
    is_absorption=True,
    raw_light=None,
    raw_atoms=None,
    saturation_limit=255.0,
    fit_mask=None,
    opaque_core_mask=None,
    triplet_diag=None,
):
    """Fit a 2D Gaussian on true physical OD or net fluorescence scale inside ROI."""
    x0_roi, x1_roi, y0_roi, y1_roi = roi_bounds
    roi = np.asarray(signal_map[y0_roi:y1_roi, x0_roi:x1_roi], dtype=np.float64)
    roi_fit_mask = (
        np.asarray(fit_mask[y0_roi:y1_roi, x0_roi:x1_roi], dtype=bool)
        if fit_mask is not None
        else np.ones(roi.shape, dtype=bool)
    )
    h, w = roi.shape
    yy, xx = np.mgrid[0:h, 0:w]

    bg_edge, bg_std = _edge_background(roi, border=border_width)
    roi_min = float(np.min(roi))
    roi_max = float(np.max(roi))
    span = max(roi_max - roi_min, 1e-4)

    sm = gaussian_filter(roi, sigma=1.2)
    amp_init = float(max(np.max(sm) - bg_edge, span * 0.15, 1e-4))
    weights = np.maximum(sm - bg_edge - 1.5 * bg_std, 0.0)
    w_sum = float(np.sum(weights))
    if w_sum > 1e-9:
        cx_init = float(np.sum(weights * xx) / w_sum)
        cy_init = float(np.sum(weights * yy) / w_sum)
        sx_init = float(np.sqrt(np.sum(weights * (xx - cx_init) ** 2) / w_sum))
        sy_init = float(np.sqrt(np.sum(weights * (yy - cy_init) ** 2) / w_sum))
        sx_init = float(np.clip(sx_init, 1.5, w * 0.6))
        sy_init = float(np.clip(sy_init, 1.5, h * 0.6))
    else:
        cx_init, cy_init = w / 2.0, h / 2.0
        sx_init, sy_init = w / 5.0, h / 5.0

    bg_lower = min(0.0 if not is_absorption else -1.0, roi_min - 3.0 * span)
    p0 = [amp_init, cx_init, cy_init, sx_init, sy_init, min(bg_edge, roi_min)]
    lower = [0.0, -0.1 * w, -0.1 * h, 0.8, 0.8, bg_lower]
    upper = [max(roi_max - bg_lower, span) * 15.0, 1.1 * w, 1.1 * h, w * 1.5, h * 1.5, roi_max + 0.5 * span]
    p0 = [float(np.clip(v, lo + 1e-7, hi - 1e-7)) for v, lo, hi in zip(p0, lower, upper)]

    use_masked = int(np.sum(roi_fit_mask)) >= 40 and not np.all(roi_fit_mask)
    fit_x = xx[roi_fit_mask] if use_masked else xx
    fit_y = yy[roi_fit_mask] if use_masked else yy
    fit_z = roi[roi_fit_mask] if use_masked else roi.ravel()

    try:
        popt, _ = curve_fit(
            _gaussian_2d_flat,
            (fit_x, fit_y),
            fit_z,
            p0=p0,
            bounds=(lower, upper),
            maxfev=6000,
        )
        amp, cx, cy, sx, sy, bg_fit = [float(v) for v in popt]
        fitted_eval = _gaussian_2d_flat((fit_x, fit_y), *popt)
        ss_res = float(np.sum((fit_z - fitted_eval) ** 2))
        ss_tot = float(np.sum((fit_z - np.mean(fit_z)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    except Exception:
        amp, cx, cy, sx, sy, bg_fit = 0.0, w / 2.0, h / 2.0, np.nan, np.nan, bg_edge
        r2 = 0.0

    gaussian_integral_px2 = float(2.0 * math.pi * amp * sx * sy) if np.isfinite(sx) and np.isfinite(sy) else 0.0
    min_amp = max(2.0 * bg_std, 1e-3 if is_absorption else 0.5)
    cloud_valid = bool(r2 >= min_r2 and amp >= min_amp and np.isfinite(sx) and np.isfinite(sy))

    sat_thresh = 0.992 * float(saturation_limit)
    roi_light_sat = (
        float(np.mean(raw_light[y0_roi:y1_roi, x0_roi:x1_roi] >= sat_thresh)) if raw_light is not None else 0.0
    )
    roi_atoms_sat = (
        float(np.mean(raw_atoms[y0_roi:y1_roi, x0_roi:x1_roi] >= sat_thresh)) if raw_atoms is not None else 0.0
    )
    saturated_warning = bool(roi_light_sat > 0.01 or roi_atoms_sat > 0.01)
    roi_opaque_frac = (
        float(np.mean(opaque_core_mask[y0_roi:y1_roi, x0_roi:x1_roi])) if opaque_core_mask is not None else 0.0
    )

    # Atom-cloud Mean OD over the 2-sigma fitted Gaussian footprint (independent of manual ROI padding)
    net_roi = roi - bg_fit
    if is_absorption:
        if cloud_valid and np.isfinite(sx) and np.isfinite(sy) and sx > 0.5 and sy > 0.5:
            cloud_mask = (((xx - cx) / (2.0 * sx)) ** 2 + ((yy - cy) / (2.0 * sy)) ** 2) <= 1.0
            cloud_area_px = int(np.sum(cloud_mask))
            if cloud_area_px > 0:
                if roi_opaque_frac > 0.0:
                    # Reconstruct cloud average using fitted 2D Gaussian model inside opaque core
                    # and measured OD elsewhere so 8-bit clipping does not underestimate Mean OD.
                    fitted_roi = _gaussian_2d_flat((xx, yy), amp, cx, cy, sx, sy, 0.0).reshape(roi.shape)
                    roi_oc = np.asarray(opaque_core_mask[y0_roi:y1_roi, x0_roi:x1_roi], dtype=bool)
                    eff_net = np.where(roi_oc, fitted_roi, net_roi)
                    mean_od = float(np.mean(eff_net[cloud_mask]))
                else:
                    mean_od = float(np.mean(net_roi[cloud_mask]))
            else:
                mean_od = float(amp * (1.0 - math.exp(-2.0)) / 2.0)
        else:
            cloud_area_px = 0
            pos_vals = net_roi[net_roi > 0.0]
            mean_od = float(np.mean(pos_vals)) if pos_vals.size > 0 else 0.0
    else:
        cloud_area_px = 0
        mean_od = np.nan

    t_diag = triplet_diag if triplet_diag is not None else {"ok": True, "codes": [], "messages_en": [], "messages_zh": []}

    return {
        "is_absorption": bool(is_absorption),
        "roi_bounds": tuple(int(v) for v in roi_bounds),
        "amp": amp,
        "peak_observed": float(np.max(sm) - bg_fit),
        "mean_od": mean_od,
        "cloud_area_px": cloud_area_px,
        "opaque_core_fraction": roi_opaque_frac,
        "bg_fit": bg_fit,
        "bg_edge": bg_edge,
        "x0_px": cx + x0_roi if cloud_valid else np.nan,
        "y0_px": cy + y0_roi if cloud_valid else np.nan,
        "sigma_x_px": sx if cloud_valid else np.nan,
        "sigma_y_px": sy if cloud_valid else np.nan,
        "gaussian_integral_px2": gaussian_integral_px2,
        "roi_net_sum": float(np.sum(net_roi)),
        "r2": r2,
        "cloud_valid": cloud_valid,
        "popt_local": (amp, cx, cy, sx, sy, bg_fit),
        "roi_light_sat_fraction": roi_light_sat,
        "roi_atoms_sat_fraction": roi_atoms_sat,
        "saturated_warning": saturated_warning,
        "saturation_limit": float(saturation_limit),
        "triplet_warnings": list(t_diag.get("codes", [])),
        "triplet_diag": t_diag,
    }


def evaluate_records_physics(
    pixel_records,
    species="87Rb",
    polarization="isotropic",
    detuning_mhz=0.0,
    saturation_s0=0.0,
    pixel_size_um=6.0,
    magnification=0.88,
    fluo_alpha_atoms_per_adu=None,
):
    """Convert cached pixel-space Gaussian fit records into physical cloud sizes (um) and atom numbers N."""
    mag = float(magnification)
    px_um = float(pixel_size_um)
    if mag <= 0 or px_um <= 0:
        raise ValueError("Pixel size and optical magnification must be positive.")

    p_eff_m = (px_um * 1e-6) / mag
    p_eff_um = px_um / mag
    sigma_eff = effective_cross_section(
        species=species,
        polarization=polarization,
        detuning_mhz=detuning_mhz,
        saturation_s0=saturation_s0,
    )

    out = []
    for rec in pixel_records:
        item = dict(rec)
        sx_px = rec["sigma_x_px"]
        sy_px = rec["sigma_y_px"]
        item["effective_pixel_um"] = p_eff_um
        item["sigma_eff_m2"] = sigma_eff
        item["sigma_x_um"] = float(sx_px * p_eff_um) if np.isfinite(sx_px) else np.nan
        item["sigma_y_um"] = float(sy_px * p_eff_um) if np.isfinite(sy_px) else np.nan
        item["sigma_x_m"] = float(sx_px * p_eff_m) if np.isfinite(sx_px) else np.nan
        item["sigma_y_m"] = float(sy_px * p_eff_m) if np.isfinite(sy_px) else np.nan

        if rec["is_absorption"]:
            item["peak_od_fit"] = rec["amp"]
            item["mean_od"] = float(rec.get("mean_od", np.nan))
            item["atom_number_gauss"] = (
                float(rec["gaussian_integral_px2"] * (p_eff_m ** 2) / sigma_eff) if rec["cloud_valid"] else 0.0
            )
            item["atom_number_sum"] = float(max(0.0, rec["roi_net_sum"]) * (p_eff_m ** 2) / sigma_eff)
        else:
            item["peak_od_fit"] = np.nan
            item["mean_od"] = np.nan
            if fluo_alpha_atoms_per_adu is not None and fluo_alpha_atoms_per_adu > 0:
                alpha = float(fluo_alpha_atoms_per_adu)
                item["atom_number_gauss"] = float(alpha * rec["gaussian_integral_px2"])
                item["atom_number_sum"] = float(alpha * max(0.0, rec["roi_net_sum"]))
            else:
                item["atom_number_gauss"] = np.nan
                item["atom_number_sum"] = np.nan
        out.append(item)
    return out


def parse_tof_times_ms(mode="step", t0_ms=2.0, dt_ms=2.0, custom_text="", count=0):
    """Generate or parse a list of TOF expansion times in milliseconds."""
    if mode == "step":
        t0 = float(t0_ms)
        dt = float(dt_ms)
        if t0 < 0 or dt <= 0:
            raise ValueError("Start time t0 must be non-negative and step dt must be positive.")
        return [float(t0 + i * dt) for i in range(int(count))]

    tokens = [tok for tok in re.split(r"[,\s;]+", str(custom_text).replace("，", ",").replace("；", ";").strip()) if tok]
    if not tokens:
        raise ValueError("Custom TOF time list is empty; provide comma-separated values in ms.")
    values = [float(tok) for tok in tokens]
    if any(v < 0 for v in values):
        raise ValueError("TOF times cannot be negative.")
    if count > 0 and len(values) != count:
        raise ValueError(f"Custom TOF count ({len(values)}) does not match image group count ({count}).")
    return values


def _linear_regression_with_error(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 2:
        return np.nan, np.nan, np.nan, 0.0
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 0:
        return np.nan, np.nan, y_mean, 0.0
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / sxx)
    intercept = float(y_mean - slope * x_mean)
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    slope_err = float(math.sqrt(max(0.0, (ss_res / (n - 2)) / sxx))) if n >= 3 else np.nan
    return slope, slope_err, intercept, r2


def fit_tof_expansion(physics_records, times_ms, species="87Rb", pixel_size_um=6.0, excluded_indices=None):
    """Fit sigma^2(t) = sigma_0^2 + (k_B * T / m) * t^2 and verify gravity drop magnification."""
    if species not in ATOM_SPECIES:
        raise ValueError(f"Unsupported species: {species}")
    if len(physics_records) != len(times_ms):
        raise ValueError(f"Frame count ({len(physics_records)}) does not match TOF count ({len(times_ms)}).")

    excluded = set(excluded_indices or ())
    mass_kg = ATOM_SPECIES[species]["mass_kg"]

    valid_idx = [
        i
        for i, rec in enumerate(physics_records)
        if i not in excluded and rec["cloud_valid"] and np.isfinite(rec["sigma_x_m"]) and np.isfinite(rec["sigma_y_m"])
    ]
    if len(valid_idx) < 2:
        return {
            "success": False,
            "used_count": len(valid_idx),
            "used_indices": valid_idx,
            "message": "Fewer than 2 valid frames remain for TOF linear regression.",
        }

    t_s = np.array([times_ms[i] * 1e-3 for i in valid_idx], dtype=np.float64)
    t2 = t_s ** 2
    sx2 = np.array([physics_records[i]["sigma_x_m"] ** 2 for i in valid_idx], dtype=np.float64)
    sy2 = np.array([physics_records[i]["sigma_y_m"] ** 2 for i in valid_idx], dtype=np.float64)

    ax, ax_err, bx, r2_x = _linear_regression_with_error(t2, sx2)
    ay, ay_err, by, r2_y = _linear_regression_with_error(t2, sy2)

    tx_k = mass_kg * ax / K_BOLTZMANN
    ty_k = mass_kg * ay / K_BOLTZMANN
    tx_err_k = (mass_kg * ax_err / K_BOLTZMANN) if np.isfinite(ax_err) else np.nan
    ty_err_k = (mass_kg * ay_err / K_BOLTZMANN) if np.isfinite(ay_err) else np.nan

    grav_mag = np.nan
    grav_r2 = 0.0
    grav_coeffs = None
    if len(valid_idx) >= 3 and (float(np.max(t_s)) - float(np.min(t_s))) > 1e-4:
        y_px = np.array([physics_records[i]["y0_px"] for i in valid_idx], dtype=np.float64)
        if np.all(np.isfinite(y_px)):
            c2, c1, c0 = [float(v) for v in np.polyfit(t_s, y_px, deg=2)]
            y_pred = c2 * (t_s ** 2) + c1 * t_s + c0
            ss_res = float(np.sum((y_px - y_pred) ** 2))
            ss_tot = float(np.sum((y_px - np.mean(y_px)) ** 2))
            grav_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-6 else 0.0
            grav_coeffs = (c0, c1, c2)
            if abs(c2) > 1.0:
                grav_mag = float(2.0 * abs(c2) * (float(pixel_size_um) * 1e-6) / GRAVITY_G)

    t2_dense = np.linspace(0.0, float(np.max(t2)) * 1.06, 200)
    return {
        "success": True,
        "species": species,
        "used_count": len(valid_idx),
        "used_indices": valid_idx,
        "slope_x_m2_s2": ax,
        "slope_y_m2_s2": ay,
        "intercept_x_m2": bx,
        "intercept_y_m2": by,
        "sigma_x0_um": math.sqrt(max(0.0, bx)) * 1e6 if np.isfinite(bx) else np.nan,
        "sigma_y0_um": math.sqrt(max(0.0, by)) * 1e6 if np.isfinite(by) else np.nan,
        "r2_x": r2_x,
        "r2_y": r2_y,
        "tx_k": tx_k,
        "ty_k": ty_k,
        "tx_uk": tx_k * 1e6,
        "ty_uk": ty_k * 1e6,
        "t_avg_uk": 0.5 * (tx_k + ty_k) * 1e6,
        "tx_err_uk": tx_err_k * 1e6 if np.isfinite(tx_err_k) else np.nan,
        "ty_err_uk": ty_err_k * 1e6 if np.isfinite(ty_err_k) else np.nan,
        "t2_dense_s2": t2_dense,
        "sx2_dense_m2": ax * t2_dense + bx,
        "sy2_dense_m2": ay * t2_dense + by,
        "gravity_magnification": grav_mag,
        "gravity_r2": grav_r2,
        "gravity_poly_px": grav_coeffs,
    }


def fit_triplet_from_paths(
    atoms_path: Path,
    light_path: Path,
    dark_path: Path,
    *,
    roi_half_size=130,
    manual_roi=None,
    search_center=None,
    search_radius=None,
    saturation_limit=None,
    i_sat_counts=0.0,
    label=None,
):
    """Load and fit one 3-frame absorption triplet in pixel space (reused by TOF, Scan, and Live Watcher)."""
    atoms, sat_a = load_image_gray(atoms_path)
    light, sat_l = load_image_gray(light_path)
    dark, sat_d = load_image_gray(dark_path)
    sat_lim = float(saturation_limit) if saturation_limit is not None else max(sat_a, sat_l, sat_d)

    od_info = compute_od_from_triplet(atoms, light, dark, saturation_limit=sat_lim, i_sat_counts=i_sat_counts)
    od_map = od_info["od_map"]
    roi_bounds = locate_frame_roi(
        od_map,
        roi_half_size=roi_half_size,
        manual_roi=manual_roi,
        search_center=search_center,
        search_radius=search_radius,
    )
    px_rec = fit_signal_frame(
        od_map,
        roi_bounds,
        is_absorption=True,
        raw_light=light,
        raw_atoms=atoms,
        saturation_limit=sat_lim,
        fit_mask=od_info["fit_mask"],
        opaque_core_mask=od_info["opaque_core_mask"],
        triplet_diag=od_info["triplet_diag"],
    )
    px_rec["label"] = label if label else Path(atoms_path).stem
    px_rec["files"] = {"atoms": str(atoms_path), "light": str(light_path), "dark": str(dark_path)}
    px_rec["i_sat_counts"] = float(od_info["i_sat_counts"])
    return px_rec, od_map, (atoms, light, dark)


def analyze_single_absorption_triplet(
    atoms_path: Path,
    light_path: Path,
    dark_path: Path,
    *,
    species="87Rb",
    polarization="isotropic",
    detuning_mhz=0.0,
    saturation_s0=0.0,
    pixel_size_um=6.0,
    magnification=0.88,
    roi_half_size=130,
    manual_roi=None,
    saturation_limit=None,
    i_sat_counts=0.0,
):
    """Analyze a single 3-frame absorption imaging set (Atoms, Light, Dark)."""
    px_rec, od_map, (atoms, light, dark) = fit_triplet_from_paths(
        atoms_path,
        light_path,
        dark_path,
        roi_half_size=roi_half_size,
        manual_roi=manual_roi,
        saturation_limit=saturation_limit,
        i_sat_counts=i_sat_counts,
    )
    phys_rec = evaluate_records_physics(
        [px_rec],
        species=species,
        polarization=polarization,
        detuning_mhz=detuning_mhz,
        saturation_s0=saturation_s0,
        pixel_size_um=pixel_size_um,
        magnification=magnification,
    )[0]
    phys_rec["od_map"] = od_map
    phys_rec["atoms_frame"] = atoms
    phys_rec["light_frame"] = light
    phys_rec["dark_frame"] = dark
    phys_rec["pixel_record"] = px_rec
    return phys_rec


def analyze_absorption_tof_folder(
    folder: Path,
    times_ms=None,
    *,
    t0_ms=2.0,
    dt_ms=2.0,
    species="87Rb",
    polarization="isotropic",
    detuning_mhz=0.0,
    saturation_s0=0.0,
    pixel_size_um=6.0,
    magnification=0.88,
    roi_half_size=130,
    manual_roi=None,
    saturation_limit=None,
    i_sat_counts=0.0,
    excluded_indices=None,
    progress_callback=None,
    on_record=None,
):
    """Analyze a folder of 3-frame absorption TOF shots and fit expansion temperatures."""
    triplets = group_absorption_triplets(folder)
    count = len(triplets)
    if times_ms is None:
        times_ms = parse_tof_times_ms(mode="step", t0_ms=t0_ms, dt_ms=dt_ms, count=count)
    elif len(times_ms) != count:
        raise ValueError(f"TOF times count ({len(times_ms)}) does not match triplet count ({count}).")

    od_maps, atoms_frames, light_frames, dark_frames, pixel_records = [], [], [], [], []
    prev_center = None

    for idx, trip in enumerate(triplets):
        px_rec, od_map, (atoms, light, dark) = fit_triplet_from_paths(
            trip["atoms"],
            trip["light"],
            trip["dark"],
            roi_half_size=roi_half_size,
            manual_roi=manual_roi,
            search_center=prev_center,
            search_radius=max(120, int(roi_half_size * 1.6)) if prev_center is not None else None,
            saturation_limit=saturation_limit,
            i_sat_counts=i_sat_counts,
            label=trip["label"],
        )
        px_rec["index"] = idx
        if px_rec["cloud_valid"]:
            prev_center = (px_rec["x0_px"], px_rec["y0_px"])

        od_maps.append(od_map)
        atoms_frames.append(atoms)
        light_frames.append(light)
        dark_frames.append(dark)
        pixel_records.append(px_rec)
        if progress_callback is not None:
            progress_callback(idx + 1, count)
        if on_record is not None:
            on_record(idx, count, px_rec, od_map, (atoms, light, dark))

    physics_records = evaluate_records_physics(
        pixel_records,
        species=species,
        polarization=polarization,
        detuning_mhz=detuning_mhz,
        saturation_s0=saturation_s0,
        pixel_size_um=pixel_size_um,
        magnification=magnification,
    )
    tof_fit = fit_tof_expansion(
        physics_records,
        times_ms,
        species=species,
        pixel_size_um=pixel_size_um,
        excluded_indices=excluded_indices,
    )
    return {
        "mode": "absorption_tof",
        "triplets": triplets,
        "times_ms": list(times_ms),
        "signal_maps": od_maps,
        "atoms_frames": atoms_frames,
        "light_frames": light_frames,
        "dark_frames": dark_frames,
        "pixel_records": pixel_records,
        "physics_records": physics_records,
        "tof_fit": tof_fit,
    }


def analyze_single_frame_tof_folder(
    folder: Path,
    times_ms=None,
    *,
    background_path: Path = None,
    t0_ms=2.0,
    dt_ms=2.0,
    species="87Rb",
    polarization="isotropic",
    detuning_mhz=0.0,
    saturation_s0=0.0,
    pixel_size_um=6.0,
    magnification=0.88,
    roi_half_size=130,
    manual_roi=None,
    saturation_limit=None,
    fluo_alpha_atoms_per_adu=None,
    excluded_indices=None,
    progress_callback=None,
    on_record=None,
):
    """Analyze a folder of single-frame TOF images (e.g., fluorescence TOF) with optional common background."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    bg_resolved = Path(background_path).resolve() if background_path else None
    files = sorted(
        [
            p
            for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
            and (bg_resolved is None or p.resolve() != bg_resolved)
        ],
        key=_natural_key,
    )
    if len(files) < 2:
        raise ValueError(f"TOF thermometry requires at least 2 images; found {len(files)}.")

    count = len(files)
    if times_ms is None:
        times_ms = parse_tof_times_ms(mode="step", t0_ms=t0_ms, dt_ms=dt_ms, count=count)
    elif len(times_ms) != count:
        raise ValueError(f"TOF times count ({len(times_ms)}) does not match image count ({count}).")

    bg_frame = load_image_gray(bg_resolved)[0] if bg_resolved else None
    signal_maps, pixel_records = [], []
    prev_center = None

    for idx, path in enumerate(files):
        arr, sat_auto = load_image_gray(path)
        sat_lim = float(saturation_limit) if saturation_limit is not None else sat_auto
        if bg_frame is not None:
            if bg_frame.shape != arr.shape:
                raise ValueError(f"Background shape {bg_frame.shape} differs from frame shape {arr.shape}.")
            sig = arr - bg_frame
        else:
            sig = arr

        roi_bounds = locate_frame_roi(
            sig,
            roi_half_size=roi_half_size,
            manual_roi=manual_roi,
            search_center=prev_center,
            search_radius=max(120, int(roi_half_size * 1.6)) if prev_center is not None else None,
        )
        px_rec = fit_signal_frame(sig, roi_bounds, is_absorption=False, raw_atoms=arr, saturation_limit=sat_lim)
        px_rec["index"] = idx
        px_rec["label"] = path.stem
        px_rec["files"] = {"frame": str(path), "background": str(bg_resolved) if bg_resolved else ""}
        if px_rec["cloud_valid"]:
            prev_center = (px_rec["x0_px"], px_rec["y0_px"])

        signal_maps.append(sig)
        pixel_records.append(px_rec)
        if progress_callback is not None:
            progress_callback(idx + 1, count)
        if on_record is not None:
            on_record(idx, count, px_rec, sig, None)

    physics_records = evaluate_records_physics(
        pixel_records,
        species=species,
        polarization=polarization,
        detuning_mhz=detuning_mhz,
        saturation_s0=saturation_s0,
        pixel_size_um=pixel_size_um,
        magnification=magnification,
        fluo_alpha_atoms_per_adu=fluo_alpha_atoms_per_adu,
    )
    tof_fit = fit_tof_expansion(
        physics_records,
        times_ms,
        species=species,
        pixel_size_um=pixel_size_um,
        excluded_indices=excluded_indices,
    )
    return {
        "mode": "single_frame_tof",
        "files": files,
        "times_ms": list(times_ms),
        "signal_maps": signal_maps,
        "pixel_records": pixel_records,
        "physics_records": physics_records,
        "tof_fit": tof_fit,
    }


def export_records_csv(
    csv_path: Path,
    physics_records,
    *,
    times_ms=None,
    excluded_indices=None,
    metadata=None,
    tof_fit=None,
):
    """Export experimental condition metadata and per-frame physics metrics as UTF-8-SIG CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    excluded = set(excluded_indices or ())
    meta = metadata or {}

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        if meta:
            f.write(
                f"# Species={meta.get('species', '')}, Polarization={meta.get('polarization', '')}, "
                f"Magnification={meta.get('magnification', '')}, Pixel_um={meta.get('pixel_size_um', '')}, "
                f"Exposure_us={meta.get('exposure_us', '')}, Gain={meta.get('gain', '')}, "
                f"Detuning_MHz={meta.get('detuning_mhz', '')}, s0={meta.get('saturation_s0', '')}\n"
            )
        if tof_fit and tof_fit.get("success"):
            f.write(
                f"# TOF_Fit: Tx_uK={tof_fit['tx_uk']:.3f}, Ty_uK={tof_fit['ty_uk']:.3f}, "
                f"Tavg_uK={tof_fit['t_avg_uk']:.3f}, R2_x={tof_fit['r2_x']:.4f}, R2_y={tof_fit['r2_y']:.4f}\n"
            )

        writer = csv.writer(f)
        writer.writerow([
            "index",
            "label",
            "tof_ms",
            "included_in_tof",
            "cloud_valid",
            "mean_od",
            "peak_od_or_amp",
            "atom_number_gauss",
            "atom_number_roi_sum",
            "sigma_x_um",
            "sigma_y_um",
            "sigma_x_px",
            "sigma_y_px",
            "x0_px",
            "y0_px",
            "fit_r2",
            "saturated_warning",
            "triplet_warnings",
        ])
        for i, rec in enumerate(physics_records):
            t_val = f"{times_ms[i]:.4f}" if times_ms is not None and i < len(times_ms) else ""
            mean_od_val = rec.get("mean_od", np.nan)
            writer.writerow([
                i,
                rec.get("label", f"frame_{i}"),
                t_val,
                0 if i in excluded else 1,
                int(rec["cloud_valid"]),
                f"{mean_od_val:.6f}" if np.isfinite(mean_od_val) else "",
                f"{rec['amp']:.6f}",
                f"{rec['atom_number_gauss']:.6e}" if np.isfinite(rec["atom_number_gauss"]) else "",
                f"{rec['atom_number_sum']:.6e}" if np.isfinite(rec["atom_number_sum"]) else "",
                f"{rec['sigma_x_um']:.3f}" if np.isfinite(rec["sigma_x_um"]) else "",
                f"{rec['sigma_y_um']:.3f}" if np.isfinite(rec["sigma_y_um"]) else "",
                f"{rec['sigma_x_px']:.3f}" if np.isfinite(rec["sigma_x_px"]) else "",
                f"{rec['sigma_y_px']:.3f}" if np.isfinite(rec["sigma_y_px"]) else "",
                f"{rec['x0_px']:.2f}" if np.isfinite(rec["x0_px"]) else "",
                f"{rec['y0_px']:.2f}" if np.isfinite(rec["y0_px"]) else "",
                f"{rec['r2']:.5f}",
                int(rec["saturated_warning"]),
                ";".join(rec.get("triplet_warnings", [])),
            ])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cold-atom absorption imaging & TOF thermometry CLI")
    parser.add_argument("--mode", choices=("single", "abs-tof", "fluo-tof"), required=True)
    parser.add_argument("--dir", type=Path, help="Folder containing TOF or triplet images")
    parser.add_argument("--atoms", type=Path, help="Atoms absorption frame path")
    parser.add_argument("--light", type=Path, help="Reference probe frame path")
    parser.add_argument("--dark", type=Path, help="Dark background frame path")
    parser.add_argument("--species", default="87Rb", choices=list(ATOM_SPECIES))
    parser.add_argument("--pol", default="isotropic", choices=("isotropic", "cycling"))
    parser.add_argument("--mag", type=float, default=0.88, help="Optical magnification M")
    parser.add_argument("--pixel-um", type=float, default=6.0, help="Camera pixel pitch (um)")
    parser.add_argument("--t0-ms", type=float, default=2.0, help="Initial TOF delay (ms)")
    parser.add_argument("--dt-ms", type=float, default=2.0, help="TOF step size (ms)")
    parser.add_argument("--out-csv", type=Path, help="Optional CSV output path")
    args = parser.parse_args(argv)

    if args.mode == "single":
        if args.dir and not (args.atoms and args.light and args.dark):
            files = sorted([p for p in args.dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS], key=_natural_key)
            assigned = auto_assign_three_files(files[:3])
        else:
            assigned = {"atoms": args.atoms, "light": args.light, "dark": args.dark}
        res = analyze_single_absorption_triplet(
            assigned["atoms"],
            assigned["light"],
            assigned["dark"],
            species=args.species,
            polarization=args.pol,
            pixel_size_um=args.pixel_um,
            magnification=args.mag,
        )
        print(
            f"[{args.species}] Peak OD = {res['peak_od_fit']:.4f} | "
            f"N_gauss = {res['atom_number_gauss']:.3e} | "
            f"sigma_x = {res['sigma_x_um']:.1f} um, sigma_y = {res['sigma_y_um']:.1f} um | R^2 = {res['r2']:.4f}"
        )
        if args.out_csv:
            export_records_csv(args.out_csv, [res], metadata=vars(args))
    elif args.mode == "abs-tof":
        summary = analyze_absorption_tof_folder(
            args.dir,
            t0_ms=args.t0_ms,
            dt_ms=args.dt_ms,
            species=args.species,
            polarization=args.pol,
            pixel_size_um=args.pixel_um,
            magnification=args.mag,
        )
        tf = summary["tof_fit"]
        print(
            f"[{args.species} Abs-TOF] Tx = {tf['tx_uk']:.2f} +/- {tf['tx_err_uk']:.2f} uK (R^2={tf['r2_x']:.4f}) | "
            f"Ty = {tf['ty_uk']:.2f} +/- {tf['ty_err_uk']:.2f} uK (R^2={tf['r2_y']:.4f})"
        )
        if args.out_csv:
            export_records_csv(
                args.out_csv, summary["physics_records"], times_ms=summary["times_ms"], metadata=vars(args), tof_fit=tf
            )
    else:
        summary = analyze_single_frame_tof_folder(
            args.dir,
            t0_ms=args.t0_ms,
            dt_ms=args.dt_ms,
            species=args.species,
            polarization=args.pol,
            pixel_size_um=args.pixel_um,
            magnification=args.mag,
        )
        tf = summary["tof_fit"]
        print(
            f"[{args.species} Fluo-TOF] Tx = {tf['tx_uk']:.2f} +/- {tf['tx_err_uk']:.2f} uK | "
            f"Ty = {tf['ty_uk']:.2f} +/- {tf['ty_err_uk']:.2f} uK"
        )
        if args.out_csv:
            export_records_csv(
                args.out_csv, summary["physics_records"], times_ms=summary["times_ms"], metadata=vars(args), tof_fit=tf
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
