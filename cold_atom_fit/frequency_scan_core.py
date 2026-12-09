# -*- coding: utf-8 -*-
"""Multiple / Frequency-Scan absorption imaging core: grouping, repeat averaging, error bars, and Lorentzian fit.

Designed primarily for MOT / cooling / repump / PGC parameter optimization (finding the frequency
that maximizes Atom Number N and Mean OD across repeated 3-frame measurements with SD/SEM error bars),
with an optional Lorentzian lineshape fit for probe absorption spectroscopy.
"""

import csv
import math
from pathlib import Path
import re

import numpy as np
from scipy.optimize import curve_fit

from cold_atom_fit.absorption_tof_core import (
    _natural_key,
    evaluate_records_physics,
    fit_triplet_from_paths,
    group_absorption_triplets,
)


FREQ_UNITS = ("MHz", "kHz", "GHz")

SCAN_LAYOUTS = ("flat_consecutive", "flat_interleaved", "subfolders")

SCAN_METRICS = {
    "atom_number_gauss": ("Atom Number N (Gauss)", "Atom Number N"),
    "mean_od": ("Mean OD (2-sigma cloud)", "Mean OD"),
    "atom_number_sum": ("Atom Number N (ROI Sum)", "Atom Number N (ROI Sum)"),
    "sigma_x_um": ("Cloud Size sigma_x (um)", r"$\sigma_x\ (\mu\mathrm{m})$"),
    "sigma_y_um": ("Cloud Size sigma_y (um)", r"$\sigma_y\ (\mu\mathrm{m})$"),
}


def parse_frequency_values(mode="step", f0=-14.0, df=2.0, custom_text="", count=0):
    """Build or parse a list of scan frequencies."""
    if mode == "step":
        start = float(f0)
        step = float(df)
        if step == 0.0:
            raise ValueError("Frequency step df must be non-zero.")
        n = int(count)
        if n <= 0:
            raise ValueError("Frequency step mode requires positive point count.")
        return [float(start + i * step) for i in range(n)]

    tokens = [
        tok
        for tok in re.split(r"[,\s;]+", str(custom_text).replace("，", ",").replace("；", ";").strip())
        if tok
    ]
    if not tokens:
        raise ValueError("Custom frequency list is empty; enter comma-separated numbers.")
    values = [float(tok) for tok in tokens]
    if count > 0 and len(values) != count:
        raise ValueError(f"Custom frequency count ({len(values)}) does not match expected group count ({count}).")
    return values


def parse_frequency_from_name(name: str):
    """Extract a signed floating-point frequency value from a folder or file name, or return None."""
    text = str(name).strip()
    # Match optional sign + number, preferring numbers directly before a unit or at token boundaries
    unit_match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:mhz|khz|ghz|hz)\b", text, flags=re.IGNORECASE)
    if unit_match:
        return float(unit_match.group(1))
    num_match = re.search(r"(?<![a-zA-Z0-9.])([+-]?\d+(?:\.\d+)?)(?![0-9.])", text)
    if num_match:
        return float(num_match.group(1))
    # Fallback for prefixes like "f-8", "freq_+4.0"
    fallback = re.search(r"([+-]?\d+(?:\.\d+)?)", text)
    if fallback:
        return float(fallback.group(1))
    return None


def assign_frequency_for_index(
    shot_index: int,
    *,
    layout="flat_consecutive",
    freq_mode="step",
    f0=-14.0,
    df=2.0,
    custom_freqs="",
    repeats=3,
    n_freqs_hint=None,
):
    """Compute (frequency_value, repeat_index_1based) for a given 0-based shot index.

    Supports live incremental arrival where total shots may not yet be complete.
    """
    r = max(1, int(repeats))
    idx = int(shot_index)

    if freq_mode == "custom":
        freq_list = parse_frequency_values(mode="custom", custom_text=custom_freqs, count=0)
        n_freqs = len(freq_list)
        if layout == "flat_interleaved":
            freq_idx = idx % n_freqs
            rep_idx = idx // n_freqs + 1
        else:
            freq_idx = min(idx // r, n_freqs - 1)
            rep_idx = (idx % r) + 1 if (idx // r) < n_freqs else (idx - (n_freqs - 1) * r + 1)
        return float(freq_list[freq_idx]), int(rep_idx)

    # Step mode
    start = float(f0)
    step = float(df)
    if step == 0.0:
        raise ValueError("Frequency step df must be non-zero.")
    if layout == "flat_interleaved":
        if n_freqs_hint is None or int(n_freqs_hint) <= 0:
            raise ValueError("Interleaved scan in step mode requires either custom frequency list or total shots.")
        n_freqs = int(n_freqs_hint)
        freq_idx = idx % n_freqs
        rep_idx = idx // n_freqs + 1
    else:
        freq_idx = idx // r
        rep_idx = (idx % r) + 1
    return float(start + freq_idx * step), int(rep_idx)


def discover_frequency_scan_triplets(
    folder: Path,
    *,
    layout="flat_consecutive",
    freq_mode="step",
    f0=-14.0,
    df=2.0,
    custom_freqs="",
    repeats=3,
):
    """Discover ordered absorption triplets and map each shot to its (frequency, repeat_index)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Frequency scan folder not found: {folder}")

    if layout == "subfolders":
        subdirs = sorted([p for p in folder.iterdir() if p.is_dir()], key=_natural_key)
        if not subdirs:
            raise ValueError(f"No frequency subfolders found inside {folder}.")

        parsed_entries = []
        parsed_ok = True
        for sub in subdirs:
            val = parse_frequency_from_name(sub.name)
            if val is None:
                parsed_ok = False
            parsed_entries.append((sub, val))

        if parsed_ok:
            parsed_entries.sort(key=lambda item: item[1])
            freq_values = [item[1] for item in parsed_entries]
            ordered_dirs = [item[0] for item in parsed_entries]
        else:
            ordered_dirs = subdirs
            freq_values = parse_frequency_values(
                mode=freq_mode, f0=f0, df=df, custom_text=custom_freqs, count=len(ordered_dirs)
            )

        out = []
        for sub, freq_val in zip(ordered_dirs, freq_values):
            sub_triplets = group_absorption_triplets(sub)
            for rep_i, trip in enumerate(sub_triplets, start=1):
                item = dict(trip)
                item["frequency"] = float(freq_val)
                item["repeat_index"] = rep_i
                item["label"] = f"{freq_val:g} (r{rep_i}) {trip['label']}"
                out.append(item)
        return out

    # Flat folder layouts
    triplets = group_absorption_triplets(folder)
    total = len(triplets)
    r = max(1, int(repeats))

    if layout == "flat_interleaved" and freq_mode == "step":
        n_freqs_hint = max(1, math.ceil(total / r))
    else:
        n_freqs_hint = None

    out = []
    for idx, trip in enumerate(triplets):
        freq_val, rep_i = assign_frequency_for_index(
            idx,
            layout=layout,
            freq_mode=freq_mode,
            f0=f0,
            df=df,
            custom_freqs=custom_freqs,
            repeats=r,
            n_freqs_hint=n_freqs_hint,
        )
        item = dict(trip)
        item["frequency"] = float(freq_val)
        item["repeat_index"] = int(rep_i)
        item["label"] = f"{freq_val:g} (r{rep_i}) {trip['label']}"
        out.append(item)
    return out


def aggregate_frequency_scan(
    physics_records,
    frequencies,
    *,
    metric_key="atom_number_gauss",
    excluded_indices=None,
    prefer_max=True,
):
    """Aggregate repeated measurements per unique frequency into mean, SD, SEM, and optimal frequency."""
    if len(physics_records) != len(frequencies):
        raise ValueError(f"Record count ({len(physics_records)}) does not match frequency count ({len(frequencies)}).")

    excluded = set(excluded_indices or ())
    bins = {}
    for idx, (rec, freq_raw) in enumerate(zip(physics_records, frequencies)):
        freq = round(float(freq_raw), 6)
        bucket = bins.setdefault(freq, {"total": 0, "valid_values": [], "valid_indices": [], "all_values": []})
        bucket["total"] += 1
        val = float(rec.get(metric_key, np.nan))
        bucket["all_values"].append(val)
        if idx not in excluded and np.isfinite(val):
            bucket["valid_values"].append(val)
            bucket["valid_indices"].append(idx)

    sorted_freqs = sorted(bins.keys())
    means, sds, sems, n_valid, n_total, raw_groups = [], [], [], [], [], []
    for f in sorted_freqs:
        b = bins[f]
        vals = np.asarray(b["valid_values"], dtype=np.float64)
        cnt = int(vals.size)
        n_valid.append(cnt)
        n_total.append(int(b["total"]))
        raw_groups.append(vals.tolist())
        if cnt == 0:
            means.append(np.nan)
            sds.append(np.nan)
            sems.append(np.nan)
        elif cnt == 1:
            means.append(float(vals[0]))
            sds.append(0.0)
            sems.append(0.0)
        else:
            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1))
            means.append(m)
            sds.append(sd)
            sems.append(float(sd / math.sqrt(cnt)))

    means_arr = np.asarray(means, dtype=np.float64)
    finite_idx = [i for i, v in enumerate(means_arr) if np.isfinite(v)]
    if finite_idx:
        best_i = max(finite_idx, key=lambda i: means_arr[i]) if prefer_max else min(finite_idx, key=lambda i: means_arr[i])
        best_freq = float(sorted_freqs[best_i])
        best_val = float(means_arr[best_i])
        best_sd = float(sds[best_i])
        best_sem = float(sems[best_i])
    else:
        best_freq = np.nan
        best_val = np.nan
        best_sd = np.nan
        best_sem = np.nan

    return {
        "metric_key": metric_key,
        "frequencies": sorted_freqs,
        "means": means,
        "sds": sds,
        "sems": sems,
        "n_valid": n_valid,
        "n_total": n_total,
        "raw_groups": raw_groups,
        "best_frequency": best_freq,
        "best_value": best_val,
        "best_sd": best_sd,
        "best_sem": best_sem,
    }


def _lorentzian(freq, amp, center, fwhm, offset):
    return offset + amp / (1.0 + 4.0 * ((freq - center) / fwhm) ** 2)


def fit_lorentzian_spectrum(frequencies, values, errors=None):
    """Optional Lorentzian fit y(f) = y0 + A / (1 + 4*((f - f0)/FWHM)^2) for probe spectroscopy."""
    f = np.asarray(frequencies, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(f) & np.isfinite(y)
    f = f[mask]
    y = y[mask]
    if f.size < 4:
        return {"success": False, "message": "At least 4 valid frequency points are required for Lorentzian fit."}

    span_f = max(float(np.max(f) - np.min(f)), 1e-3)
    y_min, y_max = float(np.min(y)), float(np.max(y))
    amp_init = max(y_max - y_min, 1e-6)
    peak_i = int(np.argmax(y))
    f0_init = float(f[peak_i])
    fwhm_init = max(span_f * 0.25, 1e-3)
    offset_init = y_min

    lower = [0.0, float(np.min(f)) - 0.5 * span_f, span_f * 1e-3, y_min - 2.0 * amp_init]
    upper = [amp_init * 10.0 + 1e-6, float(np.max(f)) + 0.5 * span_f, span_f * 5.0, y_max + amp_init]
    p0 = [
        float(np.clip(v, lo + 1e-9, hi - 1e-9))
        for v, lo, hi in zip((amp_init, f0_init, fwhm_init, offset_init), lower, upper)
    ]

    sigma_arg = None
    if errors is not None:
        err = np.asarray(errors, dtype=np.float64)[mask]
        if np.all(np.isfinite(err)) and np.all(err > 0.0):
            sigma_arg = err

    try:
        popt, pcov = curve_fit(
            _lorentzian,
            f,
            y,
            p0=p0,
            sigma=sigma_arg,
            absolute_sigma=False,
            bounds=(lower, upper),
            maxfev=8000,
        )
        amp, center, fwhm, offset = [float(v) for v in popt]
        perr = np.sqrt(np.maximum(np.diag(pcov), 0.0)) if pcov is not None else np.full(4, np.nan)
        y_pred = _lorentzian(f, *popt)
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        f_dense = np.linspace(float(np.min(f)), float(np.max(f)), 240)
        y_dense = _lorentzian(f_dense, *popt)
        return {
            "success": True,
            "amp": amp,
            "center": center,
            "center_err": float(perr[1]) if np.isfinite(perr[1]) else np.nan,
            "fwhm": fwhm,
            "fwhm_err": float(perr[2]) if np.isfinite(perr[2]) else np.nan,
            "offset": offset,
            "r2": r2,
            "f_dense": f_dense,
            "y_dense": y_dense,
        }
    except Exception as exc:
        return {"success": False, "message": str(exc)}


def analyze_frequency_scan_folder(
    folder: Path,
    *,
    layout="flat_consecutive",
    freq_mode="step",
    f0=-14.0,
    df=2.0,
    custom_freqs="",
    repeats=3,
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
    """Run batch 3-frame absorption analysis over a frequency scan folder with repeat statistics."""
    triplets = discover_frequency_scan_triplets(
        folder,
        layout=layout,
        freq_mode=freq_mode,
        f0=f0,
        df=df,
        custom_freqs=custom_freqs,
        repeats=repeats,
    )
    count = len(triplets)
    frequencies = [float(t["frequency"]) for t in triplets]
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
        px_rec["frequency"] = float(trip["frequency"])
        px_rec["repeat_index"] = int(trip["repeat_index"])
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
    agg_n = aggregate_frequency_scan(
        physics_records, frequencies, metric_key="atom_number_gauss", excluded_indices=excluded_indices
    )
    agg_od = aggregate_frequency_scan(
        physics_records, frequencies, metric_key="mean_od", excluded_indices=excluded_indices
    )
    return {
        "mode": "freq_scan",
        "triplets": triplets,
        "frequencies": frequencies,
        "signal_maps": od_maps,
        "atoms_frames": atoms_frames,
        "light_frames": light_frames,
        "dark_frames": dark_frames,
        "pixel_records": pixel_records,
        "physics_records": physics_records,
        "agg_atom_number": agg_n,
        "agg_mean_od": agg_od,
    }


def export_frequency_scan_summary_csv(
    csv_path: Path,
    physics_records,
    frequencies,
    *,
    freq_unit="MHz",
    excluded_indices=None,
    metadata=None,
):
    """Export per-frequency averaged metrics (Mean, SD, SEM, n_valid) to UTF-8-SIG CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    agg_n = aggregate_frequency_scan(
        physics_records, frequencies, metric_key="atom_number_gauss", excluded_indices=excluded_indices
    )
    agg_od = aggregate_frequency_scan(
        physics_records, frequencies, metric_key="mean_od", excluded_indices=excluded_indices
    )
    agg_sx = aggregate_frequency_scan(
        physics_records, frequencies, metric_key="sigma_x_um", excluded_indices=excluded_indices
    )
    agg_sy = aggregate_frequency_scan(
        physics_records, frequencies, metric_key="sigma_y_um", excluded_indices=excluded_indices
    )
    meta = metadata or {}

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        if meta:
            f.write(
                f"# Species={meta.get('species', '')}, Polarization={meta.get('polarization', '')}, "
                f"Magnification={meta.get('magnification', '')}, Pixel_um={meta.get('pixel_size_um', '')}, "
                f"FreqUnit={freq_unit}, ErrorBar={meta.get('error_bar_mode', 'SEM')}\n"
            )
        f.write(
            f"# Optimal_N_Freq={agg_n['best_frequency']:.6g} {freq_unit} (N={agg_n['best_value']:.4e}), "
            f"Optimal_MeanOD_Freq={agg_od['best_frequency']:.6g} {freq_unit} (MeanOD={agg_od['best_value']:.4f})\n"
        )
        writer = csv.writer(f)
        writer.writerow([
            f"frequency_{freq_unit}",
            "n_valid",
            "n_total",
            "mean_atom_number",
            "sd_atom_number",
            "sem_atom_number",
            "mean_od",
            "sd_mean_od",
            "sem_mean_od",
            "mean_sigma_x_um",
            "sd_sigma_x_um",
            "mean_sigma_y_um",
            "sd_sigma_y_um",
        ])
        for i, freq in enumerate(agg_n["frequencies"]):
            writer.writerow([
                f"{freq:.6g}",
                agg_n["n_valid"][i],
                agg_n["n_total"][i],
                f"{agg_n['means'][i]:.6e}" if np.isfinite(agg_n["means"][i]) else "",
                f"{agg_n['sds'][i]:.6e}" if np.isfinite(agg_n["sds"][i]) else "",
                f"{agg_n['sems'][i]:.6e}" if np.isfinite(agg_n["sems"][i]) else "",
                f"{agg_od['means'][i]:.6f}" if np.isfinite(agg_od["means"][i]) else "",
                f"{agg_od['sds'][i]:.6f}" if np.isfinite(agg_od["sds"][i]) else "",
                f"{agg_od['sems'][i]:.6f}" if np.isfinite(agg_od["sems"][i]) else "",
                f"{agg_sx['means'][i]:.3f}" if np.isfinite(agg_sx["means"][i]) else "",
                f"{agg_sx['sds'][i]:.3f}" if np.isfinite(agg_sx["sds"][i]) else "",
                f"{agg_sy['means'][i]:.3f}" if np.isfinite(agg_sy["means"][i]) else "",
                f"{agg_sy['sds'][i]:.3f}" if np.isfinite(agg_sy["sds"][i]) else "",
            ])
