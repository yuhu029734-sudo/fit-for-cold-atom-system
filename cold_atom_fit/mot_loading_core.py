# -*- coding: utf-8 -*-
"""Core 2D Gaussian & exponential time-evolution fitting engine for MOT fluorescence sequences.

Features:
1. Loads sequential grayscale or RGB images (.bmp/.png/.tif/.jpg) sorted in natural filename order.
2. Automatically locates the atom cloud ROI from high-SNR frames (or accepts manual pixel bounds).
3. Computes both background-subtracted ROI aperture sum and constrained 2D Gaussian fit parameters
   G(x, y) = A * exp(-((x - x0)^2 / (2*sx^2) + (y - y0)^2 / (2*sy^2))) + B.
4. Fits MOT exponential loading or trap lifetime decay curves (with optional start-delay t0),
   producing English Times New Roman + STIX figures, CSV tables, and JSON fit summaries.
"""

import argparse
import csv
import json
from pathlib import Path
import re
import sys

import matplotlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit


DEFAULT_DT_SECONDS = 0.2
DEFAULT_ROI_HALF_SIZE = 80
DEFAULT_BORDER_WIDTH = 8
DEFAULT_MIN_R2_FOR_CLOUD = 0.25

IMAGE_EXTENSIONS = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}


def _configure_matplotlib(interactive=True):
    if not interactive:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _natural_key(path: Path):
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _ascii_safe(text: str, fallback: str = "Dataset") -> str:
    cleaned = "".join(ch for ch in str(text) if 32 <= ord(ch) <= 126).strip()
    return cleaned if cleaned else fallback


def load_images(folder: Path):
    """Load all image files in natural filename order as 2D float64 arrays."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    files = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=_natural_key,
    )
    if not files:
        raise ValueError(f"No image files found ({sorted(IMAGE_EXTENSIONS)}) in: {folder}")

    frames = []
    for path in files:
        with Image.open(path) as img:
            arr = np.asarray(img, dtype=np.float64)
        if arr.ndim == 3:
            if arr.shape[2] >= 3:
                arr = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            else:
                arr = arr[:, :, 0]
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError(f"Unsupported image shape {arr.shape}: {path}")
        frames.append(arr)
    return files, frames


def select_roi_bounds(frames, roi_half_size=DEFAULT_ROI_HALF_SIZE, manual_roi=None):
    """Locate a stable ROI bounding box (x0, x1, y0, y1) from the brightest frames."""
    height, width = frames[0].shape
    if manual_roi is not None:
        x0, x1, y0, y1 = [int(v) for v in manual_roi]
        x0, x1 = max(0, x0), min(width, x1)
        y0, y1 = max(0, y0), min(height, y1)
        if x1 <= x0 + 4 or y1 <= y0 + 4:
            raise ValueError(f"Invalid manual ROI bounds: {manual_roi}")
        return (x0, x1, y0, y1), ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    prominences = []
    smoothed_cache = []
    for frame in frames:
        sm = gaussian_filter(frame, sigma=2.0)
        smoothed_cache.append(sm)
        prominences.append(float(np.percentile(sm, 99.5) - np.median(sm)))

    k = max(1, int(np.ceil(len(frames) * 0.2)))
    top_indices = np.argsort(prominences)[-k:]
    mean_bright = np.mean([smoothed_cache[idx] for idx in top_indices], axis=0)
    mean_bright = gaussian_filter(mean_bright, sigma=3.0)

    ref_row, ref_col = np.unravel_index(np.argmax(mean_bright), mean_bright.shape)
    half = int(roi_half_size)
    x0 = max(0, int(ref_col) - half)
    x1 = min(width, int(ref_col) + half)
    y0 = max(0, int(ref_row) - half)
    y1 = min(height, int(ref_row) + half)
    return (x0, x1, y0, y1), (float(ref_col), float(ref_row))


def _gaussian_2d_flat(coords, amp, x0, y0, sigma_x, sigma_y, offset):
    x, y = coords
    g = amp * np.exp(-((x - x0) ** 2 / (2.0 * sigma_x ** 2) + (y - y0) ** 2 / (2.0 * sigma_y ** 2))) + offset
    return g.ravel()


def _edge_background(roi, border=DEFAULT_BORDER_WIDTH):
    h, w = roi.shape
    b = max(1, min(int(border), h // 4, w // 4))
    mask = np.zeros((h, w), dtype=bool)
    mask[:b, :] = True
    mask[-b:, :] = True
    mask[:, :b] = True
    mask[:, -b:] = True
    edge_pixels = roi[mask]
    return float(np.median(edge_pixels)), float(np.std(edge_pixels))


def analyze_single_frame(frame, roi_bounds, border_width=DEFAULT_BORDER_WIDTH, min_r2=DEFAULT_MIN_R2_FOR_CLOUD):
    """Integrate net fluorescence and fit a 2D Gaussian within the ROI of one frame."""
    x0_roi, x1_roi, y0_roi, y1_roi = roi_bounds
    roi = frame[y0_roi:y1_roi, x0_roi:x1_roi]
    h, w = roi.shape
    yy, xx = np.mgrid[0:h, 0:w]

    bg_edge, bg_std = _edge_background(roi, border=border_width)
    net_roi = roi - bg_edge
    roi_net_sum = float(np.sum(net_roi))

    sm = gaussian_filter(roi, sigma=1.2)
    amp_init = float(max(np.max(sm) - bg_edge, 1e-3))
    weights = np.maximum(sm - bg_edge - 1.5 * bg_std, 0.0)
    w_sum = float(np.sum(weights))
    if w_sum > 1e-6:
        cx_init = float(np.sum(weights * xx) / w_sum)
        cy_init = float(np.sum(weights * yy) / w_sum)
        sx_init = float(np.sqrt(np.sum(weights * (xx - cx_init) ** 2) / w_sum))
        sy_init = float(np.sqrt(np.sum(weights * (yy - cy_init) ** 2) / w_sum))
        sx_init = float(np.clip(sx_init, 2.0, w * 0.45))
        sy_init = float(np.clip(sy_init, 2.0, h * 0.45))
    else:
        cy_init, cx_init = h / 2.0, w / 2.0
        sx_init, sy_init = w / 6.0, h / 6.0

    p0 = [amp_init, cx_init, cy_init, sx_init, sy_init, bg_edge]
    lower = [0.0, 0.0, 0.0, 1.0, 1.0, float(np.min(roi)) - 10.0]
    upper = [float(np.max(roi) - np.min(roi) + 50.0), float(w), float(h), w * 0.5, h * 0.5, float(np.max(roi)) + 10.0]
    p0 = [float(np.clip(v, lo + 1e-6, hi - 1e-6)) for v, lo, hi in zip(p0, lower, upper)]

    try:
        popt, _ = curve_fit(
            _gaussian_2d_flat,
            (xx, yy),
            roi.ravel(),
            p0=p0,
            bounds=(lower, upper),
            maxfev=4000,
        )
        amp, cx, cy, sx, sy, bg_fit = [float(v) for v in popt]
        fitted = _gaussian_2d_flat((xx, yy), *popt)
        ss_res = float(np.sum((roi.ravel() - fitted) ** 2))
        ss_tot = float(np.sum((roi.ravel() - np.mean(roi)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    except Exception:
        amp, cx, cy, sx, sy, bg_fit = 0.0, w / 2.0, h / 2.0, np.nan, np.nan, bg_edge
        r2 = 0.0

    gaussian_flux = float(2.0 * np.pi * amp * sx * sy) if np.isfinite(sx) and np.isfinite(sy) else 0.0
    cloud_valid = bool(r2 >= min_r2 and amp > max(2.5 * bg_std, 1.0))

    return {
        "roi_net_sum": roi_net_sum,
        "gaussian_flux": gaussian_flux if cloud_valid else max(0.0, roi_net_sum),
        "raw_gaussian_flux": gaussian_flux,
        "amp": amp,
        "bg_fit": bg_fit,
        "bg_edge": bg_edge,
        "x0_px": cx + x0_roi if cloud_valid else np.nan,
        "y0_px": cy + y0_roi if cloud_valid else np.nan,
        "sigma_x_px": sx if cloud_valid else np.nan,
        "sigma_y_px": sy if cloud_valid else np.nan,
        "r2": r2,
        "cloud_valid": cloud_valid,
        "popt_local": (amp, cx, cy, sx, sy, bg_fit),
    }


def _model_loading_delayed(t, i0, delta_i, tau, t0):
    dt = np.maximum(t - t0, 0.0)
    return i0 + delta_i * (1.0 - np.exp(-dt / tau))


def _model_loading_zero(t, i0, delta_i, tau):
    return i0 + delta_i * (1.0 - np.exp(-t / tau))


def _model_decay_delayed(t, i_inf, delta_i, tau, t0):
    dt = np.maximum(t - t0, 0.0)
    return i_inf + delta_i * np.exp(-dt / tau)


def _model_decay_zero(t, i_inf, delta_i, tau):
    return i_inf + delta_i * np.exp(-t / tau)


def fit_time_curve(t, y, mode="loading", allow_delay_t0=True):
    """Fit exponential MOT loading or trap lifetime decay to time series y(t)."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(t) < 4 or mode == "none":
        mean_val = float(np.mean(y))
        std_val = float(np.std(y))
        return {
            "mode": "none",
            "success": False,
            "mean": mean_val,
            "std": std_val,
            "cv": float(std_val / abs(mean_val)) if abs(mean_val) > 1e-12 else np.nan,
        }

    if mode == "auto":
        k = max(1, len(y) // 5)
        mode = "loading" if np.mean(y[-k:]) >= np.mean(y[:k]) else "decay"

    span_t = max(float(t[-1] - t[0]), 1e-6)
    y_min, y_max = float(np.min(y)), float(np.max(y))
    y_range = max(y_max - y_min, 1e-6)
    tau_init = span_t / 3.0

    try:
        if mode == "loading":
            if allow_delay_t0 and len(t) >= 5:
                p0 = [y_min, y_range, tau_init, 0.0]
                bounds = (
                    [y_min - 0.5 * y_range, 0.0, 1e-4, 0.0],
                    [y_max + 0.2 * y_range, 5.0 * y_range, 20.0 * span_t, 0.8 * span_t],
                )
                popt, pcov = curve_fit(_model_loading_delayed, t, y, p0=p0, bounds=bounds, maxfev=8000)
                i0, delta_i, tau, t0 = [float(v) for v in popt]
                perr = np.sqrt(np.diag(pcov))
                tau_err = float(perr[2]) if np.isfinite(perr[2]) else np.nan
                t_dense = np.linspace(t[0], t[-1], 400)
                y_fit = _model_loading_delayed(t, *popt)
                y_dense = _model_loading_delayed(t_dense, *popt)
            else:
                p0 = [y_min, y_range, tau_init]
                bounds = (
                    [y_min - 0.5 * y_range, 0.0, 1e-4],
                    [y_max + 0.2 * y_range, 5.0 * y_range, 20.0 * span_t],
                )
                popt, pcov = curve_fit(_model_loading_zero, t, y, p0=p0, bounds=bounds, maxfev=8000)
                i0, delta_i, tau = [float(v) for v in popt]
                t0 = 0.0
                perr = np.sqrt(np.diag(pcov))
                tau_err = float(perr[2]) if np.isfinite(perr[2]) else np.nan
                t_dense = np.linspace(t[0], t[-1], 400)
                y_fit = _model_loading_zero(t, *popt)
                y_dense = _model_loading_zero(t_dense, *popt)

            ss_res = float(np.sum((y - y_fit) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            return {
                "mode": "loading",
                "success": True,
                "tau_s": tau,
                "tau_err_s": tau_err,
                "rate_per_s": 1.0 / tau if tau > 0 else np.nan,
                "baseline": i0,
                "amplitude": delta_i,
                "steady_state": i0 + delta_i,
                "t0_s": t0,
                "r2": r2,
                "t_dense": t_dense,
                "y_dense": y_dense,
                "formula_text": (
                    f"Loading Fit ($\\tau = {tau:.3f} \\pm {tau_err:.3f}$ s, "
                    f"$t_0 = {t0:.2f}$ s, $R^2 = {r2:.4f}$)"
                ),
            }

        if mode == "decay":
            if allow_delay_t0 and len(t) >= 5:
                p0 = [y_min, y_range, tau_init, 0.0]
                bounds = (
                    [y_min - 0.5 * y_range, 0.0, 1e-4, 0.0],
                    [y_max + 0.2 * y_range, 5.0 * y_range, 20.0 * span_t, 0.8 * span_t],
                )
                popt, pcov = curve_fit(_model_decay_delayed, t, y, p0=p0, bounds=bounds, maxfev=8000)
                i_inf, delta_i, tau, t0 = [float(v) for v in popt]
                perr = np.sqrt(np.diag(pcov))
                tau_err = float(perr[2]) if np.isfinite(perr[2]) else np.nan
                t_dense = np.linspace(t[0], t[-1], 400)
                y_fit = _model_decay_delayed(t, *popt)
                y_dense = _model_decay_delayed(t_dense, *popt)
            else:
                p0 = [y_min, y_range, tau_init]
                bounds = (
                    [y_min - 0.5 * y_range, 0.0, 1e-4],
                    [y_max + 0.2 * y_range, 5.0 * y_range, 20.0 * span_t],
                )
                popt, pcov = curve_fit(_model_decay_zero, t, y, p0=p0, bounds=bounds, maxfev=8000)
                i_inf, delta_i, tau = [float(v) for v in popt]
                t0 = 0.0
                perr = np.sqrt(np.diag(pcov))
                tau_err = float(perr[2]) if np.isfinite(perr[2]) else np.nan
                t_dense = np.linspace(t[0], t[-1], 400)
                y_fit = _model_decay_zero(t, *popt)
                y_dense = _model_decay_zero(t_dense, *popt)

            ss_res = float(np.sum((y - y_fit) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            return {
                "mode": "decay",
                "success": True,
                "tau_s": tau,
                "tau_err_s": tau_err,
                "rate_per_s": 1.0 / tau if tau > 0 else np.nan,
                "baseline": i_inf,
                "amplitude": delta_i,
                "initial_level": i_inf + delta_i,
                "t0_s": t0,
                "r2": r2,
                "t_dense": t_dense,
                "y_dense": y_dense,
                "formula_text": (
                    f"Decay Fit ($\\tau = {tau:.3f} \\pm {tau_err:.3f}$ s, "
                    f"$t_0 = {t0:.2f}$ s, $R^2 = {r2:.4f}$)"
                ),
            }
    except Exception as exc:
        return {"mode": mode, "success": False, "error": str(exc)}

    raise ValueError(f"Unknown fit mode: {mode}")


def _save_plots(plt, folder, out_dir, frames, roi_bounds, t, records, fit_info, signal_metric, dt):
    from matplotlib.patches import Ellipse

    y_main = np.array([r[signal_metric] for r in records], dtype=np.float64)
    amps = np.array([r["amp"] for r in records], dtype=np.float64)
    bgs = np.array([r["bg_edge"] for r in records], dtype=np.float64)
    sx = np.array([r["sigma_x_px"] for r in records], dtype=np.float64)
    sy = np.array([r["sigma_y_px"] for r in records], dtype=np.float64)
    x0 = np.array([r["x0_px"] for r in records], dtype=np.float64)
    y0 = np.array([r["y0_px"] for r in records], dtype=np.float64)

    metric_label = (
        "Integrated Fluorescence (arb. units)"
        if signal_metric == "roi_net_sum"
        else r"2D Gaussian Flux $2\pi A \sigma_x \sigma_y$ (arb. units)"
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
    safe_name = _ascii_safe(folder.name, "Sequence")
    fig.suptitle(f"Atom Cloud Evolution ({safe_name}, $\\Delta t = {dt:g}$ s, $N = {len(frames)}$)", fontsize=13.5)

    ax0 = axes[0, 0]
    ax0.plot(t, y_main, "o", color="#1f77b4", markersize=5, alpha=0.85, label="Experimental Data")
    if fit_info.get("success"):
        ax0.plot(fit_info["t_dense"], fit_info["y_dense"], "-", color="#d62728", linewidth=2.2, label=fit_info["formula_text"])
    else:
        mean_v = float(np.mean(y_main))
        std_v = float(np.std(y_main))
        cv_pct = 100.0 * std_v / abs(mean_v) if abs(mean_v) > 1e-12 else np.nan
        ax0.axhline(mean_v, color="#d62728", linestyle="--", label=f"Mean = {mean_v:.2e} (CV = {cv_pct:.2f}%)")
    ax0.set_title("(a) Total Fluorescence Evolution")
    ax0.set_xlabel("Time $t$ (s)")
    ax0.set_ylabel(metric_label)
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=9.5)

    ax1 = axes[0, 1]
    ax1.plot(t, amps, "s-", color="#ff7f0e", markersize=4, linewidth=1.3, label="Peak Amplitude $A$")
    ax1.plot(t, bgs, "^--", color="#7f7f7f", markersize=3.5, linewidth=1.1, label="Edge Background $B$")
    ax1.set_title("(b) Peak Intensity & Background")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("Intensity (ADU)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9.5)

    ax2 = axes[1, 0]
    ax2.plot(t, sx, "o-", color="#2ca02c", markersize=4, linewidth=1.3, label=r"Horizontal Width $\sigma_x$")
    ax2.plot(t, sy, "d-", color="#9467bd", markersize=4, linewidth=1.3, label=r"Vertical Width $\sigma_y$")
    ax2.set_title(r"(c) Cloud Size ($1\sigma$) Evolution")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel(r"Gaussian Width $\sigma$ (pixels)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9.5)

    ax3 = axes[1, 1]
    if np.any(np.isfinite(x0)):
        x_mean = float(np.nanmedian(x0))
        y_mean = float(np.nanmedian(y0))
        ax3.plot(t, x0 - x_mean, "o-", color="#17becf", markersize=4, linewidth=1.3, label=f"$\\Delta x_0$ (ref {x_mean:.1f} px)")
        ax3.plot(t, y0 - y_mean, "s-", color="#e377c2", markersize=4, linewidth=1.3, label=f"$\\Delta y_0$ (ref {y_mean:.1f} px)")
    ax3.axhline(0.0, color="gray", linestyle=":", linewidth=1.0, label="Zero Drift")
    ax3.set_title("(d) Centroid Drift")
    ax3.set_xlabel("Time $t$ (s)")
    ax3.set_ylabel("Position Shift (pixels)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=9.5)

    evolution_fig_path = out_dir / "atom_state_evolution.png"
    fig.savefig(evolution_fig_path, dpi=220, bbox_inches="tight")

    idx_peak = int(np.argmax(y_main))
    sample_indices = sorted(set([0, len(frames) // 2, idx_peak]))
    fig_chk, axes_chk = plt.subplots(
        1, len(sample_indices), figsize=(4.5 * len(sample_indices), 4.2), constrained_layout=True
    )
    if len(sample_indices) == 1:
        axes_chk = [axes_chk]

    x0_roi, x1_roi, y0_roi, y1_roi = roi_bounds
    vmin_all = float(np.percentile(frames[idx_peak][y0_roi:y1_roi, x0_roi:x1_roi], 2))
    vmax_all = float(np.percentile(frames[idx_peak][y0_roi:y1_roi, x0_roi:x1_roi], 99.8))
    if vmax_all <= vmin_all:
        vmax_all = vmin_all + 1.0

    for ax_c, idx in zip(axes_chk, sample_indices):
        roi_img = frames[idx][y0_roi:y1_roi, x0_roi:x1_roi]
        rec = records[idx]
        amp, cx, cy, sx_i, sy_i, _ = rec["popt_local"]
        im = ax_c.imshow(roi_img, cmap="gray", origin="upper", vmin=vmin_all, vmax=vmax_all)
        if rec["cloud_valid"] and np.isfinite(sx_i) and np.isfinite(sy_i):
            ax_c.plot(cx, cy, "r+", markersize=10, markeredgewidth=1.8, label="Centroid")
            ell = Ellipse(
                (cx, cy),
                width=4.0 * sx_i,
                height=4.0 * sy_i,
                fill=False,
                edgecolor="#ff3333",
                linewidth=1.5,
                linestyle="--",
                label=r"$2\sigma$ Contour",
            )
            ax_c.add_patch(ell)
            ax_c.legend(loc="upper right", fontsize=8.5)
        ax_c.set_title(f"Frame #{idx} ($t={t[idx]:.2f}$ s)\n$A={amp:.1f}$, $R^2={rec['r2']:.3f}$", fontsize=10.5)
        ax_c.set_xlabel(f"ROI $x$ (+{x0_roi} px)")
        ax_c.set_ylabel(f"ROI $y$ (+{y0_roi} px)")
    fig_chk.colorbar(im, ax=axes_chk, shrink=0.82, label="Intensity (ADU)")

    check_fig_path = out_dir / "gaussian_fit_check.png"
    fig_chk.savefig(check_fig_path, dpi=180, bbox_inches="tight")
    return evolution_fig_path, check_fig_path


def analyze_folder(
    image_dir,
    dt_seconds=DEFAULT_DT_SECONDS,
    fit_mode="loading",
    signal_metric="roi_net_sum",
    allow_delay_t0=True,
    manual_roi=None,
    roi_half_size=DEFAULT_ROI_HALF_SIZE,
    border_width=DEFAULT_BORDER_WIDTH,
    min_r2=DEFAULT_MIN_R2_FOR_CLOUD,
    out_dir=None,
    show_plot=False,
):
    """Analyze a fluorescence time-lapse folder, save plots/CSV/JSON, and return fit summary."""
    plt = _configure_matplotlib(interactive=show_plot)
    folder = Path(image_dir)
    if dt_seconds <= 0:
        raise ValueError(f"Frame interval dt must be positive, got {dt_seconds}")

    files, frames = load_images(folder)
    roi_bounds, ref_center = select_roi_bounds(frames, roi_half_size=roi_half_size, manual_roi=manual_roi)

    t = np.arange(len(frames), dtype=np.float64) * float(dt_seconds)
    records = [
        analyze_single_frame(frame, roi_bounds, border_width=border_width, min_r2=min_r2)
        for frame in frames
    ]
    y_main = np.array([r[signal_metric] for r in records], dtype=np.float64)
    fit_info = fit_time_curve(t, y_main, mode=fit_mode, allow_delay_t0=allow_delay_t0)

    out_dir = folder / f"analysis_dt_{dt_seconds:g}s" if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "frame_metrics.csv"
    csv_fields = [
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
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for idx, (file_path, rec) in enumerate(zip(files, records)):
            row = {"frame_index": idx, "time_s": float(t[idx]), "filename": file_path.name}
            for key in csv_fields[3:]:
                row[key] = rec[key]
            writer.writerow(row)

    evolution_fig_path, check_fig_path = _save_plots(
        plt, folder, out_dir, frames, roi_bounds, t, records, fit_info, signal_metric, dt_seconds
    )

    summary = {
        "image_dir": str(folder.resolve()),
        "frame_count": len(frames),
        "dt_seconds": float(dt_seconds),
        "total_duration_s": float(t[-1]) if len(t) else 0.0,
        "roi_bounds_xy": list(roi_bounds),
        "reference_center_xy": list(ref_center),
        "signal_metric": signal_metric,
        "fit": {k: v for k, v in fit_info.items() if k not in ("t_dense", "y_dense")},
        "outputs": {
            "csv": str(csv_path.resolve()),
            "evolution_plot": str(evolution_fig_path.resolve()),
            "gaussian_check_plot": str(check_fig_path.resolve()),
        },
    }
    summary_path = out_dir / "fit_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if show_plot:
        plt.show()
    else:
        plt.close("all")

    return {"summary": summary, "t": t, "y": y_main, "fit_info": fit_info, "records": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cold-atom MOT fluorescence loading & lifetime batch analyzer")
    parser.add_argument("--dir", required=True, help="Path to the fluorescence image folder")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT_SECONDS, help="Time step between frames (seconds)")
    parser.add_argument(
        "--mode",
        choices=("loading", "decay", "auto", "none"),
        default="loading",
        help="Temporal fit model: loading, decay, auto, or none",
    )
    parser.add_argument(
        "--metric",
        choices=("roi_net_sum", "gaussian_flux"),
        default="roi_net_sum",
        help="Signal metric used for time-curve fitting",
    )
    parser.add_argument("--roi-half", type=int, default=DEFAULT_ROI_HALF_SIZE, help="Auto ROI half-width (pixels)")
    parser.add_argument("--no-delay", action="store_true", help="Fix start delay t0=0")
    parser.add_argument("--out-dir", help="Custom output directory")
    parser.add_argument("--no-show", action="store_true", help="Save outputs silently without displaying GUI windows")
    args = parser.parse_args(argv)

    res = analyze_folder(
        args.dir,
        dt_seconds=args.dt,
        fit_mode=args.mode,
        signal_metric=args.metric,
        allow_delay_t0=not args.no_delay,
        roi_half_size=args.roi_half,
        out_dir=args.out_dir,
        show_plot=not args.no_show,
    )
    fi = res["fit_info"]
    if fi.get("success"):
        print(f"Fit succeeded: {fi['formula_text']}")
    elif fi.get("mode") == "none":
        print(f"Trend statistics: mean={fi['mean']:.3e}, std={fi['std']:.3e}, CV={fi['cv']:.2%}")
    else:
        print(f"Fit failed: {fi.get('error', 'unknown')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] if len(sys.argv) > 1 else None))
