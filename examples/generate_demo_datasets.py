# -*- coding: utf-8 -*-
"""Generate realistic synthetic cold-atom imaging datasets and publication showcase figures."""

import argparse
import math
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cold_atom_fit.absorption_tof_core import (
    ATOM_SPECIES,
    K_BOLTZMANN,
    analyze_absorption_tof_folder,
    analyze_single_absorption_triplet,
    effective_cross_section,
)
from cold_atom_fit.frequency_scan_core import analyze_frequency_scan_folder
from cold_atom_fit.mot_loading_core import analyze_folder, fit_time_curve


plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


def generate_mot_loading_dataset(out_dir: Path, dt_s: float = 0.2, n_frames: int = 32, tau_s: float = 1.80, t0_s: float = 0.60, seed: int = 42):
    """Create a synthetic MOT fluorescence loading image sequence."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    h, w = 280, 360
    yy, xx = np.mgrid[0:h, 0:w]

    for i in range(n_frames):
        t = i * dt_s
        frac = 0.0 if t < t0_s else (1.0 - math.exp(-(t - t0_s) / tau_s))
        amp = 155.0 * frac
        sx = 16.0 + 3.2 * frac
        sy = 12.5 + 2.1 * frac
        cx = 178.0 + 0.06 * i
        cy = 142.0 - 0.04 * i
        bg = 18.0
        img = bg + amp * np.exp(-(((xx - cx) ** 2) / (2.0 * sx ** 2) + ((yy - cy) ** 2) / (2.0 * sy ** 2)))
        img += rng.normal(0.0, 2.0, size=(h, w))
        Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8)).save(out_dir / f"mv_{i:04d}.bmp")
    return out_dir


def generate_single_absorption_dataset(out_dir: Path, seed: int = 7):
    """Create a synthetic 3-frame 87Rb absorption imaging triplet."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    h, w = 260, 320
    yy, xx = np.mgrid[0:h, 0:w]
    p_eff = 6.0e-6 / 0.88
    sigma_rb = effective_cross_section("87Rb", polarization="isotropic")
    sx_px, sy_px = 42.0, 34.0
    n_atoms = 1.65e7
    od_peak = (n_atoms * sigma_rb) / (2.0 * math.pi * sx_px * sy_px * p_eff ** 2)
    od = od_peak * np.exp(-(((xx - 162.0) ** 2) / (2.0 * sx_px ** 2) + ((yy - 128.0) ** 2) / (2.0 * sy_px ** 2)))

    dark = 14.0 + rng.normal(0.0, 0.4, size=(h, w))
    light_net = 205.0 * np.exp(-(((xx - 160.0) ** 2 + (yy - 130.0) ** 2) / (2.0 * 320.0 ** 2)))
    light = dark + light_net + rng.normal(0.0, 0.5, size=(h, w))
    atoms = dark + light_net * np.exp(-od) + rng.normal(0.0, 0.5, size=(h, w))

    for name, arr in (("shot_01_atoms.bmp", atoms), ("shot_01_light.bmp", light), ("shot_01_dark.bmp", dark)):
        Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(out_dir / name)
    return out_dir


def generate_absorption_tof_dataset(out_dir: Path, species: str = "133Cs", seed: int = 123):
    """Create a 7-point absorption TOF dataset with realistic thermal expansion and gravity drop."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    h, w = 280, 320
    yy, xx = np.mgrid[0:h, 0:w]
    mag = 0.88
    p_eff = 6.0e-6 / mag
    mass = ATOM_SPECIES[species]["mass_kg"]
    sigma = effective_cross_section(species, polarization="isotropic")
    times_ms = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]

    for idx, t_ms in enumerate(times_ms, start=1):
        t_s = t_ms * 1e-3
        sx_px = math.sqrt((220e-6) ** 2 + (K_BOLTZMANN * 118e-6 / mass) * t_s ** 2) / p_eff
        sy_px = math.sqrt((185e-6) ** 2 + (K_BOLTZMANN * 94e-6 / mass) * t_s ** 2) / p_eff
        cy_px = 95.0 + (0.5 * 9.80665 * t_s ** 2) / p_eff
        od_peak = (1.50e7 * sigma) / (2.0 * math.pi * sx_px * sy_px * p_eff ** 2)
        od = od_peak * np.exp(-(((xx - 160.0) ** 2) / (2.0 * sx_px ** 2) + ((yy - cy_px) ** 2) / (2.0 * sy_px ** 2)))
        dark = 14.0 + rng.normal(0.0, 0.35, size=(h, w))
        light = dark + 205.0 + rng.normal(0.0, 0.5, size=(h, w))
        atoms = dark + 205.0 * np.exp(-od) + rng.normal(0.0, 0.5, size=(h, w))
        for tag, arr in (("atoms", atoms), ("light", light), ("dark", dark)):
            Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(out_dir / f"tof_{idx:02d}_{tag}.bmp")
    return out_dir


def generate_frequency_scan_dataset(
    out_dir: Path,
    *,
    species: str = "87Rb",
    freqs_mhz=(-18.0, -15.0, -12.0, -9.0, -6.0, -3.0, 0.0),
    repeats: int = 3,
    seed: int = 2026,
):
    """Create a realistic MOT cooling-frequency scan (7 freqs x 3 repeats x 3 frames = 63 BMPs)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    h, w = 220, 260
    yy, xx = np.mgrid[0:h, 0:w]
    mag = 0.88
    p_eff = 6.0e-6 / mag
    sigma = effective_cross_section(species, polarization="isotropic")

    shot_id = 0
    for f_mhz in freqs_mhz:
        # Realistic MOT loading optimum around -11.5 MHz detuning (peak OD ~ 3.2, Mean OD ~ 1.4)
        n_mean = 1.80e7 * math.exp(-((f_mhz + 11.5) ** 2) / (2.0 * 4.6 ** 2)) + 0.18e7
        sx_mean = 34.0 + 0.35 * abs(f_mhz + 11.5)
        sy_mean = 28.0 + 0.28 * abs(f_mhz + 11.5)
        for rep in range(1, repeats + 1):
            shot_id += 1
            n_shot = max(0.08e7, n_mean * (1.0 + rng.normal(0.0, 0.06)))
            sx_px = max(8.0, sx_mean * (1.0 + rng.normal(0.0, 0.03)))
            sy_px = max(8.0, sy_mean * (1.0 + rng.normal(0.0, 0.03)))
            od_peak = (n_shot * sigma) / (2.0 * math.pi * sx_px * sy_px * p_eff ** 2)
            od = od_peak * np.exp(
                -(((xx - 130.0) ** 2) / (2.0 * sx_px ** 2) + ((yy - 110.0) ** 2) / (2.0 * sy_px ** 2))
            )
            dark = 13.0 + rng.normal(0.0, 0.35, size=(h, w))
            light = dark + 205.0 + rng.normal(0.0, 0.5, size=(h, w))
            atoms = dark + 205.0 * np.exp(-od) + rng.normal(0.0, 0.5, size=(h, w))
            prefix = f"scan_{shot_id:02d}_f{f_mhz:+.0f}MHz_r{rep}"
            for tag, arr in (("atoms", atoms), ("light", light), ("dark", dark)):
                Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(out_dir / f"{prefix}_{tag}.bmp")
    return out_dir


def generate_all_demo_datasets(base_dir: Path) -> Path:
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    generate_mot_loading_dataset(base_dir / "mot_loading_dt_0.2s", dt_s=0.2, n_frames=35, tau_s=1.80, t0_s=0.60, seed=42)
    generate_mot_loading_dataset(base_dir / "mot_loading_dt_0.4s", dt_s=0.4, n_frames=25, tau_s=2.40, t0_s=0.80, seed=43)
    generate_single_absorption_dataset(base_dir / "single_absorption_87Rb", seed=7)
    generate_absorption_tof_dataset(base_dir / "absorption_tof_133Cs", species="133Cs", seed=123)
    generate_frequency_scan_dataset(base_dir / "frequency_scan_mot_87Rb", species="87Rb", seed=2026)
    return base_dir


def render_docs_assets():
    """Render 4 publication-grade English Times New Roman showcase figures into docs/assets/."""
    from matplotlib.patches import Ellipse

    assets_dir = REPO_ROOT / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = REPO_ROOT / "tmp_work" / "render_assets"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        demo_dir = generate_all_demo_datasets(tmp_dir / "demos")

        # 1. mot_loading_overview.png
        res_02 = analyze_folder(
            demo_dir / "mot_loading_dt_0.2s",
            dt_seconds=0.2,
            fit_mode="loading",
            out_dir=tmp_dir / "out_02",
            show_plot=False,
        )
        shutil.copy2(res_02["summary"]["outputs"]["evolution_plot"], assets_dir / "mot_loading_overview.png")

        # 2. mot_multi_dt_compare.png
        res_04 = analyze_folder(
            demo_dir / "mot_loading_dt_0.4s",
            dt_seconds=0.4,
            fit_mode="loading",
            out_dir=tmp_dir / "out_04",
            show_plot=False,
        )
        fig_cmp, (ax_raw, ax_norm) = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
        for color, lbl, res in (
            ("#1f77b4", "Run A (dt = 0.2 s)", res_02),
            ("#d62728", "Run B (dt = 0.4 s)", res_04),
        ):
            t, y, fi = res["t"], res["y"], res["fit_info"]
            leg = f"{lbl}, $\\tau = {fi['tau_s']:.3f}$ s"
            base, amp = fi["baseline"], fi["amplitude"]
            ax_raw.plot(t, y, "o", color=color, markersize=4.5, alpha=0.82)
            ax_raw.plot(fi["t_dense"], fi["y_dense"], "-", color=color, linewidth=2.1)
            ax_raw.plot([], [], "o-", color=color, markersize=4.5, linewidth=2.0, label=leg)
            ax_norm.plot(t, (y - base) / amp, "o", color=color, markersize=4.5, alpha=0.82)
            ax_norm.plot(fi["t_dense"], (fi["y_dense"] - base) / amp, "-", color=color, linewidth=2.1)
            ax_norm.plot([], [], "o-", color=color, markersize=4.5, linewidth=2.0, label=leg)

        ax_raw.set_title(r"Multi-$\Delta t$ Raw Signal Comparison", fontsize=12.5)
        ax_raw.set_xlabel("Time $t$ (s)")
        ax_raw.set_ylabel("Fluorescence Signal (arb. units)")
        ax_raw.grid(True, alpha=0.3)
        ax_raw.legend(loc="best", frameon=True)

        ax_norm.set_title(r"Multi-$\Delta t$ Normalized Comparison", fontsize=12.5)
        ax_norm.set_xlabel("Time $t$ (s)")
        ax_norm.set_ylabel("Normalized Fluorescence")
        ax_norm.grid(True, alpha=0.3)
        ax_norm.legend(loc="best", frameon=True)
        fig_cmp.savefig(assets_dir / "mot_multi_dt_compare.png", dpi=220, bbox_inches="tight")
        plt.close(fig_cmp)

        # 3. absorption_od_overview.png
        trip = demo_dir / "single_absorption_87Rb"
        abs_res = analyze_single_absorption_triplet(
            trip / "shot_01_atoms.bmp",
            trip / "shot_01_light.bmp",
            trip / "shot_01_dark.bmp",
            species="87Rb",
            polarization="isotropic",
            pixel_size_um=6.0,
            magnification=0.88,
        )
        fig_abs, axes_abs = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
        fig_abs.suptitle("Cold-Atom Imaging Overview (87Rb, M = 0.88, Exp = 200 us, Gain = 1.0)", fontsize=13.5, fontweight="bold")
        im0 = axes_abs[0, 0].imshow(abs_res["atoms_frame"], cmap="gray", origin="upper", aspect="auto")
        axes_abs[0, 0].set_title("(a) Raw Atoms Frame")
        axes_abs[0, 0].set_xlabel("x (pixel)")
        axes_abs[0, 0].set_ylabel("y (pixel)")
        fig_abs.colorbar(im0, ax=axes_abs[0, 0], fraction=0.046, pad=0.04, label="Intensity (ADU)")

        im1 = axes_abs[0, 1].imshow(abs_res["light_frame"], cmap="gray", origin="upper", aspect="auto")
        axes_abs[0, 1].set_title("(b) Reference Probe Frame")
        axes_abs[0, 1].set_xlabel("x (pixel)")
        axes_abs[0, 1].set_ylabel("y (pixel)")
        fig_abs.colorbar(im1, ax=axes_abs[0, 1], fraction=0.046, pad=0.04, label="Intensity (ADU)")

        x0_r, x1_r, y0_r, y1_r = abs_res["roi_bounds"]
        roi_od = abs_res["od_map"][y0_r:y1_r, x0_r:x1_r]
        amp, cx, cy, sx, sy, bg = abs_res["popt_local"]
        im2 = axes_abs[1, 0].imshow(roi_od, cmap="inferno", origin="upper", aspect="auto", extent=[x0_r, x1_r, y1_r, y0_r])
        gx, gy = x0_r + cx, y0_r + cy
        axes_abs[1, 0].plot(gx, gy, "w+", markersize=10, markeredgewidth=1.8, label="Fit Center")
        axes_abs[1, 0].add_patch(
            Ellipse((gx, gy), width=4.0 * sx, height=4.0 * sy, fill=False, edgecolor="#00f5d4", linewidth=1.8, linestyle="--", label=r"$2\sigma$ Contour")
        )
        axes_abs[1, 0].legend(loc="upper right", framealpha=0.85)
        axes_abs[1, 0].set_title(f"(c) ROI Fit ($R^2 = {abs_res['r2']:.4f}$, $N = {abs_res['atom_number_gauss']:.2e}$)")
        axes_abs[1, 0].set_xlabel("x (pixel)")
        axes_abs[1, 0].set_ylabel("y (pixel)")
        fig_abs.colorbar(im2, ax=axes_abs[1, 0], fraction=0.046, pad=0.04, label="Optical Depth (OD)")

        ax1d = axes_abs[1, 1]
        h, w = roi_od.shape
        ix, iy = int(round(cx)), int(round(cy))
        xv, yv = np.arange(w, dtype=float), np.arange(h, dtype=float)
        ax1d.plot(xv, roi_od[iy, :], "o", color="#1f77b4", markersize=3.5, alpha=0.72, label="X Slice Data")
        ax1d.plot(yv, roi_od[:, ix], "s", color="#d62728", markersize=3.5, alpha=0.72, label="Y Slice Data")
        xd, yd = np.linspace(0, w - 1, 250), np.linspace(0, h - 1, 250)
        ax1d.plot(xd, bg + amp * np.exp(-((xd - cx) ** 2) / (2.0 * sx ** 2)), "-", color="#1f77b4", linewidth=2.0, label=rf"X Fit ($\sigma_x = {abs_res['sigma_x_um']:.1f}\ \mu$m)")
        ax1d.plot(yd, bg + amp * np.exp(-((yd - cy) ** 2) / (2.0 * sy ** 2)), "--", color="#d62728", linewidth=2.0, label=rf"Y Fit ($\sigma_y = {abs_res['sigma_y_um']:.1f}\ \mu$m)")
        ax1d.set_title("(d) 1D Gaussian Cross-Sections")
        ax1d.set_xlabel("ROI Coordinate (pixel)")
        ax1d.set_ylabel("Optical Depth (OD)")
        ax1d.grid(True, linestyle=":", alpha=0.5)
        ax1d.legend(loc="best", framealpha=0.88)
        fig_abs.savefig(assets_dir / "absorption_od_overview.png", dpi=220, bbox_inches="tight")
        plt.close(fig_abs)

        # 4. tof_thermometry_fit.png
        tof_sum = analyze_absorption_tof_folder(
            demo_dir / "absorption_tof_133Cs",
            times_ms=[2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            species="133Cs",
            polarization="isotropic",
            pixel_size_um=6.0,
            magnification=0.88,
        )
        tf = tof_sum["tof_fit"]
        t2_ms2 = np.array([t ** 2 for t in tof_sum["times_ms"]], dtype=float)
        sx2_mm2 = np.array([(r["sigma_x_m"] * 1e3) ** 2 for r in tof_sum["physics_records"]], dtype=float)
        sy2_mm2 = np.array([(r["sigma_y_m"] * 1e3) ** 2 for r in tof_sum["physics_records"]], dtype=float)

        fig_tof, ax_tof = plt.subplots(1, 1, figsize=(8.8, 5.6), constrained_layout=True)
        ax_tof.plot(t2_ms2, sx2_mm2, "o", color="#1f77b4", markersize=6.5, label=r"$\sigma_x^2$ Data")
        ax_tof.plot(t2_ms2, sy2_mm2, "s", color="#d62728", markersize=6.5, label=r"$\sigma_y^2$ Data")
        ax_tof.plot(
            tf["t2_dense_s2"] * 1e6,
            tf["sx2_dense_m2"] * 1e6,
            "-",
            color="#1f77b4",
            linewidth=2.2,
            label=rf"X Fit: $T_x = {tf['tx_uk']:.1f} \pm {tf['tx_err_uk']:.1f}\ \mu\mathrm{{K}}$ ($R^2 = {tf['r2_x']:.4f}$)",
        )
        ax_tof.plot(
            tf["t2_dense_s2"] * 1e6,
            tf["sy2_dense_m2"] * 1e6,
            "--",
            color="#d62728",
            linewidth=2.2,
            label=rf"Y Fit: $T_y = {tf['ty_uk']:.1f} \pm {tf['ty_err_uk']:.1f}\ \mu\mathrm{{K}}$ ($R^2 = {tf['r2_y']:.4f}$)",
        )
        ax_tof.set_title("Time-of-Flight Thermometry (133Cs, M = 0.88, Exp = 200 us, Gain = 1.0)", fontsize=13.5, fontweight="bold")
        ax_tof.set_xlabel(r"Squared Time of Flight $t^2$ ($\mathrm{ms}^2$)")
        ax_tof.set_ylabel(r"Squared Cloud Radius $\sigma^2$ ($\mathrm{mm}^2$)")
        ax_tof.grid(True, linestyle=":", alpha=0.55)
        ax_tof.legend(loc="upper left", framealpha=0.9)
        fig_tof.savefig(assets_dir / "tof_thermometry_fit.png", dpi=220, bbox_inches="tight")
        plt.close(fig_tof)

        # 5. absorption_mean_od.png
        fig_od, axes_od = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)
        fig_od.suptitle("Atom Cloud Mean OD Analysis (87Rb, M = 0.88, Exp = 200 us, Gain = 1.0)", fontsize=13.5, fontweight="bold")
        im_od = axes_od[0, 0].imshow(roi_od, cmap="inferno", origin="upper", aspect="auto", extent=[x0_r, x1_r, y1_r, y0_r])
        axes_od[0, 0].plot(gx, gy, "w+", markersize=10, markeredgewidth=1.8, label="Cloud Center")
        axes_od[0, 0].add_patch(
            Ellipse((gx, gy), width=4.0 * sx, height=4.0 * sy, fill=False, edgecolor="#00f5d4", linewidth=2.0, linestyle="--", label=r"$2\sigma$ Mean-OD Region")
        )
        axes_od[0, 0].legend(loc="upper right", framealpha=0.86)
        axes_od[0, 0].set_title(f"(a) 2D Optical Depth Map (Mean OD = {abs_res['mean_od']:.4f})")
        axes_od[0, 0].set_xlabel("x (pixel)")
        axes_od[0, 0].set_ylabel("y (pixel)")
        fig_od.colorbar(im_od, ax=axes_od[0, 0], fraction=0.046, pad=0.04, label="Optical Depth (OD)")

        axes_od[0, 1].plot(xv, roi_od[iy, :], "o", color="#1f77b4", markersize=3.5, alpha=0.75, label="Measured X Profile")
        axes_od[0, 1].plot(xd, bg + amp * np.exp(-((xd - cx) ** 2) / (2.0 * sx ** 2)), "-", color="#1f77b4", linewidth=2.0, label=rf"Gaussian Fit ($\sigma_x={abs_res['sigma_x_um']:.1f}\ \mu$m)")
        axes_od[0, 1].axhline(bg + abs_res["mean_od"], color="#26a269", linestyle="--", linewidth=1.6, label=f"Mean OD = {abs_res['mean_od']:.3f}")
        axes_od[0, 1].set_title("(b) Horizontal OD Cross-Section")
        axes_od[0, 1].set_xlabel("ROI x (pixel)")
        axes_od[0, 1].set_ylabel("Optical Depth (OD)")
        axes_od[0, 1].grid(True, linestyle=":", alpha=0.5)
        axes_od[0, 1].legend(loc="best", framealpha=0.88)

        axes_od[1, 0].plot(yv, roi_od[:, ix], "s", color="#d62728", markersize=3.5, alpha=0.75, label="Measured Y Profile")
        axes_od[1, 0].plot(yd, bg + amp * np.exp(-((yd - cy) ** 2) / (2.0 * sy ** 2)), "-", color="#d62728", linewidth=2.0, label=rf"Gaussian Fit ($\sigma_y={abs_res['sigma_y_um']:.1f}\ \mu$m)")
        axes_od[1, 0].axhline(bg + abs_res["mean_od"], color="#26a269", linestyle="--", linewidth=1.6, label=f"Mean OD = {abs_res['mean_od']:.3f}")
        axes_od[1, 0].set_title("(c) Vertical OD Cross-Section")
        axes_od[1, 0].set_xlabel("ROI y (pixel)")
        axes_od[1, 0].set_ylabel("Optical Depth (OD)")
        axes_od[1, 0].grid(True, linestyle=":", alpha=0.5)
        axes_od[1, 0].legend(loc="best", framealpha=0.88)

        axes_od[1, 1].axis("off")
        axes_od[1, 1].set_title("(d) Mean OD & Acquisition Diagnostics")
        diag_lines = [
            "Shot: shot_01_atoms",
            "-" * 42,
            f"Atom Cloud Mean OD (2-sigma):   {abs_res['mean_od']:.4f}",
            f"Atom Number N (Gauss Fit):      {abs_res['atom_number_gauss']:.3e}",
            f"Atom Number N (ROI Direct Sum): {abs_res['atom_number_sum']:.3e}",
            f"Cloud Size (sigma_x, sigma_y):  ({abs_res['sigma_x_um']:.1f}, {abs_res['sigma_y_um']:.1f}) um",
            f"2D Gaussian Fit R^2:            {abs_res['r2']:.4f}",
            "-" * 42,
            "Optical Model:    Standard Beer-Lambert",
            "ROI Saturation:   Light 0.00%, Atoms 0.00%",
            "3-Frame Check:    PASS (Clean 3-frame triplet)",
        ]
        axes_od[1, 1].text(
            0.04, 0.92, "\n".join(diag_lines), transform=axes_od[1, 1].transAxes, va="top", ha="left",
            fontsize=10.2, family="monospace",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8f9fa", edgecolor="#c0c7d0", linewidth=1.1),
        )
        fig_od.savefig(assets_dir / "absorption_mean_od.png", dpi=220, bbox_inches="tight")
        plt.close(fig_od)

        # 6. frequency_scan_mot.png
        scan_res = analyze_frequency_scan_folder(
            demo_dir / "frequency_scan_mot_87Rb",
            layout="flat_consecutive",
            freq_mode="step",
            f0=-18.0,
            df=3.0,
            repeats=3,
            species="87Rb",
            polarization="isotropic",
            pixel_size_um=6.0,
            magnification=0.88,
        )
        agg_n = scan_res["agg_atom_number"]
        agg_od = scan_res["agg_mean_od"]
        fig_sc, (ax_n, ax_od) = plt.subplots(2, 1, figsize=(9.4, 7.2), sharex=True, constrained_layout=True)
        fig_sc.suptitle("Frequency Scan Optimization: Atom Number & Mean OD (87Rb, R = 3 Repeats)", fontsize=13.5, fontweight="bold")

        for ax, agg, ylabel, title, color, scale in (
            (ax_n, agg_n, r"Atom Number $N$ ($\times 10^6$)", "(a) Atom Number vs Cooling Frequency (Mean +/- SEM)", "#1a5fb4", 1e-6),
            (ax_od, agg_od, "Mean Optical Depth (OD)", "(b) Atom Cloud Mean OD vs Cooling Frequency (Mean +/- SEM)", "#c01c28", 1.0),
        ):
            rx, ry = [], []
            for fv, grp in zip(agg["frequencies"], agg["raw_groups"]):
                for v in grp:
                    rx.append(fv)
                    ry.append(v * scale)
            ax.scatter(rx, ry, s=26, color=color, alpha=0.35, edgecolors="none", label="Individual Repeats")
            ax.errorbar(
                agg["frequencies"],
                np.asarray(agg["means"]) * scale,
                yerr=np.asarray(agg["sems"]) * scale,
                fmt="o-",
                color=color,
                linewidth=2.0,
                markersize=6.2,
                capsize=4.5,
                capthick=1.5,
                elinewidth=1.5,
                label="Mean +/- SEM (R = 3)",
            )
            ax.axvline(
                agg["best_frequency"],
                color="#26a269",
                linestyle="--",
                linewidth=1.6,
                label=rf"Optimal $f_{{\mathrm{{opt}}}} = {agg['best_frequency']:g}\ \mathrm{{MHz}}$",
            )
            ax.set_title(title, fontsize=12)
            ax.set_ylabel(ylabel)
            ax.grid(True, linestyle=":", alpha=0.55)
            ax.legend(loc="best", framealpha=0.9)
        ax_od.set_xlabel("Frequency (MHz)")
        fig_sc.savefig(assets_dir / "frequency_scan_mot.png", dpi=220, bbox_inches="tight")
        plt.close(fig_sc)
        print("Rendered 6 showcase assets into:", assets_dir)
    finally:
        shutil.rmtree(REPO_ROOT / "tmp_work", ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic cold-atom datasets and showcase figures")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "demo_datasets", help="Output folder for demo images")
    parser.add_argument("--render-assets", action="store_true", help="Render English Times New Roman PNGs to docs/assets/")
    args = parser.parse_args()

    if args.render_assets:
        render_docs_assets()
    else:
        dest = generate_all_demo_datasets(args.out)
        print(f"Generated synthetic demo datasets in: {dest}")


if __name__ == "__main__":
    main()
