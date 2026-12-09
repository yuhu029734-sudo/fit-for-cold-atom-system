"""Unit and headless GUI tests for Absorption Imaging & TOF Thermometry module."""

import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest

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
    analyze_single_frame_tof_folder,
    effective_cross_section,
    evaluate_records_physics,
    fit_tof_expansion,
    group_absorption_triplets,
    parse_tof_times_ms,
)
from cold_atom_fit.absorption_tof_ui import AbsorptionTofAnalyzerApp


TMP_BASE = REPO_ROOT / "tmp_work"


class AbsorptionAndTofPhysicsTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(TMP_BASE, ignore_errors=True))

    def test_atom_species_cross_sections_and_detuning_correction(self):
        sigma_rb_iso = effective_cross_section("87Rb", polarization="isotropic", detuning_mhz=0.0, saturation_s0=0.0)
        self.assertAlmostEqual(sigma_rb_iso, 1.356e-13, delta=0.015e-13)

        lam_rb = ATOM_SPECIES["87Rb"]["wavelength_m"]
        sigma_rb_cyc = effective_cross_section("87Rb", polarization="cycling")
        np.testing.assert_allclose(sigma_rb_cyc, 3.0 * lam_rb ** 2 / (2.0 * math.pi), rtol=1e-3)

        lam_cs = ATOM_SPECIES["133Cs"]["wavelength_m"]
        sigma_cs_cyc = effective_cross_section("133Cs", polarization="cycling")
        np.testing.assert_allclose(sigma_cs_cyc, 3.0 * lam_cs ** 2 / (2.0 * math.pi), rtol=1e-3)

        gamma_mhz_rb = ATOM_SPECIES["87Rb"]["gamma_mhz"]
        sigma_detuned = effective_cross_section(
            "87Rb", polarization="cycling", detuning_mhz=0.5 * gamma_mhz_rb, saturation_s0=1.0
        )
        np.testing.assert_allclose(sigma_detuned, sigma_rb_cyc / 3.0, rtol=1e-5)

    def test_single_triplet_absorption_recovers_true_atom_number_and_peak_od(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            folder = Path(td)
            h, w = 300, 400
            yy, xx = np.mgrid[0:h, 0:w]
            pixel_um, mag = 6.0, 0.88
            p_eff = (pixel_um * 1e-6) / mag
            sigma_eff = effective_cross_section("87Rb", polarization="isotropic")

            n_true = 1.60e7
            sx_px_true, sy_px_true = 62.0, 48.0
            od_peak_true = n_true * sigma_eff / (2.0 * math.pi * sx_px_true * sy_px_true * p_eff ** 2)
            od_true = od_peak_true * np.exp(
                -((xx - 195.0) ** 2 / (2.0 * sx_px_true ** 2) + (yy - 148.0) ** 2 / (2.0 * sy_px_true ** 2))
            )
            dark = np.full((h, w), 14.0)
            light_net = 205.0 * np.exp(-((xx - 200.0) ** 2 + (yy - 150.0) ** 2) / (2.0 * 350.0 ** 2))
            light = dark + light_net
            atoms = dark + light_net * np.exp(-od_true)

            for name, img in (("shot_atoms.bmp", atoms), ("shot_light.bmp", light), ("shot_dark.bmp", dark)):
                u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
                Image.fromarray(np.stack([u8, u8, u8], axis=-1)).save(folder / name)

            res = analyze_single_absorption_triplet(
                folder / "shot_atoms.bmp",
                folder / "shot_light.bmp",
                folder / "shot_dark.bmp",
                species="87Rb",
                polarization="isotropic",
                pixel_size_um=pixel_um,
                magnification=mag,
            )
            self.assertAlmostEqual(res["peak_od_fit"], od_peak_true, delta=0.03)
            self.assertAlmostEqual(res["atom_number_gauss"] / n_true, 1.0, delta=0.025)
            self.assertFalse(res["saturated_warning"])

            Image.fromarray(np.full((h, w), 255, dtype=np.uint8)).save(folder / "shot_light_sat.bmp")
            res_sat = analyze_single_absorption_triplet(
                folder / "shot_atoms.bmp",
                folder / "shot_light_sat.bmp",
                folder / "shot_dark.bmp",
                species="87Rb",
                pixel_size_um=pixel_um,
                magnification=mag,
            )
            self.assertTrue(res_sat["saturated_warning"])

    def test_absorption_tof_folder_pairing_and_temperature_recovery_for_cs(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            folder = Path(td)
            rng = np.random.default_rng(123)
            h, w = 320, 360
            yy, xx = np.mgrid[0:h, 0:w]
            pixel_um, mag = 6.0, 0.50
            p_eff = (pixel_um * 1e-6) / mag
            mass_cs = ATOM_SPECIES["133Cs"]["mass_kg"]
            sigma_cs = effective_cross_section("133Cs", polarization="isotropic")

            tx_true_uk, ty_true_uk = 135.0, 92.0
            sx0_m, sy0_m = 180e-6, 150e-6
            n_true = 1.2e7
            times_ms = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]

            for idx, t_ms in enumerate(times_ms, start=1):
                t_s = t_ms * 1e-3
                sx_px = math.sqrt(sx0_m ** 2 + (K_BOLTZMANN * (tx_true_uk * 1e-6) / mass_cs) * t_s ** 2) / p_eff
                sy_px = math.sqrt(sy0_m ** 2 + (K_BOLTZMANN * (ty_true_uk * 1e-6) / mass_cs) * t_s ** 2) / p_eff
                cy_px = 110.0 + (0.5 * 9.80665 * t_s ** 2) / p_eff
                od_peak = n_true * sigma_cs / (2.0 * math.pi * sx_px * sy_px * p_eff ** 2)
                od = od_peak * np.exp(-((xx - 180.0) ** 2 / (2.0 * sx_px ** 2) + (yy - cy_px) ** 2 / (2.0 * sy_px ** 2)))
                dark = 12.0 + rng.normal(0.0, 0.35, size=(h, w))
                light = dark + 210.0 + rng.normal(0.0, 0.5, size=(h, w))
                atoms = dark + 210.0 * np.exp(-od) + rng.normal(0.0, 0.5, size=(h, w))
                for tag, arr in (("atoms", atoms), ("light", light), ("dark", dark)):
                    Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(folder / f"tof_{idx:02d}_{tag}.bmp")

            self.assertEqual(len(group_absorption_triplets(folder)), 7)
            summary = analyze_absorption_tof_folder(
                folder, times_ms=times_ms, species="133Cs", polarization="isotropic", pixel_size_um=pixel_um, magnification=mag
            )
            tf = summary["tof_fit"]
            self.assertAlmostEqual(tf["tx_uk"], tx_true_uk, delta=3.5)
            self.assertAlmostEqual(tf["ty_uk"], ty_true_uk, delta=3.5)
            self.assertAlmostEqual(tf["gravity_magnification"], mag, delta=0.025)

            rescaled = evaluate_records_physics(
                summary["pixel_records"], species="133Cs", polarization="isotropic", pixel_size_um=pixel_um, magnification=1.00
            )
            tof_rescaled = fit_tof_expansion(rescaled, times_ms, species="133Cs", pixel_size_um=pixel_um)
            self.assertAlmostEqual(tf["tx_uk"] / tof_rescaled["tx_uk"], 4.0, delta=1e-4)

    def test_single_frame_tof_custom_times_and_outlier_exclusion(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            folder = Path(td)
            times_ms = parse_tof_times_ms(mode="custom", custom_text="1.5, 3.0, 5.0, 8.0, 11.0, 14.0", count=6)
            h, w = 240, 260
            yy, xx = np.mgrid[0:h, 0:w]
            pixel_um, mag = 6.0, 0.42
            p_eff = (pixel_um * 1e-6) / mag
            mass_rb = ATOM_SPECIES["87Rb"]["mass_kg"]
            t_true_uk = 113.0

            for idx, t_ms in enumerate(times_ms):
                t_s = t_ms * 1e-3
                s_px = math.sqrt((160e-6) ** 2 + (K_BOLTZMANN * (t_true_uk * 1e-6) / mass_rb) * t_s ** 2) / p_eff
                if idx == 2:
                    s_px *= 2.4
                amp = 180.0 * (12.0 / s_px)
                img = 15.0 + amp * np.exp(-((xx - 130.0) ** 2 + (yy - 120.0) ** 2) / (2.0 * s_px ** 2))
                Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8)).save(folder / f"fluo_{idx:02d}.png")

            summary = analyze_single_frame_tof_folder(
                folder, times_ms=times_ms, species="87Rb", pixel_size_um=pixel_um, magnification=mag, excluded_indices={2}
            )
            self.assertAlmostEqual(summary["tof_fit"]["tx_uk"], t_true_uk, delta=2.5)
            self.assertAlmostEqual(summary["tof_fit"]["ty_uk"], t_true_uk, delta=2.5)

    def test_mean_od_invariance_modified_beer_lambert_and_progressive_callback(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            folder = Path(td)
            h, w = 260, 320
            yy, xx = np.mgrid[0:h, 0:w]
            od_peak_true = 1.40
            sx, sy = 22.0, 18.0
            od_true = od_peak_true * np.exp(-((xx - 160.0) ** 2 / (2.0 * sx ** 2) + (yy - 130.0) ** 2 / (2.0 * sy ** 2)))
            dark = np.full((h, w), 10.0)
            light = dark + 190.0
            atoms = dark + 190.0 * np.exp(-od_true)

            for tag, arr in (("atoms", atoms), ("light", light), ("dark", dark)):
                Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(folder / f"s01_{tag}.bmp")
                Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(folder / f"s02_{tag}.bmp")

            res_small = analyze_single_absorption_triplet(
                folder / "s01_atoms.bmp",
                folder / "s01_light.bmp",
                folder / "s01_dark.bmp",
                roi_half_size=70,
            )
            res_large = analyze_single_absorption_triplet(
                folder / "s01_atoms.bmp",
                folder / "s01_light.bmp",
                folder / "s01_dark.bmp",
                roi_half_size=120,
            )
            expected_mean_od = od_peak_true * (1.0 - math.exp(-2.0)) / 2.0
            self.assertAlmostEqual(res_small["mean_od"], expected_mean_od, delta=0.04)
            self.assertAlmostEqual(res_small["mean_od"], res_large["mean_od"], delta=0.02)
            self.assertEqual(res_small["triplet_warnings"], [])

            res_mod = analyze_single_absorption_triplet(
                folder / "s01_atoms.bmp",
                folder / "s01_light.bmp",
                folder / "s01_dark.bmp",
                i_sat_counts=400.0,
            )
            self.assertGreater(res_mod["mean_od"], res_small["mean_od"] + 0.05)

            streamed = []
            analyze_absorption_tof_folder(
                folder,
                times_ms=[2.0, 4.0],
                on_record=lambda idx, total, rec, _smap, _frames: streamed.append((idx, total, rec["mean_od"])),
            )
            self.assertEqual(len(streamed), 2)
            self.assertEqual([s[0] for s in streamed], [0, 1])


class AbsorptionTofUiTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(TMP_BASE, ignore_errors=True))

    def test_gui_default_english_live_toggle_rescaling_and_all_5_views(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            base = Path(td)
            tof_dir = base / "tof_shots"
            out_dir = base / "exports"
            tof_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)

            h, w = 240, 300
            yy, xx = np.mgrid[0:h, 0:w]
            pixel_um, mag = 6.0, 0.88
            p_eff = (pixel_um * 1e-6) / mag
            mass_rb = ATOM_SPECIES["87Rb"]["mass_kg"]
            sigma_rb = effective_cross_section("87Rb", polarization="isotropic")

            for idx, t_ms in enumerate((2.0, 4.0, 6.0, 8.0, 10.0), start=1):
                t_s = t_ms * 1e-3
                sx_px = math.sqrt((220e-6) ** 2 + (K_BOLTZMANN * 115e-6 / mass_rb) * t_s ** 2) / p_eff
                sy_px = math.sqrt((190e-6) ** 2 + (K_BOLTZMANN * 95e-6 / mass_rb) * t_s ** 2) / p_eff
                cy_px = 95.0 + (0.5 * 9.80665 * t_s ** 2) / p_eff
                od_peak = (1.4e7 * sigma_rb) / (2.0 * math.pi * sx_px * sy_px * p_eff ** 2)
                od = od_peak * np.exp(-((xx - 150.0) ** 2 / (2.0 * sx_px ** 2) + (yy - cy_px) ** 2 / (2.0 * sy_px ** 2)))
                dark = np.full((h, w), 14.0)
                light = dark + 200.0
                atoms = dark + 200.0 * np.exp(-od)
                for tag, arr in (("atoms", atoms), ("light", light), ("dark", dark)):
                    Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(tof_dir / f"s{idx:02d}_{tag}.bmp")

            app = AbsorptionTofAnalyzerApp(lang="en")
            app.withdraw()
            try:
                self.assertEqual(app._lang, "en")
                app.work_mode_var.set("abs_tof")
                app._on_work_mode_changed()
                app.folder_var.set(str(tof_dir))
                app.mag_var.set("0.88")
                app.t0_ms_var.set("2.0")
                app.dt_ms_var.set("2.0")
                app.start_analysis()

                deadline = time.time() + 25.0
                while app._analyzing and time.time() < deadline:
                    app.update()
                    time.sleep(0.02)
                app.update()
                self.assertFalse(app._analyzing)
                tx_before = app._tof_fit["tx_uk"]
                self.assertAlmostEqual(tx_before, 115.0, delta=3.5)

                # Live language toggle EN -> zh -> EN keeps cached fits and canonical keys
                app.toggle_language()
                self.assertEqual(app._lang, "zh")
                app.toggle_language()
                self.assertEqual(app._lang, "en")
                self.assertEqual(app._pol_key, "isotropic")

                # Instant magnification change 0.88 -> 0.44 quadruples T without reloading files
                app.mag_var.set("0.44")
                app.recompute_physics_only()
                app.update()
                self.assertAlmostEqual(app._tof_fit["tx_uk"] / tx_before, 4.0, delta=1e-3)

                for view_key in ("overview", "od_analysis", "frame_detail", "tof_temp", "tof_atoms", "gravity"):
                    app.view_var.set(view_key)
                    app._refresh_current_view()
                    app.update()
                    out_png = out_dir / f"ui_{view_key}.png"
                    app.fig.savefig(out_png, dpi=150, bbox_inches="tight")
                    self.assertGreater(out_png.stat().st_size, 5000)

                # Verify 3-frame trigger gap warning (30 ms < 50 ms safe minimum)
                app.cam_trig_gap_var.set("30")
                app.recompute_physics_only()
                app.update()
                self.assertIn("30", app.warning_var.get())
                app.cam_trig_gap_var.set("1500")
                app.recompute_physics_only()
                app.update()
                self.assertNotIn("Trigger-interval", app.warning_var.get())

                out_csv = out_dir / "tof_results.csv"
                app._export_csv_to_path(out_csv)
                self.assertGreater(out_csv.stat().st_size, 300)
            finally:
                app.destroy()

    def test_gui_frequency_scan_progressive_errorbars_and_live_monitor(self):
        from examples.generate_demo_datasets import generate_frequency_scan_dataset

        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            base = Path(td)
            scan_dir = generate_frequency_scan_dataset(
                base / "scan_demo",
                freqs_mhz=(-18.0, -15.0, -12.0, -9.0, -6.0),
                repeats=3,
                seed=77,
            )
            live_dir = base / "live_incoming"
            live_dir.mkdir(parents=True)
            out_dir = base / "out_scan"
            out_dir.mkdir(parents=True)

            app = AbsorptionTofAnalyzerApp(lang="en")
            app.withdraw()
            try:
                app.work_mode_var.set("freq_scan")
                app._on_work_mode_changed()
                app.folder_var.set(str(scan_dir))
                app.f0_var.set("-18.0")
                app.df_var.set("3.0")
                app.repeats_var.set("3")
                app.start_analysis()

                deadline = time.time() + 25.0
                while app._analyzing and time.time() < deadline:
                    app.update()
                    time.sleep(0.02)
                app.update()
                self.assertFalse(app._analyzing)
                self.assertEqual(len(app._physics_records), 15)
                self.assertAlmostEqual(app._scan_agg_n["best_frequency"], -12.0, delta=3.1)
                self.assertAlmostEqual(app._scan_agg_od["best_frequency"], -12.0, delta=3.1)

                # Switch error bar SEM -> SD and enable optional Lorentzian fit
                app.errbar_var.set("SD")
                app.lorentz_fit_var.set(True)
                app.recompute_physics_only()
                app.update()
                self.assertTrue(app._scan_lorentz_n.get("success", False))

                # Render both Dual and Single-Y frequency scan views + Mean OD view
                for sy_idx, suffix in ((0, "dual"), (2, "mean_od")):
                    app.scan_y_box.current(sy_idx)
                    app._on_scan_y_selected()
                    app.view_var.set("freq_scan")
                    app._refresh_current_view()
                    app.update()
                    png = out_dir / f"freq_{suffix}.png"
                    app.fig.savefig(png, dpi=140, bbox_inches="tight")
                    self.assertGreater(png.stat().st_size, 5000)

                summary_csv = out_dir / "freq_summary.csv"
                app._export_csv_to_path(summary_csv)
                csv_text = summary_csv.read_text(encoding="utf-8-sig")
                self.assertIn("sem_atom_number", csv_text)
                self.assertIn("sem_mean_od", csv_text)

                # Live Folder Monitor: stream 2 incoming triplets dynamically into live_dir
                app.lorentz_fit_var.set(False)
                app.folder_var.set(str(live_dir))
                app.f0_var.set("-12.0")
                app.df_var.set("2.0")
                app.repeats_var.set("1")
                app.start_live_monitor()
                self.assertTrue(app._live_monitoring)

                # Copy 2 triplets from scan_demo one after another
                src_files = sorted(scan_dir.glob("*.bmp"))
                for f in src_files[:6]:
                    shutil.copy2(f, live_dir / f.name)

                deadline_live = time.time() + 10.0
                while len(app._physics_records) < 2 and time.time() < deadline_live:
                    app.update()
                    time.sleep(0.05)
                app.update()
                self.assertGreaterEqual(len(app._physics_records), 2)
                app.stop_live_monitor()
                self.assertFalse(app._live_monitoring)
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
