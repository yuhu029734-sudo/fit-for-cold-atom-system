"""Unit and headless GUI tests for MOT fluorescence loading & lifetime module."""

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

from cold_atom_fit.mot_loading_core import analyze_folder
from cold_atom_fit.mot_loading_ui import FluorescenceAnalyzerApp


TMP_BASE = REPO_ROOT / "tmp_work"


class MotLoadingTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(TMP_BASE, ignore_errors=True))

    def _create_synthetic_sequence(self, folder: Path, mode: str, dt: float, tau: float, t0: float, n_frames: int = 28):
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(17)
        yy, xx = np.mgrid[0:180, 0:220]
        for i in range(n_frames):
            t = i * dt
            if mode == "loading":
                frac = 0.0 if t < t0 else (1.0 - math.exp(-(t - t0) / tau))
            else:
                frac = 1.0 if t < t0 else math.exp(-(t - t0) / tau)
            img = 16.0 + 135.0 * frac * np.exp(-(((xx - 112.0) ** 2) / (2.0 * 12.0 ** 2) + ((yy - 90.0) ** 2) / (2.0 * 10.0 ** 2)))
            img += rng.normal(0.0, 1.5, size=img.shape)
            Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8)).save(folder / f"frame_{i:04d}.bmp")

    def test_loading_and_decay_core_fit_accuracy(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            root = Path(td)
            load_dir = root / "load"
            decay_dir = root / "decay"
            self._create_synthetic_sequence(load_dir, "loading", dt=0.2, tau=1.50, t0=0.40)
            self._create_synthetic_sequence(decay_dir, "decay", dt=0.25, tau=2.20, t0=0.25)

            res_load = analyze_folder(load_dir, dt_seconds=0.2, fit_mode="loading", out_dir=root / "out_load", show_plot=False)
            self.assertTrue(res_load["fit_info"]["success"])
            self.assertAlmostEqual(res_load["fit_info"]["tau_s"] / 1.50, 1.0, delta=0.05)

            res_decay = analyze_folder(decay_dir, dt_seconds=0.25, fit_mode="decay", out_dir=root / "out_decay", show_plot=False)
            self.assertTrue(res_decay["fit_info"]["success"])
            self.assertAlmostEqual(res_decay["fit_info"]["tau_s"] / 2.20, 1.0, delta=0.05)

    def test_gui_default_english_live_toggle_dt_refit_and_all_7_views(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            root = Path(td)
            img_dir = root / "imgs"
            out_dir = root / "exports"
            out_dir.mkdir(parents=True, exist_ok=True)
            self._create_synthetic_sequence(img_dir, "loading", dt=0.2, tau=1.20, t0=0.0, n_frames=24)

            app = FluorescenceAnalyzerApp(lang="en")
            app.withdraw()
            try:
                self.assertEqual(app._lang, "en")
                app.dir_var.set(str(img_dir))
                app.dt_var.set("0.2")
                app.start_analysis()

                deadline = time.time() + 25.0
                while app._analyzing and time.time() < deadline:
                    app.update()
                    time.sleep(0.02)
                app.update()
                self.assertFalse(app._analyzing)
                tau_02 = app._fit_info["tau_s"]
                self.assertAlmostEqual(tau_02 / 1.20, 1.0, delta=0.06)

                # Toggle EN -> zh -> EN live; cached fits and canonical keys remain intact
                app.toggle_language()
                self.assertEqual(app._lang, "zh")
                app.toggle_language()
                self.assertEqual(app._lang, "en")
                self.assertEqual(len(app._records), 24)

                # Instant dt update 0.2 -> 0.5 scales tau by 2.5x without reloading images
                app.dt_var.set("0.5")
                app._on_dt_updated()
                app.update()
                tau_05 = app._fit_info["tau_s"]
                self.assertAlmostEqual(tau_05 / tau_02, 2.5, delta=1e-3)

                # Add two datasets to multi-dt comparison and render all 7 views
                app.legend_label_var.set("Run B (dt = 0.5 s)")
                app.add_current_to_compare()
                app.dt_var.set("0.2")
                app._on_dt_updated()
                app.legend_label_var.set("Run A (dt = 0.2 s)")
                app.add_current_to_compare()

                for view_key in ("overview", "loading", "intensity", "size", "centroid", "gaussian", "compare"):
                    app.view_var.set(view_key)
                    app._refresh_current_view()
                    app.update()
                    png = out_dir / f"mot_{view_key}.png"
                    app.fig.savefig(png, dpi=150, bbox_inches="tight")
                    self.assertGreater(png.stat().st_size, 5000)

                single_csv = out_dir / "single.csv"
                cmp_csv = out_dir / "compare.csv"
                app._write_single_csv(single_csv)
                app._write_compare_csv(cmp_csv)
                self.assertGreater(single_csv.stat().st_size, 400)
                self.assertGreater(cmp_csv.stat().st_size, 400)

                # Camera frame-rate guardrail: 0.005 s (5 ms) < 50 ms triggers warning; 0.2 s clears it
                app.dt_var.set("0.005")
                app._on_dt_updated()
                app.update()
                self.assertIn("5", app.warning_var.get())
                app.dt_var.set("0.2")
                app._on_dt_updated()
                app.update()
                self.assertEqual(app.warning_var.get(), "")
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
