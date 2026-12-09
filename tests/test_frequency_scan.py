# -*- coding: utf-8 -*-
"""Unit tests for Multiple / Frequency Scan grouping, multi-repeat averaging, error bars, and Lorentzian fit."""

import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cold_atom_fit.frequency_scan_core import (
    aggregate_frequency_scan,
    discover_frequency_scan_triplets,
    fit_lorentzian_spectrum,
    parse_frequency_from_name,
    parse_frequency_values,
)

TMP_BASE = REPO_ROOT / "tmp_work_freq"


def _write_dummy_triplet(folder: Path, prefix: str, od_amp: float = 1.0):
    h, w = 120, 140
    yy, xx = np.mgrid[0:h, 0:w]
    od = od_amp * np.exp(-((xx - 70.0) ** 2 + (yy - 60.0) ** 2) / (2.0 * 14.0 ** 2))
    dark = np.full((h, w), 10.0)
    light = dark + 180.0
    atoms = dark + 180.0 * np.exp(-od)
    for tag, arr in (("atoms", atoms), ("light", light), ("dark", dark)):
        Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(folder / f"{prefix}_{tag}.bmp")


class FrequencyScanCoreTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(TMP_BASE, ignore_errors=True))

    def test_parse_frequency_values_step_and_custom(self):
        step_vals = parse_frequency_values(mode="step", f0=-14.0, df=2.0, count=5)
        self.assertEqual(step_vals, [-14.0, -12.0, -10.0, -8.0, -6.0])

        cus_vals = parse_frequency_values(mode="custom", custom_text="-12, -10.5, -8, -6")
        self.assertEqual(cus_vals, [-12.0, -10.5, -8.0, -6.0])

    def test_parse_frequency_from_folder_names(self):
        self.assertAlmostEqual(parse_frequency_from_name("-12.5MHz"), -12.5)
        self.assertAlmostEqual(parse_frequency_from_name("freq_+4.0_MHz"), 4.0)
        self.assertAlmostEqual(parse_frequency_from_name("105.2MHz"), 105.2)
        self.assertAlmostEqual(parse_frequency_from_name("f=-8"), -8.0)
        self.assertIsNone(parse_frequency_from_name("no_number_here"))

    def test_discover_flat_consecutive_and_interleaved(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            folder = Path(td)
            for idx in range(1, 7):
                _write_dummy_triplet(folder, f"shot_{idx:02d}")

            consec = discover_frequency_scan_triplets(
                folder,
                layout="flat_consecutive",
                freq_mode="step",
                f0=-12.0,
                df=2.0,
                repeats=3,
            )
            self.assertEqual([t["frequency"] for t in consec], [-12.0, -12.0, -12.0, -10.0, -10.0, -10.0])
            self.assertEqual([t["repeat_index"] for t in consec], [1, 2, 3, 1, 2, 3])

            inter = discover_frequency_scan_triplets(
                folder,
                layout="flat_interleaved",
                freq_mode="custom",
                custom_freqs="-12, -10",
                repeats=3,
            )
            self.assertEqual([t["frequency"] for t in inter], [-12.0, -10.0, -12.0, -10.0, -12.0, -10.0])
            self.assertEqual([t["repeat_index"] for t in inter], [1, 1, 2, 2, 3, 3])

    def test_discover_subfolders_auto_parses_and_sorts_by_frequency(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            root = Path(td)
            for name in ("-8MHz", "-12MHz", "-10MHz"):
                sub = root / name
                sub.mkdir()
                _write_dummy_triplet(sub, "rep1")
                _write_dummy_triplet(sub, "rep2")

            items = discover_frequency_scan_triplets(root, layout="subfolders")
            self.assertEqual(len(items), 6)
            self.assertEqual([t["frequency"] for t in items], [-12.0, -12.0, -10.0, -10.0, -8.0, -8.0])
            self.assertEqual([t["repeat_index"] for t in items], [1, 2, 1, 2, 1, 2])

    def test_aggregate_mean_sd_sem_outlier_exclusion_and_best_freq(self):
        freqs = [-12.0, -12.0, -12.0, -10.0, -10.0, -10.0, -8.0, -8.0, -8.0]
        # Shot index 4 (at -10 MHz) is a bad shot (e.g. laser unlock -> N ~ 0)
        n_vals = [1.0e7, 1.1e7, 0.9e7, 2.0e7, 0.01e7, 2.2e7, 1.4e7, 1.5e7, 1.3e7]
        od_vals = [0.40, 0.44, 0.36, 0.80, 0.01, 0.84, 0.55, 0.57, 0.53]
        records = [
            {
                "cloud_valid": True,
                "atom_number_gauss": n_vals[i],
                "atom_number_sum": n_vals[i],
                "mean_od": od_vals[i],
                "peak_od_fit": od_vals[i] * 2.2,
                "sigma_x_um": 200.0,
                "sigma_y_um": 180.0,
                "triplet_warnings": [],
            }
            for i in range(len(freqs))
        ]

        agg = aggregate_frequency_scan(
            records,
            freqs,
            metric_key="atom_number_gauss",
            excluded_indices={4},
        )
        self.assertEqual(agg["frequencies"], [-12.0, -10.0, -8.0])
        # -12 MHz: mean = 1.0e7, sd = 0.1e7, sem = 0.1e7 / sqrt(3)
        self.assertAlmostEqual(agg["means"][0], 1.0e7, delta=1e3)
        self.assertAlmostEqual(agg["sds"][0], 0.1e7, delta=1e3)
        self.assertAlmostEqual(agg["sems"][0], 0.1e7 / math.sqrt(3.0), delta=1e3)
        # -10 MHz after excluding shot #4: values = [2.0e7, 2.2e7], mean = 2.1e7, n_valid = 2
        self.assertEqual(agg["n_valid"][1], 2)
        self.assertAlmostEqual(agg["means"][1], 2.1e7, delta=1e3)
        self.assertAlmostEqual(agg["best_frequency"], -10.0)

        agg_od = aggregate_frequency_scan(records, freqs, metric_key="mean_od", excluded_indices={4})
        self.assertAlmostEqual(agg_od["best_frequency"], -10.0)
        self.assertAlmostEqual(agg_od["best_value"], 0.82, delta=1e-6)

    def test_lorentzian_fit_recovers_resonance_center_and_fwhm(self):
        freqs = np.linspace(-20.0, 20.0, 17)
        f0_true, fwhm_true, amp_true, bg_true = -2.4, 7.5, 1.35, 0.05
        y = bg_true + amp_true / (1.0 + 4.0 * ((freqs - f0_true) / fwhm_true) ** 2)
        fit = fit_lorentzian_spectrum(freqs, y)
        self.assertTrue(fit["success"])
        self.assertAlmostEqual(fit["center"], f0_true, delta=0.05)
        self.assertAlmostEqual(fit["fwhm"], fwhm_true, delta=0.1)
        self.assertGreater(fit["r2"], 0.999)


if __name__ == "__main__":
    unittest.main()
