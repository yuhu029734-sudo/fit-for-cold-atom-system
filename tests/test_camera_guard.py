# -*- coding: utf-8 -*-
"""Unit tests for camera frame-rate / trigger-interval guardrails and triplet diagnostics."""

import unittest

import numpy as np

from cold_atom_fit.camera_guard import (
    CAMERA_PRESETS,
    diagnose_absorption_triplet,
    validate_capture_timing,
)


class CameraGuardTests(unittest.TestCase):
    def test_mv_ub31gc_preset_matches_hardware_specs(self):
        preset = CAMERA_PRESETS["MV-UB31GC"]
        self.assertAlmostEqual(preset["max_fps"], 108.0, places=2)
        self.assertAlmostEqual(preset["readout_ms"], 1000.0 / 108.0, places=2)
        self.assertAlmostEqual(preset["default_min_trigger_ms"], 50.0, places=2)
        self.assertAlmostEqual(preset["pixel_um"], 6.0, places=2)

    def test_trigger_gap_30ms_below_50ms_is_flagged(self):
        res = validate_capture_timing(
            interval_ms=30.0,
            exposure_us=200.0,
            max_fps=108.0,
            min_trigger_ms=50.0,
            mode="three_frame_trigger",
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["level"], "error")
        self.assertAlmostEqual(res["safe_min_ms"], 50.0, places=3)
        self.assertIn("30", res["message_en"])
        self.assertIn("50", res["message_en"])
        self.assertIn("30", res["message_zh"])

    def test_trigger_gap_1500ms_passes(self):
        res = validate_capture_timing(
            interval_ms=1500.0,
            exposure_us=200.0,
            max_fps=108.0,
            min_trigger_ms=50.0,
            mode="three_frame_trigger",
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["level"], "ok")

    def test_long_exposure_raises_effective_floor_above_custom_min(self):
        # Exposure = 80 ms + readout 9.26 ms = 89.26 ms > 60 ms interval!
        res = validate_capture_timing(
            interval_ms=60.0,
            exposure_us=80_000.0,
            max_fps=108.0,
            min_trigger_ms=50.0,
            mode="continuous_frame",
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["level"], "error")
        self.assertGreater(res["safe_min_ms"], 89.0)

    def test_clean_triplet_produces_no_warnings(self):
        yy, xx = np.mgrid[0:100, 0:120]
        dark = np.full((100, 120), 6.0, dtype=np.float64)
        probe = 180.0 * np.exp(-((xx - 60) ** 2 + (yy - 50) ** 2) / (2.0 * 40.0 ** 2))
        od = 1.2 * np.exp(-((xx - 60) ** 2 + (yy - 50) ** 2) / (2.0 * 10.0 ** 2))
        light = np.clip(probe + dark, 0, 255)
        atoms = np.clip(probe * np.exp(-od) + dark, 0, 255)

        diag = diagnose_absorption_triplet(atoms, light, dark, saturation_limit=255.0)
        self.assertTrue(diag["ok"])
        self.assertEqual(diag["codes"], [])

    def test_detects_light_dark_collapsed_probe_missing(self):
        dark = np.full((80, 80), 8.0, dtype=np.float64)
        light = np.full((80, 80), 8.5, dtype=np.float64)
        atoms = np.full((80, 80), 80.0, dtype=np.float64)

        diag = diagnose_absorption_triplet(atoms, light, dark)
        self.assertFalse(diag["ok"])
        self.assertIn("light_dark_collapsed", diag["codes"])

    def test_detects_swapped_atoms_and_light(self):
        yy, xx = np.mgrid[0:100, 0:100]
        dark = np.full((100, 100), 5.0, dtype=np.float64)
        probe = 170.0 * np.ones((100, 100), dtype=np.float64)
        od = 1.1 * np.exp(-((xx - 50) ** 2 + (yy - 50) ** 2) / (2.0 * 18.0 ** 2))
        # Deliberately swap atoms and light
        real_light = probe + dark
        real_atoms = probe * np.exp(-od) + dark
        diag = diagnose_absorption_triplet(real_light, real_atoms, dark)
        self.assertFalse(diag["ok"])
        self.assertIn("atoms_brighter_than_light", diag["codes"])

    def test_detects_duplicate_cached_frames(self):
        rng = np.random.default_rng(7)
        frame = 100.0 + rng.normal(0.0, 10.0, size=(80, 80))
        dark = np.full((80, 80), 5.0, dtype=np.float64)
        diag = diagnose_absorption_triplet(frame, frame.copy(), dark)
        self.assertFalse(diag["ok"])
        self.assertIn("duplicate_frames", diag["codes"])


if __name__ == "__main__":
    unittest.main()
