# -*- coding: utf-8 -*-
"""Unit tests for the live folder watcher (file stability check & incremental triplet emission)."""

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

from cold_atom_fit.live_watcher import FolderTripletWatcher

TMP_BASE = REPO_ROOT / "tmp_work_watch"


def _save_bmp(path: Path, val: int):
    Image.fromarray(np.full((40, 40), val, dtype=np.uint8)).save(path)


class LiveWatcherTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(TMP_BASE, ignore_errors=True))

    def test_flat_triplet_watcher_waits_for_file_stability_and_emits_incrementally(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            folder = Path(td)
            watcher = FolderTripletWatcher(folder, mode="abs_triplet", stability_polls=2)

            # Empty directory -> nothing ready
            self.assertEqual(watcher.poll_new(), [])

            # Write first 2 frames only -> incomplete triplet
            _save_bmp(folder / "s01_atoms.bmp", 100)
            _save_bmp(folder / "s01_light.bmp", 180)
            self.assertEqual(watcher.poll_new(), [])
            self.assertEqual(watcher.poll_new(), [])

            # Write 3rd frame -> first poll records size, second poll confirms stability and emits!
            _save_bmp(folder / "s01_dark.bmp", 10)
            self.assertEqual(watcher.poll_new(), [])
            batch1 = watcher.poll_new()
            self.assertEqual(len(batch1), 1)
            self.assertEqual(Path(batch1[0]["atoms"]).name, "s01_atoms.bmp")
            self.assertEqual(Path(batch1[0]["light"]).name, "s01_light.bmp")
            self.assertEqual(Path(batch1[0]["dark"]).name, "s01_dark.bmp")

            # Subsequent poll emits nothing until a second triplet arrives
            self.assertEqual(watcher.poll_new(), [])

            _save_bmp(folder / "s02_atoms.bmp", 95)
            _save_bmp(folder / "s02_light.bmp", 180)
            _save_bmp(folder / "s02_dark.bmp", 10)
            self.assertEqual(watcher.poll_new(), [])
            batch2 = watcher.poll_new()
            self.assertEqual(len(batch2), 1)
            self.assertEqual(Path(batch2[0]["atoms"]).name, "s02_atoms.bmp")

    def test_subfolder_watcher_detects_new_frequency_subfolders_and_triplets(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            root = Path(td)
            watcher = FolderTripletWatcher(root, mode="freq_subfolders", stability_polls=2)

            sub1 = root / "-10MHz"
            sub1.mkdir()
            _save_bmp(sub1 / "r1_atoms.bmp", 100)
            _save_bmp(sub1 / "r1_light.bmp", 180)
            _save_bmp(sub1 / "r1_dark.bmp", 10)
            self.assertEqual(watcher.poll_new(), [])
            got1 = watcher.poll_new()
            self.assertEqual(len(got1), 1)
            self.assertAlmostEqual(got1[0]["frequency"], -10.0)

            sub2 = root / "-8MHz"
            sub2.mkdir()
            _save_bmp(sub2 / "r1_atoms.bmp", 90)
            _save_bmp(sub2 / "r1_light.bmp", 180)
            _save_bmp(sub2 / "r1_dark.bmp", 10)
            self.assertEqual(watcher.poll_new(), [])
            got2 = watcher.poll_new()
            self.assertEqual(len(got2), 1)
            self.assertAlmostEqual(got2[0]["frequency"], -8.0)

    def test_single_frame_watcher_for_fluo_tof(self):
        with tempfile.TemporaryDirectory(dir=str(TMP_BASE)) as td:
            folder = Path(td)
            bg = folder / "bg.bmp"
            _save_bmp(bg, 10)
            watcher = FolderTripletWatcher(folder, mode="single_frame", background_path=bg, stability_polls=2)
            _save_bmp(folder / "f01.bmp", 120)
            self.assertEqual(watcher.poll_new(), [])
            got = watcher.poll_new()
            self.assertEqual(len(got), 1)
            self.assertEqual(Path(got[0]["frame"]).name, "f01.bmp")


if __name__ == "__main__":
    unittest.main()
