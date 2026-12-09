"""Tests for Launcher Hub, bilingual i18n coverage, and Tcl/Tk BMP character safety."""

from pathlib import Path
import shutil
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cold_atom_fit.i18n import STRINGS, tr
from cold_atom_fit.launcher_hub import ColdAtomFitHub
from examples.generate_demo_datasets import generate_all_demo_datasets


TMP_BASE = REPO_ROOT / "tmp_work"


class LauncherHubTests(unittest.TestCase):
    def setUp(self):
        TMP_BASE.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(TMP_BASE, ignore_errors=True))

    def test_all_python_files_are_bmp_safe_for_windows_tcl(self):
        py_files = [p for p in REPO_ROOT.rglob("*.py") if ".venv" not in str(p)]
        self.assertGreaterEqual(len(py_files), 8)
        for path in py_files:
            mx = max(ord(ch) for ch in path.read_text(encoding="utf-8"))
            self.assertLessEqual(mx, 0xFFFF, f"{path.name} contains non-BMP character {hex(mx)}")

    def test_i18n_keys_match_between_en_and_zh(self):
        self.assertEqual(set(STRINGS["en"]), set(STRINGS["zh"]))
        self.assertIn("Cold Atom", tr("en", "hub_header_title"))
        self.assertIn("Cold Atom", tr("zh", "hub_header_title"))

    def test_launcher_hub_default_english_toggle_and_launch_commands(self):
        app = ColdAtomFitHub(lang="en")
        app.withdraw()
        try:
            self.assertEqual(app._lang, "en")
            cmd_load = app.build_launch_command("loading")
            self.assertIn("cold_atom_fit.mot_loading_ui", cmd_load)
            self.assertEqual(cmd_load[-2:], ["--lang", "en"])

            app.toggle_language()
            self.assertEqual(app._lang, "zh")
            cmd_tof = app.build_launch_command("tof")
            self.assertIn("cold_atom_fit.absorption_tof_ui", cmd_tof)
            self.assertEqual(cmd_tof[-2:], ["--lang", "zh"])
        finally:
            app.destroy()

    def test_demo_dataset_generator_creates_all_five_folders(self):
        demo_root = generate_all_demo_datasets(TMP_BASE / "demo_check")
        for sub in (
            "mot_loading_dt_0.2s",
            "mot_loading_dt_0.4s",
            "single_absorption_87Rb",
            "absorption_tof_133Cs",
            "frequency_scan_mot_87Rb",
        ):
            self.assertTrue((demo_root / sub).is_dir())
            self.assertGreater(len(list((demo_root / sub).glob("*.bmp"))), 0)


if __name__ == "__main__":
    unittest.main()
