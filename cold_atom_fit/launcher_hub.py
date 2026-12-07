# -*- coding: utf-8 -*-
"""Unified Launcher Hub for Fit for Cold Atom System.

Launches either the MOT Fluorescence Loading & Lifetime GUI or the Absorption Imaging & TOF
Thermometry GUI as an independent subprocess (preventing multiple tk.Tk() instances in one process).
"""

import argparse
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cold_atom_fit.i18n import SUPPORTED_LANGS, tr
from examples.generate_demo_datasets import generate_all_demo_datasets


MODULE_MAP = {
    "loading": "cold_atom_fit.mot_loading_ui",
    "tof": "cold_atom_fit.absorption_tof_ui",
}


class ColdAtomFitHub(tk.Tk):
    def __init__(self, lang: str = "en"):
        super().__init__()
        self._lang = lang if lang in SUPPORTED_LANGS else "en"
        self.geometry("780x480")
        self.minsize(720, 440)
        self.status_var = tk.StringVar(value="")

        self._build_layout()
        self.set_language(self._lang)

    def _t_str(self, key: str, **kwargs) -> str:
        return tr(self._lang, key, **kwargs)

    def _build_layout(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        outer = ttk.Frame(self, padding=(18, 14, 18, 14))
        outer.pack(fill=tk.BOTH, expand=True)

        # Header + Language toggle
        header = ttk.Frame(outer)
        header.pack(fill=tk.X, pady=(0, 12))

        title_col = ttk.Frame(header)
        title_col.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.lbl_title = ttk.Label(title_col, font=("Segoe UI", 16, "bold"))
        self.lbl_title.pack(anchor=tk.W)
        self.lbl_sub = ttk.Label(title_col, foreground="#444444", justify=tk.LEFT)
        self.lbl_sub.pack(anchor=tk.W, pady=(2, 0))

        self.lang_btn = ttk.Button(header, width=17, command=self.toggle_language)
        self.lang_btn.pack(side=tk.RIGHT, anchor=tk.N, padx=(10, 0))

        # Two side-by-side module cards
        cards = ttk.Frame(outer)
        cards.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        cards.columnconfigure(0, weight=1, uniform="card")
        cards.columnconfigure(1, weight=1, uniform="card")
        cards.rowconfigure(0, weight=1)

        self.card_loading = ttk.LabelFrame(cards, padding=(12, 10))
        self.card_loading.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.lbl_loading_desc = ttk.Label(self.card_loading, justify=tk.LEFT, wraplength=320)
        self.lbl_loading_desc.pack(anchor=tk.NW, fill=tk.BOTH, expand=True)
        self.btn_loading = ttk.Button(self.card_loading, command=lambda: self.launch_module("loading"))
        self.btn_loading.pack(fill=tk.X, pady=(10, 0))

        self.card_tof = ttk.LabelFrame(cards, padding=(12, 10))
        self.card_tof.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.lbl_tof_desc = ttk.Label(self.card_tof, justify=tk.LEFT, wraplength=320)
        self.lbl_tof_desc.pack(anchor=tk.NW, fill=tk.BOTH, expand=True)
        self.btn_tof = ttk.Button(self.card_tof, command=lambda: self.launch_module("tof"))
        self.btn_tof.pack(fill=tk.X, pady=(10, 0))

        # Footer: Demo generator + Status bar
        footer = ttk.Frame(outer)
        footer.pack(fill=tk.X)
        self.btn_demo = ttk.Button(footer, command=self.generate_demos_dialog)
        self.btn_demo.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(footer, textvariable=self.status_var, foreground="#1a5fb4", wraplength=500).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

    def toggle_language(self):
        self.set_language("zh" if self._lang == "en" else "en")

    def set_language(self, lang: str):
        self._lang = lang if lang in SUPPORTED_LANGS else "en"
        self.title(self._t_str("hub_window_title"))
        self.lang_btn.configure(text=self._t_str("lang_toggle_btn"))
        self.lbl_title.configure(text=self._t_str("hub_header_title"))
        self.lbl_sub.configure(text=self._t_str("hub_header_subtitle"))

        self.card_loading.configure(text=self._t_str("hub_card_loading_title"))
        self.lbl_loading_desc.configure(text=self._t_str("hub_card_loading_desc"))
        self.btn_loading.configure(text=self._t_str("hub_card_loading_btn"))

        self.card_tof.configure(text=self._t_str("hub_card_tof_title"))
        self.lbl_tof_desc.configure(text=self._t_str("hub_card_tof_desc"))
        self.btn_tof.configure(text=self._t_str("hub_card_tof_btn"))

        self.btn_demo.configure(text=self._t_str("hub_demo_btn"))
        self.status_var.set(self._t_str("hub_status_ready"))

    def build_launch_command(self, module_key: str):
        """Return the subprocess command list for launching the requested analyzer module."""
        if module_key not in MODULE_MAP:
            raise ValueError(f"Unknown module key: {module_key}")
        return [sys.executable, "-B", "-X", "utf8", "-m", MODULE_MAP[module_key], "--lang", self._lang]

    def launch_module(self, module_key: str):
        try:
            cmd = self.build_launch_command(module_key)
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
            self.status_var.set(self._t_str("hub_status_launched", name=MODULE_MAP[module_key], pid=proc.pid))
        except Exception as exc:
            messagebox.showerror(self._t_str("hub_launch_err_title"), str(exc))

    def generate_demos_dialog(self):
        chosen = filedialog.askdirectory(
            title=self._t_str("hub_demo_title"),
            initialdir=str(REPO_ROOT),
        )
        if not chosen:
            return
        dest = generate_all_demo_datasets(Path(chosen) / "cold_atom_demo_datasets")
        self.status_var.set(self._t_str("hub_status_demo", path=dest))
        messagebox.showinfo(self._t_str("hub_demo_done_title"), self._t_str("hub_demo_done_msg", path=dest))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit for Cold Atom System Launcher Hub")
    parser.add_argument("--lang", choices=SUPPORTED_LANGS, default="en", help="Initial UI language (en or zh)")
    args = parser.parse_args(argv)
    app = ColdAtomFitHub(lang=args.lang)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
