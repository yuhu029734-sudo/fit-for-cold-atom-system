# -*- coding: utf-8 -*-
"""Package CLI entrypoint: `python -m cold_atom_fit [--module hub|loading|tof] [--lang en|zh]`."""

import argparse
import sys

from cold_atom_fit.i18n import SUPPORTED_LANGS


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit for Cold Atom System Unified Entry")
    parser.add_argument(
        "--module",
        choices=("hub", "loading", "tof"),
        default="hub",
        help="Target window to launch: hub (default), loading, or tof",
    )
    parser.add_argument("--lang", choices=SUPPORTED_LANGS, default="en", help="Initial UI language (en or zh)")
    args, remaining = parser.parse_known_args(argv)

    sub_argv = ["--lang", args.lang, *remaining]
    if args.module == "loading":
        from cold_atom_fit.mot_loading_ui import main as run_loading
        return run_loading(sub_argv)
    if args.module == "tof":
        from cold_atom_fit.absorption_tof_ui import main as run_tof
        return run_tof(sub_argv)

    from cold_atom_fit.launcher_hub import main as run_hub
    return run_hub(sub_argv)


if __name__ == "__main__":
    raise SystemExit(main())
