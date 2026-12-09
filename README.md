# Fit for Cold Atom System

An interactive, publication-ready Python desktop and CLI analysis suite for cold-atom optical imaging experiments, unifying **MOT Fluorescence Loading / Trap Lifetime Fitting** and **3-Frame Absorption Imaging & Time-of-Flight (TOF) Thermometry** under a clean Launcher Hub.

- **Default English GUI with 1-Click Live `EN / 中文` Toggle**: Switch UI language at any time without losing loaded images or cached 2D Gaussian fits.
- **Publication-Grade Scientific Figures**: All plots render strictly in **English `Times New Roman`** with **`STIX` mathematical typography** and export to **300 DPI `.png`**, **`.pdf`**, and **`.svg`**.
- **Millisecond Parameter Re-Fitting**: Pixel-space 2D Gaussian fits are cached in memory—updating frame interval $\Delta t$, atom species (`87Rb` / `85Rb` / `133Cs`), optical magnification $M$, probe detuning, or TOF time lists updates results instantaneously without re-reading image files.

---

## Visual Showcase

| MOT Fluorescence State Evolution (2x2 Overview) | Multi-$\Delta t$ Loading Curve Comparison |
| :---: | :---: |
| ![MOT Loading Overview](docs/assets/mot_loading_overview.png) | ![Multi-dt Comparison](docs/assets/mot_multi_dt_compare.png) |

| 3-Frame Absorption Imaging (`OD` & Atom Number) | Atom Cloud Mean OD Analysis (`2-sigma` Footprint) |
| :---: | :---: |
| ![Absorption OD Overview](docs/assets/absorption_od_overview.png) | ![Atom Cloud Mean OD](docs/assets/absorption_mean_od.png) |

| Time-of-Flight (TOF) Thermometry Linear Fit | Frequency Scan Optimization (`N` & `Mean OD +/- SEM`) |
| :---: | :---: |
| ![TOF Thermometry Fit](docs/assets/tof_thermometry_fit.png) | ![Frequency Scan Optimization](docs/assets/frequency_scan_mot.png) |

---

## Core Modules & Capabilities

| Feature | Module 1: MOT Loading & Lifetime (`mot_loading_ui`) | Module 2: Absorption, OD, Scan & TOF (`absorption_tof_ui`) |
| --- | --- | --- |
| **Input Format** | Sequential grayscale/RGB images (`.bmp`, `.png`, `.tif`, `.jpg`) | 3-frame single shot (`Atoms`, `Light`, `Dark`), Absorption TOF (3 frames/pt), Fluorescence TOF (1 frame/pt), or **Multiple Frequency Scan** (flat folder or frequency subfolders) |
| **Live Monitoring** | Progress bar + instant $\Delta t$ cache refitting | **Progressive real-time dynamic plotting** during batch processing + **Live Folder Monitor** (auto-fits newly saved camera triplets on disk) |
| **Atom Species** | Species-agnostic relative atom number / fluorescence flux | Built-in **`87Rb`** (780.24 nm), **`133Cs`** (852.35 nm), and **`85Rb`** D2 constants |
| **Physical Models** | $I(t) = I_0 + \Delta I \bigl(1 - e^{-\max(t - t_0, 0)/\tau}\bigr)$ & exponential decay | Beer-Lambert & Modified Beer-Lambert **Mean OD**, $\sigma_{\mathrm{eff}}(s_0, \Delta)$, TOF $\sigma^2(t) = \sigma_0^2 + \frac{k_B T}{m} t^2$, Frequency Scan **Mean $\pm$ SD/SEM** + optional Lorentzian fit |
| **Hardware Guardrails** | Camera FPS / exposure / minimum frame-interval guardrail (`MV-UB31GC` 108 FPS preset) | 3-frame trigger-gap safety check (`MV-UB31GC` preset), dropped-trigger / swapped-frame / duplicate-frame diagnostics, saturation & opaque-core protection, gravity $M_{\mathrm{grav}}$ check, bad-shot exclusion |
| **Interactive Views** | 7 views (Overview, Fit, Intensity, Size, Centroid Trajectory, 1D/2D Gaussian Check, Multi-$\Delta t$ Compare) | 7 views (Overview, **Atom Cloud Mean OD**, 2D Map & 1D Slices, TOF $\sigma^2$ vs $t^2$, $N$ & Mean OD vs TOF, Gravity Check, **Frequency Scan Avg $\pm$ Error Bar**) |
| **Data Export** | 300 DPI PNG / PDF / SVG, frame metrics `.csv`, comparison `.csv`, and `.json` | 300 DPI PNG / PDF / SVG, per-frequency summary `.csv` (Mean/SD/SEM), raw frame `.csv`, and `.json` |

---

## Quick Start

### 1. Requirements & Installation

Python 3.8+ with `numpy`, `scipy`, `matplotlib`, `Pillow`, and `tkinter` (standard with desktop Python):

```bash
git clone https://github.com/yuhu029734-sudo/fit-for-cold-atom-system.git
cd fit-for-cold-atom-system
pip install -r requirements.txt
```

Optional editable package install (registers `cold-atom-fit`, `cold-atom-loading`, and `cold-atom-tof` commands):

```bash
pip install -e .
```

### 2. Launch the Unified Hub GUI

- **Windows**: Double-click [`run_cold_atom_fit.cmd`](run_cold_atom_fit.cmd)
- **Linux / macOS**: Run `./run_cold_atom_fit.sh`
- **Python Module**:
  ```bash
  python -m cold_atom_fit              # Opens the Launcher Hub (default English)
  python -m cold_atom_fit --lang zh    # Opens the Launcher Hub in Simplified Chinese
  python -m cold_atom_fit --module loading
  python -m cold_atom_fit --module tof
  ```

### 3. Try It Immediately with Synthetic Demo Data

Click **`Generate Synthetic Demo Datasets...`** inside the Launcher Hub, or run:

```bash
python examples/generate_demo_datasets.py --out ./demo_datasets
```

This creates five ready-to-analyze folders (`mot_loading_dt_0.2s`, `mot_loading_dt_0.4s`, `single_absorption_87Rb`, `absorption_tof_133Cs`, and `frequency_scan_mot_87Rb`) so you can verify every fitting workflow right away.

---

## Command-Line Batch Usage

Both core engines can also run headlessly in scripts or lab pipelines:

```bash
# 1. Fit MOT fluorescence loading curve (dt = 0.2 s)
python -m cold_atom_fit.mot_loading_core --dir ./demo_datasets/mot_loading_dt_0.2s --dt 0.2 --mode loading --no-show

# 2. Analyze a 3-frame 87Rb absorption shot
python -m cold_atom_fit.absorption_tof_core --mode single --dir ./demo_datasets/single_absorption_87Rb --species 87Rb --mag 0.88

# 3. Analyze a 133Cs absorption TOF sequence (2..14 ms, step 2 ms) and export CSV
python -m cold_atom_fit.absorption_tof_core --mode abs-tof --dir ./demo_datasets/absorption_tof_133Cs --species 133Cs --mag 0.88 --t0-ms 2 --dt-ms 2 --out-csv ./tof_metrics.csv
```

---

## Repository Structure

```text
fit-for-cold-atom-system/
├── cold_atom_fit/
│   ├── __init__.py               # Public Python API exports
│   ├── __main__.py               # `python -m cold_atom_fit` unified entry point
│   ├── i18n.py                   # Bilingual EN / 中文 UI string registry
│   ├── launcher_hub.py           # Dual-module Launcher Hub & demo dataset button
│   ├── camera_guard.py           # Camera FPS/trigger-interval guardrails & 3-frame diagnostics
│   ├── live_watcher.py           # Write-stable live folder watcher for incoming camera triplets
│   ├── mot_loading_core.py       # MOT fluorescence 2D Gaussian & exponential fitting engine
│   ├── mot_loading_ui.py         # MOT loading/lifetime interactive Tkinter GUI
│   ├── absorption_tof_core.py    # 3-frame Mean OD, Rb/Cs cross-sections & TOF regression engine
│   ├── frequency_scan_core.py    # Multiple frequency scan, repeat averaging, SD/SEM & Lorentzian fit
│   └── absorption_tof_ui.py      # Unified Absorption, Mean OD, Live Monitor, Scan & TOF GUI
├── docs/
│   ├── PHYSICS_AND_METHODS.md    # Derivations, Steck D2 constants & error mitigation
│   ├── USER_GUIDE.md             # Step-by-step operating manual & CSV/JSON schemas
│   └── assets/                   # Publication showcase PNG figures
├── examples/
│   └── generate_demo_datasets.py # Synthetic cold-atom image & showcase figure generator
├── tests/
│   ├── test_camera_guard.py      # Camera timing guard & dropped-frame diagnostic tests
│   ├── test_frequency_scan.py    # Frequency grouping, SD/SEM error bars & Lorentzian tests
│   ├── test_live_watcher.py      # Live folder watcher & write-stability tests
│   ├── test_mot_loading.py       # MOT loading/decay & GUI unit tests
│   ├── test_absorption_tof.py    # Absorption OD, Rb/Cs TOF, live scan & GUI unit tests
│   └── test_launcher_hub.py      # Launcher Hub, i18n & BMP safety tests
├── run_cold_atom_fit.cmd         # Windows 1-click launcher
├── run_cold_atom_fit.sh          # Linux/macOS launcher
├── pyproject.toml                # PEP 621 package configuration
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Documentation

- [Physics Models & Numerical Methods](docs/PHYSICS_AND_METHODS.md)
- [User Guide & Data Conventions](docs/USER_GUIDE.md)

## Testing

Run the full automated unit and headless GUI test suite:

```bash
python -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE).
