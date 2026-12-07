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

| 3-Frame Absorption Imaging (`OD` & Atom Number) | Time-of-Flight (TOF) Thermometry Linear Fit |
| :---: | :---: |
| ![Absorption OD Overview](docs/assets/absorption_od_overview.png) | ![TOF Thermometry Fit](docs/assets/tof_thermometry_fit.png) |

---

## Core Modules & Capabilities

| Feature | Module 1: MOT Loading & Lifetime (`mot_loading_ui`) | Module 2: Absorption & TOF (`absorption_tof_ui`) |
| --- | --- | --- |
| **Input Format** | Sequential grayscale/RGB images (`.bmp`, `.png`, `.tif`, `.jpg`) | 3-frame single shot (`Atoms`, `Light`, `Dark`), 3-frame/step Absorption TOF folder, or 1-frame/step Fluorescence TOF folder |
| **Atom Species** | Species-agnostic relative atom number / fluorescence flux | Built-in **`87Rb`** (780.24 nm), **`133Cs`** (852.35 nm), and **`85Rb`** D2 constants |
| **Physical Models** | $I(t) = I_0 + \Delta I \bigl(1 - e^{-\max(t - t_0, 0)/\tau}\bigr)$ & exponential decay | Beer-Lambert $\mathrm{OD} = -\ln\frac{I_a - I_d}{I_0 - I_d}$, $\sigma_{\mathrm{eff}}(s_0, \Delta)$, $\sigma^2(t) = \sigma_0^2 + \frac{k_B T}{m} t^2$ |
| **Robustness** | Auto-ROI from brightest 20% frames + aperture net sum continuous from 0 atoms | Saturation pixel warning + 8-bit opaque-core wing masking + gravity-drop $M_{\mathrm{grav}}$ cross-check + double-click outlier exclusion |
| **Cached Recalculation** | Instant $\Delta t$, fit model, delay $t_0$, and metric updates | Instant species, polarization, magnification $M$, detuning, and TOF time updates |
| **Interactive Views** | 7 views (Overview, Fit, Intensity, Size, Centroid Trajectory, 1D/2D Gaussian Check, Multi-$\Delta t$ Compare) | 5 views (Overview, 2D Map & 1D Slices, TOF $\sigma^2$ vs $t^2$, $N$ & Peak OD vs TOF, Free-Fall Gravity Check) |
| **Data Export** | 300 DPI PNG / PDF / SVG, frame metrics `.csv`, comparison `.csv`, and `.json` | 300 DPI PNG / PDF / SVG, metadata-annotated `.csv`, and full bundle `.json` |

---

## Quick Start

### 1. Requirements & Installation

Python 3.8+ with `numpy`, `scipy`, `matplotlib`, `Pillow`, and `tkinter` (standard with desktop Python):

```bash
git clone https://github.com/<your-username>/fit-for-cold-atom-system.git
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

This creates four ready-to-analyze folders (`mot_loading_dt_0.2s`, `mot_loading_dt_0.4s`, `single_absorption_87Rb`, and `absorption_tof_133Cs`) so you can verify every fitting workflow right away.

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
│   ├── mot_loading_core.py       # MOT fluorescence 2D Gaussian & exponential fitting engine
│   ├── mot_loading_ui.py         # MOT loading/lifetime interactive Tkinter GUI
│   ├── absorption_tof_core.py    # 3-frame OD, Rb/Cs cross-sections & TOF regression engine
│   └── absorption_tof_ui.py      # Absorption & TOF interactive Tkinter GUI
├── docs/
│   ├── PHYSICS_AND_METHODS.md    # Derivations, Steck D2 constants & error mitigation
│   ├── USER_GUIDE.md             # Step-by-step operating manual & CSV/JSON schemas
│   └── assets/                   # Publication showcase PNG figures
├── examples/
│   └── generate_demo_datasets.py # Synthetic cold-atom image & showcase figure generator
├── tests/
│   ├── test_mot_loading.py       # MOT loading/decay & GUI unit tests
│   ├── test_absorption_tof.py    # Absorption OD, Rb/Cs TOF & GUI unit tests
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
