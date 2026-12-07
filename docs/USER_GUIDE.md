# User Guide

## 1. Launching the Suite

Start the Launcher Hub using any of the following methods:
- **Windows**: Double-click `run_cold_atom_fit.cmd`.
- **Linux / macOS**: Execute `./run_cold_atom_fit.sh`.
- **Python CLI**: `python -m cold_atom_fit` (or pass `--lang zh` to start directly in Simplified Chinese).

Inside any window, click the top-right **`Language: EN -> 中文`** button to switch interface text live without discarding loaded images or cached Gaussian fits.

---

## 2. Module 1: MOT Fluorescence Loading & Lifetime (`mot_loading_ui`)

1. **Select Input Folder**: Browse to or paste a folder containing sequential fluorescence frames (`.bmp`, `.png`, `.tif`, `.jpg`). Files are sorted in natural numerical order (`mv_0001.bmp`, `mv_0002.bmp`, ...).
2. **Set Frame Interval $\Delta t$ (s)**: Enter the inter-frame acquisition interval in seconds and click **`▶ Load Images & Run Fit`**.
3. **Instant Refitting**: Once the 2D Gaussian pass finishes, changing $\Delta t$, Fit Model (`Loading`, `Decay`, `Auto`, `None`), Signal Metric (`ROI Net Sum` or `2D Gaussian Flux`), or `t0` delay updates the fit in milliseconds.
4. **Multi-$\Delta t$ Comparison**: Type a legend label (e.g., `Run A (dt = 0.2 s)`) and click **`+ Add`** to queue multiple datasets on the **`7. Multi-Δt Comparison`** canvas (side-by-side raw and normalized $[0, 1]$ comparison).
5. **Export**: Save the active view (300 DPI `.png`, `.pdf`, `.svg`), export frame/comparison `.csv`, or click **`Export Full Bundle`** to save all 6–7 plots, `.csv` tables, and `summary.json` into a chosen folder.

---

## 3. Module 2: Absorption Imaging & TOF Thermometry (`absorption_tof_ui`)

### 3.1 Measurement Modes
1. **Single Absorption (3 frames)**:
   - Either select `Atoms`, `Light`, and `Dark` files individually, or click **`Auto-Pair 3 Frames from Folder...`**.
   - Auto-pairing recognizes keywords `atom/sig`, `light/ref/probe`, `dark/bg` in filenames (or falls back to alphabetical order `[0]=Atoms, [1]=Light, [2]=Dark`). Use **`Swap Atoms/Light`** if needed.
2. **Absorption TOF Folder (3 frames per time step)**:
   - Folder images are grouped by prefix + keyword (e.g., `tof_01_atoms.bmp`, `tof_01_light.bmp`, `tof_01_dark.bmp`) or every 3 consecutive sorted files.
   - ROI automatically tracks the falling cloud center across TOF steps.
3. **Single-Frame TOF Folder (1 frame per time step)**:
   - Ideal for fluorescence TOF sequences. Optionally select a common dark/background image (`Common BG`).

### 3.2 Physical & Camera Parameters (Instant Update)
After clicking **`▶ Load Images & Run Fit`** once, you may freely edit any parameter in Section 2 and press `Enter` (or click **`Update Physics & T/N`**):
- **Atom Species**: `87Rb`, `133Cs`, `85Rb`
- **Cross-Section**: `Isotropic Polarization` or `Cycling Transition (sigma+/-)`
- **Optical Magnification $M$** and **Pixel Size ($\mu$m)** (default `6.0 um` for `MV-UB31GC`)
- **Probe Detuning $\Delta$ (MHz)** and **Saturation $I/I_{\mathrm{sat}}$**
- **Camera Exposure ($\mu$s)** and **Gain**: Recorded in plot titles, CSV headers, and JSON metadata
- **TOF Schedule**: Switch between **`Step (ms)`** (`t0`, `dt`) and **`Custom (ms)`** (e.g., `1.5, 3, 6, 10, 14`)

### 3.3 Outlier Exclusion & Views
- Double-click any entry in the **`TOF Data Points`** list (or click **`Toggle Selected Point`**) to exclude/restore a bad shot and immediately refit $T_x, T_y$.
- Inspect **View 5 (`Free-Fall Gravity & M Check`)** to cross-check your entered magnification $M$ against gravitational free-fall $\Delta y = \frac{1}{2} g t^2$.

---

## 4. Output CSV & JSON Schemas

### Absorption / TOF CSV (`frame_metrics.csv`)
Comment header lines store experimental conditions (`Species`, `Polarization`, `Magnification`, `Pixel_um`, `Exposure_us`, `Gain`, `Detuning_MHz`, `s0`) and TOF summary (`Tx_uK`, `Ty_uK`, `Tavg_uK`, `R2_x`, `R2_y`), followed by columns:
`index, label, tof_ms, included_in_tof, cloud_valid, peak_od_or_amp, atom_number_gauss, atom_number_roi_sum, sigma_x_um, sigma_y_um, sigma_x_px, sigma_y_px, x0_px, y0_px, fit_r2, saturated_warning`.

### MOT Loading CSV (`frame_metrics.csv`)
Columns:
`frame_index, time_s, filename, roi_net_sum, gaussian_flux, amp, bg_edge, bg_fit, x0_px, y0_px, sigma_x_px, sigma_y_px, r2, cloud_valid`.
