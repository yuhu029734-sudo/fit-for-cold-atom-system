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

## 3. Module 2: Absorption Imaging, Mean OD, Frequency Scan & TOF (`absorption_tof_ui`)

### 3.1 Measurement Modes
1. **Single Absorption (3 frames -> Mean OD & N)**:
   - Select `Atoms`, `Light`, and `Dark` files individually, or click **`Auto-Pair 3 Frames from Folder...`**.
   - Auto-pairing recognizes keywords `atom/sig`, `light/ref/probe`, `dark/bg` in filenames (or falls back to alphabetical order `[0]=Atoms, [1]=Light, [2]=Dark`). Use **`Swap Atoms/Light`** if needed.
   - Switch to **View 2 (`Atom Cloud Mean OD Analysis`)** for a dedicated 2x2 diagnostic view displaying the 2D OD map ($2\sigma$ footprint), X/Y slices, **Mean OD**, saturation status, and 3-frame trigger integrity check.
2. **Absorption TOF Folder (3 frames per time step -> T & N)**:
   - Each TOF delay requires a fresh experimental cycle and 3 frames (`Atoms`, `Light`, `Dark`). ROI tracks the falling cloud center across TOF steps.
   - While processing a folder, the right-hand plot **updates dynamically in real time** as each triplet finishes.
3. **Single-Frame TOF Folder (1 frame per time step -> T)**:
   - Ideal for fluorescence TOF sequences. Optionally select a common dark/background image (`Common BG`).
4. **Frequency Scan / Multiple (Avg +/- Error Bar)**:
   - Optimizes MOT / cooling / repump / PGC parameters by plotting **Atom Number $N$** and **Mean OD** vs. **Frequency** (`MHz`, `kHz`, or `GHz`) with multi-repeat averaging ($R$ shots per frequency) and **`SEM` / `SD`** error bars.
   - Supports three directory layouts:
     - **Flat: Consecutive** (`[f1,f1,f1, f2,f2,f2, ...]`)
     - **Flat: Interleaved** (`[f1,f2..., f1,f2..., ...]`)
     - **Subfolders** (one folder per frequency such as `-12MHz/`, `-9MHz/`, auto-parsed numerically)
   - Toggle **`Optional Lorentzian resonance fit`** when scanning probe laser frequency to extract resonance center $f_0$ and linewidth $\Gamma$.

### 3.2 Real-Time Progressive Fitting & Live Folder Monitor
- **Batch Progressive Streaming**: Clicking **`▶ Load Images & Run Fit`** updates the active TOF or Frequency Scan plot dynamically after each completed triplet.
- **Live Folder Monitor**: In `Absorption TOF`, `Fluorescence TOF`, or `Frequency Scan` mode, point to the camera's active save directory and click **`Start Live Monitor`**. The watcher checks file write-stability before reading, automatically fits every newly saved triplet, and updates the live plot, means, and error bars until you click **`Stop Live Monitor`**.

### 3.3 Camera Frame-Rate Guardrails & Physical Parameters
- **Camera Preset (`MV-UB31GC` 108 FPS / `Custom`)**: Validates your **3-Frame Trigger Gap (ms)** (distinct from inter-shot TOF step `dt_ms`) against $T_{\mathrm{safe}} = \max(T_{\min}, \tau_{\mathrm{exp}} + 1000/\mathrm{FPS}_{\max})$. Setting e.g. `30 ms < 50 ms` raises an immediate red warning banner.
- **3-Frame Integrity Diagnostics**: Flags triplets with `light_dark_collapsed`, `atoms_brighter_than_light`, or `duplicate_frames` with `[!]` in the shot list so dropped-trigger frames can be inspected or double-clicked to exclude.
- **Instant Physics Updates**: Edit species (`87Rb` / `133Cs` / `85Rb`), cross-section, magnification $M$, pixel size, detuning $\Delta$, $I/I_{\mathrm{sat}}$, or `SEM`/`SD` error-bar mode and press `Enter` to recalculate immediately without reloading images.

### 3.4 Outlier Exclusion & Views
- Double-click any entry in the **`Shots List`** (or click **`Toggle Selected Shot`**) to exclude/restore a bad shot and immediately refit TOF temperatures or frequency-scan means and error bars.
- Inspect **View 6 (`Free-Fall Gravity & M Check`)** to cross-check magnification $M$ against gravitational free-fall $\Delta y = \frac{1}{2} g t^2$.

---

## 4. Output CSV & JSON Schemas

### Absorption / TOF Raw CSV (`frame_metrics_raw.csv`)
Comment header lines store experimental conditions (`Species`, `Polarization`, `Magnification`, `Pixel_um`, `Exposure_us`, `Gain`, `Detuning_MHz`, `s0`) and TOF summary (`Tx_uK`, `Ty_uK`, `Tavg_uK`, `R2_x`, `R2_y`), followed by columns:
`index, label, tof_ms, included_in_tof, cloud_valid, mean_od, peak_od_or_amp, atom_number_gauss, atom_number_roi_sum, sigma_x_um, sigma_y_um, sigma_x_px, sigma_y_px, x0_px, y0_px, fit_r2, saturated_warning, triplet_warnings`.

### Frequency Scan Summary CSV (`frequency_scan_summary.csv`)
Columns:
`frequency_<unit>, n_valid, n_total, mean_atom_number, sd_atom_number, sem_atom_number, mean_od, sd_mean_od, sem_mean_od, mean_sigma_x_um, sd_sigma_x_um, mean_sigma_y_um, sd_sigma_y_um`.

### MOT Loading CSV (`frame_metrics.csv`)
Columns:
`frame_index, time_s, filename, roi_net_sum, gaussian_flux, amp, bg_edge, bg_fit, x0_px, y0_px, sigma_x_px, sigma_y_px, r2, cloud_valid`.
