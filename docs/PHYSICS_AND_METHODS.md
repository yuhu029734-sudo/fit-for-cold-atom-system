# Physics Models & Numerical Methods

This document details the physical equations, alkali D2 atomic constants, and numerical safeguards implemented in `cold_atom_fit`.

---

## 1. MOT Fluorescence Loading & Trap Lifetime

In fluorescence imaging at fixed cooling-beam intensity and detuning, the background-subtracted total fluorescence count is proportional to the trapped atom number $N(t)$.

### 1.1 Per-Frame Signal Extraction
1. **Reference ROI Selection**: Smooths all frames ($\sigma = 2.0\text{ px}$), ranks frames by prominence ($99.5\text{th percentile} - \text{median}$), averages the top $20\%$ high-SNR frames, and crops a $(2r)\times(2r)$ window centered on the cloud.
2. **ROI Net Sum (`roi_net_sum`)**: Estimates per-frame local background $B_{\mathrm{edge}}$ from the median of the outer ROI border (width `8 px`) and sums $I(x, y) - B_{\mathrm{edge}}$. Because it requires no Gaussian threshold, `roi_net_sum` remains smooth and unbiased even at $t \approx 0$ before atoms accumulate.
3. **2D Gaussian Fit**: Fits each frame to
   $$G(x, y) = A \exp\!\left[-\frac{(x - x_0)^2}{2\sigma_x^2} - \frac{(y - y_0)^2}{2\sigma_y^2}\right] + B$$
   using bounded `scipy.optimize.curve_fit` initialized from thresholded image moments. Frames with $R^2 < 0.25$ or low SNR are flagged `cloud_valid = False` so noise does not pollute size ($\sigma_x, \sigma_y$) or centroid ($x_0, y_0$) trajectories.

### 1.2 Temporal Rate Models
- **MOT Loading (with optional start delay $t_0$)**:
  $$S(t) = S_0 + \Delta S \left[1 - \exp\!\left(-\frac{\max(t - t_0, 0)}{\tau}\right)\right]$$
- **Trap Lifetime Decay (with optional start delay $t_0$)**:
  $$S(t) = S_\infty + \Delta S \exp\!\left(-\frac{\max(t - t_0, 0)}{\tau}\right)$$
where $\tau$ is the $1/e$ loading or decay time constant and $R_{\mathrm{loss}} = 1/\tau$ is the loss rate.

---

## 2. Three-Frame Absorption Imaging

### 2.1 Beer-Lambert Optical Depth (`OD`)
Given three frames—**Atoms** ($I_{\mathrm{atoms}}$), **Reference Probe** ($I_{\mathrm{light}}$), and **Dark Background** ($I_{\mathrm{dark}}$)—converted to `float64` grayscale, the dark-subtracted transmission is:
$$T(x, y) = \frac{I_{\mathrm{atoms}}(x, y) - I_{\mathrm{dark}}(x, y)}{I_{\mathrm{light}}(x, y) - I_{\mathrm{dark}}(x, y)}, \qquad \mathrm{OD}(x, y) = -\ln T(x, y)$$

### 2.2 Opaque-Core Wing Masking (8-Bit Dynamic Range Protection)
On 8-bit industrial cameras (e.g., `MV-UB31GC`, `0..255` ADU), optically dense clouds ($\mathrm{OD} \gtrsim 4$) completely extinguish the probe at the center, causing $I_{\mathrm{atoms}} - I_{\mathrm{dark}} \le 0$. Naive clipping at `OD_max` flattens the Gaussian peak and underestimates $N$.

`compute_od_from_triplet()` detects illuminated pixels where $I_{\mathrm{light}} - I_{\mathrm{dark}} > 5$ and $I_{\mathrm{atoms}} - I_{\mathrm{dark}} \le 0.75$:
- Sets display floor $\mathrm{OD}_{\mathrm{floor}} = \ln\bigl((I_{\mathrm{light}} - I_{\mathrm{dark}}) / 0.5\bigr)$ for visualization;
- Excludes opaque-core pixels from the `fit_mask` during `curve_fit` so the unsaturated Gaussian wings accurately reconstruct the true peak amplitude $A$ and widths $\sigma_x, \sigma_y$.

Additionally, if more than $1\%$ of ROI pixels reach $\ge 99.2\%$ of the bit-depth ceiling (`255`, `4095`, or `65535`), a **saturation warning** is raised.

### 2.3 Atomic Constants & Effective Cross-Section

| Species | Transition | Mass $m$ (kg) | Wavelength $\lambda$ (nm) | Natural Linewidth $\Gamma / 2\pi$ (MHz) | $I_{\mathrm{sat,iso}}$ ($\mathrm{mW/cm^2}$) | $I_{\mathrm{sat,cyc}}$ ($\mathrm{mW/cm^2}$) |
| --- | --- | --- | --- | --- | --- | --- |
| **`87Rb`** | $5^2S_{1/2} \to 5^2P_{3/2}$ ($F=2 \to F'=3$) | $1.44316 \times 10^{-25}$ | $780.2412$ | $6.065$ | $3.5771$ | $1.6693$ |
| **`133Cs`** | $6^2S_{1/2} \to 6^2P_{3/2}$ ($F=4 \to F'=5$) | $2.20695 \times 10^{-25}$ | $852.3473$ | $5.2227$ | $2.7059$ | $1.1023$ |
| **`85Rb`** | $5^2S_{1/2} \to 5^2P_{3/2}$ ($F=3 \to F'=4$) | $1.40999 \times 10^{-25}$ | $780.2412$ | $6.065$ | $3.8950$ | $1.6693$ |

Resonant cross-sections:
- **Cycling ($\sigma^\pm$)**: $\sigma_0 = \dfrac{3\lambda^2}{2\pi}$
- **Isotropic Polarization**: $\sigma_0 = \dfrac{\hbar\omega\,\Gamma}{2\,I_{\mathrm{sat,iso}}}$

Effective cross-section with probe detuning $\Delta$ (MHz) and saturation parameter $s_0 = I / I_{\mathrm{sat}}$:
$$\sigma_{\mathrm{eff}} = \frac{\sigma_0}{1 + s_0 + 4(\Delta / \Gamma)^2}$$

Total atom number with effective object-space pixel pitch $p_{\mathrm{eff}} = p_{\mathrm{pixel}} / M$:
$$N_{\mathrm{gauss}} = \frac{2\pi A\,\sigma_{x,\mathrm{px}}\,\sigma_{y,\mathrm{px}}\,p_{\mathrm{eff}}^2}{\sigma_{\mathrm{eff}}}, \qquad N_{\mathrm{sum}} = \frac{p_{\mathrm{eff}}^2}{\sigma_{\mathrm{eff}}}\sum_{(i,j)\in\mathrm{ROI}}\bigl[\mathrm{OD}(i,j) - B_{\mathrm{fit}}\bigr]$$

---

## 3. Time-of-Flight (TOF) Thermometry & Gravity Magnification Check

For a thermal cloud at temperature $T_i$ released from trap potential at $t = 0$:
$$\sigma_i^2(t) = \sigma_{i0}^2 + \frac{k_B T_i}{m}\,t^2, \qquad i \in \{x, y\}$$
where $\sigma_i(t) = \sigma_{i,\mathrm{px}}(t) \cdot p_{\mathrm{eff}}$. Ordinary least-squares regression of $\sigma_i^2$ vs. $t^2$ yields slope $a_i$ ($\mathrm{m^2/s^2}$), intercept $\sigma_{i0}^2$, and temperature:
$$T_i = \frac{m\,a_i}{k_B}, \qquad \Delta T_i = \frac{m\,\Delta a_i}{k_B}$$

### Free-Fall Magnification Self-Check
When $\ge 3$ valid TOF frames exist, the vertical centroid $y_{\mathrm{px}}(t)$ is fitted to a quadratic polynomial $c_0 + c_1 t + c_2 t^2$. Because gravitational acceleration obeys $\Delta y_{\mathrm{obj}} = \frac{1}{2} g t^2$, the inferred magnification is:
$$M_{\mathrm{grav}} = \frac{2\,|c_2|\,p_{\mathrm{pixel}}}{g}, \qquad g = 9.80665\ \mathrm{m/s^2}$$
If $R^2_{\mathrm{grav}} \ge 0.92$ and $|M_{\mathrm{grav}} - M| / M > 18\%$, the UI raises a calibration check notice alerting the operator to verify the entered optical magnification $M$.

---

## 4. Atom Cloud Mean OD, Frequency Scan Error Bars & Camera Guardrails

### 4.1 Cloud-Footprint Mean OD & Optional Modified Beer-Lambert
To ensure **Mean OD** is physically meaningful and invariant to manual ROI padding, it is averaged over pixels inside the fitted $2\sigma$ Gaussian cloud ellipse:
$$\left(\frac{x - x_0}{2\sigma_x}\right)^2 + \left(\frac{y - y_0}{2\sigma_y}\right)^2 \le 1$$
When an optional effective camera saturation count $I_{\mathrm{sat,counts}} > 0$ is specified, the high-intensity Modified Beer-Lambert correction is added:
$$\mathrm{OD}_{\mathrm{corr}}(x, y) = -\ln\!\left(\frac{I_{\mathrm{atoms}} - I_{\mathrm{dark}}}{I_{\mathrm{light}} - I_{\mathrm{dark}}}\right) + \frac{I_{\mathrm{light}} - I_{\mathrm{atoms}}}{I_{\mathrm{sat,counts}}}$$

### 4.2 Multi-Repeat Frequency Scan Statistics & Optional Lorentzian Fit
For $n$ valid (non-excluded) repeated measurements $\{y_1, \dots, y_n\}$ at frequency $\nu_k$:
$$\bar{y}(\nu_k) = \frac{1}{n}\sum_{j=1}^n y_j, \qquad \mathrm{SD}(\nu_k) = \sqrt{\frac{1}{n - 1}\sum_{j=1}^n (y_j - \bar{y})^2}, \qquad \mathrm{SEM}(\nu_k) = \frac{\mathrm{SD}(\nu_k)}{\sqrt{n}}$$
When optional Lorentzian fitting is enabled (e.g., probe absorption spectroscopy), the averaged spectrum is fitted to:
$$y(\nu) = y_0 + \frac{A}{1 + 4\left(\frac{\nu - \nu_0}{\Gamma_{\mathrm{eff}}}\right)^2}$$

### 4.3 Camera Frame-Rate & Hardware Trigger-Interval Guardrail
For an external-trigger area-scan camera (such as **MindVision `MV-UB31GC`**, `onsemi MT9V024`, $752\times 480$, **108 FPS** $\implies t_{\mathrm{readout}} \approx 9.26\text{ ms}$), consecutive triggers must satisfy:
$$T_{\mathrm{trigger}} \ge T_{\mathrm{safe}} = \max\!\left(T_{\min,\mathrm{custom}},\; \tau_{\mathrm{exp}} + \frac{1000}{\mathrm{FPS}_{\max}}\right)$$
Both the MOT Loading GUI (checking $\Delta t$) and Absorption GUI (checking intra-shot 3-frame trigger gap, distinct from inter-shot TOF step) validate timing continuously and diagnose dropped/swapped/duplicated 3-frame triplets.
