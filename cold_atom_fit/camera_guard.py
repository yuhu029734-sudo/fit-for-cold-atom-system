# -*- coding: utf-8 -*-
"""Camera hardware frame-rate / trigger-interval guardrails and 3-frame integrity diagnostics.

Provides:
1. Built-in camera presets (default: MindVision MV-UB31GC, onsemi MT9V024, 752x480, 6.0 um, 108 FPS).
2. Capture-timing validation separating intra-shot 3-frame trigger spacing from inter-shot TOF steps,
   and validating continuous fluorescence frame intervals against exposure + sensor readout + safe floor.
3. Automatic 3-frame absorption triplet diagnostics detecting probable dropped triggers, missing probe
   light, swapped Atoms/Light ordering, or repeated/stale hardware buffer frames.
"""

import numpy as np


CAMERA_PRESETS = {
    "MV-UB31GC": {
        "label": "MindVision MV-UB31GC (108 FPS)",
        "sensor": "onsemi MT9V024 752x480 Global Shutter",
        "max_fps": 108.0,
        "readout_ms": 1000.0 / 108.0,
        "default_min_trigger_ms": 50.0,
        "pixel_um": 6.0,
        "bit_depth": 8,
        "exposure_min_ms": 0.0176,
        "exposure_max_ms": 270.7,
    },
    "Custom": {
        "label": "Custom Camera",
        "sensor": "User Defined",
        "max_fps": 60.0,
        "readout_ms": 1000.0 / 60.0,
        "default_min_trigger_ms": 50.0,
        "pixel_um": 6.0,
        "bit_depth": 8,
        "exposure_min_ms": 0.01,
        "exposure_max_ms": 1000.0,
    },
}


def validate_capture_timing(
    interval_ms,
    exposure_us=200.0,
    max_fps=108.0,
    min_trigger_ms=50.0,
    mode="three_frame_trigger",
):
    """Validate an inter-frame camera interval against exposure, readout, and practical trigger floor.

    Parameters
    ----------
    interval_ms : float
        Actual time between consecutive camera triggers/exposures in milliseconds.
        For absorption imaging, this is the intra-shot gap between Atoms/Light/Dark (e.g. wave.wait),
        NOT the inter-shot TOF step. For MOT loading, this is the continuous frame step dt_s * 1000.
    exposure_us : float
        Camera exposure time in microseconds.
    max_fps : float
        Camera rated maximum frame rate (frames per second).
    min_trigger_ms : float
        Measured practical minimum safe hardware trigger/transfer interval (ms), e.g. 50 ms.
    mode : str
        'three_frame_trigger' or 'continuous_frame'.
    """
    iv = float(interval_ms)
    exp_us = float(exposure_us)
    fps = float(max_fps)
    min_trig = float(min_trigger_ms)

    if iv <= 0.0:
        raise ValueError("Capture interval must be positive (ms).")
    if exp_us < 0.0:
        raise ValueError("Exposure time cannot be negative (us).")
    if fps <= 0.0:
        raise ValueError("Camera max FPS must be positive.")
    if min_trig < 0.0:
        raise ValueError("Minimum safe trigger interval cannot be negative (ms).")

    readout_ms = 1000.0 / fps
    exp_ms = exp_us / 1000.0
    theoretical_min_ms = exp_ms + readout_ms
    safe_min_ms = max(min_trig, theoretical_min_ms)
    ok = iv >= safe_min_ms

    if ok:
        return {
            "ok": True,
            "level": "ok",
            "mode": mode,
            "interval_ms": iv,
            "exposure_ms": exp_ms,
            "readout_ms": readout_ms,
            "theoretical_min_ms": theoretical_min_ms,
            "safe_min_ms": safe_min_ms,
            "message_en": (
                f"Camera timing OK: interval {iv:g} ms >= safe minimum {safe_min_ms:.2f} ms "
                f"(exp {exp_ms:.2f} ms + readout {readout_ms:.2f} ms, floor {min_trig:g} ms)."
            ),
            "message_zh": (
                f"相机触发间隔安全：{iv:g} ms >= 安全下限 {safe_min_ms:.2f} ms"
                f"（曝光 {exp_ms:.2f} ms + 读出 {readout_ms:.2f} ms，触发下限 {min_trig:g} ms）。"
            ),
        }

    if mode == "continuous_frame":
        msg_en = (
            f"Camera frame-rate warning: frame interval dt = {iv:g} ms is below safe minimum "
            f"{safe_min_ms:.2f} ms (max {fps:g} FPS, exp {exp_ms:.2f} ms, floor {min_trig:g} ms); "
            "actual capture may drop frames or distort the time axis."
        )
        msg_zh = (
            f"相机帧率超限告警：连拍间隔 Δt = {iv:g} ms 小于安全下限 {safe_min_ms:.2f} ms"
            f"（满帧 {fps:g} FPS，曝光 {exp_ms:.2f} ms，安全触发下限 {min_trig:g} ms），"
            "实际采集可能丢帧或导致时间轴失真。"
        )
    else:
        msg_en = (
            f"Trigger-interval error risk: 3-frame gap {iv:g} ms is shorter than camera safe minimum "
            f"{safe_min_ms:.2f} ms (exp {exp_ms:.2f} ms + readout {readout_ms:.2f} ms, floor {min_trig:g} ms); "
            "hardware triggers may be dropped, causing missing or misaligned Atoms/Light/Dark frames."
        )
        msg_zh = (
            f"三帧触发间隔过短告警：当前三帧间隔 {iv:g} ms < 相机安全下限 {safe_min_ms:.2f} ms"
            f"（曝光 {exp_ms:.2f} ms + 读出 {readout_ms:.2f} ms，安全下限 {min_trig:g} ms），"
            "硬件外触发极易漏帧，导致 Atoms/Light/Dark 缺帧或错位。"
        )

    return {
        "ok": False,
        "level": "error",
        "mode": mode,
        "interval_ms": iv,
        "exposure_ms": exp_ms,
        "readout_ms": readout_ms,
        "theoretical_min_ms": theoretical_min_ms,
        "safe_min_ms": safe_min_ms,
        "message_en": msg_en,
        "message_zh": msg_zh,
    }


def diagnose_absorption_triplet(atoms, light, dark, saturation_limit=255.0):
    """Inspect an (Atoms, Light, Dark) 2D triplet for dropped-trigger / ordering anomalies.

    Returns a dictionary containing:
    - ok: bool (True if no structural anomaly detected)
    - codes: list of warning code strings
    - messages_en / messages_zh: concise human-readable diagnostic messages
    - metrics: diagnostic summary numbers
    """
    a = np.asarray(atoms, dtype=np.float64)
    l = np.asarray(light, dtype=np.float64)
    d = np.asarray(dark, dtype=np.float64)
    if not (a.shape == l.shape == d.shape) or a.ndim != 2:
        raise ValueError(f"Triplet frames must have identical 2D shape: {a.shape}, {l.shape}, {d.shape}")

    codes = []
    messages_en = []
    messages_zh = []

    diff_al = float(np.mean(np.abs(a - l)))
    diff_ad = float(np.mean(np.abs(a - d)))
    diff_ld = float(np.mean(np.abs(l - d)))
    mean_ref = float(np.mean(l - d))
    max_ref = float(np.max(l - d)) if l.size else 0.0

    if diff_al < 0.25 or diff_ad < 0.25 or diff_ld < 0.25:
        codes.append("duplicate_frames")
        messages_en.append(
            "Nearly identical frames detected inside triplet (possible stale buffer or dropped trigger)."
        )
        messages_zh.append(
            "三帧中存在高度重复图像（疑似硬件丢触发导致缓存旧帧复用）。"
        )

    if mean_ref < 2.0 and max_ref < 8.0:
        codes.append("light_dark_collapsed")
        messages_en.append(
            "Reference Light frame is indistinguishable from Dark frame (missing probe pulse or shifted triplet)."
        )
        messages_zh.append(
            "参考光 (Light) 与暗场 (Dark) 亮度几乎一致（疑似无探测光脉冲或三帧错位）。"
        )

    ref = l - d
    bright_thresh = max(5.0, 0.1 * max_ref)
    bright_mask = ref > bright_thresh
    pos_frac = 0.0
    if np.any(bright_mask):
        dark_std = max(float(np.std(d)), 1.0)
        sig_thresh = max(3.0 * dark_std, 4.0)
        delta_al = a - l
        sig_mask = bright_mask & (np.abs(delta_al) > sig_thresh)
        if int(np.sum(sig_mask)) >= 20:
            pos_frac = float(np.mean(delta_al[sig_mask] > 0.0))
            net_diff = float(np.sum(delta_al[sig_mask]))
            if pos_frac > 0.70 and net_diff > 0.0:
                codes.append("atoms_brighter_than_light")
                messages_en.append(
                    "Atoms frame is systematically brighter than Light frame (Atoms/Light may be swapped or shifted)."
                )
                messages_zh.append(
                    "原子像 (Atoms) 明显亮于参考光 (Light)（疑似 Atoms/Light 顺序颠倒或跨周期错帧）。"
                )

    return {
        "ok": len(codes) == 0,
        "codes": codes,
        "messages_en": messages_en,
        "messages_zh": messages_zh,
        "metrics": {
            "mean_abs_diff_atoms_light": diff_al,
            "mean_abs_diff_atoms_dark": diff_ad,
            "mean_abs_diff_light_dark": diff_ld,
            "mean_light_minus_dark": mean_ref,
            "bright_pos_fraction": pos_frac,
            "saturation_limit": float(saturation_limit),
        },
    }
