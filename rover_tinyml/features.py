"""Shared signal windowing and feature extraction for MPU6050, 4x Encoders & HC-SR04 TinyML models.

Keeping feature math in one module guarantees zero training/runtime skew between
laptop training and Termux Ubuntu 24.04 (ROS 2 Jazzy) deployment.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

WHEEL_NAMES = ("fl", "fr", "rl", "rr")
WHEEL_PAIRS = (
    ("fl", "rl", 6, 8, 10),   # (name_a, name_b, pwm_col, enc_a_col, enc_b_col) -> Left bank
    ("fr", "rr", 7, 9, 11),   # Right bank
)

DEFAULT_METERS_PER_TICK = 0.005105   # pi * 0.065 m / 40 ticks/rev
DEFAULT_ENC_VEL_SCALE = 0.60         # m/s normalizing scale (~cruise 0.55 m/s -> 0.92)

IMU_CHANNELS = (
    "ax",
    "ay",
    "az",
    "gx",
    "gy",
    "gz",
    "pwm_l",
    "pwm_r",
    "enc_fl",
    "enc_fr",
    "enc_rl",
    "enc_rr",
)
IMU_CLASSES = (
    "idle",
    "normal_tile",
    "normal_carpet",
    "slip",
    "stall",
    "bump",
    "lifted",
    "encoder_fault",
)

ECHO_FEATURES = (
    "d_curr",
    "d_median",
    "abs_diff_prev",
    "abs_diff_median",
    "std_5",
    "max_jump",
    "abs_gz",
    "is_extreme",
)


def sanitize_range(value: float, min_range_m: float = 0.02, max_range_m: float = 3.50) -> float:
    """Clamp non-finite or out-of-band HC-SR04 readings into a finite meter range."""
    if not math.isfinite(value) or value < 0.0:
        return max_range_m
    return float(min(max(value, min_range_m), max_range_m))


def compute_encoder_rates(
    prev_ticks: Sequence[int],
    curr_ticks: Sequence[int],
    dt_s: float,
    meters_per_tick: float = DEFAULT_METERS_PER_TICK,
    vel_scale: float = DEFAULT_ENC_VEL_SCALE,
    clamp: float = 2.0,
) -> tuple[float, float, float, float]:
    """Convert cumulative signed tick deltas [FL, FR, RL, RR] into normalized wheel rates."""
    if dt_s <= 1e-4 or vel_scale <= 1e-6:
        return (0.0, 0.0, 0.0, 0.0)
    rates = []
    for i in range(4):
        dticks = float(int(curr_ticks[i]) - int(prev_ticks[i]))
        vel_mps = (dticks * meters_per_tick) / dt_s
        norm = max(-clamp, min(clamp, vel_mps / vel_scale))
        rates.append(float(norm))
    return (rates[0], rates[1], rates[2], rates[3])


def detect_single_encoder_dropout(
    window: np.ndarray,
    *,
    min_pwm_active: float = 0.20,
    min_peer_vel: float = 0.08,
    dead_vel_max: float = 0.05,
) -> list[str]:
    """Deterministically attribute dead optical encoder(s) within a (T, 12) window.

    Checks each same-side wheel pair (FL <-> RL, FR <-> RR): if the side PWM is
    actively driven and one wheel shows near-zero motion while its paired wheel
    is rolling normally, that dead wheel name is returned.
    """
    arr = np.asarray(window, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 12 or arr.shape[0] == 0:
        return []
    mean_abs = np.mean(np.abs(arr), axis=0)
    faulty: list[str] = []
    for name_a, name_b, pwm_col, col_a, col_b in WHEEL_PAIRS:
        if mean_abs[pwm_col] < min_pwm_active:
            continue
        va = float(mean_abs[col_a])
        vb = float(mean_abs[col_b])
        if va <= dead_vel_max and vb >= min_peer_vel:
            faulty.append(name_a)
        elif vb <= dead_vel_max and va >= min_peer_vel:
            faulty.append(name_b)
    return faulty


def build_imu_windows(
    samples: np.ndarray,
    labels: Sequence[int] | None = None,
    window_size: int = 50,
    stride: int = 5,
    min_purity: float = 0.80,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Slice a (N, 12) array into (M, window_size, 12) windows.

    When labels are provided, windows whose majority label covers less than
    ``min_purity`` of the window are dropped to avoid transition noise.
    """
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 2 or samples.shape[1] != len(IMU_CHANNELS):
        raise ValueError(f"Expected (N, {len(IMU_CHANNELS)}) IMU+encoder array, got {samples.shape}")

    n = samples.shape[0]
    if n < window_size:
        empty_x = np.empty((0, window_size, len(IMU_CHANNELS)), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.int32) if labels is not None else None
        return empty_x, empty_y

    if labels is not None:
        labels_arr = np.asarray(labels, dtype=np.int32)
        if len(labels_arr) != n:
            raise ValueError("labels length must match samples length")
    else:
        labels_arr = None

    windows: list[np.ndarray] = []
    win_labels: list[int] = []
    for start in range(0, n - window_size + 1, stride):
        end = start + window_size
        if labels_arr is not None:
            chunk = labels_arr[start:end]
            values, counts = np.unique(chunk, return_counts=True)
            best_idx = int(np.argmax(counts))
            if counts[best_idx] / window_size < min_purity:
                continue
            win_labels.append(int(values[best_idx]))
        windows.append(samples[start:end])

    x = (
        np.asarray(windows, dtype=np.float32)
        if windows
        else np.empty((0, window_size, len(IMU_CHANNELS)), dtype=np.float32)
    )
    y = np.asarray(win_labels, dtype=np.int32) if labels_arr is not None else None
    return x, y


def compute_echo_features(
    history: Iterable[float],
    gz: float = 0.0,
    min_range_m: float = 0.02,
    max_range_m: float = 3.50,
) -> np.ndarray:
    """Compute the 8-element feature vector for the HC-SR04 ghost-echo classifier.

    ``history`` should contain the last ``window_size`` (typically 5) readings
    ordered oldest -> newest.
    """
    vals = [sanitize_range(float(v), min_range_m, max_range_m) for v in history]
    if not vals:
        vals = [max_range_m] * 5
    while len(vals) < 5:
        vals.insert(0, vals[0])
    arr = np.asarray(vals[-5:], dtype=np.float32)

    d_curr = float(arr[-1])
    d_prev = float(arr[-2])
    d_median = float(np.median(arr))
    abs_diff_prev = abs(d_curr - d_prev)
    abs_diff_median = abs(d_curr - d_median)
    std_5 = float(np.std(arr))
    max_jump = float(np.max(np.abs(np.diff(arr))))
    abs_gz = abs(float(gz)) if math.isfinite(gz) else 0.0
    is_extreme = 1.0 if (d_curr <= min_range_m + 0.02 or d_curr >= max_range_m - 0.02) else 0.0

    return np.array(
        [d_curr, d_median, abs_diff_prev, abs_diff_median, std_5, max_jump, abs_gz, is_extreme],
        dtype=np.float32,
    )


def fit_scaler(x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Fit channel-wise mean and std over (M, T, C) or (M, F) training arrays."""
    axes = tuple(range(x.ndim - 1))
    mean = x.mean(axis=axes).astype(np.float32)
    std = np.maximum(x.std(axis=axes), eps).astype(np.float32)
    return mean, std


def apply_scaler(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply channel-wise z-score standardization."""
    return ((x - mean) / std).astype(np.float32)


def export_c_header(tflite_bytes: bytes, symbol_name: str, out_path: str) -> None:
    """Export a TFLite flatbuffer as a C header for optional STM32F446RE TFLM use."""
    hex_lines = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in tflite_bytes[i : i + 12])
        hex_lines.append(f"  {chunk}")
    body = ",\n".join(hex_lines)
    content = (
        f"// Auto-generated by rover_tinyml — do not edit by hand.\n"
        f"#ifndef {symbol_name.upper()}_H_\n"
        f"#define {symbol_name.upper()}_H_\n\n"
        f"#include <stdint.h>\n\n"
        f"alignas(16) const unsigned char {symbol_name}[] = {{\n{body}\n}};\n"
        f"const unsigned int {symbol_name}_len = {len(tflite_bytes)};\n\n"
        f"#endif  // {symbol_name.upper()}_H_\n"
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(content)
