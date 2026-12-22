"""Generate realistic synthetic 12-channel MPU6050 + PWM + 4x Encoder & HC-SR04 datasets.

NOTE: Synthetic data validates the logger schema, windowing, quantization, faulty_wheels
attribution, runtime latency, and backend payload contract. Always retrain on real logged
robot sessions (via `python3 -m rover_tinyml.data_logger_node`) before autonomous runs!
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from rover_tinyml.features import IMU_CHANNELS, IMU_CLASSES

GRAVITY = 9.80665


def generate_imu_dataset(out_csv: Path, seed: int = 42, samples_per_class: int = 2500) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    dt = 0.02  # 50 Hz
    t = 0.0

    for label_idx, label_name in enumerate(IMU_CLASSES):
        dropped_wheel = 0
        for i in range(samples_per_class):
            t += dt
            if label_name == "idle":
                pwm_l, pwm_r = 0.0, 0.0
                ax = rng.normal(0.0, 0.04)
                ay = rng.normal(0.0, 0.04)
                az = rng.normal(GRAVITY, 0.05)
                gx = rng.normal(0.0, 0.008)
                gy = rng.normal(0.0, 0.008)
                gz = rng.normal(0.0, 0.006)
                enc_fl, enc_fr, enc_rl, enc_rr = [float(rng.normal(0.0, 0.005)) for _ in range(4)]

            elif label_name == "normal_tile":
                drive = rng.uniform(0.38, 0.62)
                turn = rng.uniform(-0.10, 0.10)
                pwm_l = float(np.clip(drive - turn, -0.65, 0.65))
                pwm_r = float(np.clip(drive + turn, -0.65, 0.65))
                ax = rng.normal(0.05, 0.22)
                ay = rng.normal(0.0, 0.18)
                az = rng.normal(GRAVITY, 0.30)
                gx = rng.normal(0.0, 0.04)
                gy = rng.normal(0.0, 0.05)
                gz = rng.normal(turn * 2.2, 0.05)
                # Encoders track side PWM cleanly (~1.0x gain on smooth tile)
                enc_fl = float(pwm_l * rng.normal(1.00, 0.04))
                enc_rl = float(pwm_l * rng.normal(0.99, 0.04))
                enc_fr = float(pwm_r * rng.normal(1.00, 0.04))
                enc_rr = float(pwm_r * rng.normal(0.99, 0.04))

            elif label_name == "normal_carpet":
                drive = rng.uniform(0.45, 0.65)
                turn = rng.uniform(-0.12, 0.12)
                pwm_l = float(np.clip(drive - turn, -0.65, 0.65))
                pwm_r = float(np.clip(drive + turn, -0.65, 0.65))
                ax = rng.normal(0.02, 0.45)
                ay = rng.normal(0.0, 0.38)
                az = rng.normal(GRAVITY, 0.65)
                gx = rng.normal(0.0, 0.09)
                gy = rng.normal(0.0, 0.10)
                gz = rng.normal(turn * 1.6, 0.09)
                # Higher rolling resistance lowers wheel speed to ~0.82-0.88x PWM
                enc_fl = float(pwm_l * rng.normal(0.84, 0.05))
                enc_rl = float(pwm_l * rng.normal(0.83, 0.05))
                enc_fr = float(pwm_r * rng.normal(0.84, 0.05))
                enc_rr = float(pwm_r * rng.normal(0.83, 0.05))

            elif label_name == "slip":
                drive = rng.uniform(0.45, 0.65)
                turn = rng.uniform(-0.18, 0.18)
                pwm_l = float(np.clip(drive - turn, -0.65, 0.65))
                pwm_r = float(np.clip(drive + turn, -0.65, 0.65))
                # Wheel spin: chatter + front wheels spin ~1.45x faster than rear/chassis!
                ax = rng.normal(0.0, 0.72) + 0.5 * np.sin(2.0 * np.pi * 12.0 * t)
                ay = rng.normal(0.0, 0.55)
                az = rng.normal(GRAVITY, 0.85)
                gx = rng.normal(0.0, 0.14)
                gy = rng.normal(0.0, 0.15)
                gz = rng.normal(rng.choice([-0.85, 0.85]) + turn * 0.4, 0.22)
                enc_fl = float(pwm_l * rng.normal(1.45, 0.10))
                enc_fr = float(pwm_r * rng.normal(1.45, 0.10))
                enc_rl = float(pwm_l * rng.normal(0.95, 0.08))
                enc_rr = float(pwm_r * rng.normal(0.95, 0.08))

            elif label_name == "stall":
                # Motors commanded hard, chassis jammed & all 4 optical encoders near 0!
                drive = rng.uniform(0.42, 0.65)
                pwm_l = float(drive)
                pwm_r = float(drive)
                ax = rng.normal(-0.08, 0.07)
                ay = rng.normal(0.0, 0.06)
                az = rng.normal(GRAVITY, 0.08)
                gx = rng.normal(0.0, 0.015)
                gy = rng.normal(0.0, 0.015)
                gz = rng.normal(0.0, 0.012)
                enc_fl, enc_fr, enc_rl, enc_rr = [float(abs(rng.normal(0.0, 0.012))) for _ in range(4)]

            elif label_name == "bump":
                drive = rng.uniform(0.35, 0.60)
                pwm_l = float(drive)
                pwm_r = float(drive)
                phase = i % 50
                in_shock = 15 <= phase <= 21
                spike = 4.2 if in_shock else 0.0
                sign = 1.0 if (i // 50) % 2 == 0 else -1.0
                ax = rng.normal(-spike * 0.75, 0.35)
                ay = rng.normal(sign * spike * 0.35, 0.30)
                az = rng.normal(GRAVITY + sign * spike * 0.6, 0.50)
                gx = rng.normal(sign * spike * 0.12, 0.12)
                gy = rng.normal(spike * 0.18, 0.12)
                gz = rng.normal(sign * spike * 0.10, 0.10)
                # Transient ±15% wheel-tick dip/rebound aligned with shock spike
                bump_factor = rng.choice([0.85, 1.15]) if in_shock else 1.0
                enc_fl = float(pwm_l * bump_factor * rng.normal(1.0, 0.04))
                enc_fr = float(pwm_r * bump_factor * rng.normal(1.0, 0.04))
                enc_rl = float(pwm_l * rng.normal(1.0, 0.04))
                enc_rr = float(pwm_r * rng.normal(1.0, 0.04))

            elif label_name == "lifted":
                # Picked up: tilted gravity + free-spinning unloaded wheels >= 1.15x PWM!
                drive = rng.uniform(0.28, 0.55)
                pwm_l = float(drive)
                pwm_r = float(drive)
                tilt = rng.uniform(0.28, 0.55)
                ax = rng.normal(GRAVITY * np.sin(tilt), 0.18)
                ay = rng.normal(rng.uniform(-1.8, 1.8), 0.18)
                az = rng.normal(GRAVITY * np.cos(tilt), 0.22)
                gx = rng.normal(0.0, 0.28)
                gy = rng.normal(0.0, 0.28)
                gz = rng.normal(0.0, 0.22)
                spin = rng.uniform(1.18, 1.48)
                enc_fl = float(pwm_l * spin * rng.normal(1.0, 0.04))
                enc_fr = float(pwm_r * spin * rng.normal(1.0, 0.04))
                enc_rl = float(pwm_l * spin * rng.normal(1.0, 0.04))
                enc_rr = float(pwm_r * spin * rng.normal(1.0, 0.04))

            else:  # encoder_fault: rotate which single wheel drops out every 100 samples (2 windows)
                if i % 100 == 0:
                    dropped_wheel = (i // 100) % 4
                drive = rng.uniform(0.36, 0.62)
                turn = rng.uniform(-0.08, 0.08)
                pwm_l = float(np.clip(drive - turn, -0.65, 0.65))
                pwm_r = float(np.clip(drive + turn, -0.65, 0.65))
                # Chassis & IMU look totally normal — only ONE encoder dies to 0.0!
                ax = rng.normal(0.05, 0.22)
                ay = rng.normal(0.0, 0.18)
                az = rng.normal(GRAVITY, 0.30)
                gx = rng.normal(0.0, 0.04)
                gy = rng.normal(0.0, 0.05)
                gz = rng.normal(turn * 2.1, 0.05)
                encs = [
                    float(pwm_l * rng.normal(1.00, 0.04)),
                    float(pwm_r * rng.normal(1.00, 0.04)),
                    float(pwm_l * rng.normal(0.99, 0.04)),
                    float(pwm_r * rng.normal(0.99, 0.04)),
                ]
                encs[dropped_wheel] = 0.0
                enc_fl, enc_fr, enc_rl, enc_rr = encs

            rows.append([
                f"{t:.4f}",
                f"{ax:.5f}", f"{ay:.5f}", f"{az:.5f}",
                f"{gx:.5f}", f"{gy:.5f}", f"{gz:.5f}",
                f"{pwm_l:.4f}", f"{pwm_r:.4f}",
                f"{enc_fl:.4f}", f"{enc_fr:.4f}", f"{enc_rl:.4f}", f"{enc_rr:.4f}",
                label_idx, label_name,
            ])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp_s", *IMU_CHANNELS, "label_id", "label_name"])
        writer.writerows(rows)


def generate_echo_dataset(out_csv: Path, seed: int = 123, n_samples: int = 4000) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    sensors = ("front", "left", "right")
    t = 0.0
    dt = 0.09  # ~11 Hz per sensor sweep

    for i in range(n_samples):
        t += dt
        sensor = sensors[i % 3]
        base = float(rng.uniform(0.25, 2.60))
        gz = float(rng.normal(0.0, 0.25))
        slope = float(rng.uniform(-0.08, 0.08))
        hist = [np.clip(base + slope * k + rng.normal(0.0, 0.025), 0.02, 3.50) for k in range(5)]

        is_ghost = rng.random() < 0.30
        if is_ghost:
            kind = rng.choice(["multipath_high", "spike_low", "ceiling_drop", "noisy_burst"])
            if kind == "multipath_high":
                hist[-1] = float(np.clip(hist[-2] + rng.uniform(0.75, 2.10), 0.02, 3.50))
            elif kind == "spike_low":
                hist[-1] = float(np.clip(hist[-2] - rng.uniform(0.65, 1.80), 0.02, 3.50))
            elif kind == "ceiling_drop":
                hist[-1] = float(rng.choice([0.02, 3.50]))
            else:
                hist = [float(np.clip(base + rng.uniform(-0.9, 0.9), 0.02, 3.50)) for _ in range(5)]
            label = 0
        else:
            if rng.random() < 0.15:
                gz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.3))
                turn_slope = float(rng.uniform(0.10, 0.22))
                hist = [np.clip(base + turn_slope * k + rng.normal(0.0, 0.03), 0.05, 3.20) for k in range(5)]
            label = 1

        rows.append([
            f"{t:.4f}",
            sensor,
            *[f"{v:.4f}" for v in hist],
            f"{gz:.5f}",
            label,
        ])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp_s", "sensor", "d0", "d1", "d2", "d3", "d4", "gz", "is_valid"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic 12-ch MPU6050+4xEncoder & HC-SR04 datasets")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--samples-per-class", type=int, default=2500)
    parser.add_argument("--echo-samples", type=int, default=4000)
    args = parser.parse_args()

    imu_path = args.out_dir / "synthetic_imu.csv"
    echo_path = args.out_dir / "synthetic_echo.csv"
    generate_imu_dataset(imu_path, samples_per_class=args.samples_per_class)
    generate_echo_dataset(echo_path, n_samples=args.echo_samples)
    print(f"Wrote {imu_path} ({args.samples_per_class * len(IMU_CLASSES)} rows, {len(IMU_CHANNELS)} ch)")
    print(f"Wrote {echo_path} ({args.echo_samples} rows)")


if __name__ == "__main__":
    main()
