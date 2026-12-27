"""End-to-end verification: 12-ch/8-class synthetic data -> INT8 train -> stall & encoder_fault -> /ws/robot schema."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rover_tinyml.features import (
    IMU_CHANNELS,
    IMU_CLASSES,
    apply_scaler,
    compute_encoder_rates,
    fit_scaler,
)
from rover_tinyml.gateway_adapter import build_gateway_telemetry_envelope
from rover_tinyml.generate_synthetic_data import generate_echo_dataset, generate_imu_dataset
from rover_tinyml.runtime_node import TinyMLInferenceEngine
from rover_tinyml.train_echo_filter import load_echo_csvs, train_numpy_int8_echo
from rover_tinyml.train_imu_classifier import load_imu_csvs, train_numpy_int8_mlp

BACKEND_REPO = ROOT.parent / "Indoor_delivery_bot"


def _validate_envelope(env: dict, label: str) -> None:
    raw = json.dumps(env)
    size_b = len(raw.encode("utf-8"))
    print(f"   [{label}] envelope size: {size_b} bytes (limit 16384)")
    assert size_b < 16384, f"Envelope too large: {size_b}"
    if (BACKEND_REPO / "app" / "gateway" / "protocol.py").exists():
        if str(BACKEND_REPO) not in sys.path:
            sys.path.insert(0, str(BACKEND_REPO))
        from app.gateway.protocol import parse_envelope
        parsed = parse_envelope(raw, max_bytes=16384)
        print(f"   [{label}] PASS: Indoor_delivery_bot parse_envelope() (type={parsed.type}, robot={parsed.robot_id})")
    else:
        print(f"   [{label}] (Skipped backend protocol check: Indoor_delivery_bot repo not found.)")


def main() -> None:
    data_dir = ROOT / "data"
    models_dir = ROOT / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "config" / "tinyml_config.yaml").read_text(encoding="utf-8"))
    cfg["echo_model"]["enabled"] = True   # the pipeline check exercises the model itself; the shipped default is off
    assert len(IMU_CHANNELS) == 12, f"Expected 12 channels, got {len(IMU_CHANNELS)}"
    assert len(IMU_CLASSES) == 8 and "encoder_fault" in IMU_CLASSES

    # Unit check on compute_encoder_rates helper
    rates = compute_encoder_rates([0, 0, 0, 0], [0, 2, 2, 2], dt_s=0.02)
    assert rates[0] == 0.0 and rates[1] > 0.5 and rates[2] > 0.5 and rates[3] > 0.5, f"Bad rates: {rates}"

    print("1) Generating synthetic 12-ch MPU6050+4xEncoder & HC-SR04 datasets...")
    imu_csv = data_dir / "synthetic_imu.csv"
    echo_csv = data_dir / "synthetic_echo.csv"
    generate_imu_dataset(imu_csv, samples_per_class=2000)
    generate_echo_dataset(echo_csv, n_samples=3500)

    print("2) Training & INT8-quantizing 12-ch / 8-class IMU+Encoder health model...")
    from sklearn.model_selection import train_test_split
    x_imu, y_imu = load_imu_csvs([imu_csv], window_size=50, stride=5)
    x_tr, x_va, y_tr, y_va = train_test_split(x_imu, y_imu, test_size=0.2, random_state=42, stratify=y_imu)
    train_numpy_int8_mlp(
        x_tr, y_tr, x_va, y_va,
        out_npz=models_dir / "imu_health_int8.npz",
        out_meta=models_dir / "imu_health_scaler.json",
        epochs=25,
    )

    print("3) Training & INT8-quantizing HC-SR04 ghost-echo filter...")
    x_echo, y_echo = load_echo_csvs([echo_csv])
    ex_tr, ex_va, ey_tr, ey_va = train_test_split(x_echo, y_echo, test_size=0.2, random_state=42, stratify=y_echo)
    em, es = fit_scaler(ex_tr)
    train_numpy_int8_echo(
        apply_scaler(ex_tr, em, es), ey_tr, apply_scaler(ex_va, em, es), ey_va, em, es,
        out_npz=models_dir / "echo_filter_int8.npz",
        out_meta=models_dir / "echo_filter_scaler.json",
        epochs=25,
    )

    print("4) Smoke test A: STALL + Front multipath ghost spike (3.49 m)...")
    engine = TinyMLInferenceEngine(models_dir, cfg)
    stall_idx = int(np.where(y_va == IMU_CLASSES.index("stall"))[0][0])
    stall_win = x_va[stall_idx]
    ghost_hists = {
        "front": [0.95, 0.96, 0.95, 0.94, 3.49],
        "left": [0.62, 0.61, 0.63, 0.62, 0.62],
        "right": [1.10, 1.11, 1.10, 1.12, 1.11],
    }
    engine.evaluate_step(stall_win, ghost_hists, gz=0.01)
    stall_diag, stall_filtered = engine.evaluate_step(stall_win, ghost_hists, gz=0.01)
    assert stall_diag["tinyml"]["flags"]["stall"] is True, f"Expected stall flag: {stall_diag}"
    assert stall_diag["tinyml"]["ekf_v_scale"] == 0.0, f"Expected ekf_v_scale==0.0 on stall: {stall_diag}"
    assert stall_filtered[0] < 1.2, f"Expected front ghost spike rejected, got {stall_filtered[0]}"
    print(f"   PASS: stall=True, ekf_v_scale=0.0, front={stall_filtered[0]:.3f} m (rejected 3.49 m spike)")
    _validate_envelope(
        build_gateway_telemetry_envelope(
            robot_id="rover-01",
            filtered_ranges_m=stall_filtered,
            diagnostics=stall_diag,
            mode="AUTONOMOUS",
            safety_state="SLOW",
            localization_status="TRACKING",
            pose={"x": 1.2, "y": 0.4, "theta": 0.05},
        ),
        "stall",
    )

    print("5) Smoke test B: SINGLE ENCODER FAULT (FL=0, RL healthy) -> MUST keep ekf_v_scale > 0!")
    engine_ef = TinyMLInferenceEngine(models_dir, cfg)
    ef_indices = np.where(y_va == IMU_CLASSES.index("encoder_fault"))[0]
    # Pick a window where FL (col 8) is the dropped wheel to confirm exact attribution
    ef_win = None
    for idx in ef_indices:
        cand = x_va[int(idx)]
        if np.mean(np.abs(cand[:, 8])) < 0.02 and np.mean(np.abs(cand[:, 10])) > 0.15:
            ef_win = cand
            break
    if ef_win is None:
        ef_win = x_va[int(ef_indices[0])]
    clean_hists = {
        "front": [1.80, 1.78, 1.75, 1.72, 1.70],
        "left": [0.84, 0.84, 0.83, 0.84, 0.84],
        "right": [0.81, 0.82, 0.81, 0.82, 0.81],
    }
    engine_ef.evaluate_step(ef_win, clean_hists, gz=0.01)
    ef_diag, ef_filtered = engine_ef.evaluate_step(ef_win, clean_hists, gz=0.01)
    print("   encoder_fault diagnostics:", json.dumps(ef_diag, indent=2))
    assert ef_diag["tinyml"]["flags"]["encoder_fault"] is True, f"Expected encoder_fault flag: {ef_diag}"
    assert ef_diag["tinyml"]["faulty_wheels"], f"Expected non-empty faulty_wheels: {ef_diag}"
    assert ef_diag["tinyml"]["ekf_v_scale"] > 0.0, f"Expected ekf_v_scale > 0 on single encoder fault: {ef_diag}"
    print(f"   PASS: encoder_fault=True, faulty_wheels={ef_diag['tinyml']['faulty_wheels']}, ekf_v_scale={ef_diag['tinyml']['ekf_v_scale']}")
    _validate_envelope(
        build_gateway_telemetry_envelope(
            robot_id="rover-01",
            filtered_ranges_m=ef_filtered,
            diagnostics=ef_diag,
            mode="AUTONOMOUS",
            safety_state="SAFE",
            localization_status="TRACKING",
            pose={"x": 2.4, "y": -2.6, "theta": 0.02},
        ),
        "encoder_fault",
    )
    print("\nALL 12-CH / 8-CLASS TINYML VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
