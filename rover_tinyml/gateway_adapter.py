"""Adapter matching Indoor_delivery_bot's /ws/robot TelemetryPayload (v1 protocol).

See Indoor_delivery_bot/app/gateway/protocol.py:
  - ultrasonic: list[float], strictly finite and >= 0
  - diagnostics: dict[str, Any] (free-form JSON, kept compact < 1 KB)
  - envelope max_bytes default: 16384
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Sequence
import uuid


def _safe_float(value: float, fallback: float = 0.0, min_val: float | None = None, max_val: float | None = None) -> float:
    if not math.isfinite(value):
        v = fallback
    else:
        v = float(value)
    if min_val is not None:
        v = max(v, min_val)
    if max_val is not None:
        v = min(v, max_val)
    return round(v, 4)


def build_tinyml_diagnostics(
    *,
    imu_label: str,
    imu_confidence: float,
    imu_probs: dict[str, float],
    stall_detected: bool,
    slip_detected: bool,
    bump_detected: bool,
    lifted_detected: bool,
    echo_conf: list[float],
    velocity_gate_scale: float,
    inference_ms: float,
    backend_name: str,
    encoder_fault_detected: bool = False,
    faulty_wheels: Sequence[str] = (),
) -> dict[str, Any]:
    """Build compact diagnostics sub-object safe for TelemetryPayload.diagnostics."""
    return {
        "tinyml": {
            "state": imu_label,
            "confidence": _safe_float(imu_confidence, 0.0, 0.0, 1.0),
            "surface": (
                "carpet" if imu_label == "normal_carpet"
                else "tile" if imu_label == "normal_tile"
                else "unknown"
            ),
            "flags": {
                "stall": bool(stall_detected),
                "slip": bool(slip_detected),
                "bump": bool(bump_detected),
                "lifted": bool(lifted_detected),
                "encoder_fault": bool(encoder_fault_detected),
            },
            "faulty_wheels": [str(w) for w in faulty_wheels],
            "echo_conf": {
                "front": _safe_float(echo_conf[0], 0.0, 0.0, 1.0),
                "left": _safe_float(echo_conf[1], 0.0, 0.0, 1.0),
                "right": _safe_float(echo_conf[2], 0.0, 0.0, 1.0),
            },
            "probs": {k: _safe_float(v, 0.0, 0.0, 1.0) for k, v in imu_probs.items()},
            "ekf_v_scale": _safe_float(velocity_gate_scale, 1.0, 0.0, 1.5),
            "inference_ms": _safe_float(inference_ms, 0.0, 0.0),
            "runtime": backend_name,
        }
    }


def build_gateway_telemetry_envelope(
    *,
    robot_id: str,
    filtered_ranges_m: list[float],
    diagnostics: dict[str, Any],
    mode: str = "AUTONOMOUS",
    safety_state: str = "SAFE",
    localization_status: str = "TRACKING",
    pose: dict[str, float] | None = None,
    controller_connected: bool = True,
    message_id: str | None = None,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """Return a version-1 /ws/robot telemetry envelope conforming to protocol.py."""
    safe_ranges = [_safe_float(r, fallback=3.5, min_val=0.0) for r in filtered_ranges_m]
    ts = (timestamp or datetime.now(timezone.utc)).astimezone(timezone.utc)
    payload: dict[str, Any] = {
        "mode": mode,
        "controller_connected": bool(controller_connected),
        "safety_state": safety_state,
        "localization_status": localization_status,
        "ultrasonic": safe_ranges,
        "diagnostics": diagnostics,
    }
    if pose is not None:
        payload["pose"] = {
            "x": _safe_float(pose["x"]),
            "y": _safe_float(pose["y"]),
            "theta": _safe_float(pose["theta"]),
        }
    return {
        "version": 1,
        "type": "telemetry",
        "message_id": message_id or f"tinyml-{uuid.uuid4().hex[:16]}",
        "robot_id": robot_id,
        "timestamp": ts.isoformat().replace("+00:00", "Z"),
        "payload": payload,
    }
