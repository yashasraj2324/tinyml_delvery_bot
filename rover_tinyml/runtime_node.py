"""TinyML Inference Engine + ROS 2 Jazzy Runtime Node (Ubuntu 24.04 / Termux).

Auto-loads whichever runtime is available on the phone without pulling full TensorFlow:
  1. ai_edge_litert.interpreter  (LiteRT — recommended on Ubuntu 24.04 ARM64)
  2. tflite_runtime.interpreter
  3. tensorflow.lite
  4. Pure NumPy INT8 fallback    (loads *.npz generated with --backend numpy-int8)

Subscribes:
  - /imu/data_raw          (sensor_msgs/Imu, locked 50 Hz)
  - /wheel_ticks           (std_msgs/Int32MultiArray [FL, FR, RL, RR], locked 50 Hz)
  - /motors/pwm_feedback   (std_msgs/Int16MultiArray [pwm_L, pwm_R])
  - /range/{front,left,right} (sensor_msgs/Range)

Publishes:
  - /tinyml/state          (std_msgs/String JSON)
  - /tinyml/diagnostics    (std_msgs/String JSON ready for /ws/robot TelemetryPayload.diagnostics)
  - /range/{front,left,right}/filtered  (sensor_msgs/Range)
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import yaml

from rover_tinyml.features import (
    DEFAULT_ENC_VEL_SCALE,
    DEFAULT_METERS_PER_TICK,
    IMU_CLASSES,
    apply_scaler,
    compute_echo_features,
    compute_encoder_rates,
    detect_single_encoder_dropout,
    sanitize_range,
)
from rover_tinyml.gateway_adapter import build_tinyml_diagnostics


def _load_tflite_interpreter(model_path: Path):
    for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            mod = __import__(mod_name, fromlist=["Interpreter"])
            interp = mod.Interpreter(model_path=str(model_path))
            interp.allocate_tensors()
            return interp, mod_name.split(".")[0]
        except ImportError:
            continue
    try:
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=str(model_path))
        interp.allocate_tensors()
        return interp, "tensorflow.lite"
    except ImportError as exc:
        raise RuntimeError(
            "No LiteRT / TFLite runtime installed. Run `pip install ai-edge-litert` "
            "or train/deploy with `--backend numpy-int8`."
        ) from exc


def pop_fresh(fresh: dict, sensor: str) -> bool:
    """True once per new raw sample for ``sensor`` (consumes the flag)."""
    if fresh.get(sensor):
        fresh[sensor] = False
        return True
    return False


def select_filtered_range(hist: list[float], p_valid: float, min_r: float, max_r: float,
                         valid_thr: float, enabled: bool) -> float:
    """Filtered range for one sensor.

    With the echo model disabled (default until it is trained on real data) the reading is only
    sanitised (inf/NaN -> max range), never replaced: a synthetic-only model must not be able to hide
    a real near obstacle behind a 5-sample median.
    """
    curr = sanitize_range(hist[-1], min_r, max_r)
    if not enabled or p_valid >= valid_thr:
        return curr
    return float(np.median([sanitize_range(v, min_r, max_r) for v in hist[-5:]]))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.maximum(e.sum(), 1e-12)


class TinyMLInferenceEngine:
    """Framework-agnostic 12-ch INT8 inference engine (unit-testable without ROS 2)."""

    def __init__(self, models_dir: Path, cfg: dict) -> None:
        self.cfg = cfg
        self.imu_meta = json.loads((models_dir / "imu_health_scaler.json").read_text(encoding="utf-8"))
        self.echo_meta = json.loads((models_dir / "echo_filter_scaler.json").read_text(encoding="utf-8"))

        self.imu_mean = np.asarray(self.imu_meta["scaler_mean"], dtype=np.float32)
        self.imu_std = np.asarray(self.imu_meta["scaler_std"], dtype=np.float32)
        self.imu_classes = tuple(self.imu_meta.get("classes", IMU_CLASSES))

        self.echo_mean = np.asarray(self.echo_meta["scaler_mean"], dtype=np.float32)
        self.echo_std = np.asarray(self.echo_meta["scaler_std"], dtype=np.float32)

        self.imu_backend = self.imu_meta["backend"]
        self.echo_backend = self.echo_meta["backend"]
        self.runtime_label = self.imu_backend

        if self.imu_backend == "tflite_int8":
            self._imu_interp, rt = _load_tflite_interpreter(models_dir / self.imu_meta["model_file"])
            self._imu_in = self._imu_interp.get_input_details()[0]
            self._imu_out = self._imu_interp.get_output_details()[0]
            self.runtime_label = f"{rt}:int8"
        else:
            data = np.load(models_dir / self.imu_meta["model_file"])
            self._imu_weights = {k: data[k] for k in data.files}

        if self.echo_backend == "tflite_int8":
            self._echo_interp, _ = _load_tflite_interpreter(models_dir / self.echo_meta["model_file"])
            self._echo_in = self._echo_interp.get_input_details()[0]
            self._echo_out = self._echo_interp.get_output_details()[0]
        else:
            data = np.load(models_dir / self.echo_meta["model_file"])
            self._echo_weights = {k: data[k] for k in data.files}

        # Debounce counters prevent single-window glitches from triggering EKF stops/faults.
        self._debounce = {k: 0 for k in ("stall", "slip", "bump", "lifted", "encoder_fault")}
        self._req_windows = int(cfg["safety_gating"]["debounce_windows"])
        self._enc_req_windows = int(cfg["safety_gating"].get("encoder_dropout_streak_windows", self._req_windows))

    def predict_imu(self, window: np.ndarray) -> tuple[str, float, dict[str, float]]:
        """Run INT8 inference on a (window_size, 12) float32 IMU+PWM+Encoder window."""
        if self.imu_backend == "tflite_int8":
            x = apply_scaler(window.astype(np.float32), self.imu_mean, self.imu_std)[None, :, :]
            in_scale = self.imu_meta["input_quant"]["scale"]
            in_zp = self.imu_meta["input_quant"]["zero_point"]
            out_scale = self.imu_meta["output_quant"]["scale"]
            out_zp = self.imu_meta["output_quant"]["zero_point"]
            q_in = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)
            self._imu_interp.set_tensor(self._imu_in["index"], q_in)
            self._imu_interp.invoke()
            q_out = self._imu_interp.get_tensor(self._imu_out["index"])[0]
            probs = (q_out.astype(np.float32) - out_zp) * out_scale
            probs = np.clip(probs, 0.0, 1.0)
            probs = probs / max(float(probs.sum()), 1e-12)
        else:
            mean = window.mean(axis=0)
            std = window.std(axis=0)
            ptp = window.max(axis=0) - window.min(axis=0)
            feat = np.concatenate([mean, std, ptp], axis=0).astype(np.float32)
            h = apply_scaler(feat, self.imu_mean, self.imu_std)
            scales = self.imu_meta["layer_scales"]
            for idx, sc in enumerate(scales):
                w = self._imu_weights[f"W{idx}"].astype(np.float32) * sc["w_scale"]
                b = self._imu_weights[f"b{idx}"].astype(np.float32) * sc["b_scale"]
                h = h @ w + b
                if idx < len(scales) - 1:
                    h = np.maximum(0.0, h)
            probs = _softmax(h)

        best_idx = int(np.argmax(probs))
        prob_map = {cls: float(probs[i]) for i, cls in enumerate(self.imu_classes)}
        return self.imu_classes[best_idx], float(probs[best_idx]), prob_map

    def predict_echo_valid_prob(self, history: list[float], gz: float) -> float:
        """Return probability in [0, 1] that the latest HC-SR04 reading is a real echo."""
        min_r = float(self.cfg["echo_model"]["min_range_m"])
        max_r = float(self.cfg["echo_model"]["max_range_m"])
        feat = compute_echo_features(history, gz=gz, min_range_m=min_r, max_range_m=max_r)
        x = apply_scaler(feat, self.echo_mean, self.echo_std)
        if self.echo_backend == "tflite_int8":
            in_scale = self.echo_meta["input_quant"]["scale"]
            in_zp = self.echo_meta["input_quant"]["zero_point"]
            out_scale = self.echo_meta["output_quant"]["scale"]
            out_zp = self.echo_meta["output_quant"]["zero_point"]
            q_in = np.clip(np.round(x[None, :] / in_scale + in_zp), -128, 127).astype(np.int8)
            self._echo_interp.set_tensor(self._echo_in["index"], q_in)
            self._echo_interp.invoke()
            q_out = self._echo_interp.get_tensor(self._echo_out["index"])[0, 0]
            return float(np.clip((float(q_out) - out_zp) * out_scale, 0.0, 1.0))

        h = x
        scales = self.echo_meta["layer_scales"]
        for idx, sc in enumerate(scales):
            w = self._echo_weights[f"W{idx}"].astype(np.float32) * sc["w_scale"]
            b = self._echo_weights[f"b{idx}"].astype(np.float32) * sc["b_scale"]
            h = h @ w + b
            if idx < len(scales) - 1:
                h = np.maximum(0.0, h)
        logit = float(np.clip(h[0], -30.0, 30.0))
        return 1.0 / (1.0 + float(np.exp(-logit)))

    def evaluate_step(
        self,
        imu_window: np.ndarray,
        range_histories: dict[str, list[float]],
        gz: float,
    ) -> tuple[dict, list[float]]:
        """Run both models + faulty_wheels attribution and return (diagnostics_dict, filtered_ranges)."""
        t0 = time.perf_counter()
        label, conf, probs = self.predict_imu(imu_window)

        gates = self.cfg["safety_gating"]
        faulty_wheels = detect_single_encoder_dropout(
            imu_window,
            min_pwm_active=float(gates.get("encoder_min_pwm_active", 0.20)),
            min_peer_vel=float(gates.get("encoder_min_peer_vel", 0.08)),
            dead_vel_max=float(gates.get("encoder_dead_vel_max", 0.05)),
        )

        raw_flags = {
            "stall": probs.get("stall", 0.0) >= float(gates["stall_prob_threshold"]),
            "slip": probs.get("slip", 0.0) >= float(gates["slip_prob_threshold"]),
            "bump": probs.get("bump", 0.0) >= float(gates["bump_prob_threshold"]),
            "lifted": probs.get("lifted", 0.0) >= float(gates["lifted_prob_threshold"]),
            "encoder_fault": (
                probs.get("encoder_fault", 0.0) >= float(gates.get("encoder_fault_prob_threshold", 0.70))
                or len(faulty_wheels) > 0
            ),
        }
        flags = {}
        for k, hit in raw_flags.items():
            self._debounce[k] = self._debounce[k] + 1 if hit else 0
            req = self._enc_req_windows if k == "encoder_fault" else self._req_windows
            flags[k] = self._debounce[k] >= req

        active_faulty = faulty_wheels if flags["encoder_fault"] else []

        # CRITICAL EKF VELOCITY GATE INVARIANT:
        #   stall / lifted        -> 0.0  (hard freeze linear odometry prediction!)
        #   slip                  -> 0.35 (attenuate until traction returns)
        #   single encoder_fault  -> > 0  (1.0 tile / 0.88 carpet; EKF uses healthy partner!)
        if flags["stall"] or flags["lifted"]:
            v_scale = 0.0
        elif flags["slip"]:
            v_scale = 0.35
        elif label == "normal_carpet":
            v_scale = 0.88
        else:
            v_scale = 1.0

        min_r = float(self.cfg["echo_model"]["min_range_m"])
        max_r = float(self.cfg["echo_model"]["max_range_m"])
        valid_thr = float(self.cfg["echo_model"]["valid_threshold"])
        echo_enabled = bool(self.cfg["echo_model"].get("enabled", False))

        echo_confs: list[float] = []
        filtered: list[float] = []
        for sensor in ("front", "left", "right"):
            hist = range_histories.get(sensor, [max_r])
            p_valid = self.predict_echo_valid_prob(hist, gz=gz)
            echo_confs.append(p_valid)
            filtered.append(select_filtered_range(hist, p_valid, min_r, max_r, valid_thr, echo_enabled))

        infer_ms = (time.perf_counter() - t0) * 1000.0
        diag = build_tinyml_diagnostics(
            imu_label=label,
            imu_confidence=conf,
            imu_probs=probs,
            stall_detected=flags["stall"],
            slip_detected=flags["slip"],
            bump_detected=flags["bump"],
            lifted_detected=flags["lifted"],
            encoder_fault_detected=flags["encoder_fault"],
            faulty_wheels=active_faulty,
            echo_conf=echo_confs,
            velocity_gate_scale=v_scale,
            inference_ms=infer_ms,
            backend_name=self.runtime_label,
        )
        return diag, filtered


def run_ros_node(cfg_path: Path, models_dir: Path) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, Range
    from std_msgs.msg import Int16MultiArray, Int32MultiArray, String

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    engine = TinyMLInferenceEngine(models_dir, cfg)
    imu_cfg = cfg["imu_model"]
    win_len = int(imu_cfg["window_size"])
    pwm_scale = float(imu_cfg["pwm_scale"])
    meters_per_tick = float(imu_cfg.get("meters_per_tick", DEFAULT_METERS_PER_TICK))
    enc_vel_scale = float(imu_cfg.get("enc_vel_scale", DEFAULT_ENC_VEL_SCALE))
    ticks_stale_s = float(imu_cfg.get("wheel_ticks_stale_s", 0.10))
    min_r = float(cfg["echo_model"]["min_range_m"])
    max_r = float(cfg["echo_model"]["max_range_m"])

    class TinyMLHealthNode(Node):
        def __init__(self) -> None:
            super().__init__("tinyml_health_node")
            topics = cfg["topics"]
            self.imu_buf: deque[list[float]] = deque(maxlen=win_len)
            self.latest_pwm = [0.0, 0.0]
            self.latest_gz = 0.0
            self.prev_ticks: list[int] | None = None
            self.prev_ticks_t: float | None = None
            self.latest_enc_rates = (0.0, 0.0, 0.0, 0.0)
            self.range_hist = {
                "front": deque([max_r] * 5, maxlen=5),
                "left": deque([max_r] * 5, maxlen=5),
                "right": deque([max_r] * 5, maxlen=5),
            }
            self.last_range_msg: dict[str, Range] = {}
            self.range_fresh: dict[str, bool] = {}

            self.pub_state = self.create_publisher(String, topics["tinyml_state"], 10)
            self.pub_diag = self.create_publisher(String, topics["tinyml_diagnostics"], 10)
            self.pub_rf = {
                "front": self.create_publisher(Range, topics["range_front_filtered"], 10),
                "left": self.create_publisher(Range, topics["range_left_filtered"], 10),
                "right": self.create_publisher(Range, topics["range_right_filtered"], 10),
            }

            self.create_subscription(Imu, topics["imu_raw"], self._on_imu, qos_profile_sensor_data)
            self.create_subscription(Int32MultiArray, topics["wheel_ticks"], self._on_wheel_ticks, qos_profile_sensor_data)
            self.create_subscription(Int16MultiArray, topics["pwm_feedback"], self._on_pwm, qos_profile_sensor_data)
            for s in ("front", "left", "right"):
                self.create_subscription(
                    Range,
                    topics[f"range_{s}"],
                    lambda msg, name=s: self._on_range(name, msg),
                    qos_profile_sensor_data,
                )

            self.create_timer(0.1, self._tick)
            self.get_logger().info(f"tinyml_health_node running (12-ch/8-cls, backend={engine.runtime_label})")

        def _on_pwm(self, msg: Int16MultiArray) -> None:
            if len(msg.data) >= 2:
                self.latest_pwm = [
                    max(-1.0, min(1.0, float(msg.data[0]) / pwm_scale)),
                    max(-1.0, min(1.0, float(msg.data[1]) / pwm_scale)),
                ]

        def _on_wheel_ticks(self, msg: Int32MultiArray) -> None:
            if len(msg.data) < 4:
                return
            now = time.monotonic()
            curr = [int(msg.data[0]), int(msg.data[1]), int(msg.data[2]), int(msg.data[3])]
            if self.prev_ticks is not None and self.prev_ticks_t is not None:
                dt = now - self.prev_ticks_t
                if dt > 1e-4:
                    self.latest_enc_rates = compute_encoder_rates(
                        self.prev_ticks, curr, dt,
                        meters_per_tick=meters_per_tick, vel_scale=enc_vel_scale,
                    )
            self.prev_ticks = curr
            self.prev_ticks_t = now

        def _on_imu(self, msg: Imu) -> None:
            now = time.monotonic()
            self.latest_gz = float(msg.angular_velocity.z)
            if self.prev_ticks_t is None or (now - self.prev_ticks_t) > ticks_stale_s:
                enc_fl, enc_fr, enc_rl, enc_rr = (0.0, 0.0, 0.0, 0.0)
            else:
                enc_fl, enc_fr, enc_rl, enc_rr = self.latest_enc_rates
            self.imu_buf.append([
                float(msg.linear_acceleration.x),
                float(msg.linear_acceleration.y),
                float(msg.linear_acceleration.z),
                float(msg.angular_velocity.x),
                float(msg.angular_velocity.y),
                self.latest_gz,
                self.latest_pwm[0],
                self.latest_pwm[1],
                enc_fl,
                enc_fr,
                enc_rl,
                enc_rr,
            ])

        def _on_range(self, sensor: str, msg: Range) -> None:
            self.last_range_msg[sensor] = msg
            self.range_fresh[sensor] = True
            self.range_hist[sensor].append(sanitize_range(float(msg.range), min_r, max_r))

        def _tick(self) -> None:
            if len(self.imu_buf) < win_len:
                return
            window = np.asarray(self.imu_buf, dtype=np.float32)
            hists = {k: list(v) for k, v in self.range_hist.items()}
            diag, filtered = engine.evaluate_step(window, hists, self.latest_gz)

            msg = String()
            msg.data = json.dumps(diag, separators=(",", ":"))
            self.pub_diag.publish(msg)

            state_msg = String()
            state_msg.data = json.dumps(diag["tinyml"], separators=(",", ":"))
            self.pub_state.publish(state_msg)

            for idx, sensor in enumerate(("front", "left", "right")):
                # republish only after a NEW raw sample: a stalled firmware stream must not look alive
                if sensor in self.last_range_msg and pop_fresh(self.range_fresh, sensor):
                    out = Range()
                    out.header = self.last_range_msg[sensor].header
                    out.radiation_type = Range.ULTRASOUND
                    out.field_of_view = self.last_range_msg[sensor].field_of_view
                    out.min_range = min_r
                    out.max_range = max_r
                    out.range = float(filtered[idx])
                    self.pub_rf[sensor].publish(out)

    rclpy.init()
    node = TinyMLHealthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ROS 2 Jazzy TinyML Health & Echo Node (12-ch/8-cls)")
    parser.add_argument("--config", type=Path, default=Path("config/tinyml_config.yaml"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    run_ros_node(args.config, args.models_dir)


if __name__ == "__main__":
    main()
