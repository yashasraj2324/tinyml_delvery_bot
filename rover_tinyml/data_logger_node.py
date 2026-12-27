"""ROS 2 Jazzy TinyML Data Logger for MPU6050 + 4x Optical Encoders + STM32 PWM + 3x HC-SR04.

Run inside Termux proot-distro Ubuntu 24.04 while driving manually (Mode 1 or
calibration strip). Press single keys in the terminal to label live segments:

  0 = idle          1 = normal_tile   2 = normal_carpet
  3 = slip          4 = stall         5 = bump          6 = lifted
  7 = encoder_fault (unplug 1 optical encoder briefly while driving!)
  g = toggle HC-SR04 ghost-echo labeling (marks current echoes invalid=0)
  q = flush CSVs and exit cleanly
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime
from pathlib import Path
import select
import sys
import termios
import threading
import time
import tty

import yaml

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, Range
    from std_msgs.msg import Int16MultiArray, Int32MultiArray
except ImportError as exc:  # pragma: no cover - runtime check on non-ROS machines
    raise SystemExit(
        "ROS 2 Python packages (rclpy, sensor_msgs, std_msgs) not found. "
        "Source /opt/ros/jazzy/setup.bash inside Ubuntu 24.04 first."
    ) from exc

from rover_tinyml.features import (
    DEFAULT_ENC_VEL_SCALE,
    DEFAULT_METERS_PER_TICK,
    IMU_CHANNELS,
    IMU_CLASSES,
    compute_encoder_rates,
    sanitize_range,
)


class TinyMLDataLogger(Node):
    def __init__(self, cfg: dict, out_dir: Path, session_tag: str) -> None:
        super().__init__("tinyml_data_logger")
        self.cfg = cfg
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"{stamp}_{session_tag}" if session_tag else stamp

        self.imu_csv_path = self.out_dir / f"{prefix}_imu.csv"
        self.echo_csv_path = self.out_dir / f"{prefix}_echo.csv"

        self._imu_fh = self.imu_csv_path.open("w", newline="", encoding="utf-8")
        self._imu_writer = csv.writer(self._imu_fh)
        self._imu_writer.writerow(["timestamp_s", *IMU_CHANNELS, "label_id", "label_name"])

        self._echo_fh = self.echo_csv_path.open("w", newline="", encoding="utf-8")
        self._echo_writer = csv.writer(self._echo_fh)
        self._echo_writer.writerow(["timestamp_s", "sensor", "d0", "d1", "d2", "d3", "d4", "gz", "is_valid"])

        imu_cfg = cfg["imu_model"]
        self.pwm_scale = float(imu_cfg["pwm_scale"])
        self.meters_per_tick = float(imu_cfg.get("meters_per_tick", DEFAULT_METERS_PER_TICK))
        self.enc_vel_scale = float(imu_cfg.get("enc_vel_scale", DEFAULT_ENC_VEL_SCALE))
        self.ticks_stale_s = float(imu_cfg.get("wheel_ticks_stale_s", 0.10))
        self.min_range_m = float(cfg["echo_model"]["min_range_m"])
        self.max_range_m = float(cfg["echo_model"]["max_range_m"])
        self.hotkeys = {str(k): str(v) for k, v in imu_cfg["hotkeys"].items()}
        self.class_to_id = {name: idx for idx, name in enumerate(IMU_CLASSES)}

        self._lock = threading.Lock()
        self.current_label = "idle"
        self.echo_is_valid = 1
        self.latest_pwm = (0.0, 0.0)
        self.latest_gz = 0.0
        self.prev_ticks: list[int] | None = None
        self.prev_ticks_t: float | None = None
        self.latest_enc_rates = (0.0, 0.0, 0.0, 0.0)
        self.range_hist = {
            "front": deque(maxlen=5),
            "left": deque(maxlen=5),
            "right": deque(maxlen=5),
        }
        self.imu_count = 0
        self.echo_count = 0
        self.start_time = time.monotonic()

        topics = cfg["topics"]
        self.create_subscription(Imu, topics["imu_raw"], self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Int32MultiArray, topics["wheel_ticks"], self._on_wheel_ticks, qos_profile_sensor_data)
        self.create_subscription(Int16MultiArray, topics["pwm_feedback"], self._on_pwm, qos_profile_sensor_data)
        self.create_subscription(Range, topics["range_front"], lambda m: self._on_range("front", m), qos_profile_sensor_data)
        self.create_subscription(Range, topics["range_left"], lambda m: self._on_range("left", m), qos_profile_sensor_data)
        self.create_subscription(Range, topics["range_right"], lambda m: self._on_range("right", m), qos_profile_sensor_data)

        self.create_timer(2.0, self._flush_and_status)
        self.get_logger().info(f"Logging 12-ch IMU+Encoders -> {self.imu_csv_path}")
        self.get_logger().info(f"Logging Echo -> {self.echo_csv_path}")

    def set_label_by_key(self, key: str) -> None:
        with self._lock:
            if key in self.hotkeys:
                self.current_label = self.hotkeys[key]
                print(f"\r[LABEL] -> {self.current_label} (echo_valid={self.echo_is_valid})          ", flush=True)
            elif key.lower() == "g":
                self.echo_is_valid = 0 if self.echo_is_valid == 1 else 1
                mode_str = "VALID(1)" if self.echo_is_valid == 1 else "GHOST/INVALID(0)"
                print(f"\r[ECHO]  -> {mode_str} (imu={self.current_label})          ", flush=True)

    def _on_pwm(self, msg: Int16MultiArray) -> None:
        if len(msg.data) >= 2:
            pwm_l = max(-1.0, min(1.0, float(msg.data[0]) / self.pwm_scale))
            pwm_r = max(-1.0, min(1.0, float(msg.data[1]) / self.pwm_scale))
            with self._lock:
                self.latest_pwm = (pwm_l, pwm_r)

    def _on_wheel_ticks(self, msg: Int32MultiArray) -> None:
        if len(msg.data) < 4:
            return
        now = time.monotonic()
        curr = [int(msg.data[0]), int(msg.data[1]), int(msg.data[2]), int(msg.data[3])]
        with self._lock:
            if self.prev_ticks is not None and self.prev_ticks_t is not None:
                dt = now - self.prev_ticks_t
                if dt > 1e-4:
                    self.latest_enc_rates = compute_encoder_rates(
                        self.prev_ticks,
                        curr,
                        dt,
                        meters_per_tick=self.meters_per_tick,
                        vel_scale=self.enc_vel_scale,
                    )
            self.prev_ticks = curr
            self.prev_ticks_t = now

    def _on_imu(self, msg: Imu) -> None:
        now = time.monotonic()
        t = now - self.start_time
        ax = float(msg.linear_acceleration.x)
        ay = float(msg.linear_acceleration.y)
        az = float(msg.linear_acceleration.z)
        gx = float(msg.angular_velocity.x)
        gy = float(msg.angular_velocity.y)
        gz = float(msg.angular_velocity.z)
        with self._lock:
            pwm_l, pwm_r = self.latest_pwm
            # Decay stale encoder rates to 0.0 if /wheel_ticks stops updating > 100 ms
            if self.prev_ticks_t is None or (now - self.prev_ticks_t) > self.ticks_stale_s:
                enc_fl, enc_fr, enc_rl, enc_rr = (0.0, 0.0, 0.0, 0.0)
            else:
                enc_fl, enc_fr, enc_rl, enc_rr = self.latest_enc_rates
            label_name = self.current_label
            label_id = self.class_to_id[label_name]
            self.latest_gz = gz
            self._imu_writer.writerow([
                f"{t:.4f}",
                f"{ax:.5f}", f"{ay:.5f}", f"{az:.5f}",
                f"{gx:.5f}", f"{gy:.5f}", f"{gz:.5f}",
                f"{pwm_l:.4f}", f"{pwm_r:.4f}",
                f"{enc_fl:.4f}", f"{enc_fr:.4f}", f"{enc_rl:.4f}", f"{enc_rr:.4f}",
                label_id, label_name,
            ])
            self.imu_count += 1

    def _on_range(self, sensor: str, msg: Range) -> None:
        t = time.monotonic() - self.start_time
        d = sanitize_range(float(msg.range), self.min_range_m, self.max_range_m)
        with self._lock:
            hist = self.range_hist[sensor]
            hist.append(d)
            if len(hist) < 5:
                return
            vals = list(hist)
            gz = self.latest_gz
            is_valid = self.echo_is_valid
            self._echo_writer.writerow([
                f"{t:.4f}", sensor, *[f"{v:.4f}" for v in vals], f"{gz:.5f}", is_valid
            ])
            self.echo_count += 1

    def _flush_and_status(self) -> None:
        with self._lock:
            self._imu_fh.flush()
            self._echo_fh.flush()
            print(
                f"\r[REC] imu={self.imu_count:6d}  echo={self.echo_count:5d}  "
                f"label={self.current_label:<14s}  echo_valid={self.echo_is_valid}",
                end="",
                flush=True,
            )

    def close(self) -> None:
        with self._lock:
            self._imu_fh.flush()
            self._echo_fh.flush()
            self._imu_fh.close()
            self._echo_fh.close()
        print(f"\nSaved IMU ({self.imu_count} rows, {len(IMU_CHANNELS)} ch) and Echo ({self.echo_count} rows).")


def _keyboard_loop(node: TinyMLDataLogger, stop_event: threading.Event) -> None:
    if not sys.stdin.isatty():
        return
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop_event.is_set():
            rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
            if rlist:
                ch = sys.stdin.read(1)
                if ch.lower() == "q":
                    stop_event.set()
                    break
                node.set_label_by_key(ch)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def main() -> None:
    parser = argparse.ArgumentParser(description="ROS 2 Jazzy 12-ch TinyML Data Logger")
    parser.add_argument("--config", type=Path, default=Path("config/tinyml_config.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--tag", type=str, default="session")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print("Keys: 0=idle 1=tile 2=carpet 3=slip 4=stall 5=bump 6=lifted 7=encoder_fault g=toggle_ghost q=quit")

    rclpy.init()
    node = TinyMLDataLogger(cfg, args.out_dir, args.tag)
    stop_event = threading.Event()
    kb_thread = threading.Thread(target=_keyboard_loop, args=(node, stop_event), daemon=True)
    kb_thread.start()

    try:
        while rclpy.ok() and not stop_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
