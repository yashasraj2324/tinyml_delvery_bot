# `tinyml_rover` — 12-Channel / 8-Class TinyML Pipeline & Setup Guide

Built for your exact hardware stack:
- **MPU6050** 6-axis IMU (`50 Hz` decimated from `100 Hz` on STM32 Nucleo-F446RE)
- **4× LM393 / FC-03 Optical Wheel Encoders** (`[FL, FR, RL, RR]`, `20-slot` disks, `40 ticks/rev`, `/wheel_ticks @ 50 Hz`)
- **2× BTS7960** PWM feedback (`[pwm_L, pwm_R]`, capped `±650 / 1000`)
- **3× HC-SR04** ultrasonic sensors (`front`, `left`, `right`, sequential `30 ms` round-robin)
- **ROS 2 Jazzy** on **Ubuntu 24.04** (`Termux proot-distro`)
- Strict JSON compatibility with **`Indoor_delivery_bot`** `WS /ws/robot` (`parse_envelope(..., max_bytes=16384)`)

---

## Models

### 1. IMU + PWM + 4-Encoder Health & Fault Classifier (`imu_health_int8`)
- **Input:** `50 × 12` rolling window (`1.0 s @ 50 Hz`, `stride = 5` → `10 Hz` inference)
  - Channels: `ax, ay, az, gx, gy, gz, pwm_l, pwm_r, enc_fl, enc_fr, enc_rl, enc_rr`
- **Output (`8` classes):** `idle`, `normal_tile`, `normal_carpet`, `slip`, `stall`, `bump`, `lifted`, **`encoder_fault`**
- **Deterministic wheel attribution:** Outputs `faulty_wheels` (e.g. `["fl"]`) by comparing same-side pairs (`FL↔RL`, `FR↔RR`) whenever `|pwm_side| >= 0.20`
- **EKF velocity gate (`ekf_v_scale`):**
  - `stall` / `lifted` → **`0.0`** (freezes linear odometry prediction!)
  - `slip` → **`0.35`**
  - **`encoder_fault` (single wheel)** → **`1.0` (tile) / `0.88` (carpet)** — **keeps `ekf_v_scale > 0`** so your EKF falls back cleanly to the healthy paired wheel!
  - `normal_carpet` → **`0.88`** | `idle` / `normal_tile` → **`1.0`**

### 2. HC-SR04 Ghost-Echo Filter (`echo_filter_int8`)
- **Input:** 8 features from each sensor's last 5 readings + live `gz`
- **Output:** `echo_conf` (`0.0–1.0`); replaces multipath spikes/dropouts (`< 0.50`) with the 5-sample median so A\* never adds fake walls

---

## Complete Setup Guide (Zero Wrapper Shell Scripts)

### Part A — Verify Locally on Your PC / Laptop
```powershell
Set-Location C:\Users\admin\.gemini\antigravity\scratch\tinyml_rover
python scripts/verify_pipeline.py
```
Expected: trains both 12-ch/8-class & echo INT8 models on synthetic data, confirms **`stall` → `ekf_v_scale = 0.0`**, **`encoder_fault` → `faulty_wheels = ['fl']`, `ekf_v_scale > 0.0`**, rejects the `3.49 m` front ghost spike, and passes **`Indoor_delivery_bot.app.gateway.protocol.parse_envelope()`**.

### Part B — Set Up Your Android Phone (Termux + Ubuntu 24.04 + ROS 2 Jazzy)
1. **In Termux:** keep Android from killing the process:
   ```bash
   termux-wake-lock
   proot-distro login ubuntu
   ```
2. **Inside Ubuntu 24.04:** copy `tinyml_rover/` to `~/tinyml_rover` and install lightweight runtime deps (no full TensorFlow needed!):
   ```bash
   source /opt/ros/jazzy/setup.bash
   cd ~/tinyml_rover
   pip3 install --break-system-packages -r requirements-phone.txt
   ```
   *(If `ai-edge-litert` isn't available for your ARM64 Python build, deploy `.npz` models exported with `--backend numpy-int8` — pure NumPy runs with zero extra packages!)*

3. **Confirm STM32 micro-ROS topics are live** (with hotspot + ESP32 bridge running):
   ```bash
   ros2 run micro_ros_agent micro_ros_agent udp4 --port 8888
   ros2 topic hz /imu/data_raw /wheel_ticks /range/front
   ```
   Expected: `/imu/data_raw ~50 Hz`, `/wheel_ticks ~50 Hz`, `/range/front ~11 Hz`.

### Part C — Record Real Corridor Training Data
Run the ROS 2 logger directly inside Ubuntu 24.04 while driving manually:
```bash
source /opt/ros/jazzy/setup.bash
cd ~/tinyml_rover
python3 -m rover_tinyml.data_logger_node --config config/tinyml_config.yaml --out-dir data --tag corridor_run1
```
Press single keys while driving (`30–60 s` per class, mix light & loaded cargo bay):
- `0` = `idle` | `1` = `normal_tile` | `2` = `normal_carpet`
- `3` = `slip` | `4` = `stall` | `5` = `bump` | `6` = `lifted`
- **`7` = `encoder_fault`** *(unplug 1 optical encoder jumper briefly while rolling straight; repeat for different wheels!)*
- `g` = toggle HC-SR04 **ghost-echo** label (`0`) near angled glass/walls *(do NOT label real open doorways as ghosts!)*
- `q` = flush CSVs and exit cleanly

### Part D — Train & Export INT8 Models (Laptop / Google Colab)
- **Full-Integer INT8 `.tflite` (recommended on Python 3.10–3.12 with `pip install -r requirements-train.txt`):**
  ```bash
  python3 -m rover_tinyml.train_imu_classifier --data data/*_imu.csv --backend tflite --export-header --out-dir models
  python3 -m rover_tinyml.train_echo_filter --data data/*_echo.csv --backend tflite --export-header --out-dir models
  ```
  Outputs `imu_health_int8.tflite`, `echo_filter_int8.tflite`, `*_scaler.json`, and optional STM32 TFLM C headers (`*_model_data.h`).
- **Pure-NumPy INT8 Fallback (Python 3.13 or ARM64 phone without TensorFlow):**
  ```bash
  python3 -m rover_tinyml.train_imu_classifier --data data/*_imu.csv --backend numpy-int8 --out-dir models
  python3 -m rover_tinyml.train_echo_filter --data data/*_echo.csv --backend numpy-int8 --out-dir models
  ```

### Part E — Run Live 10 Hz Inference on the Phone
Copy your trained `models/` directory to `~/tinyml_rover/models/` and run:
```bash
source /opt/ros/jazzy/setup.bash
cd ~/tinyml_rover
python3 -m rover_tinyml.runtime_node --config config/tinyml_config.yaml --models-dir models
```
Published topics:
- `/tinyml/state` (`std_msgs/String` JSON — consumed by `ekf_localization_node` & `planner_nav_node`)
- `/tinyml/diagnostics` (`std_msgs/String` JSON — embedded directly in `TelemetryPayload.diagnostics` on `WS /ws/robot`)
- `/range/{front,left,right}/filtered` (`sensor_msgs/Range`)

---

## Troubleshooting
- **`missing 12-channel encoder columns` error:** Old 8-channel CSVs cannot train the 12-channel model — regenerate synthetic data or re-record with the upgraded `data_logger_node.py`.
- **`enc_*` stays `0.0` while wheels spin:** Verify `ros2 topic hz /wheel_ticks` (~50 Hz); the logger/runtime decays stale rates to `0.0` if `/wheel_ticks` stops updating for `> 100 ms`.
- **High CPU usage on phone:** Ensure `runtime_node` runs at `10 Hz` (default timer `0.1 s`), disable full TensorFlow on ARM64, and keep `termux-wake-lock` active.
