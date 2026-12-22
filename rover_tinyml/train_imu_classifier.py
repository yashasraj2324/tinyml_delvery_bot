"""Train 12-channel MPU6050 + PWM + 4x Optical Encoder Health & Fault Classifier.

Supports TWO export modes:
  1. --backend tflite      (Default when TensorFlow is installed, Python 3.10-3.12):
                           Trains tiny 1D-CNN (50x12 -> 8 classes) and exports FULL-INTEGER
                           INT8 .tflite + scaler/quantization JSON + optional STM32 C header (.h).
  2. --backend numpy-int8  (Zero-TensorFlow fallback, works on Python 3.13 & Termux ARM64):
                           Extracts 36 window stats (mean, std, ptp), trains sklearn MLP,
                           quantizes weights to INT8 (.npz), and exports identical
                           class contract + JSON metadata for pure-NumPy inference.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rover_tinyml.features import (
    DEFAULT_ENC_VEL_SCALE,
    DEFAULT_METERS_PER_TICK,
    IMU_CHANNELS,
    IMU_CLASSES,
    apply_scaler,
    build_imu_windows,
    export_c_header,
    fit_scaler,
)


def load_imu_csvs(paths: list[Path], window_size: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for path in paths:
        samples = []
        labels = []
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            missing = [c for c in IMU_CHANNELS if c not in (reader.fieldnames or ())]
            if missing:
                raise ValueError(
                    f"{path} is missing 12-channel encoder columns {missing}. "
                    "Re-record with the upgraded data_logger_node.py or regenerate synthetic data."
                )
            for row in reader:
                samples.append([float(row[c]) for c in IMU_CHANNELS])
                labels.append(int(row["label_id"]))
        if not samples:
            continue
        x, y = build_imu_windows(np.asarray(samples, dtype=np.float32), labels, window_size=window_size, stride=stride)
        if len(x) > 0:
            xs.append(x)
            ys.append(y)
    if not xs:
        raise ValueError("No valid 12-channel IMU windows found across input CSV files.")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def extract_window_summary_features(x: np.ndarray) -> np.ndarray:
    """Compact summary vector (mean, std, ptp -> 12*3 = 36 features) for numpy-int8 MLP."""
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    ptp = x.max(axis=1) - x.min(axis=1)
    return np.concatenate([mean, std, ptp], axis=1).astype(np.float32)


def train_tflite_1d_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    out_tflite: Path,
    out_meta: Path,
    out_header: Path | None,
    epochs: int,
) -> None:
    import tensorflow as tf  # Imported lazily so numpy-int8 mode needs zero TF.

    n_classes = len(IMU_CLASSES)
    _, win_len, n_ch = x_train.shape
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(win_len, n_ch), name="imu_pwm_enc_window"),
        tf.keras.layers.Conv1D(16, kernel_size=5, padding="same", activation="relu"),
        tf.keras.layers.Conv1D(24, kernel_size=3, strides=2, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(n_classes, activation="softmax", name="probs"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=32,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)],
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
    print(f"[TFLite 1D-CNN] Float32 val_acc={val_acc:.4f}, val_loss={val_loss:.4f}")

    rep_indices = []
    rng = np.random.default_rng(42)
    for c in range(n_classes):
        idx = np.where(y_train == c)[0]
        if len(idx) > 0:
            take = min(40, len(idx))
            rep_indices.extend(rng.choice(idx, size=take, replace=False).tolist())

    def representative_dataset():
        for i in rep_indices:
            yield [x_train[i : i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()

    out_tflite.parent.mkdir(parents=True, exist_ok=True)
    out_tflite.write_bytes(tflite_model)

    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    preds = []
    for i in range(len(x_val)):
        q_in = np.clip(np.round(x_val[i : i + 1] / in_scale + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], q_in)
        interp.invoke()
        q_out = interp.get_tensor(out_det["index"])[0]
        probs = (q_out.astype(np.float32) - out_zp) * out_scale
        preds.append(int(np.argmax(probs)))
    int8_acc = float(np.mean(np.asarray(preds) == y_val))
    print(f"[TFLite INT8] size={len(tflite_model)/1024:.2f} KB, val_acc={int8_acc:.4f}")

    meta = {
        "backend": "tflite_int8",
        "model_file": out_tflite.name,
        "window_size": int(win_len),
        "channels": list(IMU_CHANNELS),
        "classes": list(IMU_CLASSES),
        "enc_vel_scale": DEFAULT_ENC_VEL_SCALE,
        "meters_per_tick": DEFAULT_METERS_PER_TICK,
        "scaler_mean": mean.tolist(),
        "scaler_std": std.tolist(),
        "input_quant": {"scale": float(in_scale), "zero_point": int(in_zp)},
        "output_quant": {"scale": float(out_scale), "zero_point": int(out_zp)},
        "val_accuracy_float32": float(val_acc),
        "val_accuracy_int8": int8_acc,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if out_header is not None:
        export_c_header(tflite_model, "imu_health_model_data", str(out_header))
        print(f"Exported STM32 C header -> {out_header}")


def _quantize_int8_per_tensor(arr: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(arr)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, scale


def train_numpy_int8_mlp(
    x_train_w: np.ndarray,
    y_train: np.ndarray,
    x_val_w: np.ndarray,
    y_val: np.ndarray,
    out_npz: Path,
    out_meta: Path,
    epochs: int,
) -> None:
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.neural_network import MLPClassifier

    f_train = extract_window_summary_features(x_train_w)
    f_val = extract_window_summary_features(x_val_w)
    f_mean, f_std = fit_scaler(f_train)
    f_train_s = apply_scaler(f_train, f_mean, f_std)
    f_val_s = apply_scaler(f_val, f_mean, f_std)

    clf = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=max(epochs * 6, 150),
        random_state=42,
        early_stopping=True,
        n_iter_no_change=12,
    )
    clf.fit(f_train_s, y_train)
    float_acc = float(clf.score(f_val_s, y_val))

    arrays: dict[str, np.ndarray] = {}
    scales: list[dict[str, float]] = []
    for idx, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        qw, ws = _quantize_int8_per_tensor(w.astype(np.float32))
        qb, bs = _quantize_int8_per_tensor(b.astype(np.float32))
        arrays[f"W{idx}"] = qw
        arrays[f"b{idx}"] = qb
        scales.append({"w_scale": ws, "b_scale": bs})

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)

    h = f_val_s
    n_layers = len(scales)
    for idx in range(n_layers):
        w = arrays[f"W{idx}"].astype(np.float32) * scales[idx]["w_scale"]
        b = arrays[f"b{idx}"].astype(np.float32) * scales[idx]["b_scale"]
        h = h @ w + b
        if idx < n_layers - 1:
            h = np.maximum(0.0, h)
    preds = np.argmax(h, axis=1)
    int8_acc = float(np.mean(preds == y_val))

    print(f"[numpy-int8 MLP] float_val_acc={float_acc:.4f}, int8_val_acc={int8_acc:.4f}, size={out_npz.stat().st_size/1024:.2f} KB")
    print(classification_report(y_val, preds, target_names=list(IMU_CLASSES), digits=3, zero_division=0))

    cm = confusion_matrix(y_val, preds, labels=list(range(len(IMU_CLASSES)))).tolist()
    meta = {
        "backend": "numpy_int8_mlp",
        "model_file": out_npz.name,
        "window_size": int(x_train_w.shape[1]),
        "channels": list(IMU_CHANNELS),
        "classes": list(IMU_CLASSES),
        "feature_mode": "mean_std_ptp",
        "enc_vel_scale": DEFAULT_ENC_VEL_SCALE,
        "meters_per_tick": DEFAULT_METERS_PER_TICK,
        "scaler_mean": f_mean.tolist(),
        "scaler_std": f_std.tolist(),
        "layer_scales": scales,
        "val_accuracy_float32": float_acc,
        "val_accuracy_int8": int8_acc,
        "confusion_matrix": cm,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyML 12-ch IMU+4xEncoder health/fault classifier")
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="One or more logged 12-ch IMU CSV files")
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--backend", choices=("auto", "tflite", "numpy-int8"), default="auto")
    parser.add_argument("--export-header", action="store_true", help="Also emit STM32 C header (.h) for TFLM")
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        try:
            import tensorflow  # noqa: F401
            backend = "tflite"
        except ImportError:
            print("TensorFlow not installed; falling back to --backend numpy-int8 (real INT8 quantized MLP).")
            backend = "numpy-int8"

    x_raw, y = load_imu_csvs(args.data, window_size=args.window_size, stride=args.stride)
    print(f"Loaded {len(x_raw)} windows of shape {x_raw.shape[1:]} ({len(IMU_CLASSES)} classes)")

    from sklearn.model_selection import train_test_split
    x_tr, x_va, y_tr, y_va = train_test_split(x_raw, y, test_size=0.20, random_state=42, stratify=y)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "imu_health_scaler.json"
    if backend == "tflite":
        mean, std = fit_scaler(x_tr)
        x_tr_s = apply_scaler(x_tr, mean, std)
        x_va_s = apply_scaler(x_va, mean, std)
        header_path = (args.out_dir / "imu_health_model_data.h") if args.export_header else None
        train_tflite_1d_cnn(
            x_tr_s, y_tr, x_va_s, y_va, mean, std,
            out_tflite=args.out_dir / "imu_health_int8.tflite",
            out_meta=meta_path,
            out_header=header_path,
            epochs=args.epochs,
        )
    else:
        train_numpy_int8_mlp(
            x_tr, y_tr, x_va, y_va,
            out_npz=args.out_dir / "imu_health_int8.npz",
            out_meta=meta_path,
            epochs=args.epochs,
        )
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
