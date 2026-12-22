"""Train HC-SR04 Ghost-Echo / Multipath Confidence Filter.

Exports either:
  - --backend tflite     -> FULL-INTEGER INT8 .tflite + metadata JSON (+ optional C header)
  - --backend numpy-int8 -> INT8-quantized .npz MLP + metadata JSON (zero TensorFlow required)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rover_tinyml.features import (
    ECHO_FEATURES,
    apply_scaler,
    compute_echo_features,
    export_c_header,
    fit_scaler,
)


def load_echo_csvs(paths: list[Path], min_range_m: float = 0.02, max_range_m: float = 3.50) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                hist = [float(row[f"d{k}"]) for k in range(5)]
                gz = float(row["gz"])
                feat = compute_echo_features(hist, gz=gz, min_range_m=min_range_m, max_range_m=max_range_m)
                xs.append(feat)
                ys.append(int(row["is_valid"]))
    if not xs:
        raise ValueError("No echo rows loaded from CSV files.")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)


def _quantize_int8_per_tensor(arr: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(arr)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    return np.clip(np.round(arr / scale), -127, 127).astype(np.int8), scale


def train_tflite_echo(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    out_tflite: Path,
    out_meta: Path,
    out_header: Path | None,
    epochs: int,
) -> None:
    import tensorflow as tf

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(len(ECHO_FEATURES),), name="echo_features"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid", name="valid_prob"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(
        x_tr, y_tr.astype(np.float32),
        validation_data=(x_va, y_va.astype(np.float32)),
        epochs=epochs,
        batch_size=32,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)],
        verbose=1,
    )
    _, val_acc = model.evaluate(x_va, y_va.astype(np.float32), verbose=0)

    def rep_ds():
        for i in range(min(300, len(x_tr))):
            yield [x_tr[i : i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_ds
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()
    out_tflite.write_bytes(tflite_bytes)

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    preds = []
    for i in range(len(x_va)):
        q_in = np.clip(np.round(x_va[i : i + 1] / in_scale + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], q_in)
        interp.invoke()
        q_out = interp.get_tensor(out_det["index"])[0, 0]
        prob = (float(q_out) - out_zp) * out_scale
        preds.append(1 if prob >= 0.5 else 0)
    int8_acc = float(np.mean(np.asarray(preds) == y_va))
    print(f"[Echo TFLite INT8] size={len(tflite_bytes)/1024:.2f} KB, float_acc={val_acc:.4f}, int8_acc={int8_acc:.4f}")

    meta = {
        "backend": "tflite_int8",
        "model_file": out_tflite.name,
        "features": list(ECHO_FEATURES),
        "scaler_mean": mean.tolist(),
        "scaler_std": std.tolist(),
        "input_quant": {"scale": float(in_scale), "zero_point": int(in_zp)},
        "output_quant": {"scale": float(out_scale), "zero_point": int(out_zp)},
        "val_accuracy_float32": float(val_acc),
        "val_accuracy_int8": int8_acc,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if out_header is not None:
        export_c_header(tflite_bytes, "echo_filter_model_data", str(out_header))


def train_numpy_int8_echo(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    out_npz: Path,
    out_meta: Path,
    epochs: int,
) -> None:
    from sklearn.metrics import classification_report
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        max_iter=max(epochs * 6, 150),
        random_state=42,
        early_stopping=True,
    )
    clf.fit(x_tr, y_tr)
    float_acc = float(clf.score(x_va, y_va))

    arrays: dict[str, np.ndarray] = {}
    scales: list[dict[str, float]] = []
    for idx, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        qw, ws = _quantize_int8_per_tensor(w.astype(np.float32))
        qb, bs = _quantize_int8_per_tensor(b.astype(np.float32))
        arrays[f"W{idx}"] = qw
        arrays[f"b{idx}"] = qb
        scales.append({"w_scale": ws, "b_scale": bs})

    np.savez_compressed(out_npz, **arrays)

    h = x_va
    for idx in range(len(scales)):
        w = arrays[f"W{idx}"].astype(np.float32) * scales[idx]["w_scale"]
        b = arrays[f"b{idx}"].astype(np.float32) * scales[idx]["b_scale"]
        h = h @ w + b
        if idx < len(scales) - 1:
            h = np.maximum(0.0, h)
    logits = np.clip(h[:, 0], -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(np.int32)
    int8_acc = float(np.mean(preds == y_va))
    print(f"[Echo numpy-int8 MLP] size={out_npz.stat().st_size/1024:.2f} KB, float_acc={float_acc:.4f}, int8_acc={int8_acc:.4f}")
    print(classification_report(y_va, preds, target_names=["ghost", "valid"], digits=3, zero_division=0))

    meta = {
        "backend": "numpy_int8_mlp",
        "model_file": out_npz.name,
        "features": list(ECHO_FEATURES),
        "scaler_mean": mean.tolist(),
        "scaler_std": std.tolist(),
        "layer_scales": scales,
        "val_accuracy_float32": float_acc,
        "val_accuracy_int8": int8_acc,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyML HC-SR04 ghost-echo filter")
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--backend", choices=("auto", "tflite", "numpy-int8"), default="auto")
    parser.add_argument("--export-header", action="store_true")
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        try:
            import tensorflow  # noqa: F401
            backend = "tflite"
        except ImportError:
            print("TensorFlow not installed; falling back to --backend numpy-int8.")
            backend = "numpy-int8"

    x_raw, y = load_echo_csvs(args.data)
    from sklearn.model_selection import train_test_split
    x_tr, x_va, y_tr, y_va = train_test_split(x_raw, y, test_size=0.20, random_state=42, stratify=y)
    mean, std = fit_scaler(x_tr)
    x_tr_s = apply_scaler(x_tr, mean, std)
    x_va_s = apply_scaler(x_va, mean, std)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "echo_filter_scaler.json"
    if backend == "tflite":
        header_path = (args.out_dir / "echo_filter_model_data.h") if args.export_header else None
        train_tflite_echo(
            x_tr_s, y_tr, x_va_s, y_va, mean, std,
            out_tflite=args.out_dir / "echo_filter_int8.tflite",
            out_meta=meta_path,
            out_header=header_path,
            epochs=args.epochs,
        )
    else:
        train_numpy_int8_echo(
            x_tr_s, y_tr, x_va_s, y_va, mean, std,
            out_npz=args.out_dir / "echo_filter_int8.npz",
            out_meta=meta_path,
            epochs=args.epochs,
        )
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
