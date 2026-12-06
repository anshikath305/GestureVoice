"""Train the GestureVoice CNN on the RealSign ISL alphabet dataset.

Run from the project root:

    python src/train.py                 # full training run
    python src/train.py --epochs 4 --train-limit 1300   # quick smoke test

Artifacts produced:
    models/gesturevoice_model.keras   best checkpoint (lowest validation loss)
    models/class_labels.json          index -> letter mapping
    models/model_config.json          training configuration + environment
    models/model_summary.txt          Keras architecture summary
    results/training_history.json     per-epoch accuracy/loss
    dataset/_cache/                   preprocessed uint8 image arrays (gitignored)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from preprocessing import (
    CACHE_DIR,
    CLASS_LABELS_PATH,
    CLASS_NAMES,
    DATASET_DIR,
    IMG_SIZE,
    MODELS_DIR,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    MODEL_SUMMARY_PATH,
    RESULTS_DIR,
    SPLITS,
    augment_batch,
    list_class_images,
    load_image_uint8,
)

SEED = 42


def scan_split(split: str) -> tuple[list[Path], list[int]]:
    """Collect (path, integer label) pairs for one split, sorted for determinism."""
    split_dir = DATASET_DIR / split
    if not split_dir.is_dir():
        raise SystemExit(f"missing dataset split: {split_dir} (run download_dataset.py first)")
    paths: list[Path] = []
    labels: list[int] = []
    for label, letter in enumerate(CLASS_NAMES):
        class_dir = split_dir / letter
        if not class_dir.is_dir():
            raise SystemExit(f"missing class folder: {class_dir}")
        files = list_class_images(class_dir)
        if not files:
            raise SystemExit(f"no images in {class_dir}")
        paths.extend(files)
        labels.extend([label] * len(files))
    return paths, labels


def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a split as uint8 RGB arrays, caching to .npy in dataset/_cache.

    uint8 keeps the in-memory footprint at ~1 byte per channel value (about
    900 MB for the training split) and decoding ~18k JPEGs takes a minute, so
    the cache makes repeat runs start instantly.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    x_path = CACHE_DIR / f"x_{split}_{IMG_SIZE}_u8.npy"
    y_path = CACHE_DIR / f"y_{split}.npy"

    paths, labels = scan_split(split)
    if x_path.exists() and y_path.exists():
        x = np.load(x_path)
        y = np.load(y_path)
        if len(x) == len(paths) and len(y) == len(paths):
            print(f"[data] {split}: {len(x)} images from cache, shape {x.shape[1:]}")
            return x, y
        print(f"[data] {split}: cache out of date, rebuilding")

    print(f"[data] {split}: decoding {len(paths)} images ...")
    started = time.time()
    x = np.empty((len(paths), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        x[i] = load_image_uint8(path, size=IMG_SIZE)
        if (i + 1) % 4000 == 0:
            print(f"       {i + 1}/{len(paths)}")
    y = np.asarray(labels, dtype=np.int64)
    np.save(x_path, x)
    np.save(y_path, y)
    print(f"[data] {split}: loaded {x.shape} in {time.time() - started:.1f}s")
    return x, y


def hardware_info() -> dict:
    """Report what TensorFlow is actually using (no aspirational claims)."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "gpu_devices": [g.name for g in gpus],
        "training_device": "GPU" if gpus else "CPU",
    }


def make_dataset(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                 augment: bool, seed: int = SEED):
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(min(len(x), 5000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)

    rng = np.random.default_rng(seed)

    def _prepare(images, labels):
        images = tf.cast(images, tf.float32) / 255.0
        if augment:
            images = tf.numpy_function(
                lambda imgs: augment_batch(imgs, rng), [images], tf.float32
            )
            images.set_shape([None, IMG_SIZE, IMG_SIZE, 3])
        return images, labels

    ds = ds.map(_prepare, num_parallel_calls=1 if augment else tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--train-limit", type=int, default=0,
                        help="debug: use only N training images")
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    import tensorflow as tf
    from tensorflow import keras

    from model import build_cnn, compile_model

    keras.utils.set_random_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    hw = hardware_info()
    print("[env]", json.dumps(hw))

    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")

    if args.train_limit:
        x_train, y_train = x_train[:args.train_limit], y_train[:args.train_limit]
        print(f"[data] debug limit -> {len(x_train)} training images")

    print(f"[data] train={x_train.shape} val={x_val.shape} classes={len(CLASS_NAMES)}")
    print("[data] per-class train counts:", np.bincount(y_train, minlength=len(CLASS_NAMES)).tolist())

    train_ds = make_dataset(x_train, y_train, args.batch_size, shuffle=True,
                            augment=not args.no_augment)
    val_ds = make_dataset(x_val, y_val, args.batch_size, shuffle=False, augment=False)

    model = build_cnn(len(CLASS_NAMES), IMG_SIZE, dropout=args.dropout)
    compile_model(model, args.learning_rate, label_smoothing=args.label_smoothing)
    model.summary()
    _write_summary(model)

    # Selection is on validation *accuracy*: with label smoothing the loss and
    # the accuracy can move in opposite directions, and the deliverable is a
    # model that classifies correctly, not one with the lowest log-loss.
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(args.out), monitor="val_accuracy",
                                        mode="max", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                      patience=args.patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", mode="max",
                                          factor=0.5, patience=2, min_lr=1e-5, verbose=1),
        keras.callbacks.CSVLogger(str(RESULTS_DIR / "training_log.csv")),
    ]

    started = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.time() - started

    model.save(args.out)  # best weights were restored by EarlyStopping

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    epochs_run = len(hist.get("loss", []))
    hist["epochs_run"] = epochs_run
    hist["training_seconds"] = round(elapsed, 1)
    (RESULTS_DIR / "training_history.json").write_text(json.dumps(hist, indent=2))

    CLASS_LABELS_PATH.write_text(json.dumps({
        "classes": CLASS_NAMES,
        "index_to_class": {str(i): c for i, c in enumerate(CLASS_NAMES)},
        "class_to_index": {c: i for i, c in enumerate(CLASS_NAMES)},
    }, indent=2))

    config = {
        "model_file": "models/gesturevoice_model.keras",
        "architecture": "custom CNN: 4 conv blocks (32/32/64/64/128/128 filters), "
                        "batch norm, max pooling, dropout, GAP, dense 128, softmax 26",
        "input_shape": [IMG_SIZE, IMG_SIZE, 3],
        "num_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "parameters": int(model.count_params()),
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "loss": "sparse_categorical_crossentropy",
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "augmentation": not args.no_augment,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "augmentation_ops": "rotation +-12 deg, zoom 0.90-1.12, shift +-7 px, "
                            "brightness/contrast jitter (+-15%); no horizontal flip",
        "preprocessing": "whole-frame resize -> 128x128 -> RGB -> /255",
        "train_images": int(len(x_train)),
        "val_images": int(len(x_val)),
        "epochs_run": epochs_run,
        "training_seconds": round(elapsed, 1),
        "best_val_accuracy": float(max(hist.get("val_accuracy", [0]))),
        "best_val_loss": float(min(hist.get("val_loss", [0]))),
        "environment": hw,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    MODEL_CONFIG_PATH.write_text(json.dumps(config, indent=2))

    print(f"\n[train] {epochs_run} epochs in {elapsed/60:.1f} min; best val acc "
          f"{config['best_val_accuracy']:.4f}, best val loss {config['best_val_loss']:.4f}")
    print(f"[train] saved {args.out}")
    return 0


def _write_summary(model) -> None:
    lines: list[str] = []
    model.summary(print_fn=lambda s, **_: lines.append(s))
    MODEL_SUMMARY_PATH.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
