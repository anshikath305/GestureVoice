"""Train the six-class landmark MLP (v2 schema, 179 features) for C, L, O, T, U, V.

    python src/train_landmarks.py
    python src/train_landmarks.py --epochs 120 --live-weight 3

Inputs
------
* ``dataset/landmarks/<split>_v2.npz`` — features extracted from the RealSign
  images by ``src/extract_landmarks.py`` (train / val / test, v2 schema).
* ``dataset/landmarks/live_samples_v2.csv`` — samples from your own hand
  collected with ``collect_landmarks.py`` (v2 schema, 179 features).
  Excludes the 3 inconsistent two-hand U samples during training.

Leakage control
---------------
* Official split folders preserved (test split never trained on).
* Near-duplicate feature vectors collapsed.
* Live samples split by session (unseen session held out for evaluation).
* Previous model (`landmark_model.keras`) preserved until v2 model is evaluated.

Outputs
-------
    models/landmark_model_v2.keras     the v2 MLP
    models/landmark_labels_v2.json     class index -> letter
    models/landmark_config_v2.json     feature version v2 + mean/scale
    results/landmark_report.txt        evaluation metrics
    results/landmark_confusion.png     confusion matrix plot
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from landmarks import (  # noqa: E402
    CONFIG_PATH_V2,
    FEATURE_DIM_V2,
    FEATURE_VERSION_V2,
    LABELS_PATH_V2,
    LANDMARK_DIR,
    LETTER_TO_INDEX,
    MODEL_PATH_V2,
    SUPPORTED_LETTERS,
    feature_config_v2,
)

RESULTS_DIR = PROJECT_ROOT / "results"
LIVE_CSV_V2 = LANDMARK_DIR / "live_samples_v2.csv"
SEED = 42


def load_split_v2(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = LANDMARK_DIR / f"{split}_v2.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}; run: python src/extract_landmarks.py")
    data = np.load(path, allow_pickle=True)
    return (data["X"].astype(np.float32), data["y"].astype(np.int64),
            data["n_hands"].astype(np.int32) if "n_hands" in data else np.ones(len(data["y"]), np.int32))


def load_live_v2() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Live samples as (X, y, session_id, n_hands), excluding inconsistent 2-hand U samples."""
    if not LIVE_CSV_V2.exists():
        return (np.zeros((0, FEATURE_DIM_V2), np.float32), np.zeros(0, np.int64),
                np.zeros(0, dtype=object), np.zeros(0, np.int32))
    xs, ys, ss, nhs = [], [], [], []
    excluded_count = 0
    with LIVE_CSV_V2.open(newline="") as fh:
        for row in csv.DictReader(fh):
            letter = row.get("letter")
            if letter not in LETTER_TO_INDEX:
                continue
            try:
                nh = int(row.get("n_hands", 1))
            except (TypeError, ValueError):
                nh = 1

            # Exclude the 3 inconsistent two-hand U samples as requested
            if letter == "U" and nh >= 2:
                excluded_count += 1
                continue

            try:
                feats = [float(row[f"f{i}"]) for i in range(FEATURE_DIM_V2)]
            except (KeyError, TypeError, ValueError):
                continue
            xs.append(feats)
            ys.append(LETTER_TO_INDEX[letter])
            ss.append(row.get("session", "unknown"))
            nhs.append(nh)
    if excluded_count > 0:
        print(f"[data] excluded {excluded_count} two-hand U sample(s) from live data as requested")
    if not xs:
        return (np.zeros((0, FEATURE_DIM_V2), np.float32), np.zeros(0, np.int64),
                np.zeros(0, dtype=object), np.zeros(0, np.int32))
    return (np.asarray(xs, np.float32), np.asarray(ys, np.int64),
            np.asarray(ss, dtype=object), np.asarray(nhs, np.int32))


def dedupe(x: np.ndarray, y: np.ndarray, decimals: int = 4) -> tuple[np.ndarray, np.ndarray, int]:
    seen: set[bytes] = set()
    keep: list[int] = []
    for i, row in enumerate(x):
        key = np.round(row, decimals).tobytes()
        if key in seen:
            continue
        seen.add(key)
        keep.append(i)
    removed = len(x) - len(keep)
    return x[keep], y[keep], removed


def build_model(input_dim: int, n_classes: int, dropout: float = 0.3,
                units: int = 128) -> "object":
    import tensorflow as tf

    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(units, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(units // 2, activation="relu"),
        tf.keras.layers.Dropout(dropout / 2),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ], name="landmark_mlp_v2")


def class_weights(y: np.ndarray, n_classes: int) -> dict[int, float]:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (n_classes * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def evaluate(model, x: np.ndarray, y: np.ndarray, title: str) -> float:
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix)

    if len(y) == 0:
        print(f"[eval] {title}: no samples")
        return float("nan")
    probs = model.predict(x, verbose=0)
    pred = probs.argmax(1)
    acc = float(accuracy_score(y, pred))
    print(f"\n[eval] {title}: accuracy {acc * 100:.2f}% on {len(y)} samples")
    print(classification_report(y, pred, labels=list(range(len(SUPPORTED_LETTERS))),
                                target_names=SUPPORTED_LETTERS, digits=3, zero_division=0))
    cm = confusion_matrix(y, pred, labels=list(range(len(SUPPORTED_LETTERS))))
    print("[eval] confusion matrix (rows = true, cols = predicted)")
    print("        " + " ".join(f"{l:>5s}" for l in SUPPORTED_LETTERS))
    for i, letter in enumerate(SUPPORTED_LETTERS):
        print(f"    {letter:>2s}  " + " ".join(f"{v:5d}" for v in cm[i]))
    per_class = {l: float(cm[i, i] / max(cm[i].sum(), 1)) for i, l in enumerate(SUPPORTED_LETTERS)}
    print("[eval] per-class accuracy: " +
          " ".join(f"{l}={v * 100:.1f}%" for l, v in per_class.items()))
    return acc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=__import__('argparse').RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--units", type=int, default=128)
    parser.add_argument("--live-weight", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--no-live", action="store_true")
    args = parser.parse_args()

    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    x_train, y_train, nh_train = load_split_v2("train")
    x_val, y_val, nh_val = load_split_v2("val")
    x_test, y_test, nh_test = load_split_v2("test")

    print(f"[data] train 1-hand: {int((nh_train == 1).sum())}, 2-hand: {int((nh_train >= 2).sum())}")
    print(f"[data] val 1-hand:   {int((nh_val == 1).sum())}, 2-hand:   {int((nh_val >= 2).sum())}")
    print(f"[data] test 1-hand:  {int((nh_test == 1).sum())}, 2-hand:  {int((nh_test >= 2).sum())}")

    n_before = len(y_train)
    x_train, y_train, removed = dedupe(x_train, y_train)
    print(f"[data] train: {n_before} -> {len(y_train)} after removing {removed} duplicate vectors")
    print(f"[data] val: {len(y_val)}, test: {len(y_test)}")

    live_x, live_y, live_s, live_nh = (np.zeros((0, FEATURE_DIM_V2), np.float32), np.zeros(0, np.int64),
                                       np.zeros(0, dtype=object), np.zeros(0, np.int32))
    if not args.no_live:
        live_x, live_y, live_s, live_nh = load_live_v2()
        print(f"[data] live samples (v2): {len(live_y)} from {len(set(live_s.tolist()))} session(s)")
        if len(live_y):
            print("[data] live per class: " +
                  " ".join(f"{l}={int((live_y == LETTER_TO_INDEX[l]).sum())}"
                           for l in SUPPORTED_LETTERS))

    x_hold = np.zeros((0, FEATURE_DIM_V2), np.float32)
    y_hold = np.zeros(0, np.int64)
    if len(live_y) >= 2:
        sessions = sorted(set(live_s.tolist()))
        if len(sessions) >= 3:
            hold = set(sessions[-max(1, len(sessions) // 4):])
            mask = np.array([s in hold for s in live_s])
            x_hold, y_hold = live_x[mask], live_y[mask]
            live_x, live_y, live_s, live_nh = live_x[~mask], live_y[~mask], live_s[~mask], live_nh[~mask]
            print(f"[data] held out live session(s) {sorted(hold)} as unseen-signer test: {len(y_hold)}")
        else:
            newest = sessions[-1]
            mask = live_s == newest
            x_hold, y_hold = live_x[mask], live_y[mask]
            live_x, live_y, live_s, live_nh = live_x[~mask], live_y[~mask], live_s[~mask], live_nh[~mask]
            print(f"[data] held out live session {newest} as unseen-signer test: {len(y_hold)}")
    elif len(live_y):
        x_hold, y_hold = live_x, live_y
        print("[data] only one live session: used for training only")

    n_dataset = len(y_train)
    if len(live_y):
        reps = max(1, int(round(args.live_weight)))
        x_train = np.concatenate([x_train] + [live_x] * reps)
        y_train = np.concatenate([y_train] + [live_y] * reps)
        print(f"[data] training rows: {n_dataset} dataset + {len(live_y)} live x{reps} = {len(y_train)}")
    else:
        print(f"[data] training rows: {n_dataset} (dataset only)")

    n_classes = len(SUPPORTED_LETTERS)
    mean = x_train.mean(axis=0).astype(np.float32)
    scale = x_train.std(axis=0).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)

    def standardise(a: np.ndarray) -> np.ndarray:
        return (a - mean) / scale

    model = build_model(FEATURE_DIM_V2, n_classes, dropout=args.dropout, units=args.units)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=8, min_lr=1e-4),
    ]
    history = model.fit(standardise(x_train), y_train,
                        validation_data=(standardise(x_val), y_val),
                        epochs=args.epochs, batch_size=args.batch_size,
                        class_weight=class_weights(y_train, n_classes),
                        callbacks=callbacks, verbose=2)

    model.save(str(MODEL_PATH_V2))
    LABELS_PATH_V2.write_text(json.dumps({
        "classes": list(SUPPORTED_LETTERS),
        "index_to_class": {i: l for i, l in enumerate(SUPPORTED_LETTERS)},
        "class_to_index": dict(LETTER_TO_INDEX),
        "feature_version": FEATURE_VERSION_V2,
    }, indent=2))
    config = feature_config_v2()
    config.update({
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "trained_on": {
            "dataset_train_rows": int(n_dataset),
            "live_rows": int(len(live_y)) if not args.no_live else 0,
            "live_sessions": sorted(set(live_s.tolist())) if len(live_s) else [],
            "duplicates_removed": int(removed),
        },
    })
    CONFIG_PATH_V2.write_text(json.dumps(config, indent=2))
    print(f"[train] saved {MODEL_PATH_V2}")
    print(f"[train] saved {LABELS_PATH_V2}, {CONFIG_PATH_V2}")

    report_lines: list[str] = []
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        acc_val = evaluate(model, standardise(x_val), y_val, "validation (dataset split v2)")
        acc_test = evaluate(model, standardise(x_test), y_test, "test (dataset split v2, never trained on)")
        acc_hold = evaluate(model, standardise(x_hold), y_hold,
                            "held-out live session (unseen)") if len(y_hold) else float("nan")
    print(buf.getvalue())
    report_lines.append(buf.getvalue())
    report_lines.append(
        f"summary v2: val={acc_val * 100:.2f}%  test={acc_test * 100:.2f}%  "
        f"held-out-live={'n/a' if np.isnan(acc_hold) else f'{acc_hold * 100:.2f}%'}")
    (RESULTS_DIR / "landmark_report_v2.txt").write_text("\n".join(report_lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(y_test, model.predict(standardise(x_test), verbose=0).argmax(1),
                              labels=list(range(n_classes)))
        fig, ax = plt.subplots(figsize=(5.5, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n_classes), SUPPORTED_LETTERS)
        ax.set_yticks(range(n_classes), SUPPORTED_LETTERS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"Landmark MLP v2 — test split ({acc_test * 100:.1f}%)")
        for i in range(n_classes):
            for j in range(n_classes):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "landmark_confusion_v2.png", dpi=140)
        print(f"[train] saved {RESULTS_DIR / 'landmark_confusion_v2.png'}")
    except Exception as exc:  # noqa: BLE001
        print(f"[train] could not draw confusion matrix: {exc}")

    print("\n".join(report_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
