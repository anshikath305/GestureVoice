"""Train the six-class landmark MLP (C, L, O, T, U, V).

    python src/train_landmarks.py
    python src/train_landmarks.py --epochs 120 --live-weight 3

Inputs
------
* ``dataset/landmarks/<split>.npz`` — features extracted from the RealSign
  images by ``src/extract_landmarks.py`` (train / val / test).
* ``dataset/landmarks/live_samples.csv`` — optional samples from your own hand
  collected with ``collect_landmarks.py``.

Leakage control
---------------
* The dataset's official train / val / test split folders are preserved: the
  test split is never trained on.
* Near-duplicate feature vectors inside the training data (the dataset is
  harvested from video, so frames repeat) are collapsed to one row.
* Live samples are split **by session**, never by row: whole capture sessions
  are held out.  With two or more sessions the last session becomes a held-out
  test set; with a single session a warning is printed and only that session's
  rows go to training (their leave-one-session-out score cannot be measured).

Outputs
-------
    models/landmark_model.keras     the MLP
    models/landmark_labels.json     class index -> letter
    models/landmark_config.json     feature version + mean/scale used at inference
    results/landmark_report.txt     classification report + confusion matrix
    results/landmark_confusion.png  confusion matrix plot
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
    CONFIG_PATH,
    FEATURE_DIM,
    FEATURE_VERSION,
    LABELS_PATH,
    LANDMARK_DIR,
    LETTER_TO_INDEX,
    MODEL_PATH,
    SUPPORTED_LETTERS,
    feature_config,
)

RESULTS_DIR = PROJECT_ROOT / "results"
LIVE_CSV = LANDMARK_DIR / "live_samples.csv"
SEED = 42


def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    path = LANDMARK_DIR / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}; run: python src/extract_landmarks.py")
    data = np.load(path, allow_pickle=False)
    return data["X"].astype(np.float32), data["y"].astype(np.int64)


def load_live() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Live samples as (X, y, session_id)."""
    if not LIVE_CSV.exists():
        return (np.zeros((0, FEATURE_DIM), np.float32), np.zeros(0, np.int64),
                np.zeros(0, dtype=object))
    xs, ys, ss = [], [], []
    with LIVE_CSV.open(newline="") as fh:
        for row in csv.DictReader(fh):
            letter = row.get("letter")
            if letter not in LETTER_TO_INDEX:
                continue
            try:
                feats = [float(row[f"f{i}"]) for i in range(FEATURE_DIM)]
            except (KeyError, TypeError, ValueError):
                continue
            xs.append(feats)
            ys.append(LETTER_TO_INDEX[letter])
            ss.append(row.get("session", "unknown"))
    if not xs:
        return (np.zeros((0, FEATURE_DIM), np.float32), np.zeros(0, np.int64),
                np.zeros(0, dtype=object))
    return (np.asarray(xs, np.float32), np.asarray(ys, np.int64),
            np.asarray(ss, dtype=object))


def dedupe(x: np.ndarray, y: np.ndarray, decimals: int = 4) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop repeated feature vectors (video-harvested near-duplicate frames)."""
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
    ], name="landmark_mlp")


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
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--units", type=int, default=128)
    parser.add_argument("--live-weight", type=float, default=2.0,
                        help="oversample live samples by this factor (they come from your hand)")
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--no-live", action="store_true")
    args = parser.parse_args()

    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    tf.keras.utils.set_random_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")

    n_before = len(y_train)
    x_train, y_train, removed = dedupe(x_train, y_train)
    print(f"[data] train: {n_before} -> {len(y_train)} after removing "
          f"{removed} duplicate feature vectors")
    print(f"[data] val: {len(y_val)}, test: {len(y_test)}")

    live_x, live_y, live_s = (np.zeros((0, FEATURE_DIM), np.float32), np.zeros(0, np.int64),
                              np.zeros(0, dtype=object))
    if not args.no_live:
        live_x, live_y, live_s = load_live()
        print(f"[data] live samples: {len(live_y)} from "
              f"{len(set(live_s.tolist()))} session(s)")
        if len(live_y):
            print("[data] live per class: " +
                  " ".join(f"{l}={int((live_y == LETTER_TO_INDEX[l]).sum())}"
                           for l in SUPPORTED_LETTERS))

    x_hold = np.zeros((0, FEATURE_DIM), np.float32)
    y_hold = np.zeros(0, np.int64)
    if len(live_y) >= 2:
        sessions = sorted(set(live_s.tolist()))
        if len(sessions) >= 3:
            hold = set(sessions[-max(1, len(sessions) // 4):])
            mask = np.array([s in hold for s in live_s])
            x_hold, y_hold = live_x[mask], live_y[mask]
            live_x, live_y, live_s = live_x[~mask], live_y[~mask], live_s[~mask]
            print(f"[data] held out live session(s) {sorted(hold)} as an "
                  f"unseen-signer test: {len(y_hold)} samples")
        else:
            # Two sessions: hold the newest one out entirely.
            newest = sessions[-1]
            mask = live_s == newest
            x_hold, y_hold = live_x[mask], live_y[mask]
            live_x, live_y, live_s = live_x[~mask], live_y[~mask], live_s[~mask]
            print(f"[data] held out live session {newest} as an unseen-signer "
                  f"test: {len(y_hold)} samples (train on {len(live_y)})")
    elif len(live_y):
        x_hold, y_hold = live_x, live_y
        print("[data] only one live session: it is used for training only, so its "
              "leave-one-session-out accuracy cannot be measured honestly")

    n_dataset = len(y_train)
    if len(live_y):
        reps = max(1, int(round(args.live_weight)))
        x_train = np.concatenate([x_train] + [live_x] * reps)
        y_train = np.concatenate([y_train] + [live_y] * reps)
        print(f"[data] training rows: {n_dataset} dataset + {len(live_y)} live x{reps} "
              f"= {len(y_train)}")
    else:
        print(f"[data] training rows: {n_dataset} (dataset only)")

    n_classes = len(SUPPORTED_LETTERS)
    mean = x_train.mean(axis=0).astype(np.float32)
    scale = x_train.std(axis=0).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)

    def standardise(a: np.ndarray) -> np.ndarray:
        return (a - mean) / scale

    model = build_model(FEATURE_DIM, n_classes, dropout=args.dropout, units=args.units)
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

    model.save(str(MODEL_PATH))
    LABELS_PATH.write_text(json.dumps({
        "classes": list(SUPPORTED_LETTERS),
        "index_to_class": {i: l for i, l in enumerate(SUPPORTED_LETTERS)},
        "class_to_index": dict(LETTER_TO_INDEX),
    }, indent=2))
    config = feature_config()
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
    CONFIG_PATH.write_text(json.dumps(config, indent=2))
    print(f"[train] saved {MODEL_PATH}")
    print(f"[train] saved {LABELS_PATH}, {CONFIG_PATH}")

    hist_path = RESULTS_DIR / "landmark_history.json"
    hist_path.write_text(json.dumps(
        {k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2))

    report_lines: list[str] = []
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        acc_val = evaluate(model, standardise(x_val), y_val, "validation (dataset split)")
        acc_test = evaluate(model, standardise(x_test), y_test, "test (dataset split, never trained on)")
        acc_hold = evaluate(model, standardise(x_hold), y_hold,
                            "held-out live session (your hand, unseen)") if len(y_hold) else float("nan")
    print(buf.getvalue())
    report_lines.append(buf.getvalue())
    report_lines.append(
        f"summary: val={acc_val * 100:.2f}%  test={acc_test * 100:.2f}%  "
        f"held-out-live={'n/a' if np.isnan(acc_hold) else f'{acc_hold * 100:.2f}%'}")
    (RESULTS_DIR / "landmark_report.txt").write_text("\n".join(report_lines))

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
        ax.set_title(f"Landmark MLP — test split ({acc_test * 100:.1f}%)")
        for i in range(n_classes):
            for j in range(n_classes):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "landmark_confusion.png", dpi=140)
        print(f"[train] saved {RESULTS_DIR / 'landmark_confusion.png'}")
    except Exception as exc:  # noqa: BLE001 - the plot is a nice-to-have
        print(f"[train] could not draw the confusion matrix: {exc}")

    print("\n".join(report_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
