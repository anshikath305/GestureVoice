#!/usr/bin/env python3
"""Offline checks for the GestureVoice inference pipeline (no camera needed).

Answers, with numbers instead of guesses:
    A  label mapping       model output index -> letter
    B  path parity         evaluate.py path vs the webcam inference path
    C  framing / scale     accuracy when the sign occupies less of the crop
    D  mirroring           accuracy with the app.py horizontal flip applied
    E  colour shift        accuracy with the camera's white balance applied
    F  prediction bias     which classes act as "sinks" (over-predicted)
    G  no-hand frame       what a background-only frame is predicted as

Reads only the untouched test split; writes only to diagnostics/offline/.
    python src/diagnose_dataset.py --per-class 40
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import GesturePredictor  # noqa: E402
from preprocessing import (  # noqa: E402
    CLASS_NAMES, DATASET_DIR, IMG_SIZE, centre_roi, list_class_images,
    preprocess_frame, to_model_input, to_uint8_rgb,
)

PROJECT_ROOT = SRC_DIR.parent
OUT_DIR = PROJECT_ROOT / "diagnostics" / "offline"
FRAMES_DIR = PROJECT_ROOT / "diagnostics" / "frames"

# app.py geometry
TOP_BANNER_H, BOTTOM_PANEL_H = 92, 150
CAMERA_FRAME = (720, 1280)
DATASET_ASPECT = 321.4 / 261.7          # measured mean test-image w/h (1.228)


def eval_path(img_bgr: np.ndarray) -> np.ndarray:
    """Exactly what src/evaluate.py does: resize BGR, then convert to RGB."""
    resized = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def load_images(per_class: int):
    images, labels, paths = [], [], []
    for idx, letter in enumerate(CLASS_NAMES):
        files = list_class_images(DATASET_DIR / "test" / letter)
        step = max(1, len(files) // per_class)
        for path in files[::step][:per_class]:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            images.append(img)
            labels.append(idx)
            paths.append(path)
    return images, np.asarray(labels), paths


def background_frame() -> np.ndarray:
    """A realistic empty scene: the mean of the captured diagnostic frames."""
    means = []
    for path in sorted(FRAMES_DIR.glob("*.png")):
        if path.name.startswith("."):      # macOS AppleDouble resource forks
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        img = cv2.resize(img, (CAMERA_FRAME[1], CAMERA_FRAME[0]))
        means.append(img.reshape(-1, 3))
    if means:
        return np.full((CAMERA_FRAME[0], CAMERA_FRAME[1], 3),
                       np.mean(np.concatenate(means), axis=0), dtype=np.uint8)
    return np.full((CAMERA_FRAME[0], CAMERA_FRAME[1], 3), 120, dtype=np.uint8)


def guide_box(frame: np.ndarray):
    return centre_roi(frame.shape, fraction=0.95, top_inset=TOP_BANNER_H,
                      bottom_inset=BOTTOM_PANEL_H)


def composite(img_bgr: np.ndarray, bg: np.ndarray, frac: float) -> np.ndarray:
    """Paste a dataset crop into a 1280x720 'webcam view' at ``frac`` of the box height."""
    frame = bg.copy()
    box = guide_box(frame)
    bw, bh = box[2] - box[0], box[3] - box[1]
    target_h = max(24, int(bh * frac))
    target_w = max(24, int(target_h * DATASET_ASPECT))
    resized = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    x0, y0 = cx - target_w // 2, cy - target_h // 2
    frame[y0:y0 + target_h, x0:x0 + target_w] = resized
    return frame


def colour_shift(img_bgr: np.ndarray, gain: np.ndarray) -> np.ndarray:
    out = img_bgr.astype(np.float32) * gain
    return np.clip(out, 0, 255).astype(np.uint8)


def predict_batch(predictor, batch_rgb: np.ndarray, batch_size: int = 64) -> np.ndarray:
    x = to_model_input(batch_rgb)
    return predictor.model.predict(x, batch_size=batch_size, verbose=0)


def summarise(name: str, probs: np.ndarray, y_true: np.ndarray) -> dict:
    y_pred = probs.argmax(1)
    conf = probs.max(1)
    correct = y_pred == y_true
    per_class = {}
    for i, letter in enumerate(CLASS_NAMES):
        m = y_true == i
        if m.any():
            per_class[letter] = float(correct[m].mean())
    return {
        "condition": name,
        "n": int(len(y_true)),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
        "mean_conf_correct": float(conf[correct].mean()) if correct.any() else 0.0,
        "mean_conf_wrong": float(conf[~correct].mean()) if (~correct).any() else 0.0,
        "share_conf_ge_0.70": float((conf >= 0.70).mean()),
        "accuracy_when_conf_ge_0.70": (
            float(correct[conf >= 0.70].mean()) if (conf >= 0.70).any() else 0.0),
        "predicted_counts": dict(Counter(CLASS_NAMES[i] for i in y_pred).most_common()),
        "per_class_accuracy": per_class,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=40)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    predictor = GesturePredictor()
    model = predictor.model
    print(f"[A] model output layer: {model.output_shape}, units "
          f"{model.layers[-1].units}, activation {model.layers[-1].activation.__name__}")
    print(f"[A] labels.json classes: {predictor.class_names}")
    print(f"[A] preprocessing CLASS_NAMES: {CLASS_NAMES}")
    print(f"[A] mapping identical: {predictor.class_names == CLASS_NAMES}")

    images, y_true, paths = load_images(args.per_class)
    print(f"[data] {len(images)} test images, {args.per_class} per class")

    results = {}

    # --- B: path parity (evaluate.py vs webcam inference path) -------------
    eval_imgs = np.stack([eval_path(i) for i in images])
    web_imgs = np.stack([to_uint8_rgb(i) for i in images])
    diff = np.abs(eval_imgs.astype(np.int16) - web_imgs.astype(np.int16))
    probs_eval = predict_batch(predictor, eval_imgs)
    probs_web = predict_batch(predictor, web_imgs)
    agree = (probs_eval.argmax(1) == probs_web.argmax(1)).mean()
    print(f"[B] max pixel diff evaluate-path vs webcam-path: {diff.max()} "
          f"(mean {diff.mean():.3f}); prediction agreement {agree*100:.2f}%")
    results["path_parity"] = {
        "max_pixel_diff": int(diff.max()), "mean_pixel_diff": float(diff.mean()),
        "prediction_agreement": float(agree),
        "accuracy_evaluate_path": float((probs_eval.argmax(1) == y_true).mean()),
        "accuracy_webcam_path": float((probs_web.argmax(1) == y_true).mean()),
    }
    results["baseline"] = summarise("test images via webcam path", probs_web, y_true)

    # --- D: mirroring (the app.py flip) -----------------------------------
    mirrored = np.stack([to_uint8_rgb(cv2.flip(i, 1)) for i in images])
    probs_mirror = predict_batch(predictor, mirrored)
    results["mirrored"] = summarise("mirrored (app.py flip)", probs_mirror, y_true)
    print(f"[D] accuracy normal {results['baseline']['accuracy']*100:.2f}% -> "
          f"mirrored {results['mirrored']['accuracy']*100:.2f}%")

    # --- C: how much of the crop the sign occupies -------------------------
    bg = background_frame()
    box = guide_box(bg)
    print(f"[C] guide box on a 1280x720 frame: {box} -> "
          f"{box[2]-box[0]}x{box[3]-box[1]} (aspect {(box[2]-box[0])/(box[3]-box[1]):.3f}); "
          f"dataset aspect {DATASET_ASPECT:.3f}")
    results["guide_box"] = {"box": box,
                            "aspect": (box[2] - box[0]) / (box[3] - box[1]),
                            "dataset_aspect": float(DATASET_ASPECT)}
    for frac in (1.0, 0.75, 0.55, 0.40):
        frames = [composite(i, bg, frac) for i in images]
        batch = np.stack([to_uint8_rgb(f[box[1]:box[3], box[0]:box[2]]) for f in frames])
        p = predict_batch(predictor, batch)
        results[f"scale_{frac:.2f}"] = summarise(f"sign = {frac:.0%} of box height", p, y_true)
        print(f"[C] sign at {frac:4.0%} of box height: accuracy "
              f"{results[f'scale_{frac:.2f}']['accuracy']*100:5.2f}%   "
              f"top predictions {list(results[f'scale_{frac:.2f}']['predicted_counts'])[:5]}")

    # --- combined: the app mirrors AND the sign is smaller than the crop ---
    for frac in (0.67, 0.55):
        frames = [composite(i, bg, frac) for i in images]
        batch = np.stack([to_uint8_rgb(cv2.flip(f, 1)[box[1]:box[3], box[0]:box[2]])
                          for f in frames])
        p = predict_batch(predictor, batch)
        key = f"mirror_scale_{frac:.2f}"
        results[key] = summarise(f"mirrored + sign = {frac:.0%} of box height", p, y_true)
        print(f"[D2] mirrored, sign {frac:4.0%} of box height: accuracy "
              f"{results[key]['accuracy']*100:5.2f}%   top predictions "
              f"{list(results[key]['predicted_counts'])[:6]}")

    # --- E: colour / white balance shift ----------------------------------
    cam_bgr = np.array([111.0, 136.5, 148.7])
    ds_bgr = np.array([131.1, 134.8, 134.4])
    gain = cam_bgr / ds_bgr
    shifted = np.stack([to_uint8_rgb(colour_shift(i, gain)) for i in images])
    probs_col = predict_batch(predictor, shifted)
    results["colour_shift"] = summarise("camera white balance applied", probs_col, y_true)
    results["colour_shift"]["gain_bgr"] = [float(g) for g in gain]
    print(f"[E] camera white-balance gain BGR {np.round(gain,3).tolist()}: accuracy "
          f"{results['colour_shift']['accuracy']*100:.2f}%")

    # --- G: background-only frame -----------------------------------------
    probs_bg = predict_batch(predictor, np.stack([to_uint8_rgb(bg)]))[0]
    order = np.argsort(probs_bg)[::-1][:5]
    results["background_frame"] = {
        "top5": [[CLASS_NAMES[i], float(probs_bg[i])] for i in order],
        "note": "a frame with no hand at all",
    }
    print(f"[G] empty scene -> " + ", ".join(f"{CLASS_NAMES[i]} {probs_bg[i]*100:.1f}%"
                                             for i in order))

    # --- F: where do wrong predictions go? --------------------------------
    sink = Counter()
    for cond in ("baseline", "mirrored", "scale_0.55", "scale_0.40"):
        counts = results[cond]["predicted_counts"]
        for letter, c in counts.items():
            sink[letter] += c
    total = sum(sink.values())
    results["predicted_share_all_conditions"] = {
        l: round(c / total, 4) for l, c in sink.most_common()}
    print("[F] over-predicted letters across conditions: " +
          ", ".join(f"{l} {c/total*100:.1f}%" for l, c in sink.most_common(8)))

    (OUT_DIR / "offline_checks.json").write_text(json.dumps(results, indent=2))
    print(f"[done] wrote {OUT_DIR / 'offline_checks.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
