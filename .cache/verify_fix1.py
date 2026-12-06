"""Scratch verification for Fix 1 (mirroring) — not part of the project.

Checks, using app.py's own helpers and the real trained model:

1. ``app.split_views`` keeps the camera frame for the model and mirrors only the
   preview.
2. app.py's live loop no longer flips the frame before predicting (source check).
3. Test-split images through the app's inference path: unmirrored vs mirrored
   accuracy, so the orientation the app now uses is the correct one.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import app  # noqa: E402
from inference import GesturePredictor  # noqa: E402
from preprocessing import CLASS_NAMES, list_class_images  # noqa: E402

PER_CLASS = 40
rng = np.random.default_rng(0)


def view_check() -> dict:
    # Asymmetric synthetic frame: a white block only in the top-left corner.
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[100:200, 50:250] = 255
    model_view, display_view = app.split_views(frame)
    return {
        "model_view_is_original": bool(model_view is frame),
        "model_view_unchanged": bool(np.array_equal(model_view, frame)),
        "display_mirrored": bool(np.array_equal(display_view, cv2.flip(frame, 1))),
        "display_differs_from_model": bool(not np.array_equal(display_view, model_view)),
        # The centred guide box must frame the same region in both views.
        "box_identical_in_both_views": app.guide_box(model_view) == app.guide_box(display_view),
        "box": list(app.guide_box(frame)),
    }


def source_check() -> dict:
    text = (ROOT / "app.py").read_text()
    loop = text.split("def main(", 1)[1]
    return {
        "loop_uses_split_views": "split_views(camera_frame)" in loop,
        "loop_predicts_on_model_frame": "probabilities(model_frame, box=box)" in loop,
        "no_predict_on_mirrored_frame": "probabilities(frame, box=box)" not in loop,
        "no_flip_before_predict": not re.search(r"cv2\.flip\([^)]*\)\s*\n\s*box = guide_box", loop),
    }


def accuracy(predictor: GesturePredictor, mirror: bool) -> dict:
    correct = total = 0
    per_class: dict[str, list[int]] = {}
    test_dir = ROOT / "dataset" / "test"
    for letter in CLASS_NAMES:
        paths = list_class_images(test_dir / letter)
        if not paths:
            continue
        picks = rng.choice(len(paths), size=min(PER_CLASS, len(paths)), replace=False)
        hit = 0
        for i in picks:
            img = cv2.imread(str(paths[int(i)]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            frame = cv2.flip(img, 1) if mirror else img
            label, _, _ = predictor.predict(frame)
            total += 1
            if label == letter:
                correct += 1
                hit += 1
        per_class[letter] = [hit, len(picks)]
    return {"accuracy": correct / total if total else 0.0, "n": total,
            "per_class": per_class}


def main() -> int:
    predictor = GesturePredictor()
    views = view_check()
    source = source_check()
    raw = accuracy(predictor, mirror=False)
    mirrored = accuracy(predictor, mirror=True)

    worst = sorted(((v[0] / v[1], k) for k, v in mirrored["per_class"].items()))[:6]
    print(f"[fix1] views       : {views}")
    print(f"[fix1] app source  : {source}")
    print(f"[fix1] unmirrored  : {raw['accuracy'] * 100:.2f}% of {raw['n']} test images")
    print(f"[fix1] mirrored    : {mirrored['accuracy'] * 100:.2f}% of {mirrored['n']} test images")
    print(f"[fix1] worst mirrored letters: "
          + ", ".join(f"{k} {v * 100:.0f}%" for v, k in worst))

    ok = (all(v for k, v in views.items() if k != "box")
          and all(source.values())
          and raw["accuracy"] > 0.90
          and mirrored["accuracy"] < 0.70)
    print(f"[fix1] {'PASS' if ok else 'FAIL'} — model input orientation is correct")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
