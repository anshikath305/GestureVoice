"""Scratch experiment: does a MediaPipe hand crop beat the fixed guide box?

Composites untouched test images into a 1280x720 frame at the guide-box position
at several scales (as DIAGNOSTIC_REPORT.md did), then compares:

* fixed guide box (what app.py used before this change)
* whole composite frame
* MediaPipe hand crop at several fill factors

Not part of the project.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_detect import HandDetector, crop_window_for  # noqa: E402
from inference import GesturePredictor  # noqa: E402
from preprocessing import CLASS_NAMES, list_class_images  # noqa: E402

FRAME_W, FRAME_H = 1280, 720
BOX = (338, 105, 942, 557)          # guide box from DIAGNOSTIC_REPORT.md
SCALES = (1.00, 0.75, 0.55, 0.40)
FILLS = (0.50, 0.60, 0.68, 0.75, 0.85)
PER_CLASS = 10
rng = np.random.default_rng(0)


def background() -> np.ndarray:
    """Neutral indoor-ish backdrop (flat grey, slightly darker at the edges)."""
    frame = np.full((FRAME_H, FRAME_W, 3), 118, np.uint8)
    yy = np.linspace(-1, 1, FRAME_H)[:, None, None]
    frame = np.clip(frame.astype(np.float32) + yy * 12, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


def composite(img: np.ndarray, scale: float) -> np.ndarray:
    frame = background()
    x0, y0, x1, y1 = BOX
    target_h = int((y1 - y0) * scale)
    target_w = int(target_h * img.shape[1] / img.shape[0])
    if target_w > FRAME_W - 20:                       # very wide source image
        target_w = FRAME_W - 20
        target_h = int(target_w * img.shape[0] / img.shape[1])
    resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    px, py = cx - target_w // 2, cy - target_h // 2
    frame[py:py + target_h, px:px + target_w] = resized
    return frame


def main() -> int:
    detector = HandDetector(num_hands=1)
    predictor = GesturePredictor()
    test_dir = ROOT / "dataset" / "test"

    keys = ["guide_box", "whole_frame"] + [f"fill_{f:.2f}" for f in FILLS]
    results = {s: {k: [0, 0] for k in keys} for s in SCALES}
    detected = {s: [0, 0] for s in SCALES}

    for letter in CLASS_NAMES:
        paths = list_class_images(test_dir / letter)
        picks = rng.choice(len(paths), size=min(PER_CLASS, len(paths)), replace=False)
        for i in picks:
            img = cv2.imread(str(paths[int(i)]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            for scale in SCALES:
                frame = composite(img, scale)
                label, _, _ = predictor.predict(frame, box=BOX)
                results[scale]["guide_box"][0] += int(label == letter)
                results[scale]["guide_box"][1] += 1

                label, _, _ = predictor.predict(frame)
                results[scale]["whole_frame"][0] += int(label == letter)
                results[scale]["whole_frame"][1] += 1

                det = detector.detect(frame)
                detected[scale][0] += int(det is not None)
                detected[scale][1] += 1
                for fill in FILLS:
                    key = f"fill_{fill:.2f}"
                    if det is None:
                        results[scale][key][1] += 1          # miss = wrong
                        continue
                    box = crop_window_for(det.bbox, frame.shape, fill=fill)
                    pred, _, _ = predictor.predict(frame, box=box)
                    results[scale][key][0] += int(pred == letter)
                    results[scale][key][1] += 1

    detector.close()
    for scale in SCALES:
        n = detected[scale][1]
        print(f"--- sign at {scale * 100:.0f}% of box height "
              f"(hand detected on {detected[scale][0]}/{n} frames)")
        for key in keys:
            c, t = results[scale][key]
            print(f"    {key:<12} {100 * c / max(t, 1):6.2f}%  (n={t})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
