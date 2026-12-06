"""Scratch calibration: how large is a hand in the RealSign test images?

Used to pick ``HAND_FILL`` in src/hand_detect.py, and to compare candidate fill
factors by accuracy through the real CNN.  Not part of the project.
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

PER_CLASS = 8
FILLS = (0.28, 0.32, 0.36, 0.40, 0.45, 0.50, 0.60, "whole")
rng = np.random.default_rng(0)


def main() -> int:
    detector = HandDetector(num_hands=1)
    predictor = GesturePredictor()

    widths, heights, aspects, det_rate = [], [], [], []
    correct = {f: 0 for f in FILLS}
    total = {f: 0 for f in FILLS}
    test_dir = ROOT / "dataset" / "test"

    for letter in CLASS_NAMES:
        paths = list_class_images(test_dir / letter)
        picks = rng.choice(len(paths), size=min(PER_CLASS, len(paths)), replace=False)
        hits = 0
        for i in picks:
            img = cv2.imread(str(paths[int(i)]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            det = detector.detect(img)
            if det is None:
                continue
            hits += 1
            h, w = img.shape[:2]
            bw, bh = det.bbox_size
            widths.append(bw / w)
            heights.append(bh / h)
            aspects.append(bw / max(bh, 1))
            for f in FILLS:
                box = None if f == "whole" else crop_window_for(det.bbox, img.shape, fill=f)
                label, _, _ = predictor.predict(img, box=box)
                total[f] += 1
                correct[f] += int(label == letter)
        det_rate.append((letter, hits, len(picks)))

    detector.close()
    print(f"[hands] detected on {sum(h[1] for h in det_rate)}/{sum(h[2] for h in det_rate)} images")
    print(f"[hands] bbox width  / image width : median {np.median(widths):.3f} "
          f"(p10 {np.percentile(widths, 10):.3f}, p90 {np.percentile(widths, 90):.3f})")
    print(f"[hands] bbox height / image height: median {np.median(heights):.3f} "
          f"(p10 {np.percentile(heights, 10):.3f}, p90 {np.percentile(heights, 90):.3f})")
    print(f"[hands] bbox aspect (w/h): median {np.median(aspects):.3f}")
    for f in FILLS:
        n = total[f]
        name = f if isinstance(f, str) else f"{f:.2f}"
        print(f"[fill {name:>5}] accuracy {100 * correct[f] / n:5.2f}%  (n={n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
