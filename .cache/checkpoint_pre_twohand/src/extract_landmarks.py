"""Extract MediaPipe landmarks from the labelled RealSign images (6 classes).

Run from the project root:

    python src/extract_landmarks.py                # train + val + test
    python src/extract_landmarks.py --splits train # one split

Output (per split): ``dataset/landmarks/<split>.npz`` with

    X       (N, 88) float32  feature vectors (src/landmarks.py v1)
    y       (N,)    int64    class index into C, L, O, T, U, V
    files   (N,)    str      source image path, for auditing / leakage checks
    letters (N,)    str      source letter, so the mapping is auditable

Images where MediaPipe finds no hand are counted and skipped, never invented.
Splits are the dataset's own official train / val / test folders, so no test
image is ever used for training.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hand_detect import HandDetector  # noqa: E402
from landmarks import (  # noqa: E402
    FEATURE_DIM,
    LANDMARK_DIR,
    LETTER_TO_INDEX,
    SUPPORTED_LETTERS,
    extract_features,
)
from preprocessing import DATASET_DIR, is_image_file  # noqa: E402


def extract_split(split: str, detector: HandDetector, limit: int = 0) -> tuple[np.ndarray, ...]:
    rows: list[np.ndarray] = []
    labels: list[int] = []
    files: list[str] = []
    letters: list[str] = []
    counts: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])  # ok, total

    for letter in SUPPORTED_LETTERS:
        class_dir = DATASET_DIR / split / letter
        if not class_dir.is_dir():
            print(f"[extract] missing folder {class_dir}, skipping")
            continue
        images = sorted(p for p in class_dir.iterdir() if is_image_file(p))
        if limit:
            images = images[:limit]
        started = time.time()
        for path in images:
            counts[letter][1] += 1
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            det = detector.detect(img)
            if det is None or det.normalized is None:
                continue
            rows.append(extract_features(det.normalized, aspect=w / h))
            labels.append(LETTER_TO_INDEX[letter])
            files.append(str(path.relative_to(PROJECT_ROOT)))
            letters.append(letter)
            counts[letter][0] += 1
        ok, total = counts[letter]
        print(f"[extract] {split}/{letter}: {ok}/{total} images gave landmarks "
              f"({ok / max(total, 1) * 100:.1f}%) in {time.time() - started:.1f}s")

    if rows:
        x = np.stack(rows).astype(np.float32)
        assert x.shape[1] == FEATURE_DIM
    else:
        x = np.zeros((0, FEATURE_DIM), np.float32)
    return x, np.asarray(labels, np.int64), np.asarray(files), np.asarray(letters)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0, help="max images per class (testing)")
    args = parser.parse_args()

    LANDMARK_DIR.mkdir(parents=True, exist_ok=True)
    detector = HandDetector(min_detection_confidence=0.4, min_presence_confidence=0.4)
    overall: dict[str, dict[str, int]] = {}
    try:
        for split in args.splits:
            x, y, files, letters = extract_split(split, detector, args.limit)
            out = LANDMARK_DIR / f"{split}.npz"
            np.savez_compressed(out, X=x, y=y, files=files, letters=letters)
            per_class = {l: int((y == LETTER_TO_INDEX[l]).sum()) for l in SUPPORTED_LETTERS}
            overall[split] = per_class
            identical = collections.Counter(x.round(4).tobytes() for x in x)
            dupes = sum(c - 1 for c in identical.values() if c > 1)
            print(f"[extract] {split}: {len(y)} landmark samples -> {out}")
            print(f"[extract] {split} per class: {per_class}")
            print(f"[extract] {split} duplicate feature vectors: {dupes}")
    finally:
        detector.close()

    print("[extract] summary (images that produced landmarks):")
    for split, per_class in overall.items():
        print(f"  {split:5s} total={sum(per_class.values()):4d}  {per_class}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
