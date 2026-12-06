"""Extract MediaPipe v2 (two-hand) landmarks from the labelled RealSign images (6 classes).

Run from the project root:

    python src/extract_landmarks.py                # train + val + test (v2)
    python src/extract_landmarks.py --splits train # one split

Output (per split): ``dataset/landmarks/<split>_v2.npz`` with

    X       (N, 179) float32 v2 feature vectors (src/landmarks.py v2)
    y       (N,)     int64   class index into C, L, O, T, U, V
    n_hands (N,)     int32   number of hands detected in each image
    files   (N,)     str     source image path
    letters (N,)     str     source letter

Images where MediaPipe finds no hand are counted and skipped.
Splits are the dataset's own official train / val / test folders.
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
    FEATURE_DIM_V2,
    FEATURE_VERSION_V2,
    LANDMARK_DIR,
    LETTER_TO_INDEX,
    SUPPORTED_LETTERS,
    extract_features_v2,
)
from preprocessing import DATASET_DIR, is_image_file  # noqa: E402


def extract_split(split: str, detector: HandDetector, limit: int = 0) -> tuple[np.ndarray, ...]:
    rows: list[np.ndarray] = []
    labels: list[int] = []
    n_hands_list: list[int] = []
    files: list[str] = []
    letters: list[str] = []
    counts: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])  # ok_1h, ok_2h, total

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
            counts[letter][2] += 1
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            dets = detector.detect_all(img)
            if not dets:
                continue
            try:
                feats = extract_features_v2(dets, aspect=w / h)
            except ValueError:
                continue
            nh = len(dets)
            rows.append(feats)
            labels.append(LETTER_TO_INDEX[letter])
            n_hands_list.append(nh)
            files.append(str(path.relative_to(PROJECT_ROOT)))
            letters.append(letter)
            if nh == 1:
                counts[letter][0] += 1
            elif nh >= 2:
                counts[letter][1] += 1
        ok_1h, ok_2h, total = counts[letter]
        ok = ok_1h + ok_2h
        print(f"[extract] {split}/{letter}: {ok}/{total} images gave landmarks "
              f"({ok_1h} 1-hand, {ok_2h} 2-hand, {ok / max(total, 1) * 100:.1f}%) in {time.time() - started:.1f}s")

    if rows:
        x = np.stack(rows).astype(np.float32)
        assert x.shape[1] == FEATURE_DIM_V2, f"expected dim {FEATURE_DIM_V2}, got {x.shape[1]}"
    else:
        x = np.zeros((0, FEATURE_DIM_V2), np.float32)
    return (x, np.asarray(labels, np.int64), np.asarray(n_hands_list, np.int32),
            np.asarray(files), np.asarray(letters))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0, help="max images per class (testing)")
    args = parser.parse_args()

    LANDMARK_DIR.mkdir(parents=True, exist_ok=True)
    detector = HandDetector(min_detection_confidence=0.4, min_presence_confidence=0.4, num_hands=2)
    overall: dict[str, dict[str, int]] = {}
    try:
        for split in args.splits:
            x, y, nhands, files, letters = extract_split(split, detector, args.limit)
            out = LANDMARK_DIR / f"{split}_v2.npz"
            np.savez_compressed(out, X=x, y=y, n_hands=nhands, files=files, letters=letters,
                                feature_version=FEATURE_VERSION_V2)
            per_class = {l: int((y == LETTER_TO_INDEX[l]).sum()) for l in SUPPORTED_LETTERS}
            overall[split] = per_class
            identical = collections.Counter(x.round(4).tobytes() for x in x)
            dupes = sum(c - 1 for c in identical.values() if c > 1)
            print(f"[extract] {split}: {len(y)} landmark samples (v2) -> {out}")
            print(f"[extract] {split} per class: {per_class}")
            print(f"[extract] {split} 1-hand count: {int((nhands == 1).sum())}, 2-hand count: {int((nhands >= 2).sum())}")
            print(f"[extract] {split} duplicate feature vectors: {dupes}")
    finally:
        detector.close()

    print("[extract] summary (v2 images that produced landmarks):")
    for split, per_class in overall.items():
        print(f"  {split:5s} total={sum(per_class.values()):4d}  {per_class}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
