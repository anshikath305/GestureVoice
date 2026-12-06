"""Preprocessing shared by training, evaluation and live webcam inference.

One module for both paths on purpose: a mismatch between the images the CNN is
trained on and the images it sees from the webcam is the largest source of
real-world accuracy loss in a project like this.

What the dataset actually looks like (verified in Phase 1): two-handed ISL
alphabet signs, framed chest-up, hand filling the middle of a landscape image
of roughly 344x262 px.  Because the gesture spans the whole frame, a tight
centre *square* crop clips fingers, so the transform is a plain whole-frame
resize:

    camera frame -> centre 4:3 region -> resize 128x128 -> BGR to RGB -> /255

The webcam region has the same aspect ratio as the dataset images, so both
domains are squeezed identically.  No MediaPipe: the dataset images are
already close-up crops, and MediaPipe's palm detector needs a wider shot, so
adding it would crop the two domains differently.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = PROJECT_ROOT / "dataset" / "_cache"

IMG_SIZE = 128
NUM_CLASSES = 26
CLASS_NAMES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

MODEL_PATH = MODELS_DIR / "gesturevoice_model.keras"
CLASS_LABELS_PATH = MODELS_DIR / "class_labels.json"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"
MODEL_SUMMARY_PATH = MODELS_DIR / "model_summary.txt"

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Aspect ratio of the dataset frames (mean w/h, measured in Phase 1).
DATASET_ASPECT = 4 / 3


def is_image_file(path: Path) -> bool:
    """True for real image files (skips macOS ``._`` resource-fork files)."""
    return path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_SUFFIXES


def list_class_images(class_dir: Path) -> list[Path]:
    return sorted(p for p in class_dir.iterdir() if is_image_file(p))


def frame_region(frame_bgr: np.ndarray, box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Cut the region of a webcam frame that the model should see."""
    if box is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = box
    x0, x1 = int(np.clip(x0, 0, w - 1)), int(np.clip(x1, x0 + 1, w))
    y0, y1 = int(np.clip(y0, 0, h - 1)), int(np.clip(y1, y0 + 1, h))
    return frame_bgr[y0:y1, x0:x1]


def to_uint8_rgb(bgr_region: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """BGR region -> uint8 RGB array resized to (size, size, 3).

    Kept as uint8 so the image cache on disk stays ~1 byte per channel value;
    normalisation to [0, 1] happens in ``to_model_input`` for both paths.
    """
    rgb = cv2.cvtColor(bgr_region, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def to_model_input(rgb_uint8: np.ndarray) -> np.ndarray:
    """uint8 RGB image(s) -> float32 in [0, 1] (the only normalisation used)."""
    return rgb_uint8.astype(np.float32) / 255.0


def load_image_uint8(path: Path | str, size: int = IMG_SIZE) -> np.ndarray:
    """Load a dataset image exactly the way a webcam frame is prepared."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"unreadable image: {path}")
    return to_uint8_rgb(img, size=size)


def preprocess_frame(frame_bgr: np.ndarray, box: tuple[int, int, int, int] | None = None,
                     size: int = IMG_SIZE) -> np.ndarray:
    """Full webcam path: crop region -> resize -> RGB -> float32 /255."""
    return to_model_input(to_uint8_rgb(frame_region(frame_bgr, box), size=size))


def centre_roi(frame_shape: tuple[int, ...], fraction: float = 0.80,
               top_inset: int = 0, bottom_inset: int = 0) -> tuple[int, int, int, int]:
    """A centred 4:3 guide box in which the user should hold their hands.

    ``top_inset`` / ``bottom_inset`` keep the box clear of the UI banners; it is
    still centred horizontally and keeps the dataset's aspect ratio, so the
    crop matches how training images are framed.
    """
    h, w = frame_shape[:2]
    avail_h = max(32, h - top_inset - bottom_inset)
    roi_h = int(avail_h * fraction)
    roi_w = int(min(w, roi_h * DATASET_ASPECT))
    roi_h = int(min(avail_h, roi_w / DATASET_ASPECT))
    cx = w // 2
    cy = top_inset + avail_h // 2
    return (cx - roi_w // 2, cy - roi_h // 2, cx + roi_w // 2, cy + roi_h // 2)


def augment_batch(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light geometric + photometric augmentation for a batch of float images.

    Deliberately conservative.  No horizontal flipping: mirroring a hand sign
    changes which letter it is, so a flip would teach the network wrong
    associations.  Rotation/zoom are small because a two-handed gesture's
    spatial arrangement *is* the class signal.
    """
    out = np.empty_like(images)
    n, h, w, _ = images.shape
    for i in range(n):
        img = images[i]
        angle = float(rng.uniform(-12.0, 12.0))
        scale = float(rng.uniform(0.90, 1.12))
        tx = float(rng.uniform(-7.0, 7.0))
        ty = float(rng.uniform(-7.0, 7.0))
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        warped = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-0.08, 0.08))
        out[i] = np.clip(warped * alpha + beta, 0.0, 1.0)
    return out


def dataset_stats() -> dict[str, dict[str, int]]:
    """Per-split, per-class image counts (used by docs and sanity checks)."""
    stats: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_dir = DATASET_DIR / split
        if not split_dir.is_dir():
            continue
        stats[split] = {
            cls.name: len(list_class_images(cls))
            for cls in sorted(split_dir.iterdir()) if cls.is_dir()
        }
    return stats
