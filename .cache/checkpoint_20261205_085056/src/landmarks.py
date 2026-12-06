"""Landmark features + the six-class (C, L, O, T, U, V) landmark classifier.

The CNN in ``models/gesturevoice_model.keras`` classifies pixels and does not
generalise to a new signer's hand.  This module works on the 21 MediaPipe hand
landmarks instead: the features describe hand *geometry* (relative finger
positions, joint angles, fingertip distances), so they do not depend on skin
tone, background or how large the hand appears in frame.

Normalisation (the whole point)
-------------------------------
1. Aspect correction: MediaPipe's ``x`` and ``z`` are fractions of the image
   *width* while ``y`` is a fraction of the *height*, so ``x`` and ``z`` are
   multiplied by ``width / height`` to put all three axes in one unit.
2. Translation: every landmark is expressed relative to landmark 0 (the wrist),
   so moving the hand around the frame changes nothing.
3. Scale: those relative coordinates are divided by the palm size (the largest
   of wrist->index/middle/ring/little MCP distances).  Palm size, unlike the
   full hand extent, barely changes when fingers curl, so the divisor is stable
   for closed hands (O, T) as well as open ones (C, U, V).

Feature vector (88 values, ``FEATURE_VERSION`` "v1")
---------------------------------------------------
    0..62   21 landmarks x (dx, dy, dz), wrist-relative, palm-normalised
    63..72  cosines of the thumb (2) and index/middle/ring/little (2 each)
            joint angles -> how curled each finger is
    73..77  wrist -> fingertip distances / palm size
    78..87  all 10 fingertip-pair distances / palm size (spread of the hand)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
LANDMARK_DIR = PROJECT_ROOT / "dataset" / "landmarks"

MODEL_PATH = MODELS_DIR / "landmark_model.keras"
CONFIG_PATH = MODELS_DIR / "landmark_config.json"
LABELS_PATH = MODELS_DIR / "landmark_labels.json"

# Exactly the six single-hand letters this version recognises, alphabetical so
# the class index order is stable and reproducible.
SUPPORTED_LETTERS = ["C", "L", "O", "T", "U", "V"]
LETTER_TO_INDEX = {name: i for i, name in enumerate(SUPPORTED_LETTERS)}

FEATURE_VERSION = "v1"
NUM_LANDMARKS = 21

# MediaPipe landmark indices.
WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
MCP_REFERENCE = (5, 9, 13, 17)          # index..little knuckles: palm size
FINGER_CHAINS = (
    (1, 2, 3, 4),       # thumb
    (5, 6, 7, 8),       # index
    (9, 10, 11, 12),    # middle
    (13, 14, 15, 16),   # ring
    (17, 18, 19, 20),   # little
)


def feature_dim() -> int:
    """Length of one feature vector (computed, not hard-coded)."""
    return NUM_LANDMARKS * 3 + len(FINGER_CHAINS) * 2 + len(TIPS) + 10


FEATURE_DIM = feature_dim()


def _cos_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Cosine of the angle at ``b`` in the chain a-b-c (1.0 = straight)."""
    v1, v2 = a - b, c - b
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def normalise_landmarks(landmarks, aspect: float = 1.0) -> np.ndarray:
    """(21,3) MediaPipe landmarks -> (21,3) aspect-corrected wrist-relative."""
    pts = np.asarray(landmarks, dtype=np.float64).reshape(NUM_LANDMARKS, -1)[:, :3].copy()
    pts[:, 0] *= aspect
    pts[:, 2] *= aspect
    return pts


def extract_features(landmarks, aspect: float = 1.0) -> np.ndarray:
    """MediaPipe landmarks (21 x >=2 values) -> 88 float32 features.

    ``aspect`` is ``frame_width / frame_height``; it only matters because
    MediaPipe normalises x and z by width and y by height.
    """
    pts = normalise_landmarks(landmarks, aspect)
    rel = pts - pts[WRIST]
    scale = max(float(np.linalg.norm(rel[i])) for i in MCP_REFERENCE)
    scale = max(scale, 1e-6)
    rel = rel / scale

    feats: list[float] = [float(v) for v in rel.reshape(-1)]

    for chain in FINGER_CHAINS:
        a, b, c, d = (rel[i] for i in chain)
        feats.append(_cos_angle(a, b, c))    # at the proximal joint
        feats.append(_cos_angle(b, c, d))    # at the distal joint

    feats.extend(float(np.linalg.norm(rel[i])) for i in TIPS)

    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            feats.append(float(np.linalg.norm(rel[TIPS[i]] - rel[TIPS[j]])))

    out = np.asarray(feats, dtype=np.float32)
    assert out.shape == (FEATURE_DIM,), out.shape
    return out


def feature_config() -> dict:
    """Everything inference needs to rebuild exactly the same features."""
    return {
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "num_landmarks": NUM_LANDMARKS,
        "classes": list(SUPPORTED_LETTERS),
        "normalisation": [
            "x,z *= width/height (MediaPipe normalises x,z by width, y by height)",
            "translate: all landmarks minus landmark 0 (wrist)",
            "scale: divide by max |wrist - MCP(5,9,13,17)| (palm size)",
        ],
        "features": {
            "block_0": "21 landmarks x (dx,dy,dz), wrist-relative, palm-normalised",
            "block_1": "cos(angle at PIP) and cos(angle at DIP) for thumb,index,middle,ring,little",
            "block_2": "wrist->fingertip distances / palm size",
            "block_3": "10 fingertip-pair distances / palm size",
        },
    }


@dataclass
class LandmarkPrediction:
    letter: str
    confidence: float
    probabilities: np.ndarray

    def top_k(self, k: int = 3) -> list[tuple[str, float]]:
        order = np.argsort(self.probabilities)[::-1][:k]
        return [(SUPPORTED_LETTERS[int(i)], float(self.probabilities[int(i)]))
                for i in order]


class LandmarkClassifier:
    """Loads the trained MLP plus its feature statistics."""

    def __init__(self, model_path: Path | str = MODEL_PATH,
                 config_path: Path | str = CONFIG_PATH,
                 labels_path: Path | str = LABELS_PATH):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"landmark model not found: {model_path}\n"
                "Train it first:  python src/train_landmarks.py"
            )
        import tensorflow as tf

        self.model = tf.keras.models.load_model(str(model_path), compile=False)

        labels_path = Path(labels_path)
        if labels_path.exists():
            payload = json.loads(labels_path.read_text())
            self.class_names = list(payload.get("classes", SUPPORTED_LETTERS))
        else:
            self.class_names = list(SUPPORTED_LETTERS)

        config = json.loads(Path(config_path).read_text()) if Path(config_path).exists() else {}
        if config.get("feature_dim") not in (None, FEATURE_DIM):
            raise ValueError(
                f"model was trained on {config.get('feature_dim')} features but this "
                f"code produces {FEATURE_DIM}; retrain with src/train_landmarks.py"
            )
        mean = np.asarray(config.get("mean", [0.0] * FEATURE_DIM), dtype=np.float32)
        scale = np.asarray(config.get("scale", [1.0] * FEATURE_DIM), dtype=np.float32)
        self.mean = mean
        self.scale = np.where(np.abs(scale) < 1e-6, 1.0, scale).astype(np.float32)

    def predict_features(self, features: np.ndarray) -> LandmarkPrediction:
        x = (np.asarray(features, dtype=np.float32) - self.mean) / self.scale
        probs = self.model.predict(np.expand_dims(x, axis=0), verbose=0)[0]
        idx = int(np.argmax(probs))
        return LandmarkPrediction(self.class_names[idx], float(probs[idx]), probs)

    def predict_landmarks(self, landmarks, aspect: float = 1.0) -> LandmarkPrediction:
        return self.predict_features(extract_features(landmarks, aspect))


if __name__ == "__main__":  # smoke test of the feature maths
    rng = np.random.default_rng(0)
    fake = rng.random((NUM_LANDMARKS, 3)).astype(np.float32)
    print("feature_dim:", FEATURE_DIM)
    print("features:", extract_features(fake, aspect=4 / 3)[:6], "...")
    shifted = fake + np.array([0.3, -0.2, 0.0], np.float32)
    print("translation invariant:",
          bool(np.allclose(extract_features(fake), extract_features(shifted), atol=1e-5)))
    print("scale invariant:",
          bool(np.allclose(extract_features(fake),
                           extract_features(fake * 1.7), atol=1e-5)))
