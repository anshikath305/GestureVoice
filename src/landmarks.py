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


# ==========================================================================
# v2 schema: up to two hands in one shared, hand-relative frame
# ==========================================================================
#
# The v1 (88-feature) schema is kept exactly as it was so the v1 model and the
# v1 CSV keep working.  Nothing here changes v1 behaviour.
#
# Hand ordering (so frame N and frame N+1 put the same hand in the same slot):
# MediaPipe hands us a handedness label that assumes a *mirrored* (selfie)
# frame.  Our camera frames are unmirrored, so the label is swapped: the hand
# MediaPipe calls "Left" is physically the right hand.  After that correction
# the anatomical LEFT hand always takes slot 0 and the RIGHT hand slot 1,
# independent of where they are in the picture.  If the label is missing or
# ambiguous ("?") the slots are filled left-to-right by wrist x.
#
# Shared frame (this is what keeps the two hands' relative position):
#   origin O = mean of the wrists of the hands that are present
#   scale  S = mean palm size of the hands that are present
# Both hands' coordinates are expressed in that one frame, so the gap and the
# orientation between the hands survive; normalising each hand separately
# would destroy them.
#
# Missing hand: its 63 coordinates, its 20 local features and its palm ratio
# are exactly 0.0 and its presence flag is 0.  Nothing is filled in.
#
# Layout (``FEATURE_DIM_V2`` = 179 values):
#    0..1    presence flag per slot (1 hand / 2 hands)
#    2..127  2 x 21 landmarks x (dx, dy, dz), relative to O, divided by S
#  128..167  2 x 20 local features from a wrist-relative, palm-scaled frame:
#              10 joint-angle cosines, 10 fingertip-pair distances
#  168..176  hand-to-hand: wrist offset (3), wrist distance (1),
#              5 fingertip-to-fingertip distances (thumb..little), all / S
#  177..178  palm size of each hand / S

FEATURE_VERSION_V2 = "v2"
HAND_SLOTS = 2
LOCAL_FEATURES_PER_HAND = len(FINGER_CHAINS) * 2 + 10   # 20
TIP_PAIR_COUNT = 10

LEFT_SIDE, RIGHT_SIDE, UNKNOWN_SIDE = 0, 1, 2
SIDE_NAMES = ("left", "right", "unknown")

MODEL_PATH_V2 = MODELS_DIR / "landmark_model_v2.keras"
CONFIG_PATH_V2 = MODELS_DIR / "landmark_config_v2.json"
LABELS_PATH_V2 = MODELS_DIR / "landmark_labels_v2.json"
LIVE_CSV_V2 = LANDMARK_DIR / "live_samples_v2.csv"


def _feature_dim_v2() -> int:
    return (HAND_SLOTS                                  # presence flags
            + HAND_SLOTS * NUM_LANDMARKS * 3
            + HAND_SLOTS * LOCAL_FEATURES_PER_HAND
            + 3 + 1 + 5                                 # hand-to-hand block
            + HAND_SLOTS)                               # palm ratio per hand


FEATURE_DIM_V2 = _feature_dim_v2()


def actual_side(handedness: str | None) -> int:
    """Corrected anatomical side of a MediaPipe handedness label.

    MediaPipe assumes the input image is mirrored (a selfie).  Our frames are
    not mirrored, so its labels are swapped and are corrected here.
    """
    name = (handedness or "").strip().lower()
    if name == "right":      # mirrored-frame "Right" -> the signer's left hand
        return LEFT_SIDE
    if name == "left":
        return RIGHT_SIDE
    return UNKNOWN_SIDE


def _unpack_hand(hand) -> tuple[np.ndarray, str]:
    """Accept a ``HandDetection`` or a ``(landmarks, handedness)`` tuple."""
    if hasattr(hand, "normalized"):
        landmarks = getattr(hand, "normalized")
        if landmarks is None:
            raise ValueError("hand has no normalized landmarks")
        return np.asarray(landmarks, dtype=np.float64), str(getattr(hand, "handedness", "?"))
    landmarks, handedness = hand
    return np.asarray(landmarks, dtype=np.float64), str(handedness)


def order_hands(hands, aspect: float = 1.0) -> list[tuple[int, np.ndarray]]:
    """At most two hands as ``[(side, aspect-corrected points)]``, LEFT first."""
    entries: list[tuple[int, np.ndarray]] = []
    for hand in hands[:HAND_SLOTS]:
        landmarks, handedness = _unpack_hand(hand)
        entries.append((actual_side(handedness), normalise_landmarks(landmarks, aspect)))
    # Known sides first (left, then right), unknown last; ties broken by wrist x.
    entries.sort(key=lambda e: (e[0], float(e[1][WRIST, 0])))
    return entries


def palm_size(pts: np.ndarray) -> float:
    """Largest wrist -> MCP distance in raw (aspect-corrected) units."""
    return max(float(np.linalg.norm(pts[i] - pts[WRIST])) for i in MCP_REFERENCE)


def _local_features(rel: np.ndarray) -> list[float]:
    """20 shape features from a wrist-relative, palm-scaled hand."""
    feats: list[float] = []
    for chain in FINGER_CHAINS:
        a, b, c, d = (rel[i] for i in chain)
        feats.append(_cos_angle(a, b, c))
        feats.append(_cos_angle(b, c, d))
    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            feats.append(float(np.linalg.norm(rel[TIPS[i]] - rel[TIPS[j]])))
    return feats


def extract_features_v2(hands, aspect: float = 1.0) -> np.ndarray:
    """One or two hands -> 179 float32 features (schema v2).

    ``hands`` is a list of ``HandDetection`` objects or ``(landmarks,
    handedness)`` pairs.  Raises ``ValueError`` when the list is empty: an
    absent hand must never be fabricated as a sample.
    """
    entries = order_hands(hands, aspect)
    if not entries:
        raise ValueError("extract_features_v2 needs at least one detected hand")

    palms = [palm_size(pts) for _, pts in entries]
    scale = float(np.mean(palms))
    scale = max(scale, 1e-6)
    origin = np.mean([pts[WRIST] for _, pts in entries], axis=0)

    feats: list[float] = [0.0] * HAND_SLOTS
    for slot in range(len(entries)):
        feats[slot] = 1.0

    for slot in range(HAND_SLOTS):                      # shared-frame coordinates
        if slot < len(entries):
            pts = entries[slot][1]
            feats.extend(float(v) for v in ((pts - origin) / scale).reshape(-1))
        else:
            feats.extend([0.0] * (NUM_LANDMARKS * 3))

    for slot in range(HAND_SLOTS):                      # per-hand local shape
        if slot < len(entries):
            pts = entries[slot][1]
            local = (pts - pts[WRIST]) / max(palm_size(pts), 1e-6)
            feats.extend(_local_features(local))
        else:
            feats.extend([0.0] * LOCAL_FEATURES_PER_HAND)

    if len(entries) == 2:                               # hand-to-hand geometry
        a, b = entries[0][1], entries[1][1]
        delta = (b[WRIST] - a[WRIST]) / scale
        feats.extend(float(v) for v in delta)
        feats.append(float(np.linalg.norm(b[WRIST] - a[WRIST])) / scale)
        for tip in TIPS:
            feats.append(float(np.linalg.norm(b[tip] - a[tip])) / scale)
    else:
        feats.extend([0.0] * (3 + 1 + 5))

    for slot in range(HAND_SLOTS):                      # palm size ratio
        feats.append(float(palms[slot] / scale) if slot < len(palms) else 0.0)

    out = np.asarray(feats, dtype=np.float32)
    assert out.shape == (FEATURE_DIM_V2,), out.shape
    return out


def feature_config_v2() -> dict:
    """The v2 preprocessing contract, saved next to the trained model."""
    return {
        "feature_version": FEATURE_VERSION_V2,
        "feature_dim": FEATURE_DIM_V2,
        "num_landmarks": NUM_LANDMARKS,
        "hand_slots": HAND_SLOTS,
        "classes": list(SUPPORTED_LETTERS),
        "hand_order": [
            "MediaPipe handedness is mirrored-frame; it is swapped for our unmirrored frames",
            "slot 0 = signer's left hand, slot 1 = signer's right hand",
            "labels missing/ambiguous: slots filled left-to-right by wrist x",
        ],
        "normalisation": [
            "x,z *= width/height (MediaPipe normalises x,z by width, y by height)",
            "one shared frame for both hands: origin = mean wrist, scale = mean palm size",
            "local block: per hand wrist-relative / its own palm size (shape only)",
            "absent hand: 63 coords + 20 local features + palm ratio all 0.0, presence 0",
        ],
        "features": {
            "block_0": "2 hand-presence flags",
            "block_1": "2 x (21 landmarks x dx,dy,dz) in the shared frame / S",
            "block_2": "2 x 20 local shape features (10 joint angles, 10 fingertip distances)",
            "block_3": "hand-to-hand wrist offset (3) + wrist distance (1) + 5 fingertip distances",
            "block_4": "2 palm-size ratios",
        },
    }


class LandmarkClassifierV2:
    """Two-hand six-class classifier; refuses to load a v1 (88-feature) model."""

    def __init__(self, model_path: Path | str = MODEL_PATH_V2,
                 config_path: Path | str = CONFIG_PATH_V2,
                 labels_path: Path | str = LABELS_PATH_V2):
        model_path, config_path = Path(model_path), Path(config_path)
        if not model_path.exists() or not config_path.exists():
            raise FileNotFoundError(
                f"two-hand landmark model not found: {model_path}\n"
                "Train it first:  python src/train_landmarks.py"
            )
        config = json.loads(config_path.read_text())
        if config.get("feature_version") != FEATURE_VERSION_V2:
            raise ValueError(
                f"{config_path} is {config.get('feature_version')!r}, not "
                f"{FEATURE_VERSION_V2!r}: this app only loads the two-hand schema"
            )
        if config.get("feature_dim") != FEATURE_DIM_V2:
            raise ValueError(
                f"model config expects {config.get('feature_dim')} features but this "
                f"code produces {FEATURE_DIM_V2}; re-extract and retrain"
            )

        import tensorflow as tf

        self.model = tf.keras.models.load_model(str(model_path), compile=False)
        input_dim = int(self.model.input_shape[-1])
        if input_dim != FEATURE_DIM_V2:
            raise ValueError(
                f"model input is {input_dim} values but the v2 schema is "
                f"{FEATURE_DIM_V2}; wrong model file"
            )

        payload = json.loads(Path(labels_path).read_text()) if Path(labels_path).exists() else {}
        self.class_names = list(payload.get("classes", SUPPORTED_LETTERS))
        mean = np.asarray(config.get("mean", [0.0] * FEATURE_DIM_V2), dtype=np.float32)
        scale = np.asarray(config.get("scale", [1.0] * FEATURE_DIM_V2), dtype=np.float32)
        if mean.shape != (FEATURE_DIM_V2,) or scale.shape != (FEATURE_DIM_V2,):
            raise ValueError("model config mean/scale do not match the v2 feature dimension")
        self.mean = mean
        self.scale = np.where(np.abs(scale) < 1e-6, 1.0, scale).astype(np.float32)

    def predict_features(self, features: np.ndarray) -> LandmarkPrediction:
        x = (np.asarray(features, dtype=np.float32) - self.mean) / self.scale
        probs = self.model.predict(np.expand_dims(x, axis=0), verbose=0)[0]
        idx = int(np.argmax(probs))
        return LandmarkPrediction(self.class_names[idx], float(probs[idx]), probs)

    def predict_hands(self, hands, aspect: float = 1.0) -> LandmarkPrediction:
        return self.predict_features(extract_features_v2(hands, aspect))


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
