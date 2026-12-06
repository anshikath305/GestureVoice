"""Load the trained GestureVoice model and turn webcam frames into letters.

This module is what ``app.py`` uses.  It contains no fallback to random or
hardcoded letters: if the trained model cannot be loaded, it raises.
"""

from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import numpy as np

from preprocessing import (
    CLASS_LABELS_PATH,
    CLASS_NAMES,
    IMG_SIZE,
    MODEL_PATH,
    preprocess_frame,
)


class GesturePredictor:
    """Wraps the saved Keras model with the shared preprocessing."""

    def __init__(self, model_path: Path | str = MODEL_PATH,
                 labels_path: Path | str = CLASS_LABELS_PATH):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"trained model not found: {model_path}\n"
                "Train it first:  python src/train.py"
            )
        import tensorflow as tf  # imported lazily so --help stays fast

        self.model = tf.keras.models.load_model(str(model_path), compile=False)
        self.img_size = int(self.model.input_shape[1] or IMG_SIZE)

        labels_path = Path(labels_path)
        if labels_path.exists():
            self.class_names = json.loads(labels_path.read_text())["classes"]
        else:
            self.class_names = list(CLASS_NAMES)
        if len(self.class_names) != self.model.output_shape[-1]:
            raise ValueError(
                f"class label count ({len(self.class_names)}) does not match "
                f"model outputs ({self.model.output_shape[-1]})"
            )

    def probabilities(self, frame_bgr: np.ndarray,
                      box: tuple[int, int, int, int] | None = None) -> np.ndarray:
        x = preprocess_frame(frame_bgr, box=box, size=self.img_size)
        batch = np.expand_dims(x, axis=0)
        preds = self.model.predict(batch, verbose=0)
        return preds[0]

    def predict(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int] | None = None
                ) -> tuple[str, float, np.ndarray]:
        probs = self.probabilities(frame_bgr, box=box)
        idx = int(np.argmax(probs))
        return self.class_names[idx], float(probs[idx]), probs


class PredictionSmoother:
    """Turn a noisy per-frame stream into a stable, confident letter.

    A letter is reported as stable only when at least ``min_votes`` of the last
    ``window`` frames agree on it *and* each of those frames passed the
    confidence threshold.  This is what stops the display (and the speaker)
    from flickering between letters.
    """

    def __init__(self, window: int = 12, min_votes: int = 9, min_confidence: float = 0.70):
        self.window = window
        self.min_votes = min_votes
        self.min_confidence = min_confidence
        self._history: deque[tuple[str, float]] = deque(maxlen=window)
        self.stable_label: str | None = None
        self.stable_confidence: float = 0.0

    def reset(self) -> None:
        self._history.clear()
        self.stable_label = None
        self.stable_confidence = 0.0

    def update(self, label: str, confidence: float) -> str | None:
        """Feed one frame's prediction; return the stable letter or None."""
        if confidence < self.min_confidence:
            # Low-confidence frames are not evidence; drop them so a moving
            # hand cannot slowly drag the majority vote to a wrong letter.
            self._history.append(("<low>", confidence))
        else:
            self._history.append((label, confidence))

        counts = Counter(lbl for lbl, _ in self._history if lbl != "<low>")
        if not counts:
            self.stable_label = None
            self.stable_confidence = 0.0
            return None

        candidate, votes = counts.most_common(1)[0]
        if votes >= self.min_votes:
            confs = [c for lbl, c in self._history if lbl == candidate]
            self.stable_label = candidate
            self.stable_confidence = float(np.mean(confs))
            return candidate

        self.stable_label = None
        self.stable_confidence = 0.0
        return None


class AnnouncementGate:
    """Decide when a stable letter is worth speaking.

    Prevents repeated announcements of the same letter and enforces a cooldown
    so a held gesture is spoken once, not every frame.
    """

    def __init__(self, cooldown_seconds: float = 1.8):
        self.cooldown_seconds = cooldown_seconds
        self.last_spoken: str | None = None
        self.last_time: float = 0.0

    def should_announce(self, label: str | None, now: float,
                        min_confidence: float = 0.70, confidence: float = 1.0) -> bool:
        if label is None or confidence < min_confidence:
            return False
        if now - self.last_time < self.cooldown_seconds:
            return False
        same_as_last = label == self.last_spoken and (now - self.last_time) < 30.0
        if same_as_last:
            return False
        return True

    def mark_spoken(self, label: str, now: float) -> None:
        self.last_spoken = label
        self.last_time = now

    def reset(self) -> None:
        self.last_spoken = None
        self.last_time = 0.0
