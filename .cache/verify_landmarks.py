"""Verification of the landmark pipeline: classes, invariance, no-hand, voice.

    python .cache/verify_landmarks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_detect import HandDetector  # noqa: E402
from landmarks import (  # noqa: E402
    CONFIG_PATH,
    FEATURE_DIM,
    LABELS_PATH,
    LANDMARK_DIR,
    MODEL_PATH,
    SUPPORTED_LETTERS,
    LandmarkClassifier,
    extract_features,
)
from preprocessing import DATASET_DIR  # noqa: E402

ok = True


def check(name: str, passed: bool, detail: str = "") -> None:
    global ok
    ok = ok and passed
    print(f"[{'PASS' if passed else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")


clf = LandmarkClassifier()
labels = json.loads(LABELS_PATH.read_text())
config = json.loads(CONFIG_PATH.read_text())

check("class order is exactly C L O T U V",
      labels["classes"] == ["C", "L", "O", "T", "U", "V"] == clf.class_names,
      str(clf.class_names))
check("model output layer has 6 units",
      int(clf.model.output_shape[-1]) == 6, str(clf.model.output_shape))
check("feature config matches code",
      config["feature_dim"] == FEATURE_DIM == 88, f"{config['feature_dim']}/{FEATURE_DIM}")
check("preprocessing stats saved with the model",
      len(config["mean"]) == FEATURE_DIM and len(config["scale"]) == FEATURE_DIM)
check("CNN weights and labels still untouched",
      (ROOT / "models/gesturevoice_model.keras").exists()
      and len(json.loads((ROOT / "models/class_labels.json").read_text())["classes"]) == 26,
      "26-class baseline kept")

# --- one dataset sample per class + robustness to position / scale ---------
detector = HandDetector(min_detection_confidence=0.4, min_presence_confidence=0.4)
per_class_hits: dict[str, list[str]] = {l: [] for l in SUPPORTED_LETTERS}
no_hand_frames = 0
no_hand_seen = 0

try:
    for letter in SUPPORTED_LETTERS:
        files = sorted(p for p in (DATASET_DIR / "test" / letter).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("."))
        picked = 0
        for path in files:
            if picked >= 3:
                break
            img = cv2.imread(str(path))
            if img is None:
                continue
            h, w = img.shape[:2]
            variants = {"original": img}
            # smaller hand: paste the image shrunk onto a canvas (further away)
            small = cv2.resize(img, (int(w * 0.6), int(h * 0.6)))
            canvas = np.full((h, w, 3), 40, np.uint8)
            oy, ox = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
            canvas[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
            variants["smaller"] = canvas
            # moved hand: panned within the frame
            shifted = np.full((h, w, 3), 40, np.uint8)
            dx, dy = int(w * 0.12), int(h * 0.10)
            shifted[dy:, dx:] = img[:h - dy, :w - dx]
            variants["shifted"] = shifted
            for name, frame in variants.items():
                det = detector.detect(frame)
                if det is None or det.normalized is None:
                    continue
                feat = extract_features(det.normalized, aspect=frame.shape[1] / frame.shape[0])
                pred = clf.predict_features(feat)
                per_class_hits[letter].append(f"{name}:{pred.letter}")
            picked += 1
finally:
    pass

for letter in SUPPORTED_LETTERS:
    hits = per_class_hits[letter]
    good = sum(1 for h in hits if h.split(":")[1] == letter)
    check(f"class {letter}: correct predictions", hits and good * 2 >= len(hits),
          f"{good}/{len(hits)} correct across original/smaller/shifted variants")

# --- no-hand rejection ----------------------------------------------------
for gray in (0, 128, 255):
    frame = np.full((720, 1280, 3), gray, np.uint8)
    noise = np.clip(frame.astype(np.int16) + np.random.default_rng(gray).normal(0, 18, frame.shape),
                    0, 255).astype(np.uint8)
    for f in (frame, noise):
        no_hand_seen += 1
        if detector.detect(f) is not None:
            no_hand_frames += 1
check("no-hand frames rejected (flat + noisy grey)",
      no_hand_frames == 0, f"{no_hand_frames}/{no_hand_seen} falsely detected")
detector.close()

# --- voice ----------------------------------------------------------------
from speech import Speaker  # noqa: E402

speaker = Speaker()
queued = all(speaker.say(letter) for letter in ("C", "V"))
speaker.message_queue.join()
speaker.stop()
check("voice backend queues and speaks letters", queued and speaker.available,
      f"backend={speaker._backend}")

print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
