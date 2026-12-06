"""Throwaway check: exercise app.py's drawing + smoothing code without a camera."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import app
from inference import AnnouncementGate, PredictionSmoother
from preprocessing import centre_roi, preprocess_frame

# --- 1. UI drawing on a synthetic 1280x720 frame -------------------------
frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
cv2.rectangle(frame, (300, 150), (900, 600), (70, 70, 70), -1)  # fake "scene"
box = centre_roi(frame.shape)
assert len(box) == 4, box
x0, y0, x1, y1 = box
aspect = (x1 - x0) / (y1 - y0)
print(f"guide box {box} aspect={aspect:.3f} (dataset aspect target 1.333)")
assert abs(aspect - 4 / 3) < 0.02, "guide box aspect drifted from the dataset aspect"

cv2.rectangle(frame, (x0, y0), (x1, y1), app.GREEN, 2)
app.draw_panel(frame, "B", 0.91, "Recognised: B", app.GREEN, 27.4, True, True)
cv2.imwrite("/tmp/gv_ui_preview.png", frame)
print("wrote /tmp/gv_ui_preview.png")

# panel with no stable prediction either
frame2 = frame.copy()
app.draw_panel(frame2, None, 0.41, "Show a clear sign inside the box", app.AMBER, 0.0, False, False)
cv2.imwrite("/tmp/gv_ui_preview_idle.png", frame2)

# --- 2. preprocessing shape/range ----------------------------------------
x = preprocess_frame(frame, box=box)
print("model input:", x.shape, x.dtype, float(x.min()), float(x.max()))
assert x.shape == (128, 128, 3) and x.dtype == np.float32
assert 0.0 <= x.min() and x.max() <= 1.0

# --- 3. smoother: stable after enough agreeing confident frames ----------
s = PredictionSmoother(window=12, min_votes=9, min_confidence=0.7)
results = [s.update("C", 0.95) for _ in range(8)]
print("first 8 frames stable?", results[-1])
assert results[-1] is None, "reported stable before enough votes"
results = [s.update("C", 0.95) for _ in range(4)]
print("after 12 frames stable?", results[-1])
assert results[-1] == "C", "never became stable"

# low-confidence frames must not create a stable letter
s2 = PredictionSmoother(window=12, min_votes=9, min_confidence=0.7)
low = [s2.update("D", 0.30) for _ in range(12)]
assert all(r is None for r in low), "low-confidence frames produced a stable letter"
print("low-confidence frames produce no stable letter: OK")

# a wrong letter cannot sneak in by persistence when votes are split
s3 = PredictionSmoother(window=12, min_votes=9, min_confidence=0.7)
mixed = []
for i in range(12):
    mixed.append(s3.update("A" if i % 2 == 0 else "B", 0.9))
assert mixed[-1] is None, "split vote should not be stable"
print("split vote across two letters stays unstable: OK")

# --- 4. announcement gate ------------------------------------------------
g = AnnouncementGate(cooldown_seconds=1.8)
assert g.should_announce("C", now=10.0, confidence=0.95) is True
g.mark_spoken("C", 10.0)
assert g.should_announce("C", now=10.5, confidence=0.95) is False, "repeated same letter"
assert g.should_announce("C", now=12.0, confidence=0.95) is False, "same letter repeated after cooldown"
assert g.should_announce("D", now=12.0, confidence=0.95) is True, "new letter after cooldown"
assert g.should_announce("E", now=12.1, confidence=0.4) is False, "low confidence announced"
print("announcement gate logic: OK")
print("\nALL UI/PIPELINE CHECKS PASSED")
