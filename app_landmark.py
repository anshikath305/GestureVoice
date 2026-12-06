#!/usr/bin/env python3
"""GestureVoice (landmark edition v2 — two-hand) — C, L, O, T, U, V with voice feedback.

Pipeline per frame:

    camera frame (unmirrored) -> MediaPipe up to 2 hands (up to 42 landmarks)
        -> 179 v2 geometry features (shared frame, wrist-relative, palm-scale normalised)
        -> six-class MLP v2 -> letter + confidence
        -> majority smoothing -> macOS `say`

No hand -> no features, no prediction, no speech.  The old CNN in app.py is
left untouched as a baseline; it is not used here at all.

Windows
    GestureVoice — C L O T U V (two-hand)

Keys
    q / Esc  quit          s  voice on/off      c  clear the smoother
    h        help toggle   f  freeze/unfreeze predictions (for photos)

Usage
    python app_landmark.py
    python app_landmark.py --no-speech
    python app_landmark.py --selftest 60      # headless check, no window
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hand_detect import HAND_MODEL_PATH, HandDetection, HandDetector, draw_hands  # noqa: E402
from landmarks import (  # noqa: E402
    SUPPORTED_LETTERS,
    LandmarkClassifierV2,
    extract_features_v2,
)
from speech import Speaker  # noqa: E402

WINDOW = "GestureVoice — C L O T U V (two-hand)"
GREEN = (120, 235, 120)
WHITE = (255, 255, 255)
GREY = (185, 185, 185)
AMBER = (60, 200, 250)
RED = (80, 80, 240)
MAGENTA = (255, 120, 255)
PANEL = (30, 30, 30)
BOTTOM = 176


class Smoother:
    """Majority vote over the last ``window`` frames above a confidence floor."""

    def __init__(self, window: int = 8, min_votes: int = 5):
        self.window = window
        self.min_votes = min_votes
        self.history: list[str] = []
        self.letter: str | None = None
        self.confidence = 0.0

    def reset(self) -> None:
        self.history.clear()
        self.letter = None
        self.confidence = 0.0

    def update(self, letter: str, confidence: float) -> str | None:
        self.history = (self.history + [letter])[-self.window:]
        if len(self.history) < self.min_votes:
            self.letter = None
            return None
        counts = Counter(self.history)
        candidate, votes = counts.most_common(1)[0]
        if votes >= self.min_votes:
            self.letter = candidate
            self.confidence = votes / len(self.history)
            return candidate
        self.letter = None
        return None


class Gate:
    """Speak a letter once, then not again for ``cooldown`` seconds."""

    def __init__(self, cooldown: float = 1.5):
        self.cooldown = cooldown
        self.last_letter: str | None = None
        self.last_time = 0.0

    def allows(self, letter: str | None, now: float) -> bool:
        if letter is None:
            return False
        if letter == self.last_letter:
            return False
        return now - self.last_time >= self.cooldown

    def mark(self, letter: str, now: float) -> None:
        self.last_letter = letter
        self.last_time = now

    def reset(self) -> None:
        self.last_letter = None
        self.last_time = 0.0


def open_camera(index: int, width: int, height: int):
    for backend in (cv2.CAP_AVFOUNDATION, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, _ = cap.read()
            if ok:
                print(f"[app] camera {index} opened (backend {backend})")
                return cap
        cap.release()
    return None


def draw_ui(frame: np.ndarray, letter: str | None, confidence: float, top: list,
            min_conf: float, fps: float, voice: bool, n_hands: int,
            show_help: bool, frozen: bool) -> None:
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 84), PANEL, -1)
    cv2.rectangle(overlay, (0, h - BOTTOM), (w, h), PANEL, -1)
    cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)

    cv2.putText(frame, "GestureVoice v2", (18, 36), cv2.FONT_HERSHEY_DUPLEX, 0.95, GREEN, 2)
    cv2.putText(frame, "two-hand landmark MLP · C L O T U V", (18, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, GREY, 1)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 130, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, GREY, 1)
    cv2.putText(frame, "voice: on" if voice else "voice: off", (w - 130, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY if voice else AMBER, 1)

    hand_text = f"hands: {n_hands}/2"
    hand_color = GREEN if n_hands > 0 else RED
    cv2.putText(frame, hand_text, (w - 320, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                hand_color, 2)
    if frozen:
        cv2.putText(frame, "FROZEN", (w - 320, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, AMBER, 2)

    top_of_panel = h - BOTTOM
    shown = letter or "-"
    color = WHITE if letter else GREY
    cv2.putText(frame, shown, (26, top_of_panel + 108), cv2.FONT_HERSHEY_DUPLEX, 2.6,
                color, 5)
    cv2.putText(frame, "letter", (30, top_of_panel + 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, GREY, 1)

    conf_pct = int(round(confidence * 100))
    passed = confidence >= min_conf
    cv2.putText(frame, f"{conf_pct}% confidence", (140, top_of_panel + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
    cv2.rectangle(frame, (140, top_of_panel + 36), (420, top_of_panel + 52),
                  (70, 70, 70), -1)
    cv2.rectangle(frame, (140, top_of_panel + 36),
                  (140 + int(280 * max(0.0, min(confidence, 1.0))), top_of_panel + 52),
                  GREEN if passed else AMBER, -1)
    gate = f"gate {int(min_conf * 100)}%: {'PASS' if passed else 'BELOW'}"
    cv2.putText(frame, gate, (140, top_of_panel + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                GREEN if passed else AMBER, 1)
    state = ("no hand detected" if n_hands == 0 else
             (f"stable: {letter}" if letter else "hold the sign steady"))
    cv2.putText(frame, state, (140, top_of_panel + 106), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, GREEN if letter else (RED if n_hands == 0 else AMBER), 1)

    x = w - 250
    cv2.putText(frame, "top predictions", (x, top_of_panel + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)
    for i, (name, prob) in enumerate(top[:3]):
        y = top_of_panel + 50 + i * 26
        cv2.putText(frame, f"{name}", (x, y + 6), cv2.FONT_HERSHEY_DUPLEX, 0.7,
                    WHITE if i else GREEN, 2)
        cv2.rectangle(frame, (x + 34, y - 8), (x + 34 + int(170 * prob), y + 4),
                      GREEN if i == 0 else (110, 110, 110), -1)
        cv2.putText(frame, f"{prob * 100:.0f}%", (x + 210, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)

    cv2.putText(frame, "C L O T U V (two-hand)", (18, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, GREY, 1)
    if show_help:
        cv2.putText(frame, "Q quit   S voice   C clear   F freeze   H help",
                    (w - 420, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)


def run_selftest(clf: LandmarkClassifierV2, frames_to_read: int, camera: int,
                 hand_model: Path, hand_conf: float) -> int:
    cap = open_camera(camera, 1280, 720)
    if cap is None:
        print("[selftest] FAILED: cannot open the webcam")
        return 2
    detector = HandDetector(hand_model, min_detection_confidence=hand_conf,
                            min_presence_confidence=hand_conf, num_hands=2)
    n = detections = 0
    det_ms: list[float] = []
    cls_ms: list[float] = []
    preds: list[str] = []
    started = time.time()
    failures = 0
    try:
        while n < frames_to_read:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    break
                time.sleep(0.02)
                continue
            failures = 0
            t0 = time.perf_counter()
            dets = detector.detect_all(frame)
            det_ms.append((time.perf_counter() - t0) * 1000)
            n += 1
            if not dets:
                continue
            detections += 1
            h, w = frame.shape[:2]
            try:
                feats = extract_features_v2(dets, aspect=w / h)
            except ValueError:
                continue
            t0 = time.perf_counter()
            pred = clf.predict_features(feats)
            cls_ms.append((time.perf_counter() - t0) * 1000)
            preds.append(f"{pred.letter}:{pred.confidence:.2f}")
    finally:
        cap.release()
        detector.close()

    elapsed = time.time() - started
    print(f"[selftest] frames={n} in {elapsed:.2f}s ({n / max(elapsed, 1e-6):.1f} FPS)")
    print(f"[selftest] hands detected in frames: {detections}/{n}")
    if det_ms:
        print(f"[selftest] hand landmarks: mean {np.mean(det_ms):.1f} ms")
    if cls_ms:
        print(f"[selftest] MLP v2: mean {np.mean(cls_ms):.2f} ms")
        print(f"[selftest] predictions: {' '.join(preds[:20])}")
        print("[selftest] v2 model, labels and features loaded and running.")
    else:
        print("[selftest] no hand in view -> no prediction (correct).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--hand-model", type=Path, default=HAND_MODEL_PATH)
    parser.add_argument("--min-hand-confidence", type=float, default=0.4)
    parser.add_argument("--min-confidence", type=float, default=0.60,
                        help="per-frame confidence needed before a frame counts as a vote")
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--min-votes", type=int, default=5)
    parser.add_argument("--cooldown", type=float, default=1.5)
    parser.add_argument("--speech-rate", type=int, default=190)
    parser.add_argument("--no-speech", action="store_true")
    parser.add_argument("--selftest", type=int, default=0)
    args = parser.parse_args()

    print("[app] loading two-hand landmark model (v2)")
    clf = LandmarkClassifierV2()
    print(f"[app] v2 model ready: {clf.model.count_params():,} parameters, "
          f"classes {clf.class_names}")

    if args.selftest:
        return run_selftest(clf, args.selftest, args.camera, args.hand_model,
                            args.min_hand_confidence)

    detector = HandDetector(args.hand_model,
                            min_detection_confidence=args.min_hand_confidence,
                            min_presence_confidence=args.min_hand_confidence,
                            num_hands=2)
    speaker = Speaker(rate=args.speech_rate, enabled=not args.no_speech)
    print(f"[app] speech: {speaker._backend}")

    smoother = Smoother(window=args.window, min_votes=args.min_votes)
    gate = Gate(cooldown=args.cooldown)

    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print("[app] ERROR: cannot open the webcam")
        detector.close()
        speaker.stop()
        return 2

    print("[app] running two-hand v2 app — press Q in the window to quit")
    show_help = True
    frozen = False
    fps = 0.0
    prev = time.time()
    failures = 0
    last_letter: str | None = None
    last_conf = 0.0
    last_top: list = []
    spoken_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    print("[app] camera stopped returning frames")
                    break
                time.sleep(0.02)
                continue
            failures = 0
            display = cv2.flip(frame, 1)          # mirrored preview only
            now = time.time()

            dets = detector.detect_all(frame) if not frozen else []
            top: list = []

            if dets:
                draw_hands(display, dets, mirror=True)
                h, w = frame.shape[:2]
                try:
                    feats = extract_features_v2(dets, aspect=w / h)
                    pred = clf.predict_features(feats)
                    top = pred.top_k(3)
                    if pred.confidence >= args.min_confidence:
                        stable = smoother.update(pred.letter, pred.confidence)
                    else:
                        stable = smoother.update("<low>", pred.confidence)
                    if stable is not None:
                        last_letter = stable
                        last_conf = smoother.confidence
                        if gate.allows(stable, now):
                            if speaker.say(stable):
                                gate.mark(stable, now)
                                spoken_count += 1
                                print(f"[app] spoke '{stable}' "
                                      f"(confidence {pred.confidence:.2f})")
                    else:
                        last_letter = None
                        last_conf = 0.0
                except ValueError:
                    smoother.reset()
                    gate.reset()
                    last_letter = None
                    last_conf = 0.0
            elif not frozen:
                smoother.reset()
                gate.reset()
                last_letter = None
                last_conf = 0.0
                top = []

            last_top = top or last_top

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            draw_ui(display, last_letter, last_conf, last_top, args.min_confidence,
                    fps, speaker.enabled, len(dets), show_help, frozen)
            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                print(f"[app] voice {'on' if speaker.toggle() else 'off'}")
            elif key == ord("c"):
                smoother.reset()
                gate.reset()
                last_letter = None
                last_conf = 0.0
                print("[app] cleared")
            elif key == ord("f"):
                frozen = not frozen
                smoother.reset()
                gate.reset()
                print(f"[app] {'frozen (detection paused)' if frozen else 'live'}")
            elif key == ord("h"):
                show_help = not show_help
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        speaker.stop()
        print(f"[app] closed ({spoken_count} letters spoken)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
