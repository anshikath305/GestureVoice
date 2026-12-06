#!/usr/bin/env python3
"""GestureVoice — real-time Indian Sign Language alphabet recognition with voice.

Show an ISL alphabet sign to the webcam, inside the on-screen guide box.  The
trained CNN predicts the letter, the window shows the letter and its
confidence, and macOS ``say`` speaks it once the prediction is stable.

Keys
----
    q / Esc   quit
    s         toggle voice feedback on/off
    c         clear the smoothing buffer
    h         toggle the help overlay

Usage
-----
    python app.py                 # default webcam, voice on
    python app.py --camera 1      # a different camera
    python app.py --no-speech     # silent mode
    python app.py --selftest 60   # headless check: 60 frames, no window
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Make src/ importable when the app is launched as `python app.py`.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import AnnouncementGate, GesturePredictor, PredictionSmoother  # noqa: E402
from preprocessing import MODEL_PATH, centre_roi  # noqa: E402
from speech import Speaker  # noqa: E402

WINDOW_NAME = "GestureVoice"
TOP_BANNER_H = 92
BOTTOM_PANEL_H = 150
GREEN = (120, 235, 120)
WHITE = (255, 255, 255)
GREY = (180, 180, 180)
AMBER = (60, 200, 250)
RED = (80, 80, 240)
PANEL = (32, 32, 32)


def guide_box(frame: np.ndarray) -> tuple[int, int, int, int]:
    """The 4:3 region the user frames their hands in, clear of both banners."""
    return centre_roi(frame.shape, fraction=0.95, top_inset=TOP_BANNER_H,
                      bottom_inset=BOTTOM_PANEL_H)


def split_views(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split one camera frame into ``(model view, display view)``.

    Training used no horizontal flips, because mirroring an ISL sign changes the
    letter it shows.  The model therefore gets the frame exactly as the camera
    delivered it, while the window gets the flipped copy so the preview feels
    like a mirror.  The guide box is centred, so the same coordinates frame the
    same region in both views.
    """
    return frame, cv2.flip(frame, 1)


def draw_panel(frame: np.ndarray, letter: str | None, confidence: float,
               status: str, status_color, fps: float, speech_on: bool,
               show_help: bool) -> None:
    """Draw the GestureVoice UI onto ``frame`` in place."""
    h, w = frame.shape[:2]

    # top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, TOP_BANNER_H), PANEL, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, "GestureVoice", (18, 38), cv2.FONT_HERSHEY_DUPLEX, 1.05, GREEN, 2)
    cv2.putText(frame, "ISL alphabet recognition", (18, 68), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, GREY, 1)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 130, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, GREY, 1)
    voice_state = "voice: on" if speech_on else "voice: off"
    cv2.putText(frame, voice_state, (w - 130, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                GREY if speech_on else AMBER, 1)

    # bottom panel: big letter + confidence bar + status + instructions
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - BOTTOM_PANEL_H), (w, h), PANEL, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.line(frame, (0, h - BOTTOM_PANEL_H), (w, h - BOTTOM_PANEL_H), (70, 70, 70), 1)

    shown_letter = letter if letter else "-"
    color = WHITE if letter else GREY
    cv2.putText(frame, shown_letter, (24, h - 58), cv2.FONT_HERSHEY_DUPLEX, 2.6, color, 4)
    letter_w = 24 + int(2.6 * 40)

    conf_pct = int(round(confidence * 100))
    bar_x, bar_y, bar_w, bar_h = letter_w + 30, h - 104, 260, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 70), -1)
    filled = int(bar_w * max(0.0, min(confidence, 1.0)))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), GREEN, -1)
    cv2.putText(frame, f"{conf_pct}% confidence", (bar_x, bar_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    cv2.putText(frame, status, (bar_x, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                status_color, 2)

    if show_help:
        cv2.putText(frame, "Hold hands inside the box   |   Q quit    S voice    C clear    H help",
                    (18, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.46, GREY, 1)


def status_for(letter: str | None, confidence: float, min_conf: float,
               has_frames: bool) -> tuple[str, tuple[int, int, int]]:
    if not has_frames:
        return "Starting camera...", GREY
    if letter is not None:
        return f"Recognised: {letter}", GREEN
    if confidence < min_conf:
        return "Show a clear sign inside the box", AMBER
    return "Reading gesture...", AMBER


def open_camera(index: int, width: int, height: int):
    """Open the webcam, trying both the AVFoundation and default backends."""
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


def run_selftest(predictor: GesturePredictor, frames_to_read: int, camera: int) -> int:
    """Headless verification: camera access + model inference timing."""
    cap = open_camera(camera, 1280, 720)
    if cap is None:
        print("[selftest] FAILED: could not open the webcam.")
        print("[selftest] On macOS, allow camera access for the terminal/IDE running "
              "this script in System Settings > Privacy & Security > Camera.")
        return 2

    smoother = PredictionSmoother()
    frame_count = 0
    started = time.time()
    latencies: list[float] = []
    letters: list[str] = []
    try:
        while frame_count < frames_to_read:
            ok, frame = cap.read()
            if not ok:
                print("[selftest] camera returned no frame")
                break
            box = guide_box(frame)  # headless: no preview, so no flip either
            t0 = time.perf_counter()
            probs = predictor.probabilities(frame, box=box)
            latencies.append((time.perf_counter() - t0) * 1000)
            idx = int(np.argmax(probs))
            label, conf = predictor.class_names[idx], float(probs[idx])
            smoother.update(label, conf)
            letters.append(f"{label}:{conf:.2f}")
            frame_count += 1
    finally:
        cap.release()

    elapsed = time.time() - started
    if not latencies:
        print("[selftest] FAILED: no frames processed")
        return 1
    print(f"[selftest] frames={frame_count} in {elapsed:.2f}s "
          f"({frame_count/elapsed:.1f} FPS)")
    print(f"[selftest] model latency: mean {np.mean(latencies):.1f} ms, "
          f"max {np.max(latencies):.1f} ms")
    print(f"[selftest] predictions: {' '.join(letters[:20])}")
    print("[selftest] OK — camera, preprocessing and model inference all work.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--min-votes", type=int, default=9)
    parser.add_argument("--cooldown", type=float, default=1.8)
    parser.add_argument("--speech-rate", type=int, default=190)
    parser.add_argument("--no-speech", action="store_true")
    parser.add_argument("--selftest", type=int, default=0,
                        help="process N frames headlessly (no window) and exit")
    args = parser.parse_args()

    print(f"[app] loading model {args.model}")
    predictor = GesturePredictor(args.model)
    print(f"[app] model ready: {predictor.model.count_params():,} parameters, "
          f"{len(predictor.class_names)} classes")

    if args.selftest:
        return run_selftest(predictor, args.selftest, args.camera)

    speaker = Speaker(rate=args.speech_rate, enabled=not args.no_speech)
    print(f"[app] speech backend: "
          f"{speaker._backend}{'' if speaker.available else ' (silent)'}")

    smoother = PredictionSmoother(window=args.window, min_votes=args.min_votes,
                                  min_confidence=args.min_confidence)
    gate = AnnouncementGate(cooldown_seconds=args.cooldown)

    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print("[app] ERROR: cannot open the webcam.")
        print("[app] macOS: System Settings > Privacy & Security > Camera -> allow "
              "your terminal / IDE, then rerun.")
        speaker.stop()
        return 2

    print("[app] running. Press Q (or Esc) in the window to quit.")
    show_help = True
    prev_time = time.time()
    fps = 0.0
    last_letter: str | None = None
    last_conf = 0.0

    try:
        while True:
            ok, camera_frame = cap.read()
            if not ok:
                print("[app] camera frame not available, stopping")
                break

            # The model sees the camera frame unflipped (training had no flips);
            # only the preview is mirrored, for natural user interaction.
            model_frame, frame = split_views(camera_frame)
            box = guide_box(model_frame)

            probs = predictor.probabilities(model_frame, box=box)
            idx = int(np.argmax(probs))
            confidence = float(probs[idx])
            smoothed = smoother.update(predictor.class_names[idx], confidence)

            if smoothed is not None:
                last_letter = smoothed
                last_conf = smoother.stable_confidence

            now = time.time()
            if gate.should_announce(smoothed, now, min_confidence=args.min_confidence,
                                    confidence=smoother.stable_confidence if smoothed else 0.0):
                if speaker.say(smoothed):
                    gate.mark_spoken(smoothed, now)
                    print(f"[app] spoke '{smoothed}'")

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
            prev_time = now

            status, color = status_for(smoothed if smoothed else last_letter,
                                       confidence, args.min_confidence, True)

            # guide box: green once a letter is stable
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]),
                          GREEN if smoothed else WHITE, 2)
            shown = smoothed if smoothed else None
            draw_panel(frame, shown, smoother.stable_confidence if shown else confidence,
                       status, color, fps, speaker.enabled, show_help)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                enabled = speaker.toggle()
                print(f"[app] voice {'enabled' if enabled else 'disabled'}")
            elif key == ord("c"):
                smoother.reset()
                gate.reset()
                last_letter = None
                last_conf = 0.0
                print("[app] buffer cleared")
            elif key == ord("h"):
                show_help = not show_help
    finally:
        cap.release()
        cv2.destroyAllWindows()
        speaker.stop()
        print("[app] closed")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
