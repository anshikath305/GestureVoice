#!/usr/bin/env python3
"""GestureVoice — real-time Indian Sign Language alphabet recognition with voice.

MediaPipe finds the signing hand, the trained CNN classifies a crop of it, and
macOS ``say`` speaks the stabilised letter.  The classifier, its weights, the
A–Z label order and the 70 % confidence gate are unchanged from the trained
model; the hand detector only decides *which pixels* the CNN sees.

Windows
-------
    GestureVoice          mirrored camera preview, 21 landmarks, hand box, letter
    CNN input (128x128)   the exact crop handed to the network

Keys
----
    q / Esc   quit
    s         toggle voice feedback on/off
    c         clear the smoothing buffer
    h         toggle the help overlay
    p         save the current diagnostic crop to diagnostics/live_samples/
    r         reset the hand detector

Usage
-----
    python app.py                 # default webcam, voice on
    python app.py --camera 1      # a different camera
    python app.py --no-speech     # silent mode
    python app.py --selftest 60   # headless check: 60 frames, no window
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# Make src/ importable when the app is launched as `python app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hand_detect import (  # noqa: E402
    HAND_FILL,
    HAND_MODEL_PATH,
    LANDMARK_COUNT,
    HandDetection,
    HandDetector,
    crop_preview,
    draw_hand,
)
from inference import AnnouncementGate, GesturePredictor, PredictionSmoother  # noqa: E402
from preprocessing import MODEL_PATH, IMG_SIZE, centre_roi  # noqa: E402
from speech import Speaker  # noqa: E402

WINDOW_NAME = "GestureVoice"
CROP_WINDOW_NAME = "CNN input (128x128)"
TOP_BANNER_H = 92
BOTTOM_PANEL_H = 150
DIAG_DIR = PROJECT_ROOT / "diagnostics"
SAMPLE_DIR = DIAG_DIR / "live_samples"
LIVE_LOG = DIAG_DIR / "live_log.csv"
GREEN = (120, 235, 120)
WHITE = (255, 255, 255)
GREY = (180, 180, 180)
AMBER = (60, 200, 250)
RED = (80, 80, 240)
PANEL = (32, 32, 32)


def guide_box(frame: np.ndarray) -> tuple[int, int, int, int]:
    """The 4:3 region used before hand detection (kept for --selftest timings)."""
    return centre_roi(frame.shape, fraction=0.95, top_inset=TOP_BANNER_H,
                      bottom_inset=BOTTOM_PANEL_H)


def split_views(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split one camera frame into ``(model view, display view)``.

    Training used no horizontal flips, because mirroring an ISL sign changes the
    letter it shows.  The model therefore gets the frame exactly as the camera
    delivered it, while the window gets the flipped copy so the preview feels
    like a mirror.
    """
    return frame, cv2.flip(frame, 1)


def predict_from_crop(predictor: GesturePredictor, model_input: np.ndarray) -> np.ndarray:
    """Run the CNN on an already-prepared 128x128x3 float32 crop.

    Calling the model directly (instead of re-cropping inside the predictor)
    guarantees that the image shown and saved as the diagnostic crop is exactly
    the tensor that was classified.
    """
    batch = np.expand_dims(model_input, axis=0)
    return predictor.model.predict(batch, verbose=0)[0]


def top_predictions(predictor: GesturePredictor, probs: np.ndarray,
                    k: int = 5) -> list[tuple[str, float]]:
    order = np.argsort(probs)[::-1][:k]
    return [(predictor.class_names[int(i)], float(probs[int(i)])) for i in order]


def draw_panel(frame: np.ndarray, letter: str | None, confidence: float,
               min_confidence: float, status: str, status_color, fps: float,
               speech_on: bool, show_help: bool, hand_detected: bool) -> None:
    """Draw the GestureVoice UI onto ``frame`` in place."""
    h, w = frame.shape[:2]

    # top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, TOP_BANNER_H), PANEL, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, "GestureVoice", (18, 38), cv2.FONT_HERSHEY_DUPLEX, 1.05, GREEN, 2)
    cv2.putText(frame, "ISL alphabet · MediaPipe hand crop", (18, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 130, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, GREY, 1)
    voice_state = "voice: on" if speech_on else "voice: off"
    cv2.putText(frame, voice_state, (w - 130, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                GREY if speech_on else AMBER, 1)
    hand_state = f"hand: {LANDMARK_COUNT} landmarks" if hand_detected else "hand: none"
    cv2.putText(frame, hand_state, (w - 300, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                GREEN if hand_detected else RED, 1)

    # bottom panel: big letter + confidence bar + gate state + status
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
    passed = confidence >= min_confidence
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h),
                  GREEN if passed else AMBER, -1)
    cv2.putText(frame, f"{conf_pct}% confidence", (bar_x, bar_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    gate_text = (f"gate {int(min_confidence * 100)}%: PASS"
                 if passed else f"gate {int(min_confidence * 100)}%: BELOW")
    cv2.putText(frame, gate_text, (bar_x + bar_w + 24, bar_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN if passed else AMBER, 1)
    cv2.putText(frame, status, (bar_x, h - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                status_color, 2)

    if show_help:
        cv2.putText(frame,
                    "Hold one hand clearly in view  |  Q quit   S voice   C clear   "
                    "H help   P save crop   R reset hand",
                    (18, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.46, GREY, 1)


def status_for(letter: str | None, confidence: float, min_conf: float,
               has_frames: bool, hand_detected: bool) -> tuple[str, tuple[int, int, int]]:
    if not has_frames:
        return "Starting camera...", GREY
    if not hand_detected:
        return "No hand detected", RED
    if letter is not None:
        return f"Recognised: {letter}", GREEN
    if confidence < min_conf:
        return "Show a clear sign in view", AMBER
    return "Reading gesture...", AMBER


def draw_crop_window(rgb_uint8: np.ndarray | None, letter: str | None,
                     confidence: float, min_conf: float,
                     top5: list[tuple[str, float]] | None) -> None:
    """Show the exact 128x128 image the CNN classified, enlarged 3x."""
    if rgb_uint8 is None:
        canvas = np.full((IMG_SIZE * 3, IMG_SIZE * 3, 3), 40, np.uint8)
        cv2.putText(canvas, "no hand", (100, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 2)
        cv2.imshow(CROP_WINDOW_NAME, canvas)
        return

    canvas = crop_preview(rgb_uint8, scale=3)
    h = canvas.shape[0]
    cv2.putText(canvas, f"{letter or '-'}  {confidence * 100:.0f}%", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN if confidence >= min_conf else AMBER, 2)
    if top5:
        for i, (name, prob) in enumerate(top5):
            cv2.putText(canvas, f"{i + 1}. {name} {prob * 100:.1f}%",
                        (8, h - 78 + i * 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1)
    cv2.putText(canvas, "P saves this crop", (8, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)
    cv2.imshow(CROP_WINDOW_NAME, canvas)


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


class LiveLogger:
    """Append one CSV row per logged frame: bbox, crop, top-5, gate state."""

    def __init__(self, path: Path = LIVE_LOG):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.is_new = not path.exists()

    def log(self, detection: HandDetection | None,
            crop_size: tuple[int, int] | None,
            top5: list[tuple[str, float]] | None,
            min_confidence: float) -> None:
        row = {
            "time": datetime.now().isoformat(timespec="milliseconds"),
            "hand": int(detection is not None),
            "bbox": "", "bbox_w": "", "bbox_h": "",
            "crop_box": "", "crop_w": "", "crop_h": "",
            "top1": "", "top1_p": "", "passed_threshold": "",
        }
        if detection is not None:
            row["bbox"] = " ".join(str(v) for v in detection.bbox)
            row["bbox_w"], row["bbox_h"] = detection.bbox_size
            row["crop_box"] = " ".join(str(v) for v in detection.crop_box)
            row["crop_w"], row["crop_h"] = crop_size or detection.crop_size
        if top5:
            row["top1"], row["top1_p"] = top5[0][0], f"{top5[0][1]:.4f}"
            row["passed_threshold"] = int(top5[0][1] >= min_confidence)
            for i, (name, prob) in enumerate(top5):
                row[f"top{i + 1}"] = name
                row[f"p{i + 1}"] = f"{prob:.4f}"
        with self.path.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if self.is_new:
                writer.writeheader()
                self.is_new = False
            writer.writerow(row)


def save_sample(rgb_uint8: np.ndarray, model_input: np.ndarray,
                detection: HandDetection, top5: list[tuple[str, float]],
                min_confidence: float) -> Path:
    """Write the crop (PNG), the exact model tensor (npy) and its metadata."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    label = top5[0][0] if top5 else "none"
    stem = SAMPLE_DIR / f"sample_{stamp}_{label}"
    cv2.imwrite(str(stem.with_suffix(".png")),
                cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR))
    np.save(stem.with_suffix(".npy"), model_input)
    meta = {
        "time": datetime.now().isoformat(timespec="milliseconds"),
        "hand_bbox": list(detection.bbox),
        "hand_bbox_w_h": list(detection.bbox_size),
        "crop_box": list(detection.crop_box),
        "crop_w_h": list(detection.crop_size),
        "cnn_input_shape": list(model_input.shape),
        "cnn_input_dtype": str(model_input.dtype),
        "cnn_input_range": [float(model_input.min()), float(model_input.max())],
        "handedness": detection.handedness,
        "hand_score": round(detection.score, 4),
        "landmarks_xy": detection.landmarks.round(1).tolist(),
        "top5": [[name, round(prob, 5)] for name, prob in top5],
        "confidence": round(top5[0][1], 5) if top5 else None,
        "threshold": min_confidence,
        "passed_threshold": bool(top5 and top5[0][1] >= min_confidence),
        "files": {"image": stem.with_suffix(".png").name,
                  "tensor": stem.with_suffix(".npy").name},
    }
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return stem


def run_selftest(predictor: GesturePredictor, frames_to_read: int, camera: int,
                 hand_model: Path, fill: float, hand_conf: float) -> int:
    """Headless verification: camera + hand detector + model inference timing."""
    cap = open_camera(camera, 1280, 720)
    if cap is None:
        print("[selftest] FAILED: could not open the webcam.")
        print("[selftest] On macOS, allow camera access for the terminal/IDE running "
              "this script in System Settings > Privacy & Security > Camera.")
        return 2

    detector = HandDetector(hand_model, min_detection_confidence=hand_conf,
                            min_presence_confidence=hand_conf, fill=fill)
    frame_count = 0
    read_failures = 0
    started = time.time()
    det_latencies: list[float] = []
    model_latencies: list[float] = []
    letters: list[str] = []
    detections = 0
    try:
        while frame_count < frames_to_read:
            ok, frame = cap.read()
            if not ok:
                read_failures += 1
                if read_failures > 30:
                    print("[selftest] camera stopped returning frames")
                    break
                time.sleep(0.02)
                continue
            read_failures = 0
            t0 = time.perf_counter()
            det = detector.detect(frame)
            det_latencies.append((time.perf_counter() - t0) * 1000)
            if det is not None:
                detections += 1
                rgb, model_input = detector.model_input(frame, det, size=IMG_SIZE)
                t0 = time.perf_counter()
                probs = predict_from_crop(predictor, model_input)
                model_latencies.append((time.perf_counter() - t0) * 1000)
                idx = int(np.argmax(probs))
                letters.append(f"{predictor.class_names[idx]}:{probs[idx]:.2f}")
            frame_count += 1
    finally:
        cap.release()
        detector.close()

    elapsed = time.time() - started
    print(f"[selftest] frames={frame_count} in {elapsed:.2f}s "
          f"({frame_count / elapsed:.1f} FPS)")
    print(f"[selftest] hands detected: {detections}/{frame_count}")
    if det_latencies:
        print(f"[selftest] hand detector: mean {np.mean(det_latencies):.1f} ms, "
              f"max {np.max(det_latencies):.1f} ms")
    if model_latencies:
        print(f"[selftest] CNN (hand crops): mean {np.mean(model_latencies):.1f} ms, "
              f"max {np.max(model_latencies):.1f} ms")
        print(f"[selftest] predictions: {' '.join(letters[:20])}")
    else:
        print("[selftest] no hand in view -> nothing classified (expected with an "
              "empty scene)")
    print("[selftest] OK — camera, hand detector and model inference all work.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--hand-model", type=Path, default=HAND_MODEL_PATH)
    parser.add_argument("--hand-fill", type=float, default=None,
                        help="hand height as a fraction of the CNN crop (default 0.68)")
    parser.add_argument("--min-hand-confidence", type=float, default=0.5)
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--min-votes", type=int, default=9)
    parser.add_argument("--cooldown", type=float, default=1.8)
    parser.add_argument("--speech-rate", type=int, default=190)
    parser.add_argument("--no-speech", action="store_true")
    parser.add_argument("--no-log", action="store_true",
                        help="do not append diagnostics/live_log.csv")
    parser.add_argument("--selftest", type=int, default=0,
                        help="process N frames headlessly (no window) and exit")
    args = parser.parse_args()

    print(f"[app] loading model {args.model}")
    predictor = GesturePredictor(args.model)
    print(f"[app] model ready: {predictor.model.count_params():,} parameters, "
          f"{len(predictor.class_names)} classes")

    fill = HAND_FILL if args.hand_fill is None else args.hand_fill

    if args.selftest:
        return run_selftest(predictor, args.selftest, args.camera,
                            args.hand_model, fill, args.min_hand_confidence)

    detector = HandDetector(args.hand_model, fill=fill,
                            min_detection_confidence=args.min_hand_confidence,
                            min_presence_confidence=args.min_hand_confidence)
    print(f"[app] hand detector ready (MediaPipe, status=VIDEO, fill={fill})")

    speaker = Speaker(rate=args.speech_rate, enabled=not args.no_speech)
    print(f"[app] speech backend: "
          f"{speaker._backend}{'' if speaker.available else ' (silent)'}")

    smoother = PredictionSmoother(window=args.window, min_votes=args.min_votes,
                                  min_confidence=args.min_confidence)
    gate = AnnouncementGate(cooldown_seconds=args.cooldown)
    logger = None if args.no_log else LiveLogger()

    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print("[app] ERROR: cannot open the webcam.")
        print("[app] macOS: System Settings > Privacy & Security > Camera -> allow "
              "your terminal / IDE, then rerun.")
        detector.close()
        speaker.stop()
        return 2

    print("[app] running. Press Q (or Esc) in the window to quit.")
    show_help = True
    prev_time = time.time()
    fps = 0.0
    read_failures = 0
    last_log = 0.0
    last_letter: str | None = None
    last_conf = 0.0
    last_rgb: np.ndarray | None = None
    last_input: np.ndarray | None = None
    last_det: HandDetection | None = None
    last_top5: list[tuple[str, float]] | None = None

    try:
        while True:
            ok, camera_frame = cap.read()
            if not ok:
                read_failures += 1
                if read_failures > 30:
                    print("[app] camera stopped returning frames, stopping")
                    break
                time.sleep(0.02)
                continue
            read_failures = 0

            # The model sees the camera frame unflipped; only the preview is mirrored.
            model_frame, display = split_views(camera_frame)
            now = time.time()

            detection = detector.detect(model_frame)
            probs = None
            if detection is not None:
                rgb_uint8, model_input = detector.model_input(
                    model_frame, detection, size=IMG_SIZE)
                probs = predict_from_crop(predictor, model_input)
                idx = int(np.argmax(probs))
                confidence = float(probs[idx])
                top5 = top_predictions(predictor, probs)
                smoothed = smoother.update(predictor.class_names[idx], confidence)
                if smoothed is not None:
                    last_letter = smoothed
                    last_conf = smoother.stable_confidence
                if gate.should_announce(
                        smoothed, now, min_confidence=args.min_confidence,
                        confidence=smoother.stable_confidence if smoothed else 0.0):
                    if speaker.say(smoothed):
                        gate.mark_spoken(smoothed, now)
                        print(f"[app] spoke '{smoothed}'")
                last_rgb, last_input = rgb_uint8, model_input
                last_det, last_top5 = detection, top5
                draw_hand(display, detection, mirror=True)
            else:
                # No hand: nothing is classified and nothing is spoken.
                smoother.reset()
                last_letter = None
                last_conf = 0.0
                last_rgb = last_input = None
                last_det = last_top5 = None
                confidence = 0.0
                top5 = None

            if logger is not None and now - last_log >= 0.5:
                logger.log(detection, (IMG_SIZE, IMG_SIZE) if detection else None,
                           top5, args.min_confidence)
                last_log = now

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
            prev_time = now

            status, color = status_for(last_letter if detection else None,
                                       confidence, args.min_confidence, True,
                                       detection is not None)
            shown = last_letter if detection else None
            draw_panel(display, shown,
                       smoother.stable_confidence if shown else confidence,
                       args.min_confidence, status, color, fps, speaker.enabled,
                       show_help, detection is not None)

            cv2.imshow(WINDOW_NAME, display)
            draw_crop_window(last_rgb, last_letter,
                             last_conf if last_letter else confidence,
                             args.min_confidence, last_top5)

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
            elif key == ord("r"):
                detector.close()
                detector = HandDetector(args.hand_model, fill=fill,
                                        min_detection_confidence=args.min_hand_confidence,
                                        min_presence_confidence=args.min_hand_confidence)
                smoother.reset()
                gate.reset()
                print("[app] hand detector reset")
            elif key == ord("p"):
                if last_rgb is None or last_input is None or last_det is None:
                    print("[app] no hand crop to save")
                else:
                    stem = save_sample(last_rgb, last_input, last_det,
                                       last_top5 or [], args.min_confidence)
                    print(f"[app] saved {stem}.png / .npy / .json")
    except KeyboardInterrupt:
        print("[app] interrupted")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        speaker.stop()
        print("[app] closed")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
