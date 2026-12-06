"""Collect landmark samples from your own hand into a labelled CSV.

    python collect_landmarks.py            # open the webcam and start collecting
    python collect_landmarks.py --camera 1

The collector is deliberately tiny.  A hand must be visible (MediaPipe found
21 landmarks) before anything can be captured.

Keys
----
    c v o u t l   select the label to collect
    SPACE         collect the current landmark sample for the selected label
    1..5          label shortcuts in the on-screen order (C V O U T L)
    b             toggle a 0.4 s burst (collect while held-ish) for variations
    z             undo the last sample of this session (deletes its CSV row)
    h             toggle help
    q / Esc       quit

Samples are appended to ``dataset/landmarks/live_samples.csv`` with a
``session`` column (one per run) so training can keep whole sessions together
and avoid leakage between bursts of near-identical frames.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hand_detect import HAND_MODEL_PATH, HandDetector, draw_hand  # noqa: E402
from landmarks import (  # noqa: E402
    FEATURE_DIM,
    LANDMARK_DIR,
    SUPPORTED_LETTERS,
    extract_features,
)

CSV_PATH = LANDMARK_DIR / "live_samples.csv"
WINDOW = "Landmark collector"
LABEL_KEYS = {ord("c"): "C", ord("v"): "V", ord("o"): "O",
              ord("u"): "U", ord("t"): "T", ord("l"): "L"}
NUMBER_KEYS = {ord("1"): "C", ord("2"): "V", ord("3"): "O",
               ord("4"): "U", ord("5"): "T", ord("6"): "L"}
HEADER = ["time", "session", "letter", "hand_score"] + [f"f{i}" for i in range(FEATURE_DIM)]

GREEN = (120, 235, 120)
WHITE = (255, 255, 255)
GREY = (190, 190, 190)
AMBER = (60, 200, 250)
RED = (80, 80, 240)
PANEL = (30, 30, 30)


def _ensure_csv() -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        with CSV_PATH.open("w", newline="") as fh:
            csv.writer(fh).writerow(HEADER)


def _count_existing(session: str) -> dict[str, int]:
    counts = {letter: 0 for letter in SUPPORTED_LETTERS}
    if not CSV_PATH.exists():
        return counts
    with CSV_PATH.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("session") == session and row.get("letter") in counts:
                counts[row["letter"]] += 1
    return counts


def _append(row: list) -> None:
    with CSV_PATH.open("a", newline="") as fh:
        csv.writer(fh).writerow(row)


def draw_ui(display: np.ndarray, label: str | None, counts: dict[str, int],
            hand: bool, burst: bool, status: str, session: str) -> None:
    h, w = display.shape[:2]
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (w, 96), PANEL, -1)
    cv2.rectangle(overlay, (0, h - 120), (w, h), PANEL, -1)
    cv2.addWeighted(overlay, 0.75, display, 0.25, 0, display)

    cv2.putText(display, "GestureVoice landmark collector", (16, 34),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, GREEN, 2)
    cv2.putText(display, f"session {session}   samples in file: {sum(counts.values())}",
                (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    cv2.putText(display, "hand: detected" if hand else "hand: NOT detected",
                (w - 230, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                GREEN if hand else RED, 1)
    cv2.putText(display, "burst: on" if burst else "burst: off",
                (w - 230, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                AMBER if burst else GREY, 1)

    y = h - 92
    for i, letter in enumerate(SUPPORTED_LETTERS):
        selected = letter == label
        x = 24 + i * 120
        color = GREEN if selected else GREY
        cv2.rectangle(display, (x, y), (x + 104, y + 52),
                      (60, 60, 60) if selected else (44, 44, 44), -1)
        if selected:
            cv2.rectangle(display, (x, y), (x + 104, y + 52), GREEN, 2)
        cv2.putText(display, letter, (x + 14, y + 40), cv2.FONT_HERSHEY_DUPLEX, 1.5,
                    color, 3)
        cv2.putText(display, f"{i + 1}  x{counts.get(letter, 0)}", (x + 52, y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(display, status, (24, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--hand-model", type=Path, default=HAND_MODEL_PATH)
    parser.add_argument("--min-hand-confidence", type=float, default=0.4)
    parser.add_argument("--selftest", type=int, default=0,
                        help="read N frames headlessly (no window, saves nothing)")
    args = parser.parse_args()

    _ensure_csv()
    session = datetime.now().strftime("s%Y%m%d_%H%M%S")
    counts = _count_existing(session)

    detector = HandDetector(args.hand_model,
                            min_detection_confidence=args.min_hand_confidence,
                            min_presence_confidence=args.min_hand_confidence)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("[collect] cannot open the webcam (macOS: allow camera access "
              "for your terminal in System Settings > Privacy & Security)")
        detector.close()
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if args.selftest:
        found = 0
        read = 0
        try:
            while read < args.selftest:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                read += 1
                det = detector.detect(frame)
                if det is not None and det.normalized is not None:
                    found += 1
                    extract_features(det.normalized, aspect=frame.shape[1] / frame.shape[0])
        finally:
            cap.release()
            detector.close()
        print(f"[collect] selftest: {read} frames, {found} with a hand, "
              f"CSV header at {CSV_PATH} ({sum(counts.values())} samples in this session)")
        print("[collect] selftest OK — camera, landmarks and feature extraction work.")
        return 0

    label: str | None = None
    burst = False
    last_burst = 0.0
    status = "press 1-6 or C V O U T L to select a label"
    last_saved = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            display = cv2.flip(frame, 1)     # mirror the preview only
            det = detector.detect(frame)     # model view: unmirrored
            now = time.time()

            if det is not None:
                draw_hand(display, det, mirror=True)

            want_sample = False
            if burst and det is not None and label and now - last_burst >= 0.4:
                want_sample = True
                last_burst = now

            draw_ui(display, label, counts, det is not None, burst, status, session)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in LABEL_KEYS:
                label = LABEL_KEYS[key]
                status = f"label {label}: press SPACE to collect"
            elif key in NUMBER_KEYS:
                label = NUMBER_KEYS[key]
                status = f"label {label}: press SPACE to collect"
            elif key == ord("b"):
                burst = not burst
                status = "burst on: a sample every 0.4 s while a hand is visible"
            elif key == ord("h"):
                status = "1-6 label, SPACE sample, B burst, Z undo, Q quit"
            elif key == ord(" "):
                want_sample = True

            if key == ord("z"):
                rows = CSV_PATH.read_text().splitlines()
                for i in range(len(rows) - 1, 0, -1):
                    if f",{session}," in rows[i]:
                        parts = rows[i].split(",")
                        if parts[2] in counts and counts[parts[2]] > 0:
                            counts[parts[2]] -= 1
                        del rows[i]
                        break
                CSV_PATH.write_text("\n".join(rows) + "\n")
                status = "removed the last sample of this session"

            if want_sample:
                if det is None or det.normalized is None:
                    status = "NOT saved: no hand detected"
                elif label is None:
                    status = "NOT saved: choose a label first (1-6)"
                else:
                    h, w = frame.shape[:2]
                    feats = extract_features(det.normalized, aspect=w / h)
                    row = [datetime.now().isoformat(timespec="milliseconds"), session,
                           label, f"{det.score:.3f}"] + [f"{v:.6f}" for v in feats]
                    _append(row)
                    counts[label] += 1
                    last_saved = now
                    status = (f"saved {label} #{counts[label]}  "
                              f"(total {sum(counts.values())})")

            if now - last_saved < 0.25 and last_saved:
                cv2.rectangle(display, (0, 0), (display.shape[1], display.shape[0]),
                              GREEN, 6)

            cv2.imshow(WINDOW, display)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print(f"[collect] session {session} counts: {counts}")
        print(f"[collect] saved to {CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
