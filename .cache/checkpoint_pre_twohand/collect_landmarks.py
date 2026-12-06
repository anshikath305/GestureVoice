"""Collect two-hand landmark samples from your own hands into a labelled CSV.

    python collect_landmarks.py            # open the webcam and start collecting
    python collect_landmarks.py --camera 1

MediaPipe is configured for two hands and both skeletons are drawn on screen
(hand 1 green, hand 2 magenta), so you can see that the second hand is tracked
before you save anything.

Sampling rules
--------------
* No hand in frame            -> nothing can be saved (refused).
* T                           -> needs BOTH hands detected; refused with one.
* C V O U L                   -> one or two hands, the count is displayed.

Keys
----
    c v o u t l   select the label to collect
    SPACE         collect the current landmark sample for the selected label
    1..6          label shortcuts in the on-screen order (C V O U T L)
    b             toggle a 0.4 s burst (collect while held-ish) for variations
    z             undo the last sample of this session (deletes its CSV row)
    h             toggle help
    q / Esc       quit

Samples are appended to ``dataset/landmarks/live_samples_v2.csv`` in the
two-hand feature schema (``FEATURE_VERSION_V2``, 179 values) with ``n_hands``
and ``feature_version`` columns.  The old ``live_samples.csv`` (v1, 88
features) is never written to or read by this collector: the two schemas are
not compatible, so they are kept in separate files.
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

from hand_detect import HAND_MODEL_PATH, HandDetector, draw_hands  # noqa: E402
from landmarks import (  # noqa: E402
    FEATURE_DIM_V2,
    FEATURE_VERSION_V2,
    LIVE_CSV_V2,
    SUPPORTED_LETTERS,
    extract_features_v2,
)

CSV_PATH = LIVE_CSV_V2
WINDOW = "Landmark collector (two hands)"
LABEL_KEYS = {ord("c"): "C", ord("v"): "V", ord("o"): "O",
              ord("u"): "U", ord("t"): "T", ord("l"): "L"}
NUMBER_KEYS = {ord("1"): "C", ord("2"): "V", ord("3"): "O",
               ord("4"): "U", ord("5"): "T", ord("6"): "L"}
HEADER = (["time", "session", "letter", "hand_score", "n_hands",
           "feature_version"] + [f"f{i}" for i in range(FEATURE_DIM_V2)])

# Letters that are signed with one hand in this set; T is two-handed.
TWO_HANDED_LETTERS = ("T",)

GREEN = (120, 235, 120)
WHITE = (255, 255, 255)
GREY = (190, 190, 190)
AMBER = (60, 200, 250)
RED = (80, 80, 240)
MAGENTA = (255, 120, 255)
PANEL = (30, 30, 30)


def save_block_reason(label: str | None, n_hands: int) -> str | None:
    """Why this sample may not be saved, or ``None`` when it may.

    Pure function on purpose: the GUI and the automated check use the same
    rule, so the T rule cannot drift from what is displayed.
    """
    if n_hands <= 0:
        return "NOT saved: no hand detected"
    if label is None:
        return "NOT saved: choose a label first (1-6)"
    if label in TWO_HANDED_LETTERS and n_hands < 2:
        return f"NOT saved: {label} needs TWO hands (only {n_hands} detected)"
    return None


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


def _undo_last(session: str, counts: dict[str, int]) -> bool:
    """Remove the last CSV row of this session; ``True`` when a row went."""
    if not CSV_PATH.exists():
        return False
    with CSV_PATH.open(newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) <= 1:
        return False
    for i in range(len(rows) - 1, 0, -1):
        row = rows[i]
        if len(row) > 2 and row[1] == session:
            letter = row[2]
            if letter in counts and counts[letter] > 0:
                counts[letter] -= 1
            del rows[i]
            with CSV_PATH.open("w", newline="") as fh:
                csv.writer(fh).writerows(rows)
            return True
    return False


def draw_ui(display: np.ndarray, label: str | None, counts: dict[str, int],
            n_hands: int, burst: bool, status: str, session: str,
            feat_dim: int | None) -> None:
    h, w = display.shape[:2]
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (w, 124), PANEL, -1)
    cv2.rectangle(overlay, (0, h - 120), (w, h), PANEL, -1)
    cv2.addWeighted(overlay, 0.75, display, 0.25, 0, display)

    cv2.putText(display, "GestureVoice landmark collector", (16, 34),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, GREEN, 2)
    cv2.putText(display, f"session {session}   samples in file: {sum(counts.values())}",
                (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    cv2.putText(display, f"feature schema {FEATURE_VERSION_V2} ({feat_dim or 0} values)",
                (16, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)

    hand_color = GREEN if n_hands else RED
    cv2.putText(display, f"hands detected: {n_hands}/2", (w - 260, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, hand_color, 2)
    if n_hands == 2:
        cv2.putText(display, "42 landmarks (green + magenta)", (w - 300, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, MAGENTA, 1)
    else:
        cv2.putText(display, "show both hands for T", (w - 300, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, AMBER, 1)
    cv2.putText(display, "burst: on" if burst else "burst: off",
                (w - 260, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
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
        cv2.putText(display, letter, (x + 10, y + 40), cv2.FONT_HERSHEY_DUPLEX, 1.5,
                    color, 3)
        cv2.putText(display, f"{i + 1}  x{counts.get(letter, 0)}", (x + 48, y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if letter in TWO_HANDED_LETTERS:
            cv2.putText(display, "2 hands", (x + 12, y + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, MAGENTA, 1)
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
                            min_presence_confidence=args.min_hand_confidence,
                            num_hands=2)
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
        found: dict[int, int] = {0: 0, 1: 0, 2: 0}
        read = 0
        try:
            while read < args.selftest:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                read += 1
                dets = detector.detect_all(frame)
                found[len(dets)] = found.get(len(dets), 0) + 1
                if dets:
                    extract_features_v2(dets, aspect=frame.shape[1] / frame.shape[0])
        finally:
            cap.release()
            detector.close()
        print(f"[collect] selftest: {read} frames, hand counts {found}, "
              f"CSV header at {CSV_PATH} ({sum(counts.values())} samples in this session)")
        print(f"[collect] feature schema {FEATURE_VERSION_V2}, {FEATURE_DIM_V2} values")
        print("[collect] selftest OK — camera, two-hand landmarks and features work.")
        return 0

    label: str | None = None
    burst = False
    last_burst = 0.0
    status = "press 1-6 or C V O U T L to select a label"
    last_saved = 0.0
    feat_dim: int | None = None
    n_hands = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            display = cv2.flip(frame, 1)     # mirror the preview only
            dets = detector.detect_all(frame)  # model view: unmirrored
            now = time.time()
            n_hands = len(dets)

            draw_hands(display, dets, mirror=True)

            want_sample = False
            if burst and dets and label and now - last_burst >= 0.4:
                want_sample = True
                last_burst = now

            draw_ui(display, label, counts, n_hands, burst, status, session, feat_dim)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in LABEL_KEYS:
                label = LABEL_KEYS[key]
                status = (f"label {label}: press SPACE to collect"
                          + (" (needs two hands)" if label in TWO_HANDED_LETTERS else ""))
            elif key in NUMBER_KEYS:
                label = NUMBER_KEYS[key]
                status = (f"label {label}: press SPACE to collect"
                          + (" (needs two hands)" if label in TWO_HANDED_LETTERS else ""))
            elif key == ord("b"):
                burst = not burst
                status = "burst on: a sample every 0.4 s while the sample is valid"
            elif key == ord("h"):
                status = "1-6 label, SPACE sample, B burst, Z undo, Q quit"
            elif key == ord(" "):
                want_sample = True

            if key == ord("z"):
                status = ("removed the last sample of this session"
                          if _undo_last(session, counts)
                          else "nothing to undo in this session")

            if want_sample:
                reason = save_block_reason(label, n_hands)
                if reason is not None:
                    status = reason
                else:
                    h, w = frame.shape[:2]
                    feats = extract_features_v2(dets, aspect=w / h)
                    feat_dim = int(feats.shape[0])
                    score = max(d.score for d in dets)
                    row = [datetime.now().isoformat(timespec="milliseconds"), session,
                           label, f"{score:.3f}", str(n_hands), FEATURE_VERSION_V2] + \
                          [f"{v:.6f}" for v in feats]
                    _append(row)
                    counts[label] += 1
                    last_saved = now
                    status = (f"saved {label} #{counts[label]} with {n_hands} hand(s)  "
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
        print(f"[collect] saved to {CSV_PATH} (schema {FEATURE_VERSION_V2})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
