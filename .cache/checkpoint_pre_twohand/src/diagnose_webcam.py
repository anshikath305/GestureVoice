#!/usr/bin/env python3
"""Temporary diagnostic viewer for the GestureVoice webcam pipeline.

This script does NOT touch the trained model, the dataset or results/.  It
shows *exactly* what the CNN is being fed, and what it predicts before and
after the temporal smoother, so a live recognition failure can be traced to a
specific stage instead of guessed at.

Windows
-------
    GestureVoice diag   original camera frame + guide box + prediction panels
    CNN input 128x128   the exact uint8 RGB crop that goes into the model

Keys
----
    q / Esc   quit
    s         save the current original webcam frame
    p         save the crop + the preprocessed (float32) model input
    r         reset prediction history (smoother + gate)

Outputs (never the dataset / model / results)
---------------------------------------------
    diagnostics/log.csv                  one row per processed frame
    diagnostics/frames/frame_XXXX.png    saved original frames
    diagnostics/crops/crop_XXXX.png      uint8 RGB region sent to the CNN
    diagnostics/preprocessed/pre_XXXX.npy  exact float32 model input

Usage
-----
    python src/diagnose_webcam.py                       # live, mirrors like app.py
    python src/diagnose_webcam.py --no-mirror           # raw camera orientation
    python src/diagnose_webcam.py --capture 10 --interval 1.0   # headless sample run
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import AnnouncementGate, GesturePredictor, PredictionSmoother  # noqa: E402
from preprocessing import centre_roi, preprocess_frame, to_uint8_rgb  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
DIAG_DIR = PROJECT_ROOT / "diagnostics"
FRAMES_DIR = DIAG_DIR / "frames"
CROPS_DIR = DIAG_DIR / "crops"
PRE_DIR = DIAG_DIR / "preprocessed"
LOG_PATH = DIAG_DIR / "log.csv"

# Must match app.py so the diagnostic reproduces the shipped behaviour exactly.
TOP_BANNER_H = 92
BOTTOM_PANEL_H = 150
PANEL = (32, 32, 32)
WHITE = (255, 255, 255)
GREY = (180, 180, 180)
GREEN = (120, 235, 120)
AMBER = (60, 200, 250)


def guide_box(frame: np.ndarray) -> tuple[int, int, int, int]:
    """Same guide box as app.py."""
    return centre_roi(frame.shape, fraction=0.95, top_inset=TOP_BANNER_H,
                      bottom_inset=BOTTOM_PANEL_H)


def draw_top5(frame: np.ndarray, probs: np.ndarray, names: list[str],
              x: int, y: int, title: str) -> None:
    cv2.putText(frame, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    order = np.argsort(probs)[::-1][:5]
    for i, idx in enumerate(order):
        yy = y + 20 + i * 19
        pct = float(probs[idx]) * 100
        bar_w = int(pct * 2.0)
        cv2.rectangle(frame, (x, yy - 10), (x + bar_w, yy + 2), (90, 90, 90), -1)
        cv2.putText(frame, f"{names[idx]} {pct:5.1f}%", (x + 205, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    GREEN if i == 0 else WHITE, 1)


def overlay(frame: np.ndarray, box, probs, app_probs, names, stable, stable_conf,
            fps: float, mirror: bool, frames_seen: int) -> np.ndarray:
    h, w = frame.shape[:2]
    pad = frame.copy()
    cv2.rectangle(pad, (0, 0), (w, TOP_BANNER_H), PANEL, -1)
    cv2.rectangle(pad, (0, h - BOTTOM_PANEL_H), (w, h), PANEL, -1)
    cv2.addWeighted(pad, 0.72, frame, 0.28, 0, frame)

    cv2.putText(frame, "GestureVoice DIAGNOSTIC", (16, 34), cv2.FONT_HERSHEY_DUPLEX,
                0.85, AMBER, 2)
    cv2.putText(frame, f"frames {frames_seen}   {fps:4.1f} FPS   "
                       f"mirror={'ON (app.py)' if mirror else 'OFF (raw)'}",
                (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, GREY, 1)

    # guide box
    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]),
                  GREEN if stable else WHITE, 2)
    cv2.putText(frame, f"crop {box[2]-box[0]}x{box[3]-box[1]} -> 128x128",
                (box[0] + 4, box[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)

    # raw (unmirrored, as captured) top-5, left
    idx = int(np.argmax(probs))
    draw_top5(frame, probs, names, 20, h - 128, "RAW frame, unmirrored")
    cv2.putText(frame, f"raw: {names[idx]} {probs[idx]*100:5.1f}%",
                (20, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)

    # app-path (mirrored) top-5, right
    idx2 = int(np.argmax(app_probs))
    draw_top5(frame, app_probs, names, w - 300, h - 128, "APP path (mirrored)")
    stable_txt = f"smoothed: {stable} ({stable_conf*100:.0f}%)" if stable else "smoothed: -"
    cv2.putText(frame, stable_txt, (w - 300, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, GREEN if stable else GREY, 1)
    return frame


def capture_loop(predictor: GesturePredictor, args) -> int:
    DIAG_DIR.mkdir(exist_ok=True)
    for d in (FRAMES_DIR, CROPS_DIR, PRE_DIR):
        d.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print("[diag] cannot open the camera (macOS: allow camera for your terminal).")
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    smoother = PredictionSmoother(window=args.window, min_votes=args.min_votes,
                                  min_confidence=args.min_confidence)
    gate = AnnouncementGate(cooldown_seconds=1.8)
    names = predictor.class_names
    header = (["frame", "time_s", "mirror", "raw_letter", "raw_conf", "app_letter",
               "app_conf", "stable_letter", "stable_conf", "top5_raw"]
              + [f"p_{n}" for n in names])
    new_log = not args.append_log
    log_file = open(LOG_PATH, "a" if args.append_log else "w", newline="")
    writer = csv.writer(log_file)
    if new_log:
        writer.writerow(header)

    frames_seen = 0
    saved = 0
    prev = time.time()
    fps = 0.0
    stable = None
    last_stable_conf = 0.0
    started = time.time()
    last_auto = 0.0
    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                print("[diag] camera returned no frame, stopping")
                break
            frames_seen += 1

            app_frame = cv2.flip(raw, 1) if args.mirror else raw
            box = guide_box(app_frame)

            probs_raw = predictor.probabilities(raw, box=box if args.mirror else None)
            probs_app = probs_raw if not args.mirror else predictor.probabilities(app_frame, box=box)

            i_raw = int(np.argmax(probs_raw))
            i_app = int(np.argmax(probs_app))
            smoothed = smoother.update(names[i_app], float(probs_app[i_app]))
            if smoothed:
                stable = smoothed
                last_stable_conf = smoother.stable_confidence

            top5 = ",".join(f"{names[i]}:{probs_app[i]:.3f}"
                            for i in np.argsort(probs_app)[::-1][:5])
            writer.writerow([frames_seen, round(time.time() - started, 3), int(args.mirror),
                             names[i_raw], round(float(probs_raw[i_raw]), 4),
                             names[i_app], round(float(probs_app[i_app]), 4),
                             stable or "", round(last_stable_conf, 4), top5]
                            + [f"{p:.4f}" for p in probs_app])
            log_file.flush()

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            # headless capture mode
            if args.capture:
                if frames_seen >= args.capture:
                    break
                if now - last_auto >= args.interval:
                    last_auto = now
                    saved += 1
                    save_sample(raw, app_frame, box, saved, quiet=True)
                time.sleep(0.02)
                continue

            view = overlay(app_frame.copy(), box, probs_raw, probs_app, names,
                           stable, last_stable_conf, fps, args.mirror, frames_seen)
            cv2.imshow("GestureVoice diag", view)

            crop_u8 = to_uint8_rgb(app_frame[box[1]:box[3], box[0]:box[2]])
            big = cv2.resize(cv2.cvtColor(crop_u8, cv2.COLOR_RGB2BGR), (384, 384),
                             interpolation=cv2.INTER_NEAREST)
            model_in = preprocess_frame(app_frame, box=box)
            info = (f"CNN input {model_in.shape} {model_in.dtype} "
                    f"min {model_in.min():.2f} max {model_in.max():.2f}  "
                    f"mean {model_in.mean():.3f}")
            cv2.putText(big, "exact 128x128 crop -> resize", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            cv2.putText(big, info, (8, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.imshow("CNN input 128x128", big)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                saved += 1
                save_sample(raw, app_frame, box, saved, save_crop=False)
            elif key == ord("p"):
                saved += 1
                save_sample(raw, app_frame, box, saved)
            elif key == ord("r"):
                smoother.reset()
                gate.reset()
                stable = None
                last_stable_conf = 0.0
                print("[diag] history reset")
    finally:
        log_file.close()
        cap.release()
        if not args.capture:
            cv2.destroyAllWindows()
        print(f"[diag] frames={frames_seen} samples_saved={saved} log={LOG_PATH}"
              f" mirror={'on' if args.mirror else 'off'}")
    return 0


def save_sample(raw, app_frame, box, n: int, save_crop: bool = True, quiet: bool = False):
    stamp = time.strftime("%H%M%S")
    tag = f"{n:03d}_{stamp}"
    cv2.imwrite(str(FRAMES_DIR / f"frame_{tag}.png"), raw)
    if save_crop:
        crop_u8 = to_uint8_rgb(app_frame[box[1]:box[3], box[0]:box[2]])
        cv2.imwrite(str(CROPS_DIR / f"crop_{tag}.png"),
                    cv2.cvtColor(crop_u8, cv2.COLOR_RGB2BGR))
        np.save(PRE_DIR / f"pre_{tag}.npy", preprocess_frame(app_frame, box=box))
    if not quiet:
        print(f"[diag] saved sample {tag}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mirror", dest="mirror", action="store_true", default=True,
                        help="mirror the frame exactly as app.py does (default)")
    parser.add_argument("--no-mirror", dest="mirror", action="store_false")
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--min-votes", type=int, default=9)
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--capture", type=int, default=0,
                        help="headless: capture N frames, save samples, then exit")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="seconds between saved samples in --capture mode")
    parser.add_argument("--append-log", action="store_true")
    args = parser.parse_args()

    predictor = GesturePredictor()
    print(f"[diag] model {predictor.model.count_params():,} params, "
          f"{len(predictor.class_names)} classes, input {predictor.model.input_shape}")
    return capture_loop(predictor, args)


if __name__ == "__main__":
    raise SystemExit(main())
