"""Scratch verification for the MediaPipe hand-crop experiment.

Checks the claims made in the report:

A. model + class labels are byte-identical to the pre-change checkpoint
B. all 21 landmarks and all 21 connections are actually drawn
C. the CNN receives exactly the crop that is displayed/saved
D. a frame with no hand is rejected (nothing classified)
E. detector coverage on real hand images

Writes visual proofs to .cache/verify/ for inspection.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import app  # noqa: E402
from hand_detect import HAND_CONNECTIONS, HAND_FILL, HandDetector, crop_window_for  # noqa: E402
from inference import GesturePredictor  # noqa: E402
from preprocessing import CLASS_NAMES, list_class_images, to_model_input  # noqa: E402

OUT = ROOT / ".cache" / "verify"
CHECKPOINT = sorted((ROOT / ".cache").glob("checkpoint_*"))[-1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_a() -> dict:
    want = {}
    for line in (CHECKPOINT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        want[name.strip()] = digest
    got = {name: sha256(ROOT / name) for name in want}
    model_files = [k for k in want if k.startswith("models/")]
    return {"unchanged": all(want[k] == got[k] for k in model_files),
            "files": {k: {"before": want[k][:12], "now": got[k][:12]} for k in want}}


def check_b(det, image) -> dict:
    """Every landmark and every connection must leave a mark on the canvas."""
    from hand_detect import draw_hand
    canvas = image.copy()
    draw_hand(canvas, det, mirror=False)

    diff = cv2.absdiff(canvas, image).max(axis=2)
    h, w = diff.shape
    pts = [(int(round(x)), int(round(y))) for x, y in det.landmarks]

    landmarks_visible = 0
    for (x, y) in pts:
        patch = diff[max(0, y - 3):min(h, y + 4), max(0, x - 3):min(w, x + 4)]
        landmarks_visible += int(patch.max() > 0)

    connections_visible = 0
    for a, b in HAND_CONNECTIONS:
        mx = int(round((pts[a][0] + pts[b][0]) / 2))
        my = int(round((pts[a][1] + pts[b][1]) / 2))
        patch = diff[max(0, my - 4):min(h, my + 5), max(0, mx - 4):min(w, mx + 5)]
        connections_visible += int(patch.max() > 0)

    cv2.imwrite(str(OUT / "landmarks.png"), canvas)
    return {"landmarks_found": len(pts),
            "landmarks_visible": landmarks_visible,
            "connections_found": len(HAND_CONNECTIONS),
            "connections_visible": connections_visible}


def check_c(det, predictor, image) -> dict:
    """Capture the tensor the CNN actually gets and compare it to the crop."""
    captured: list[np.ndarray] = []
    original = predictor.model.predict

    def spy(batch, **kwargs):
        captured.append(np.array(batch[0]))
        return original(batch, **kwargs)

    predictor.model.predict = spy
    try:
        rgb, model_input = HandDetector.model_input(image, det)
        probs = app.predict_from_crop(predictor, model_input)
    finally:
        predictor.model.predict = original

    # Round-trip through the PNG exactly as the 'p' key saves it.
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "cnn_input.png"
    cv2.imwrite(str(png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    reloaded = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
    roundtrip = to_model_input(reloaded)

    return {
        "crop_uint8_shape": list(rgb.shape),
        "tensor_shape": list(model_input.shape),
        "tensor_dtype": str(model_input.dtype),
        "value_range": [round(float(model_input.min()), 3), round(float(model_input.max()), 3)],
        "cnn_got_exact_tensor": bool(captured and np.array_equal(captured[0], model_input)),
        "saved_png_reproduces_tensor": bool(np.array_equal(roundtrip, model_input)),
        "max_abs_diff_png": float(np.abs(roundtrip - model_input).max()),
        "probabilities_sum": round(float(probs.sum()), 4),
        "predicted": predictor.class_names[int(np.argmax(probs))],
        "confidence": round(float(probs.max()), 4),
    }


def check_d(det, predictor) -> dict:
    """Blank and background-only frames must not be classified."""
    plain = np.full((720, 1280, 3), 118, np.uint8)
    noisy = np.clip(plain.astype(np.int16) + np.random.default_rng(0).integers(
        -20, 21, plain.shape), 0, 255).astype(np.uint8)
    results = {}
    for name, frame in (("flat_grey", plain), ("grainy_grey", noisy)):
        d = det.detect(frame)
        results[name] = {"hand_detected": d is not None}
    return results


def check_e(det, predictor, per_class: int = 4) -> dict:
    correct = total = detected = 0
    for letter in CLASS_NAMES:
        paths = list_class_images(ROOT / "dataset" / "test" / letter)[:per_class]
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            total += 1
            d = det.detect(img)
            if d is None:
                continue
            detected += 1
            _, model_input = HandDetector.model_input(img, d)
            probs = app.predict_from_crop(predictor, model_input)
            correct += int(predictor.class_names[int(np.argmax(probs))] == letter)
    return {"accuracy": round(100 * correct / total, 2),
            "accuracy_when_detected": round(100 * correct / max(detected, 1), 2),
            "detected": f"{detected}/{total}", "n": total, "fill": HAND_FILL}


def webcam_scene(det) -> tuple[np.ndarray, str, object]:
    """A dataset hand composited small into a 1280x720 frame (webcam-like)."""
    for letter in ("B", "C", "D", "E", "F", "L", "A"):
        for idx in (3, 10, 20, 30):
            img = cv2.imread(
                str(list_class_images(ROOT / "dataset" / "test" / letter)[idx]),
                cv2.IMREAD_COLOR)
            if img is None:
                continue
            frame = np.full((720, 1280, 3), 118, np.uint8)
            target_h = 300
            target_w = int(target_h * img.shape[1] / img.shape[0])
            resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            px, py = 640 - target_w // 2, 330 - target_h // 2
            frame[py:py + target_h, px:px + target_w] = resized
            hand = det.detect(frame)
            if hand is not None:
                return frame, f"{letter}[{idx}]", hand
    raise RuntimeError("no reference image with a detectable hand")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    predictor = GesturePredictor()
    det = HandDetector()

    image = cv2.imread(str(list_class_images(ROOT / "dataset" / "test" / "A")[3]),
                       cv2.IMREAD_COLOR)
    hand = det.detect(image)
    if hand is None:
        print("[verify] FAIL: no hand detected in the reference image")
        return 1

    a = check_a()
    b = check_b(hand, image)
    c = check_c(hand, predictor, image)
    d = check_d(det, predictor)
    e = check_e(det, predictor)

    # Visual proof on a webcam-like scene: mirrored preview + crop window.
    scene, scene_name, scene_hand = webcam_scene(det)
    rgb, _ = HandDetector.model_input(scene, scene_hand)
    display = cv2.flip(scene, 1)
    from hand_detect import draw_hand, crop_preview
    draw_hand(display, scene_hand, mirror=True)
    cv2.rectangle(display, (0, 0), (display.shape[1], 92), (32, 32, 32), -1)
    cv2.putText(display, "GestureVoice - mirrored preview, 21 landmarks, hand box",
                (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 235, 120), 2)
    crop = crop_preview(rgb, scale=3)
    cv2.imwrite(str(OUT / "webcam_scene_preview.png"), display)
    cv2.imwrite(str(OUT / "webcam_scene_crop.png"), crop)
    visual = {"detected": True, "source": scene_name,
              "bbox": list(scene_hand.bbox),
              "crop": list(scene_hand.crop_box),
              "crop_size": list(scene_hand.crop_size)}

    det.close()

    print(f"[A] model/labels identical to checkpoint: {a['unchanged']}  {a['files']}")
    print(f"[B] landmarks drawn {b['landmarks_visible']}/{b['landmarks_found']}, "
          f"connections drawn {b['connections_visible']}/{b['connections_found']}")
    print(f"[C] {c}")
    print(f"[D] no-hand frames: {d}")
    print(f"[E] hand-crop accuracy on {e['n']} test images (fill {e['fill']}): "
          f"{e['accuracy']}%")
    print(f"[visual] webcam-like scene: {visual}")

    ok = (a["unchanged"]
          and b["landmarks_visible"] == 21 and b["connections_visible"] == len(HAND_CONNECTIONS)
          and c["tensor_shape"] == [128, 128, 3] and c["tensor_dtype"] == "float32"
          and c["cnn_got_exact_tensor"] and c["saved_png_reproduces_tensor"]
          and not any(v["hand_detected"] for v in d.values())
          and visual.get("detected", False))
    print(f"[verify] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
