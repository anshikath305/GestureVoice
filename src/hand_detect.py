"""MediaPipe hand detection -> a training-consistent crop for the trained CNN.

This module is *only* a framing front-end.  The classifier is still
``models/gesturevoice_model.keras`` (26 classes, A-Z): nothing here changes the
network, its weights, the class order or the confidence threshold.

Why a hand crop at all
----------------------
The diagnostic (``DIAGNOSTIC_REPORT.md``) showed the CNN needs the sign to fill
the frame the way the RealSign training images do: at 55 % of the guided frame
height accuracy collapsed to 19 %.  A fixed centre box cannot know where the
hand is, so MediaPipe locates it and the crop is built around the detected hand.

How the crop stays compatible with training
-------------------------------------------
Training transform (``src/preprocessing.py``): 4:3 region -> resize 128x128 ->
BGR-to-RGB -> float32 / 255.  The hand crop reproduces exactly that: a 4:3
window centred on the hand, with the hand occupying ``HAND_FILL`` of its height
(measured on the training-style test images, see ``HAND_FILL``), then the same
``to_uint8_rgb`` + ``to_model_input`` calls.  The window is never stretched
independently in x and y, so the hand's own aspect ratio is preserved, and the
only squeeze applied is the identical 4:3 -> square resize training used.
No mirroring: the model sees the camera frame unflipped.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from preprocessing import (
    DATASET_ASPECT,
    IMG_SIZE,
    MODELS_DIR,
    to_model_input,
    to_uint8_rgb,
)

HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

# Fraction of the crop height the detected hand should occupy.  Measured: the
# hand in this dataset spans 0.68 of the image height (median), so a 0.68 fill
# reproduces the training framing; a webcam simulation also put 0.68 among the
# best values (README section 11, DIAGNOSTIC_REPORT.md).
HAND_FILL = 0.68

# Extra margin around the landmark bounding box before the crop is expanded to
# the dataset aspect ratio, as a fraction of the hand's larger side.
BBOX_PAD = 0.08

# Standard MediaPipe hand topology: 21 landmarks, 21 connections.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # little
    (0, 17),                                   # palm base
)

LANDMARK_COUNT = 21


@dataclass(frozen=True)
class HandDetection:
    """One detected hand in *camera* (unmirrored) pixel coordinates."""

    landmarks: np.ndarray                 # (21, 2) float32, x/y in pixels
    bbox: tuple[int, int, int, int]       # padded landmark box, x0,y0,x1,y1
    crop_box: tuple[int, int, int, int]   # 4:3 window fed to the CNN
    score: float
    handedness: str
    # (21, 3) float32 landmarks exactly as MediaPipe reports them (x, y and
    # z in [0, 1], relative to the frame).  These are what the landmark
    # classifier uses; the pixel landmarks above exist for drawing/cropping.
    normalized: np.ndarray | None = None

    @property
    def bbox_size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.bbox
        return x1 - x0, y1 - y0

    @property
    def crop_size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.crop_box
        return x1 - x0, y1 - y0


def _clip_window(cx: float, cy: float, win_w: float, win_h: float,
                 frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Integer window of fixed size around (cx, cy), shifted to stay in frame."""
    win_w = int(min(round(win_w), frame_w))
    win_h = int(min(round(win_h), frame_h))
    x0 = int(round(cx - win_w / 2))
    y0 = int(round(cy - win_h / 2))
    x0 = max(0, min(x0, frame_w - win_w))
    y0 = max(0, min(y0, frame_h - win_h))
    return x0, y0, x0 + win_w, y0 + win_h


def crop_window_for(bbox: tuple[int, int, int, int], frame_shape: tuple[int, ...],
                    fill: float = HAND_FILL,
                    aspect: float = DATASET_ASPECT) -> tuple[int, int, int, int]:
    """The 4:3 window that makes the bbox occupy ``fill`` of its height.

    The bbox itself is never resized, so the hand keeps its aspect ratio; the
    window only grows until the hand is the size the CNN expects to see.
    """
    h, w = frame_shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    win_h = max(bh / fill, (bw / fill) / aspect)
    win_w = win_h * aspect
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return _clip_window(cx, cy, win_w, win_h, w, h)


class HandDetector:
    """Thin wrapper over MediaPipe's Hand Landmarker (Tasks API, VIDEO mode).

    Configured for up to two hands.  ``detect_all`` returns every hand it finds
    (0, 1 or 2); ``detect`` returns only the most confident one and is kept for
    the unchanged CNN baseline in ``app.py``.
    """

    def __init__(self, model_path: Path | str = HAND_MODEL_PATH,
                 min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 num_hands: int = 2,
                 fill: float = HAND_FILL):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"hand landmarker model not found: {model_path}\n"
                "Download it with:\n"
                "  curl -fsSL -o models/hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task"
            )
        # Imported lazily: mediapipe pulls in a lot of native code.
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self.fill = fill
        self.num_hands = num_hands
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = 0

    # -- detection ---------------------------------------------------------
    def detect_all(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        """Detect up to ``num_hands`` hands, most confident first.

        Returns an empty list when no hand is present: nothing is ever invented
        for an absent hand.
        """
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        ts = int(time.monotonic() * 1000)
        self._last_ts = max(ts, self._last_ts + 1)  # VIDEO mode needs increasing ms
        result = self._landmarker.detect_for_video(mp_image, self._last_ts)

        detections: list[HandDetection] = []
        for i, hand in enumerate(result.hand_landmarks or []):
            pts = np.array([[lm.x * w, lm.y * h] for lm in hand], dtype=np.float32)
            normalized = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
            score = 1.0
            handedness = "?"
            if result.handedness and i < len(result.handedness) and result.handedness[i]:
                category = result.handedness[i][0]
                score = float(category.score)
                handedness = category.category_name or "?"

            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
            pad = BBOX_PAD * max(x1 - x0, y1 - y0)
            bbox = (max(0, int(np.floor(x0 - pad))), max(0, int(np.floor(y0 - pad))),
                    min(w, int(np.ceil(x1 + pad))), min(h, int(np.ceil(y1 + pad))))

            detections.append(HandDetection(
                landmarks=pts,
                bbox=bbox,
                crop_box=crop_window_for(bbox, frame_bgr.shape, fill=self.fill),
                score=score,
                handedness=handedness,
                normalized=normalized,
            ))

        detections.sort(key=lambda d: -d.score)
        return detections

    def detect(self, frame_bgr: np.ndarray) -> HandDetection | None:
        """Most confident hand, ``None`` when there is no hand (CNN baseline)."""
        detections = self.detect_all(frame_bgr)
        return detections[0] if detections else None

    # -- CNN input ---------------------------------------------------------
    @staticmethod
    def model_input(frame_bgr: np.ndarray, detection: HandDetection,
                    size: int = IMG_SIZE) -> tuple[np.ndarray, np.ndarray]:
        """``(uint8_rgb_128, float32_128)`` for the exact crop fed to the CNN."""
        x0, y0, x1, y1 = detection.crop_box
        region = frame_bgr[y0:y1, x0:x1]
        if region.size == 0:  # degenerate window: fall back to the whole frame
            region = frame_bgr
        rh, rw = region.shape[:2]
        if min(rh, rw) < size:
            # A far-away hand gives a crop smaller than the network input; the
            # training images were all larger than 128 px, so this upscale has
            # no training counterpart and is done smoothly rather than blockily.
            scale = size / min(rh, rw)
            region = cv2.resize(region, (max(size, int(round(rw * scale))),
                                         max(size, int(round(rh * scale)))),
                                interpolation=cv2.INTER_LINEAR)
        rgb = to_uint8_rgb(region, size=size)      # resize 128 -> RGB, as training
        return rgb, to_model_input(rgb)            # float32 in [0, 1]

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:  # noqa: BLE001 - closing twice must not crash the app
            pass

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


# -- drawing ---------------------------------------------------------------
def _to_display(pt: tuple[float, float], frame_w: int, mirror: bool) -> tuple[int, int]:
    x, y = int(round(pt[0])), int(round(pt[1]))
    return (frame_w - 1 - x if mirror else x), y


# One colour per detected hand, so the first and second hand are told apart at a
# glance: hand 1 green, hand 2 magenta.  The connections use a lighter shade.
HAND_PALETTE: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((120, 235, 120), (60, 180, 90)),      # BGR green / dark green
    ((255, 120, 255), (200, 60, 200)),     # BGR magenta / purple
)


def hand_colors(index: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """``(landmark_color, connection_color)`` for hand ``index`` (0 or 1)."""
    return HAND_PALETTE[index % len(HAND_PALETTE)]


def draw_hand(frame: np.ndarray, detection: HandDetection, mirror: bool = True,
              landmark_color=(0, 255, 0), connection_color=(0, 200, 255),
              box_color=(255, 180, 40)) -> None:
    """Draw the bbox + all 21 landmarks and their connections, in place."""
    h, w = frame.shape[:2]
    pts = [_to_display(detection.landmarks[i], w, mirror)
           for i in range(LANDMARK_COUNT)]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, pts[start], pts[end], connection_color, 2, cv2.LINE_AA)

    x0, y0, x1, y1 = detection.bbox
    w0, h0 = _to_display((x0, y0), w, mirror)
    w1, h1 = _to_display((x1, y1), w, mirror)
    cv2.rectangle(frame, (min(w0, w1), h0), (max(w0, w1), h1), box_color, 2)

    for i, pt in enumerate(pts):
        radius = 6 if i in (4, 8, 12, 16, 20) else 4   # fingertips slightly larger
        cv2.circle(frame, pt, radius, landmark_color, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, radius, (0, 0, 0), 1, cv2.LINE_AA)


def draw_hands(frame: np.ndarray, detections: list[HandDetection],
               mirror: bool = True) -> None:
    """Draw every detected hand, each in its own colour, labelled L / R.

    With two hands present this draws 42 landmarks and 42 connections, so the
    second hand can be verified visually on screen.
    """
    h, w = frame.shape[:2]
    for index, det in enumerate(detections):
        landmark_color, connection_color = hand_colors(index)
        pts = [_to_display(det.landmarks[i], w, mirror) for i in range(LANDMARK_COUNT)]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, pts[start], pts[end], connection_color, 2, cv2.LINE_AA)
        for i, pt in enumerate(pts):
            radius = 6 if i in (4, 8, 12, 16, 20) else 4
            cv2.circle(frame, pt, radius, landmark_color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, radius, (0, 0, 0), 1, cv2.LINE_AA)

        x0, y0, x1, y1 = det.bbox
        w0, h0 = _to_display((x0, y0), w, mirror)
        w1, h1 = _to_display((x1, y1), w, mirror)
        cv2.rectangle(frame, (min(w0, w1), h0), (max(w0, w1), h1),
                      connection_color, 1)

        label = f"{index + 1}:{det.handedness}"
        anchor = pts[0]  # wrist
        cv2.putText(frame, label, (anchor[0] + 8, anchor[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, landmark_color, 2, cv2.LINE_AA)


def crop_preview(rgb_uint8: np.ndarray, scale: int = 3) -> np.ndarray:
    """Nearest-neighbour enlargement of the exact CNN input, for the screen."""
    big = cv2.resize(rgb_uint8, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(big, cv2.COLOR_RGB2BGR)
