# GestureVoice

**Real-Time Indian Sign Language Alphabet Recognition with Voice Feedback**

GestureVoice is a computer-vision system that recognises the 26 fingerspelled letters
of the Indian Sign Language (ISL) alphabet from a laptop webcam, displays the predicted
letter with a confidence score, and speaks the letter aloud.

> **Scope.** This project recognises **individual alphabet signs (A–Z)**. It is *not* a
> sign-language translator and does not understand words, grammar or sentences. J and Z
> in ISL are motion signs; this model sees single frames only, so it treats every letter
> as a static hand shape.

---

## 0. Landmark edition (six letters: C, L, O, T, U, V)

The pixel CNN below is kept as a baseline, but live recognition now runs on hand
geometry instead of pixels: MediaPipe's 21 landmarks -> 88 features -> a small MLP.
**Only C, L, O, T, U and V are supported in this mode.**

| Step | Command |
|---|---|
| Extract landmarks from the labelled dataset | `./run.sh extract` |
| Collect samples from your own hand | `./run.sh collect` (`C V O U T L` or `1`–`6`, then `SPACE`) |
| Train the six-class MLP | `./run.sh train-lm` |
| Run live recognition + voice | `./run.sh app-lm` |
| Headless check | `./run.sh selftest-lm` |

Features (`src/landmarks.py`, version `v1`, 88 values): the 21 landmarks moved to
the wrist, divided by palm size (wrist to the index/middle/ring/little knuckles) so
position and distance do not matter, plus 10 joint-angle cosines, 5 wrist->fingertip
distances and the 10 fingertip-pair distances. The same module computes features for
the dataset, the collector and the live app, and the mean/scale used for standar-
disation is saved in `models/landmark_config.json` so inference cannot drift.

Measured (official dataset splits, MediaPipe found a hand in 3,955/4,200 train,
552/600 val and 1,126/1,200 test images):

| Split | Accuracy |
|---|---|
| Validation | 94.75 % |
| Test | 95.20 % (C 100, L 100, O 96.6, T 100, U 98.4, V 72.6) |

V is the weak class: 45 of its 164 test misses are predicted as O. Images where
MediaPipe finds no hand (O: 19 %, V: 18 %) are reported and skipped, never invented.
The MLP itself has 20,550 parameters and runs in well under a millisecond.

---

## 1. Project overview

A webcam frame is cropped to a fixed guide region, resized to 128×128, normalised, and
passed to a custom convolutional neural network trained from scratch on the public
RealSign ISL alphabet dataset. The model outputs a probability for each of the 26 letters.
A smoothing layer turns the noisy per-frame stream into a stable letter, and macOS's
built-in `say` command speaks it on a background thread.

Everything — dataset download, preprocessing, training, evaluation, inference and speech —
is in this repository and was executed end-to-end on the author's machine.

## 2. Problem statement

Millions of Deaf and hard-of-hearing people in India use ISL, but most hearing people do
not know it. Fingerspelling (the 26-letter manual alphabet) is the entry point to ISL.
Manually looking up hand shapes is slow, and a student learning ISL has no instant feedback
on whether their hand shape is correct. The problem addressed here is:

> Given a single webcam image of a person forming an ISL alphabet sign, predict which of
> the 26 letters it is, with a calibrated confidence, in real time, and announce it audibly.

## 3. Objectives

1. Acquire and verify a real, public ISL alphabet dataset with all 26 classes.
2. Build a lightweight CNN trained from scratch (no pretrained sign-language model) that
   classifies 128×128 hand images into 26 classes.
3. Measure performance honestly on the dataset's held-out test split.
4. Deliver a real-time OpenCV application that uses the trained model — never a mock,
   random or hardcoded prediction.
5. Add non-blocking voice feedback so the recognised letter is spoken once per stable
   gesture.
6. Keep the system simple enough for one student to explain and defend.

## 4. Dataset: source and structure

**Source:** [RealSign62/RealSign-Indian-Sign-Language-Dataset](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset)
— "An Open-Source Indian Sign Language Database", CC0-1.0 licence. Images contributed by
four signers with different lighting, skin tones and backgrounds.

**Download.** The repository stores the data as `Dataset.zip` (≈657 MB) in Git LFS, so the
plain raw URL returns only a 134-byte pointer. `download_dataset.py` fetches the object from
the LFS media endpoint and verifies it against the SHA-256 recorded in the pointer file
(`008cae24…8de2b5`, 656,689,688 bytes).

**Verified structure** (produced by `python download_dataset.py --verify`):

| Split (official) | Local folder | Images | Classes | Per class | Notes |
|---|---|---|---|---|---|
| `Training` | `dataset/train` | 18,198 | 26 | 699–700 | used for weight updates |
| `Validation` | `dataset/val` | 2,579 | 26 | 75–101 | model selection / early stopping |
| `Testing` | `dataset/test` | 5,200 | 26 | 199–200 | untouched until final evaluation |
| `Letters` | `dataset/extra_letters` | 52 | 26 | 2 | author's visualisation images, unused |

Total: 25,977 images, 26 class folders `A`–`Z` per split.

Other verified facts:

* Image dimensions vary a lot (hundreds of distinct sizes, e.g. 344×262, 490×313,
  217×196, 293×293), so a resize step is mandatory. Typical aspect ratio ≈ 4:3.
* Images are **chest-up shots of two hands** forming the sign, not tightly cropped palms.
  This decided the preprocessing strategy (Section 8).
* 2 test files (`E/301.jpg`, `K/301.jpg`) are unreadable/corrupt; they are reported and
  skipped by the evaluator.
* **Data leakage warning:** comparing 16×16 perceptual fingerprints across splits found
  599 images shared between train and test, 98 between train and val, and 51 between
  val and test. The published dataset therefore contains near-duplicate frames (frames
  harvested from video) across splits. The official splits were preserved as instructed,
  but this means the test score in Section 10 is **optimistic** versus a new signer in
  front of a webcam. This is reported rather than hidden.

The dataset itself is **not** committed to git (see `.gitignore`): `dataset/` is ignored
and is re-creatable with `python download_dataset.py`.

## 5. ML problem type

* **Task:** supervised multi-class image classification (26 mutually exclusive classes).
* **Input:** one RGB image, 128×128×3, values in [0, 1].
* **Output:** probability distribution over 26 letters (softmax).
* **Loss:** sparse categorical cross-entropy (labels are integer class ids 0–25).
* **Metric of record:** accuracy on the untouched official test split, with macro/weighted
  precision, recall and F1, per-class accuracy and a confusion matrix.

## 6. Why a CNN

Hand-shape recognition depends on local spatial patterns — finger configurations, relative
hand positions, gaps between fingers — and on their arrangement across the whole frame.
Convolutional layers share weights across positions, so they learn these patterns with far
fewer parameters than a dense network on raw pixels, and are robust to small shifts and
scaling. A custom CNN is also the honest choice for this brief: the model is fully
explainable (~160k parameters, six convolutions) and trains from scratch on the ISL data.

Random Forest was explicitly rejected: on raw pixels it treats each pixel as an independent
feature, ignores spatial structure, and needs a hand-crafted feature stage to work at all.

## 7. Model architecture

`src/model.py` builds `gesturevoice_cnn` — **160,634 parameters**, input 128×128×3:

| Stage | Layer | Output shape |
|---|---|---|
| stem | Conv 32, 3×3, stride 2 → BN → ReLU | 64×64×32 |
| block 1 | Conv 32 → BN → ReLU → MaxPool | 32×32×32 |
| block 2 | Conv 64 → BN → ReLU | 32×32×64 |
| block 3 | Conv 64 → BN → ReLU → MaxPool | 16×16×64 |
| block 4 | Conv 128 → BN → ReLU → Dropout 0.2 | 16×16×128 |
| head | GlobalAveragePooling → Dense 128 → BN → ReLU → Dropout 0.4 → Dense 26 softmax | 26 |

Design notes:

* **Stride-2 stem.** Measured on this machine, convolving at full 128×128 resolution cost
  ~1.25 s per training step; halving the resolution immediately after the first layer cut
  that to ~0.30 s (≈4× faster) with identical capacity — the difference between hours and
  tens of minutes of CPU training. This was verified with a benchmark, not assumed.
* **Batch normalisation momentum 0.9** instead of the 0.99 default. With ~570 steps per
  epoch the default moving averages were still far from converged after one epoch, which
  made validation accuracy look like chance (~3.9%) while training accuracy was 58%.
  Raising the momentum fixed the train/eval discrepancy.
* **Global average pooling** instead of Flatten keeps the parameter count small and adds
  translation tolerance.
* Dropout (0.2 before GAP, 0.4 in the head) reduces overfitting.

The architecture, parameter count and layer summary are saved to
`models/model_summary.txt` and `models/model_config.json`.

## 8. Data preprocessing

One module (`src/preprocessing.py`) is shared by training, evaluation and the webcam app so
both domains are transformed identically:

1. Take a **4:3 region** of the frame (whole dataset image; on webcam, the centred guide
   box in which the user holds their hands).
2. **Resize to 128×128** (`INTER_AREA`), which squashes the 4:3 region to a square in
   exactly the same way for dataset images and webcam frames.
3. Convert **BGR → RGB**.
4. **Normalise to [0, 1]** as float32 (`/255`).

Dataset images are stored in an on-disk uint8 cache (`dataset/_cache/`, gitignored) to keep
training startup fast and memory near 1 byte per channel value.

**Why MediaPipe now (session 3 change).** The first release fed a fixed centre box to the
CNN. `DIAGNOSTIC_REPORT.md` measured why that fails live: with the sign at 55 % of the box
height accuracy fell to 19.15 %, and when the hands sat outside the box the crop was curtain.
A fixed box cannot know where the hand is, so `src/hand_detect.py` now runs MediaPipe's Hand
Landmarker (Tasks API, one hand, VIDEO mode) on the **unmirrored** frame, takes the bounding
box of all 21 landmarks, pads it by 8 %, and expands it to a 4:3 window in which the hand
fills **68 %** of the crop height. That 0.68 is measured, not guessed: on the test split a
detected hand spans 0.68 of the image height (median), so the crop reproduces the training
framing. The crop is never stretched in x and y separately, and the only squeeze is the same
4:3 → 128×128 resize used for training images.

The detector is a framing front-end only: same model, same weights, same A–Z order, same
70 % gate. It is not a landmark classifier and does not retrain anything.

**Measured trade-off.** On untouched test images the hand crop scores 81.73 % versus 92.49 %
for the whole image, because MediaPipe misses hands in some close-up frames (95 of 104
sampled, 173 of 208 in an earlier sample). Accuracy on the frames where it does detect is
**89.47 %** — still below the whole-frame 92.49 %, because a tight conv crop loses the
second hand that two-handed ISL signs rely on.
In simulated webcam frames, where the sign is smaller in the frame, the crop reverses the
collapse the fixed box suffered (see Section 15).

**Augmentation (training only):** rotation ±8°, zoom 0.94–1.06, translation ±5 px,
brightness/contrast ±10 %, with border replication. **No horizontal flipping** — mirroring a
hand sign changes which letter it is, so flips would teach wrong associations. Validation and
test data are never augmented.

**Class mapping** is fixed and explicit: `CLASS_NAMES = A…Z`, index = position in that list,
saved to `models/class_labels.json` next to the model. No leakage is introduced: augmentation
touches only training images, early stopping uses validation only, and the test split is read
from the original JPEGs after training is complete.

## 9. Training procedure

```
python src/train.py
```

* Adam, learning rate 1e-3, `ReduceLROnPlateau` (×0.5, patience 3, min 1e-5)
* Sparse categorical cross-entropy, batch size 32
* `ModelCheckpoint` on `val_loss` → `models/gesturevoice_model.keras` (best epoch kept)
* `EarlyStopping` on `val_loss`, patience 5, restoring best weights
* Up to 15 epochs; per-epoch metrics also logged to `results/training_log.csv`

**Hardware acceleration.** The Mac is Apple Silicon (arm64, macOS 26.6.2). TensorFlow 2.20
reports **CPU-only** here: `tensorflow-metal` has no build matching this TensorFlow version,
so GPU/Metal acceleration is unavailable in this environment. Training therefore ran on CPU
(8 logical cores) — roughly 3–4 minutes per epoch. `src/train.py` prints the detected device
and stores it in `models/model_config.json`, so the claim is verifiable rather than a guess.

## 10. Evaluation results

```
python src/evaluate.py            # test split
python src/evaluate.py --split val
```

Outputs: `results/metrics.json`, `results/classification_report.txt`,
`results/accuracy_loss.png`, `results/confusion_matrix.png`,
`results/per_class_accuracy.png`, `results/error_analysis.txt`.

### Summary

Measured with `python src/evaluate.py` on the **official test split** (5198 images,
26 classes), using the saved `models/gesturevoice_model.keras`:

| Metric | Value |
|---|---|
| **Test accuracy** | **92.50%** |
| Precision (weighted) | 94.02% |
| Recall (weighted) | 92.50% |
| F1-score (weighted) | 91.82% |
| Precision (macro) | 94.03% |
| Recall (macro) | 92.50% |
| F1-score (macro) | 91.83% |
| Mean confidence on correct predictions | 94.2% |
| Mean confidence on wrong predictions | 57.2% |
| Coverage at 70% confidence | 88.9% of test images |
| Accuracy among those kept at 70% confidence | 97.40% |

Training: 13 epochs (46.4 min on CPU), best validation accuracy
**85.61%** at epoch 8, final epoch train accuracy
99.97% / validation accuracy 85.46%.

Weakest letters on the test set: S (25.00%), V (74.50%), X (75.00%), I (75.00%), Q (75.00%).
Most frequent confusions: X→B (50×); V→U (50×); S→Y (50×); S→T (50×); Q→Y (50×).

The full per-class precision/recall/F1 table is in `results/classification_report.txt`,
the raw and normalised matrices in `results/confusion_matrix.png`, and the confusion
analysis in `results/error_analysis.txt`.

**Honest reading of this number.** The test split is not fully independent of training:
599 images in the test set are near-duplicates of training images (Section 4). This score
therefore measures performance on signs that partly resemble the training data. A new
signer in front of a laptop camera is a harder setting, and the live application was
verified only on individual letters, not measured across all 26.


## 11. How real-time recognition works

`app.py` runs this loop per frame:

1. Read a frame from the default camera (AVFoundation backend on macOS). The preview is
   mirrored for natural interaction, but the model is given the **unmirrored** frame:
   training used no horizontal flips, so a mirrored sign is the wrong input (mirrored test
   images score 46.87 % versus 92.49 % unmirrored — see `DIAGNOSTIC_REPORT.md`).
2. MediaPipe's Hand Landmarker finds the signing hand in that unmirrored frame: 21
   landmarks, all drawn with the 21-skeleton connections plus the hand's bounding box.
3. The padded landmark box becomes a 4:3 crop window sized so the hand is 68 % of its
   height (`src/hand_detect.py`), then resize 128×128 → RGB → float32 /255, exactly the
   training transform. The window is never stretched, and no flip is applied.
4. Run the trained model (`models/gesturevoice_model.keras`) directly on that tensor → 26
   probabilities. The same 128×128 array is shown in the *CNN input* window and saved by the
   **P** key, so what you see is what was classified.
5. Take the top class and its probability.
6. Feed it to `PredictionSmoother` over the last 12 frames: a letter becomes **stable** only
   when ≥9 frames agree and each of those frames had confidence ≥70 %. Frames below the
   confidence threshold are discarded rather than counted, so a moving hand cannot drag the
   vote to a wrong letter.
7. If the stable letter changed (or the cooldown elapsed), queue it for speech and draw it.

With **no hand detected** the app draws nothing, classifies nothing, speaks nothing and
clears the smoothing buffer, so a letter can never be announced from an empty scene.

Two windows: *GestureVoice* (mirrored preview, landmarks, hand box, letter, confidence and
whether it passes the 70 % gate) and *CNN input (128x128)* (the exact crop, enlarged, with
the top-5). The status line distinguishes *"No hand detected"*, *"Reading gesture…"*,
*"Show a clear sign in view"* and *"Recognised: X"*. Keys: **Q/Esc** quit, **S** toggle
voice, **C** clear buffers, **H** toggle help, **P** save the current crop to
`diagnostics/live_samples/`, **R** reset the hand detector.

The 70 % gate is not arbitrary. On the test split, keeping only predictions at ≥70 %
confidence keeps 88.9 % of images and raises accuracy from 92.50 % to **97.40 %**
(`results/metrics.json`), while wrong predictions average only 57.2 % confidence — so the
threshold removes most errors. On this Mac the model takes ~55 ms per frame, giving 13.3 FPS
averaged over 40 live camera frames including capture, smoothing and drawing
(measured with `python app.py --selftest 40`).

## 12. How voice feedback works

`src/speech.py` provides a `Speaker` with a bounded queue (2 utterances) and a daemon worker
thread. `Speaker.say(text)` only enqueues — a few microseconds — so the video loop never
blocks while audio plays. On macOS the worker runs `say -r 190 <letter>` via
`subprocess.run`; on other platforms it falls back to `pyttsx3`. If the queue is full the
oldest pending utterance is dropped, so the speaker always says the newest letter.

`AnnouncementGate` decides *whether* to speak: a letter is announced only when it is stable
**and** its confidence is ≥70 % **and** the same letter was not just announced **and** the
1.8 s cooldown has passed. A held gesture is therefore spoken once, not once per frame.

## 13. Installation

Requirements: macOS (Apple Silicon or Intel), Python 3.10–3.12, a webcam.

```bash
cd GestureVoice
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

or simply:

```bash
./run.sh setup
```

`requirements.txt` pins `mediapipe==1.3.0` (Tasks API; it has no protobuf pin, so it installs
alongside TensorFlow 2.20 without changing protobuf). The hand-landmarker model is a 7.5 MB
asset and is **not** in `requirements.txt`:

```bash
curl -fsSL -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

`app.py` stops with that command in its error message if the file is missing.

If your Terminal/IDE asks for camera access, allow it in
**System Settings → Privacy & Security → Camera**.

> **External-disk note.** On an exFAT/NTFS volume macOS writes hidden `._*` AppleDouble
> files next to every file, which can break image scans and matplotlib style loading.
> `run.sh` prunes them before each command, and all image scanning ignores dotfiles.

## 14. Commands

| Action | Command |
|---|---|
| Download + verify dataset (26 classes) | `python download_dataset.py` |
| Verify only (no download) | `python download_dataset.py --verify` |
| Train the CNN | `python src/train.py` |
| Train quickly (smoke test) | `python src/train.py --epochs 2 --train-limit 1300` |
| Evaluate on test split | `python src/evaluate.py` |
| Run the live app | `python app.py` |
| Silent mode | `python app.py --no-speech` |
| Headless camera + model check | `python app.py --selftest 40 --no-speech` |
| Everything via the helper script | `./run.sh download`, `train`, `evaluate`, `app`, `selftest` |

**Demo script for evaluation day:** run `python app.py`, hold hands inside the box in a
well-lit room, form a letter, hold it ~1 s until the box turns green and the letter is
spoken, then change letters.

## 15. Current limitations and future improvements

**Limitations**

* **J and Z are motion letters in ISL** and are treated here as static frames. Recognition of
  them will be unreliable; all other letters are static shapes.
* **Test accuracy is optimistic.** The published splits share 599 near-duplicate images
  between train and test (Section 4), so the number in Section 10 measures performance on
  signs that partly resemble training images. A new signer and a laptop camera is a harder,
  unmeasured setting.
* **Hand-detector coverage limits the crop.** MediaPipe found a hand in 173 of 208 sampled
  test images and in 69–83 % of simulated webcam frames, so a missed detection means no
  prediction at all (by design) rather than a wrong one. On untouched test images the crop
  scores 81.73 % against 92.49 % for the whole frame; the crop wins where the fixed box lost,
  scoring 60.8 % versus 29.6 % with the sign at 55 % of the frame height and 52.7 % versus
  10.0 % at 40 %. Close-up frames where the whole image already filled the old guide box are
  the one regime where the fixed box was better.
* **Domain gap for live use.** The dataset is chest-up, two-handed, indoor framing; the app
  asks the user to reproduce that framing inside the guide box. Lighting, background, camera
  angle and hand size still differ, so live accuracy is expected to be lower than the test
  number. The camera path was verified mechanically (capture → preprocessing → model →
  speech, ~13 FPS), and re-framed dataset images pushed through the app's exact inference
  path scored 4/5 — but nobody measured live accuracy across all 26 letters performed by a
  person.
* **Errors cluster by signer.** Misclassifications come in blocks of exactly 50 test frames
  (e.g. 50× X→B, 50× V→U, 50× S→Y), i.e. an entire recording condition fails at once rather
  than random images. This is why validation accuracy (85.61 %) is well below test accuracy
  (92.50 %): unseen signers, not unseen frames, are the hard part.
* **Alphabet only.** No words, grammar, facial expression or sentence translation.
* **CPU-only training** in this environment (no `tensorflow-metal` build for TF 2.20), so
  the model was kept deliberately small; a bigger backbone would likely improve accuracy.
* **Not signer-independent by construction.** Four signers are represented; a classifier can
  still latch onto background/skin/lighting cues.

**Future improvements**

* Collect webcam-captured samples from the user and fine-tune, closing the domain gap.
* Sequence model (CNN + GRU/LSTM over frames) to support J/Z and fingerspelled words.
* Temporal segmentation so letters can be spelled continuously into a word buffer.
* Better data hygiene: deduplicate across splits, or re-split by signer, for a trustworthy
  measure of generalisation.
* Quantise/prune the model and deploy it on-device (phone) for wider accessibility.

---

## Repository layout

```
GestureVoice/
├── dataset/                  # downloaded + verified data (gitignored)
│   ├── train/  val/  test/   # A–Z image folders
│   └── dataset_summary.json  # counts, sizes, corruption and leakage report
├── models/
│   ├── gesturevoice_model.keras
│   ├── hand_landmarker.task  # MediaPipe hand landmarker (7.5 MB, see Section 13)
│   ├── class_labels.json
│   ├── model_config.json
│   └── model_summary.txt
├── src/
│   ├── preprocessing.py      # shared transform for dataset and webcam
│   ├── model.py              # CNN definition
│   ├── train.py              # training + checkpointing
│   ├── evaluate.py           # metrics, plots, error analysis
│   ├── inference.py          # predictor, smoothing, announcement gate
│   ├── hand_detect.py        # MediaPipe hand landmarks -> training-style 128x128 crop
│   └── speech.py             # non-blocking TTS
├── results/                  # metrics, reports, graphs (gitignored plots)
├── app.py                    # live webcam application
├── download_dataset.py       # download + integrity + verification
├── requirements.txt
├── run.sh
├── README.md
└── PROJECT_REPORT.md
```

## Citation

```bibtex
@misc{Boggaram_RealSign-Indian-Sign-Language-Dataset_An_Open-Source,
  author = {Boggaram, Aaptha and Boggaram, Ankith and Srinivasa Ramanujan, Ashwin
            and Sharma, Aryan and R, Bharathi},
  title  = {{RealSign-Indian-Sign-Language-Dataset: An Open-Source Indian Sign Language Database}},
  url    = {https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset}
}
```
