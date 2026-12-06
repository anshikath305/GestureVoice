# GestureVoice: Real-Time Indian Sign Language Alphabet Recognition with Voice Feedback

**Project Report — Machine Learning**
**Author:** _add your name / roll number_
**Date:** December 2026

---

## Abstract

Communication between Deaf and hard-of-hearing ISL users and hearing people is limited by
how few hearing people know Indian Sign Language. This project builds **GestureVoice**, a
real-time system that recognises the 26 fingerspelled letters of the ISL alphabet from a
webcam and speaks them aloud. A custom convolutional neural network (160,634 parameters,
built from scratch in TensorFlow/Keras) is trained on the public RealSign ISL alphabet
dataset (25,977 images from four signers, 26 classes). Images are resized to 128×128, kept
in RGB and normalised to [0, 1]; augmentation is limited to small rotations, zooms,
translations and brightness changes, with no horizontal flips because mirroring changes a
sign's meaning. On the dataset's untouched test split the model reaches
**92.50% accuracy**. The trained model is then used by an OpenCV application that
crops a fixed-guide region from the webcam, applies the identical preprocessing, smooths
predictions across 12 frames with a 70 % confidence gate, and announces only stable letters
through macOS's `say` command on a background thread. The system recognises single letters,
not sentences: it is a fingerspelling classifier, **not** a full sign-language translator.

## 1. Introduction

Indian Sign Language is the primary language of many Deaf people in India and has its own
vocabulary, grammar and fingerspelling alphabet. Fingerspelling is used for names, technical
terms and words without a dedicated sign, and it is the first thing a beginner learns.
Feedback while learning is a bottleneck: a learner has no automatic way to check whether a
hand shape is right. GestureVoice offers exactly that feedback — show a sign, see the letter
and confidence, hear it spoken.

## 2. Problem statement

Given a single image of a person forming one ISL alphabet sign, predict the corresponding
letter among 26 classes, report a calibrated confidence, and do so fast enough to run live
from a laptop webcam. The system must use an actually trained classifier: no hardcoded,
random or rule-based letter assignment.

## 3. Objectives

1. Acquire a genuine public ISL alphabet dataset and verify all 26 classes, counts,
   dimensions, corruption and duplicates.
2. Train a lightweight custom CNN from scratch on that data, with no pretrained
   sign-language model.
3. Evaluate honestly on the official held-out test split: accuracy, precision, recall, F1,
   classification report, confusion matrix.
4. Build a real-time webcam application that loads the saved model and predicts letter and
   confidence per frame.
5. Stabilise predictions (confidence threshold + temporal voting) and speak a letter once
   per stable gesture, without blocking video processing.
6. Document the work so it can be explained and defended.

## 4. Dataset

**RealSign Indian Sign Language Dataset** (Boggaram et al., CC0-1.0). Images of two-handed
ISL fingerspelled letters captured from four signers with varied lighting, skin tones and
clothing.

The repository stores the data in Git LFS, so the download script retrieves the LFS object
(656,689,688 bytes) and verifies its SHA-256 against the pointer file before extracting.

Verified contents (via `python download_dataset.py --verify`):

| Split | Images | Classes | Per class |
|---|---|---|---|
| Training | 18,198 | 26 | 699–700 |
| Validation | 2,579 | 26 | 75–101 |
| Testing | 5,200 | 26 | 199–200 |

* The official three-way split was preserved; no re-splitting was done.
* Image sizes vary widely (e.g. 344×262, 490×313, 217×196), so every image is resized.
* 2 corrupt test files (`E/301.jpg`, `K/301.jpg`) are skipped by the evaluator.
* A 16×16 perceptual-fingerprint comparison found **599 images duplicated between the
  train and test splits** (and 98 train/val, 51 val/test). The published splits are
  therefore not fully independent, which makes the test score optimistic. This was kept as
  published (per the brief) and is reported as a limitation.

## 5. Method

### 5.1 Preprocessing

Whole frame (4:3 region) → resize 128×128 → BGR→RGB → divide by 255. The same function
(`src/preprocessing.py`) is used for dataset images and webcam frames. MediaPipe hand
cropping was evaluated conceptually and rejected: dataset images are already close-up
chest-up shots, while MediaPipe's palm detector requires a wider field of view and would
crop a different region, adding a mismatch instead of removing one.

### 5.2 Augmentation

Rotation ±8°, zoom 0.94–1.06, translation ±5 px, brightness/contrast ±10 %, applied to
training data only. No horizontal flip: a mirrored two-handed sign is not the same letter.

### 5.3 Architecture

| Stage | Layers | Output |
|---|---|---|
| Stem | Conv 32, 3×3, stride 2, BN, ReLU | 64×64×32 |
| Block 1 | Conv 32, BN, ReLU, MaxPool | 32×32×32 |
| Block 2 | Conv 64, BN, ReLU | 32×32×64 |
| Block 3 | Conv 64, BN, ReLU, MaxPool | 16×16×64 |
| Block 4 | Conv 128, BN, ReLU, Dropout 0.2 | 16×16×128 |
| Head | GAP → Dense 128 → BN → ReLU → Dropout 0.4 → Dense 26 (softmax) | 26 |

160,634 parameters. Two engineering decisions worth defending:

* **Stride-2 stem.** Measured on this machine, full-resolution convolution cost about
  1.25 s per training step versus 0.30 s with the stride-2 stem — roughly 4× faster with
  the same number of parameters, which is what made CPU training practical.
* **BN momentum 0.9.** With the 0.99 default, the moving statistics were still unconverged
  after one epoch, and validation accuracy read as chance (3.9 %) while training accuracy
  was 58 %. Raising the momentum fixed this train/eval discrepancy.

### 5.4 Training

Adam (lr 1e-3), sparse categorical cross-entropy, batch size 32, `ModelCheckpoint` on
validation loss, `EarlyStopping` (patience 5, restore best), `ReduceLROnPlateau` (×0.5,
patience 3). Training ran on **CPU** (8 cores): TensorFlow 2.20 on this Apple Silicon Mac has
no matching `tensorflow-metal` build, so no GPU backend was available.

## 6. Results

### 6.1 Test-set performance

Evaluated once, after training, on the untouched official test split
(5198 images, 26 classes):

| Metric | Value |
|---|---|
| Accuracy | **92.50%** |
| Precision / Recall / F1 (weighted) | 94.02% / 92.50% / 91.82% |
| Precision / Recall / F1 (macro) | 94.03% / 92.50% / 91.83% |
| Mean confidence — correct predictions | 94.2% |
| Mean confidence — wrong predictions | 57.2% |
| Coverage at 70% confidence | 88.9% |
| Accuracy among test images kept at 70% confidence | 97.40% |

### 6.2 Training behaviour

13 epochs, 46.4 minutes on CPU. Best validation accuracy
85.61% (epoch 8); final epoch train accuracy 99.97%
against validation accuracy 85.46%. Training and validation curves are in
`results/accuracy_loss.png`; the gap between the two is the overfitting signal discussed in
Section 6.4.

### 6.3 Confusion analysis

Weakest letters on the test set: S (25.00%), V (74.50%), X (75.00%), I (75.00%), Q (75.00%).

Most frequent confusions: X→B (50×); V→U (50×); S→Y (50×); S→T (50×); Q→Y (50×).

These are hand shapes that genuinely differ by one finger position, which is exactly where a
128×128 input and a small CNN runs out of resolution. `results/confusion_matrix.png` shows the
full picture; `results/error_analysis.txt` lists all confusions and per-class accuracy.

A notable structural detail: every confusion is a block of exactly 50 test frames
(50× X→B, 50× V→U, 50× S→Y, 50× S→T, 50× Q→Y, 50× I→V, 48× S→N, 31× W→O). The test split is
organised as four groups of 50 frames per class, so the failures are entire recording
conditions/signers, not random images. S is the clearest casualty: three of its four groups
fail, giving 25 % recall. This is the same phenomenon that separates validation (85.61 %,
unseen frames from a leave-out set) from test (92.50 %, which contains frames duplicated in
training): the model generalises across frames far better than across people and settings.
That is the honest headline limitation of this project.

### 6.4 Overfitting and what was changed

The first training attempt (no label smoothing, dropout 0.4, monitoring validation *loss*)
reached 95.9% training accuracy but only 78.1% validation accuracy after two epochs — the
network was memorising. Three changes were made and re-run:

1. **Label smoothing 0.05**, so confidently wrong memorised answers are penalised.
2. **Dropout raised to 0.5** in the classification head.
3. **Stronger augmentation** (rotation ±12°, zoom 0.90–1.12, shift ±7 px, brightness ±15%),
   still with no horizontal flips.
4. **Model selection on validation accuracy** rather than validation loss, because with label
   smoothing the two can move in opposite directions.

The reported model is the best-validation-accuracy checkpoint of the retrained run. Despite
these measures a train/validation gap remains (99.97% vs 85.46%),
which is the expected consequence of only four signers and a dataset whose splits share
near-duplicate frames.

### 6.5 Notes on measurement

The test set is not fully independent: 599 test images are near-duplicates of training
images (Section 4), so this accuracy is optimistic for a new signer. Live webcam accuracy
is expected to be lower and was not measured across all 26 letters.


## 7. Real-time application

* Camera frames are mirrored and a centred 4:3 guide box is drawn.
* The box region is preprocessed identically to training and passed to the saved model.
* `PredictionSmoother` keeps the last 12 predictions; a letter is stable only with ≥9
  agreeing frames, each above 70 % confidence. Low-confidence frames are excluded from the
  vote rather than counted, so motion cannot drag the result to a wrong letter.
* `AnnouncementGate` speaks a letter only when it is stable and different from the last
  announcement, with a 1.8 s cooldown.
* Speech runs in a daemon thread with a 2-slot queue using macOS `say`; the video loop never
  blocks. `S` toggles voice, `C` clears buffers, `Q`/`Esc` quits.

Test-set accuracy and live webcam accuracy are different quantities: the test images come
from the same four signers and the same framing as training data, whereas a laptop camera
introduces new backgrounds, lighting and hand sizes. The live application's real-world
accuracy was checked on individual letters only and is not claimed to equal the test score.

## 8. Discussion

ISL alphabet recognition is a 26-way static image classification problem. **Full sign
language translation is a different and far harder problem**: it requires continuous
recognition of dynamic signs (motion, both hands independently, facial expression and body
posture), segmentation of a continuous stream into sign units, and mapping to a spoken
language's grammar, which differs structurally from ISL. GestureVoice performs neither
segmentation nor translation — it classifies one static hand shape per frame and outputs one
letter. It cannot spell words automatically, understand grammar, or translate sentences, and
it does not claim to.

Practical lessons:

* Preprocessing consistency between training and inference matters more than network depth
  at this scale.
* Temporal voting plus a confidence gate is what makes a classifier usable live; raw
  per-frame argmax flickers between letters even at high accuracy.
* Measuring hardware before training (benchmarking step time) avoided a multi-hour run.

## 9. Limitations

1. J and Z are motion letters in ISL; as static frames they are unreliable here.
2. Test accuracy is optimistic: 599 near-duplicate images are shared between train and test.
3. Domain gap: dataset framing (chest-up, two hands, indoor) differs from arbitrary webcam
   conditions, so live accuracy is lower than test accuracy.
4. Single letters only — no words, grammar or sentences.
5. CPU-only training limited model size and epoch count.

## 10. Future work

* Fine-tune on webcam-captured samples to close the domain gap.
* Add a temporal model (CNN + GRU) for J/Z and for continuous spelling.
* Re-split by signer, or deduplicate across splits, to measure generalisation honestly.
* Quantise the model for on-device mobile use.

## 11. Conclusion

GestureVoice shows that a small, from-scratch CNN combined with careful, shared preprocessing
and temporal smoothing can recognise the ISL alphabet from a webcam and announce letters
aloud in real time, and that its performance can be measured and reported honestly — including
where the dataset itself makes that measurement optimistic.

## References

1. A. Boggaram, A. Boggaram, A. Srinivasa Ramanujan, A. Sharma, R. Bharathi.
   *RealSign Indian Sign Language Dataset: An Open-Source Indian Sign Language Database.*
   https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset (CC0-1.0).
2. A. Géron. *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 3rd ed.
3. F. Chollet. *Deep Learning with Python*, 2nd ed.
4. TensorFlow/Keras documentation — `tf.keras.layers`, `tf.data`.
5. OpenCV documentation — video capture and image transformations.
6. scikit-learn documentation — `classification_report`, `confusion_matrix`.
7. Apple `say` command manual page.
