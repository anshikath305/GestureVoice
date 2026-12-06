# GestureVoice — Live Webcam Misclassification Diagnostic

**Scope:** the shipped model and results were left untouched. Nothing in `app.py`,
`src/preprocessing.py`, `src/inference.py` or `dataset/` was modified. All work is
read-only analysis plus two new diagnostic scripts.

| Item | Value |
|---|---|
| Model | `models/gesturevoice_model.keras` — 160,634 params, input (None,128,128,3), output (None,26) |
| Reported test accuracy | 92.50% (5,198 images) |
| Live symptom | one or two letters (N, X) announced regardless of the sign shown |
| Verdict | **not a labelling or preprocessing-order bug.** Two pipeline defects plus one capture-framing defect, all measured below |

---

## 1. Tests performed

Two new scripts, both outside the app:

| Script | Purpose |
|---|---|
| `src/diagnose_webcam.py` | Live diagnostic window (Q quit, S frame, P crop+input, R reset). Shows the raw frame, the exact 128×128 CNN input, top-5 raw and app-path probabilities, and the smoothed letter separately. Logs every frame to `diagnostics/log.csv`. Has a headless `--capture N --interval S` mode. |
| `src/diagnose_dataset.py` | Offline checks A–G on the untouched test split (40 images/class, 1,039 images) through the *webcam* code path. |

Commands actually run:

```bash
.venv/bin/python src/diagnose_webcam.py --capture 40 --interval 0.35
.venv/bin/python src/diagnose_dataset.py --per-class 40
```

Outputs: `diagnostics/log.csv`, `diagnostics/frames/`, `diagnostics/crops/`,
`diagnostics/preprocessed/*.npy`, `diagnostics/offline/offline_checks.json`,
`diagnostics/scene_with_box.png`.

---

## 2. Results

### A. Label mapping — **PASS, no problem**

- Output layer: `(None, 26)`, `units=26`, activation `softmax`.
- `models/class_labels.json` `classes` list is byte-identical to
  `preprocessing.CLASS_NAMES` (`A`…`Z`), and `index_to_class` is 0→A … 25→Z.
- Per-class accuracy computed with that mapping on 1,039 test images reproduces
  `results/classification_report.txt` exactly (S 0.25, V 0.745, X 0.75,
  I 0.75, Q 0.75, W 0.81). A permuted or offset mapping could not reproduce
  the published report.

**Conclusion:** no index/label mismatch.

### B. Dataset inference path parity — **PASS, no problem**

`src/evaluate.py` resizes in BGR then converts to RGB; the webcam path converts
then resizes. Measured over 1,039 images:

| Metric | Result |
|---|---|
| max pixel difference | **1 / 255** (mean 0.000) |
| prediction agreement | **100.00%** |
| accuracy, evaluate path | 92.49% |
| accuracy, webcam path | 92.49% |

The two orders are numerically equivalent here. This reproduces 92.50% too, so
the model cannot be blamed for a pipeline reading error.

### C. Webcam preprocessing / framing — **PROBLEM (largest numeric effect)**

| Quantity | Value |
|---|---|
| CNN input | `(128,128,3)` float32, range **[0.00, 1.00]** — correct |
| guide box on 1280×720 | `(338,105)–(942,557)` = **604×452**, aspect **1.336** |
| dataset image aspect (mean of test set) | 321.4×261.7 = **1.228** |
| camera white balance (BGR mean) | 111 / 136 / 149 |
| dataset white balance (BGR mean) | 131 / 135 / 134 |

Effect of the sign occupying less of the guide box (test images composited into
a 1280×720 frame at the real guide-box position, then run through the app path):

| Sign height in box | Accuracy | Top predicted letters |
|---|---|---|
| 100% | **92.01%** | Y, J, N, B, T |
| 75% | **72.57%** | Z, Y, N, J, E |
| 55% | **19.15%** | Z 650, **N 154**, G, Y, O |
| 40% | **4.43%** | Z 1017, N 10 |

White-balance shift alone costs 2.1 points (92.49% → **90.38%**) — real but minor.

### D. Mirroring — **PROBLEM (confirmed defect)**

`app.py` does `frame = cv2.flip(frame, 1)` before cropping and predicting.
Training never flipped an image (`model_config.json`: *"no horizontal flip"*).

| Condition | Accuracy |
|---|---|
| test images, normal | **92.49%** |
| test images, mirrored exactly as the app does | **46.87%** |

Per-class recall after mirroring: A 1.00, B 1.00, U 1.00 but
**I 0.00, K 0.00, P 0.00, C 0.07, N 0.07, L 0.10, O 0.20, H 0.25, R 0.25,
S 0.25, M 0.35, T 0.38** — the mirrored stream also concentrates on a few
classes (B 144, Y 81, N 68 of 1,039 predictions).

### E. Live capture (48 frames, app path) — **background being classified**

| Column | Distribution |
|---|---|
| `raw_letter` (unmirrored) | **J × 48** at ≈0.75 confidence |
| `app_letter` (mirrored, what ships) | **N × 25, J × 23** |
| `stable_letter` | J × 32 |
| app confidence | mean **0.713**, min 0.522, max 0.924; **26/48 frames ≥ 0.70** |

The 0.70 gate therefore opens and announces a letter.

`diagnostics/scene_with_box.png` shows why: the user sits at the **right edge**
of the frame with hands at roughly `y 560–720`, while the guide box spans
`y 105–557` and sits over the **curtain**. The 128×128 crop
(`diagnostics/crops/crop_008_005101.png`) is 100% curtain fabric.

### F. Confident wrong answers on non-gestures — **PROBLEM**

| Input | Prediction |
|---|---|
| mean of the 12 captured camera frames, no hand | **Z 63.4%**, U 14.6%, G 9.4%, N 3.6% |
| the actual curtain crop | J 75% (unmirrored) / N ~70% (mirrored) |

The model has 26 gesture classes and **no background class**, and the app has no
hand-presence check, so every frame yields a confident letter.

Across degraded conditions the over-predicted ("sink") letters are
**Z 42.5%, N 6.8%, B 4.7%, Y 4.6%, G 3.5%** — N is consistently the second
choice at small scale, which is consistent with the reported N.

### G. Smoothing / announcement gate — **no bug found**

`PredictionSmoother` only keeps the last 12 frames, requires 9 agreeing
high-confidence votes, and drops sub-threshold frames; `AnnouncementGate` blocks
repeats and enforces a 1.8 s cooldown. Headless checks from the earlier build
(gate/cooldown/repeat rules, low-confidence and split votes never stable) still
hold, and the live log shows a stable letter only after the window fills.

It does **amplify** the existing problem: when the raw stream alternates
J/N because of mirroring, the majority window locks whichever is more frequent
and holds it, so the display looks deliberate rather than flickering.

---

## 3. Confirmed vs suspected

**Confirmed, with measurements**

1. The app mirrors frames; the model was trained without mirroring. Costs
   **45.6 accuracy points** (92.49 → 46.87) and collapses several letters to 0%.
2. The sign occupies far less of the guide box than the training framing.
   Below ~75% of box height, accuracy falls off a cliff (75% → 72.6%,
   55% → 19.2%, 40% → 4.4%). Combined with mirroring: **67% → 15.7%**,
   55% → 6.9%.
3. In the captured session the guide box did not contain the hands at all; it
   contained curtain. The model answered at 0.71–0.75 confidence.
4. There is no hand/background rejection, so background frames produce
   confident letters (63.4% Z on an empty scene).
5. Label mapping, tensor layout, normalisation, dtype, range, and evaluate-vs-
   webcam path equivalence are all correct.

**Suspected, not proven**

- The exact letters N and X depend on the background texture and on which
  letters the mirrored model favours; N is reproducible (live log + second
  choice in every degraded test), X was not reproduced in this session.
- Aspect mismatch (1.336 vs 1.228) is a small secondary squeeze that was not
  isolated; the composite test at 100% cost only 0.5 points, so it is not a
  primary cause.
- The dataset's own per-class defects (S 25%, plus N/T/U/Y/B acting as sinks)
  are pre-existing and separate from this symptom; they were already documented
  in `results/error_analysis.txt`.

---

## 4. Most likely root cause

The webcam stream is not the kind of image the CNN was trained on, and the app
changes it before feeding it in.

Ranked by measured contribution:

1. **Horizontal mirroring in `app.py`** — halves accuracy and biases output to a
   few classes. Pure bug: the model was trained on unmirrored images.
2. **Capture framing** — the sign must fill the guide box; in the recorded
   session it did not even enter it, and at realistic laptop distance it fills
   only ~50–70% of the box height, where measured accuracy is 7–20%.
3. **No hand-present check** — the model always returns a letter, so an empty or
   wrong region produces a confident, stable, spoken letter instead of
   "no hand".
4. **Camera white balance** — 2.1 points, minor.

N/X are therefore *symptoms*: letters the network falls back to when it sees
mirrored, undersized, or non-hand input — not a training failure.

---

## 5. Recommended fixes, in priority order

Nothing below has been applied.

| # | Fix | Expected effect | Risk / cost |
|---|---|---|---|
| 1 | Feed the **unmirrored** frame to the model (keep the mirrored window for user comfort, but predict before flipping) | Restores the model's true accuracy: 46.9% → **92.5%** on the same test images | One-line change, no retraining |
| 2 | Enforce framing: require the hands to fill most of the guide box; either enlarge the box to the detected hand bounding box (aspect ≈1.23 like the dataset) or instruct the user to move closer | 19% → ~92% in the scale test | Needs a hand detector (MediaPipe Hands) for the auto-crop; ~1 session of work |
| 3 | Add a **hand-presence gate**: predict only when a hand is detected (or a well-calibrated "no hand" signal); otherwise show "no hand" and never speak | Removes the confident-letter-on-curtain failure (75% J, 63% Z) | Must keep the 0.70 threshold — do not lower it |
| 4 | Mild grey-world / white-balance normalisation on the crop | +2.1 points measured | Low risk, cheap |
| 5 | Change the guide-box aspect from 4:3 to the dataset's 1.23 | Small, unisolated | Cosmetic unless (2) is done |

**Do not** lower the confidence threshold, relax the vote requirement, or add a
letter allow-list — the evidence shows high confidence is exactly what fails
here.

---

## 6. Is retraining necessary?

**No, not for the main defects.** Mirroring, framing and hand rejection are
inference-side and can be fixed and re-measured against the same model. The
model already reaches 92.5% on correctly framed, unmirrored images.

Retraining (or a short fine-tune on hand-cropped frames) becomes worth
considering only after fixes 1–3, if the live path still underperforms. That
would be a separate, measurable experiment — the current dataset also has a
known train/test duplicate issue and per-class weaknesses (S, V, X, I, Q) that
would need addressing at the same time.

---

## 7. What still needs a person in front of the camera

I ran the live diagnostic on this machine and captured 48 frames, but those
frames contain the room, not deliberate gestures, so **no sign has been
recognised from a real human hand yet**. After fix 1, re-run:

```bash
.venv/bin/python src/diagnose_webcam.py      # then hold each of A–Z in the box
```

and check `diagnostics/log.csv` — `app_letter` vs `raw_letter` should now agree,
and the top-5 should be dominated by the letter actually shown.

---

## 8. Reproduction / artifacts

```bash
.venv/bin/python src/diagnose_dataset.py --per-class 40   # checks A–G, writes JSON
.venv/bin/python src/diagnose_webcam.py --capture 40 --interval 0.35   # live capture
```

| Path | Content |
|---|---|
| `diagnostics/offline/offline_checks.json` | every number in this report |
| `diagnostics/log.csv` | per-frame raw/app/smoothed letter, all 26 probabilities |
| `diagnostics/frames/` | captured camera frames |
| `diagnostics/crops/` | the exact uint8 crop sent to the CNN |
| `diagnostics/preprocessed/` | exact float32 model inputs (`.npy`) |
| `diagnostics/scene_with_box.png` | frame with the guide box drawn |
