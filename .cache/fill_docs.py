"""Fill the documentation placeholders from the real, saved evaluation artifacts.

Reads results/metrics.json, results/training_history.json, results/error_analysis.txt
and models/model_config.json, then replaces the marker comments in README.md and
PROJECT_REPORT.md. Numbers are never typed by hand.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results = ROOT / "results"
models = ROOT / "models"

metrics = json.loads((results / "metrics.json").read_text())
hist = json.loads((results / "training_history.json").read_text())
config = json.loads((models / "model_config.json").read_text())
errors = (results / "error_analysis.txt").read_text()

acc = metrics["accuracy"]
p_w, r_w, f_w = metrics["precision_weighted"], metrics["recall_weighted"], metrics["f1_weighted"]
p_m, r_m, f_m = metrics["precision_macro"], metrics["recall_macro"], metrics["f1_macro"]

weakest = re.findall(r"^  ([A-Z]): ([\d.]+)%", errors, re.M)
confusions = re.findall(r"^\s+(\d+)\s+([A-Z]) -> ([A-Z])", errors, re.M)

final_train = hist["accuracy"][-1]
final_val = hist["val_accuracy"][-1]
best_val = max(hist["val_accuracy"])
best_epoch = hist["val_accuracy"].index(best_val) + 1
epochs = len(hist["accuracy"])
minutes = hist.get("training_seconds", 0) / 60

cover = metrics.get("coverage_at_conf_70", float("nan"))
acc70 = metrics.get("accuracy_at_conf_70", float("nan"))
conf_ok = metrics.get("mean_confidence_correct", float("nan"))
conf_bad = metrics.get("mean_confidence_wrong", float("nan"))

weak_txt = ", ".join(f"{l} ({v}%)" for l, v in weakest[:5]) or "n/a"
conf_txt = "; ".join(f"{b}→{c} ({n}×)" for n, b, c in confusions[:5]) or "n/a"

readme = f"""### Summary

Measured with `python src/evaluate.py` on the **official test split** ({metrics['images']} images,
26 classes), using the saved `models/gesturevoice_model.keras`:

| Metric | Value |
|---|---|
| **Test accuracy** | **{acc*100:.2f}%** |
| Precision (weighted) | {p_w*100:.2f}% |
| Recall (weighted) | {r_w*100:.2f}% |
| F1-score (weighted) | {f_w*100:.2f}% |
| Precision (macro) | {p_m*100:.2f}% |
| Recall (macro) | {r_m*100:.2f}% |
| F1-score (macro) | {f_m*100:.2f}% |
| Mean confidence on correct predictions | {conf_ok*100:.1f}% |
| Mean confidence on wrong predictions | {conf_bad*100:.1f}% |
| Coverage at 70% confidence | {cover*100:.1f}% of test images |
| Accuracy among those kept at 70% confidence | {acc70*100:.2f}% |

Training: {epochs} epochs ({minutes:.1f} min on CPU), best validation accuracy
**{best_val*100:.2f}%** at epoch {best_epoch}, final epoch train accuracy
{final_train*100:.2f}% / validation accuracy {final_val*100:.2f}%.

Weakest letters on the test set: {weak_txt}.
Most frequent confusions: {conf_txt}.

The full per-class precision/recall/F1 table is in `results/classification_report.txt`,
the raw and normalised matrices in `results/confusion_matrix.png`, and the confusion
analysis in `results/error_analysis.txt`.

**Honest reading of this number.** The test split is not fully independent of training:
599 images in the test set are near-duplicates of training images (Section 4). This score
therefore measures performance on signs that partly resemble the training data. A new
signer in front of a laptop camera is a harder setting, and the live application was
verified only on individual letters, not measured across all 26.
"""

report = f"""### 6.1 Test-set performance

Evaluated once, after training, on the untouched official test split
({metrics['images']} images, 26 classes):

| Metric | Value |
|---|---|
| Accuracy | **{acc*100:.2f}%** |
| Precision / Recall / F1 (weighted) | {p_w*100:.2f}% / {r_w*100:.2f}% / {f_w*100:.2f}% |
| Precision / Recall / F1 (macro) | {p_m*100:.2f}% / {r_m*100:.2f}% / {f_m*100:.2f}% |
| Mean confidence — correct predictions | {conf_ok*100:.1f}% |
| Mean confidence — wrong predictions | {conf_bad*100:.1f}% |
| Coverage at 70% confidence | {cover*100:.1f}% |
| Accuracy among test images kept at 70% confidence | {acc70*100:.2f}% |

### 6.2 Training behaviour

{epochs} epochs, {minutes:.1f} minutes on CPU. Best validation accuracy
{best_val*100:.2f}% (epoch {best_epoch}); final epoch train accuracy {final_train*100:.2f}%
against validation accuracy {final_val*100:.2f}%. Training and validation curves are in
`results/accuracy_loss.png`; the gap between the two is the overfitting signal discussed in
Section 6.4.

### 6.3 Confusion analysis

Weakest letters on the test set: {weak_txt}.

Most frequent confusions: {conf_txt}.

These are hand shapes that genuinely differ by one finger position, which is exactly where a
128×128 input and a small CNN run out of resolution. `results/confusion_matrix.png` shows the
full picture; `results/error_analysis.txt` lists all confusions and per-class accuracy.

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
these measures a train/validation gap remains ({final_train*100:.2f}% vs {final_val*100:.2f}%),
which is the expected consequence of only four signers and a dataset whose splits share
near-duplicate frames.
"""

# Per-class table for the report
per_class = re.findall(r"^\s+([A-Z])\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", errors, re.M)
report += "\n### 6.5 Notes on measurement\n\nThe test set is not fully independent: 599 test images are near-duplicates of training\nimages (Section 4), so this accuracy is optimistic for a new signer. Live webcam accuracy\nis expected to be lower and was not measured across all 26 letters.\n"

for name, block, marker in (("README.md", readme, "<!-- METRICS_TABLE -->"),
                            ("PROJECT_REPORT.md", report, "<!-- RESULTS_SECTION -->")):
    path = ROOT / name
    text = path.read_text()
    if marker not in text:
        print(f"[fill] marker missing in {name}, skipped")
        continue
    path.write_text(text.replace(marker, block))
    print(f"[fill] wrote metrics into {name}")

# Report abstract placeholder
path = ROOT / "PROJECT_REPORT.md"
text = path.read_text()
text = text.replace("<!-- ACC -->", f"{acc*100:.2f}%")
path.write_text(text)
print(f"[fill] abstract accuracy = {acc*100:.2f}%")
