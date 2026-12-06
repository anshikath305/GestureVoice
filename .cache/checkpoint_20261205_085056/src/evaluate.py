"""Evaluate the trained GestureVoice model on the untouched test split.

Run from the project root:

    python src/evaluate.py                 # test split
    python src/evaluate.py --split val     # validation split

Outputs (all in results/):
    metrics.json               accuracy, precision, recall, F1 (weighted + macro)
    classification_report.txt  per-class precision/recall/F1/support
    accuracy_loss.png          training vs validation accuracy and loss curves
    confusion_matrix.png       raw and normalised confusion matrices
    per_class_accuracy.png     accuracy per letter
    error_analysis.txt         most confused letter pairs

The test images are read from the original JPEGs (not the training cache) and
are never used for training or checkpoint selection.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "mpl"))

import numpy as np

from inference import GesturePredictor
from preprocessing import (
    CLASS_NAMES,
    DATASET_DIR,
    IMG_SIZE,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    RESULTS_DIR,
    list_class_images,
)


def load_test_split(split: str):
    """Read *original* images for evaluation (no cached/augmented copies)."""
    split_dir = DATASET_DIR / split
    if not split_dir.is_dir():
        raise SystemExit(f"missing split directory: {split_dir}")
    x = np.empty((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    images, labels = [], []
    import cv2

    for idx, letter in enumerate(CLASS_NAMES):
        class_dir = split_dir / letter
        files = list_class_images(class_dir)
        for path in files:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[eval] skipping unreadable file {path}")
                continue
            rgb = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE),
                                          interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            images.append(rgb)
            labels.append(idx)
        print(f"[eval] {split}/{letter}: {len(files)} images")
    x = np.asarray(images, dtype=np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    return x, y


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    predictor = GesturePredictor(MODEL_PATH)
    print(f"[eval] loaded model {MODEL_PATH}")
    x, y_true = load_test_split(args.split)
    print(f"[eval] {args.split}: {len(x)} images, {len(np.unique(y_true))} classes present")

    # Same normalisation as training/inference: uint8 RGB -> float32 / 255
    x_float = x.astype(np.float32) / 255.0
    probs = predictor.model.predict(x_float, batch_size=args.batch_size, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    confidences = probs[np.arange(len(probs)), y_pred]

    accuracy = float(accuracy_score(y_true, y_pred))
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted",
                                                       zero_division=0)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro",
                                                       zero_division=0)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4,
                                   zero_division=0)

    metrics = {
        "split": args.split,
        "images": int(len(x)),
        "classes": len(CLASS_NAMES),
        "accuracy": accuracy,
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f_w),
        "precision_macro": float(p_m),
        "recall_macro": float(r_m),
        "f1_macro": float(f_m),
        "mean_confidence": float(np.mean(confidences)),
    }
    if args.split == "test":
        # Useful for the live app: what confidence threshold separates right from wrong.
        correct = y_pred == y_true
        metrics["mean_confidence_correct"] = float(np.mean(confidences[correct])) if correct.any() else 0.0
        metrics["mean_confidence_wrong"] = float(np.mean(confidences[~correct])) if (~correct).any() else 0.0
        for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
            kept = confidences >= thr
            metrics[f"coverage_at_conf_{int(thr*100)}"] = float(kept.mean())
            metrics[f"accuracy_at_conf_{int(thr*100)}"] = (
                float(accuracy_score(y_true[kept], y_pred[kept])) if kept.any() else 0.0
            )
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS_DIR / "classification_report.txt").write_text(
        f"GestureVoice classification report ({args.split} split, {len(x)} images)\n"
        f"{'=' * 72}\n\n{report}\n"
        f"Overall accuracy: {accuracy:.4f}\n"
        f"Weighted precision/recall/F1: {p_w:.4f} / {r_w:.4f} / {f_w:.4f}\n"
        f"Macro    precision/recall/F1: {p_m:.4f} / {r_m:.4f} / {f_m:.4f}\n"
    )
    print(report)
    print(f"[eval] accuracy = {accuracy:.4f}")

    plot_training_curves(plt)
    plot_confusion(plt, y_true, y_pred, confusion_matrix, accuracy)
    plot_per_class(plt, y_true, y_pred, classification_report, accuracy_score)
    write_error_analysis(y_true, y_pred, confidences, accuracy)

    print(f"[eval] results written to {RESULTS_DIR}")
    return 0


def plot_training_curves(plt) -> None:
    history_path = RESULTS_DIR / "training_history.json"
    if not history_path.exists():
        print("[eval] no training_history.json, skipping curves")
        return
    hist = json.loads(history_path.read_text())
    epochs = range(1, len(hist.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, hist["accuracy"], "o-", label="train accuracy", markersize=3)
    axes[0].plot(epochs, hist["val_accuracy"], "s-", label="validation accuracy", markersize=3)
    axes[0].set_title("GestureVoice — accuracy")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, hist["loss"], "o-", label="train loss", markersize=3)
    axes[1].plot(epochs, hist["val_loss"], "s-", label="validation loss", markersize=3)
    axes[1].set_title("GestureVoice — loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("categorical cross-entropy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "accuracy_loss.png", dpi=150)
    plt.close(fig)
    print(f"[eval] wrote {RESULTS_DIR / 'accuracy_loss.png'}")


def plot_confusion(plt, y_true, y_pred, confusion_matrix, accuracy: float) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8.5))
    for ax, matrix, title, fmt in (
        (axes[0], cm, "Confusion matrix (counts)", "d"),
        (axes[1], cm_norm, "Confusion matrix (row-normalised)", ".2f"),
    ):
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_title(f"{title} — test accuracy {accuracy*100:.2f}%")
        ax.set_xlabel("predicted letter")
        ax.set_ylabel("true letter")
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, fontsize=7)
        ax.set_yticklabels(CLASS_NAMES, fontsize=7)
        threshold = matrix.max() * 0.5
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                if fmt == "d" and value == 0:
                    continue
                ax.text(j, i, format(value, fmt), ha="center", va="center", fontsize=5.5,
                        color="white" if value > threshold else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"[eval] wrote {RESULTS_DIR / 'confusion_matrix.png'}")


def plot_per_class(plt, y_true, y_pred, classification_report, accuracy_score) -> None:
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    bars = ax.bar(CLASS_NAMES, per_class * 100, color="#2b7a78")
    ax.set_ylim(0, 105)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("GestureVoice — per-letter test accuracy")
    ax.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, per_class):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 100 + 1.5, f"{value*100:.0f}",
                ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "per_class_accuracy.png", dpi=150)
    plt.close(fig)
    print(f"[eval] wrote {RESULTS_DIR / 'per_class_accuracy.png'}")


def write_error_analysis(y_true, y_pred, confidences, accuracy: float) -> None:
    n = len(CLASS_NAMES)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class_acc = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)

    pairs = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], CLASS_NAMES[i], CLASS_NAMES[j]))
    pairs.sort(reverse=True)

    worst = np.argsort(per_class_acc)[:6]
    lines = [
        f"GestureVoice error analysis — test split, overall accuracy {accuracy*100:.2f}%",
        "=" * 72,
        "",
        "Weakest letters (true -> accuracy):",
    ]
    for i in worst:
        lines.append(f"  {CLASS_NAMES[i]}: {per_class_acc[i]*100:.2f}% "
                     f"({cm[i].sum() - cm[i, i]} of {cm[i].sum()} misclassified)")
    lines += ["", "Most frequent confusions (count, true letter -> predicted letter):"]
    for count, true_letter, pred_letter in pairs[:15]:
        lines.append(f"  {count:4d}  {true_letter} -> {pred_letter}")

    wrong = y_pred != y_true
    if wrong.any():
        lines += [
            "",
            f"Mean confidence on correct predictions: {confidences[~wrong].mean():.4f}",
            f"Mean confidence on wrong predictions:   {confidences[wrong].mean():.4f}",
            "A confidence threshold above the wrong-prediction mean is a sensible "
            "cut-off for the live app.",
        ]
    (RESULTS_DIR / "error_analysis.txt").write_text("\n".join(lines) + "\n")
    print(f"[eval] wrote {RESULTS_DIR / 'error_analysis.txt'}")


if __name__ == "__main__":
    raise SystemExit(main())
