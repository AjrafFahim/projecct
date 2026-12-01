"""Generate plots and compact comparison tables from saved research runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .data import FINDINGS


def create_run_report(output_dir: str | Path) -> None:
    out = Path(output_dir)
    metrics = json.loads((out / "test_metrics.json").read_text(encoding="utf-8"))
    predictions = np.load(out / "heldout_predictions.npz")
    y_true, probabilities = predictions["labels"], predictions["probabilities"]

    history_path = out / "training_history.csv"
    if history_path.exists():
        history = pd.read_csv(history_path)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(history["epoch"], history["train_loss"], label="train")
        ax.plot(history["epoch"], history["validation_loss"], label="validation")
        ax.set(xlabel="Epoch", ylabel="BCE loss", title="Training history")
        ax.legend(); fig.tight_layout(); fig.savefig(out / "loss_curves.png", dpi=150); plt.close(fig)

    for index, finding in enumerate(FINDINGS):
        truth, score = y_true[:, index].astype(int), probabilities[:, index]
        if len(np.unique(truth)) == 2:
            fpr, tpr, _ = roc_curve(truth, score)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(fpr, tpr); ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
            ax.set(xlabel="False positive rate", ylabel="Sensitivity", title=f"ROC: {finding}")
            fig.tight_layout(); fig.savefig(out / f"roc_{index}.png", dpi=140); plt.close(fig)
        if truth.sum() > 0:
            precision, recall, _ = precision_recall_curve(truth, score)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(recall, precision)
            ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall: {finding}")
            fig.tight_layout(); fig.savefig(out / f"pr_{index}.png", dpi=140); plt.close(fig)

        if truth.sum() > 0 and truth.sum() < len(truth):
            observed, predicted_probability = calibration_curve(truth, score, n_bins=10, strategy="uniform")
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(predicted_probability, observed, marker="o")
            ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
            ax.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction",
                   title=f"Calibration: {finding}")
            fig.tight_layout(); fig.savefig(out / f"calibration_{index}.png", dpi=140); plt.close(fig)

        threshold = metrics["per_finding"][finding]["threshold"]
        counts = metrics["per_finding"][finding]["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4, 4))
        matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
        ax.imshow(matrix, cmap="Blues")
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, str(value), ha="center", va="center")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["negative", "positive"],
               yticklabels=["negative", "positive"], xlabel="Predicted", ylabel="Label",
               title=f"Confusion matrix: {finding}")
        fig.tight_layout(); fig.savefig(out / f"confusion_{index}.png", dpi=140); plt.close(fig)

    summary = [{"model_name": metrics.get("model_name", out.name), "finding": finding, **values}
               for finding, values in metrics["per_finding"].items()]
    pd.DataFrame(summary).to_csv(out / "per_class_metrics.csv", index=False)


def compare_runs(root: str | Path) -> Path:
    """Aggregate real per-finding held-out metrics from completed experiment folders."""
    root = Path(root)
    rows = []
    for metrics_path in root.rglob("test_metrics.json"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for finding, values in metrics.get("per_finding", {}).items():
            rows.append({"model_name": metrics.get("model_name", metrics_path.parent.name),
                         "finding": finding, "auroc": values.get("auroc"),
                         "auprc": values.get("auprc"), "f1": values.get("f1"),
                         "sensitivity": values.get("sensitivity"),
                         "specificity": values.get("specificity"),
                         "brier_score": values.get("brier_score"),
                         "ece_10_bins": values.get("expected_calibration_error_10_bins")})
    result = root / "model_comparison.csv"
    if rows:
        pd.DataFrame(rows).to_csv(result, index=False)
    return result
