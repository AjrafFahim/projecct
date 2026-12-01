"""Per-finding metrics and validation-only threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .data import FINDINGS


def tune_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Select each class threshold by validation-set F1; test labels are never used."""
    thresholds = {}
    for index, finding in enumerate(FINDINGS):
        labels = y_true[:, index].astype(int)
        if np.unique(labels).size < 2:
            thresholds[finding] = 0.5
            continue
        candidates = np.linspace(0.05, 0.95, 91)
        scores = [f1_score(labels, probabilities[:, index] >= t, zero_division=0) for t in candidates]
        thresholds[finding] = float(candidates[int(np.argmax(scores))])
    return thresholds


def evaluate_probabilities(y_true: np.ndarray, probabilities: np.ndarray,
                           thresholds: dict[str, float]) -> dict:
    output = {"per_finding": {}}
    aucs, aps, precisions, recalls, f1s = [], [], [], [], []
    for index, finding in enumerate(FINDINGS):
        truth = y_true[:, index].astype(int)
        pred_score = probabilities[:, index]
        pred = (pred_score >= thresholds[finding]).astype(int)
        has_both = len(np.unique(truth)) == 2
        auc = float(roc_auc_score(truth, pred_score)) if has_both else None
        ap = float(average_precision_score(truth, pred_score)) if truth.sum() > 0 else None
        brier = float(brier_score_loss(truth, pred_score))
        ece = expected_calibration_error(truth, pred_score)
        if auc is not None:
            aucs.append(auc)
        if ap is not None:
            aps.append(ap)
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel().tolist()
        output["per_finding"][finding] = {
            "threshold": float(thresholds[finding]),
            "positive_count": int(truth.sum()),
            "negative_count": int(len(truth) - truth.sum()),
            "auroc": auc,
            "auprc": ap,
            "brier_score": brier,
            "expected_calibration_error_10_bins": ece,
            "sensitivity": float(recall_score(truth, pred, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if tn + fp else None,
            "precision": float(precision_score(truth, pred, zero_division=0)),
            "recall": float(recall_score(truth, pred, zero_division=0)),
            "f1": float(f1_score(truth, pred, zero_division=0)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        precisions.append(precision_score(truth, pred, zero_division=0))
        recalls.append(recall_score(truth, pred, zero_division=0))
        f1s.append(f1_score(truth, pred, zero_division=0))
    output["macro_auroc"] = float(np.mean(aucs)) if aucs else None
    output["macro_auprc"] = float(np.mean(aps)) if aps else None
    predicted = (probabilities >= np.array([thresholds[k] for k in FINDINGS])).astype(int)
    output["macro_precision"] = float(np.mean(precisions)) if precisions else None
    output["macro_recall"] = float(np.mean(recalls)) if recalls else None
    output["macro_f1"] = float(np.mean(f1s)) if f1s else None
    output["micro_precision"] = float(precision_score(y_true.reshape(-1), predicted.reshape(-1), zero_division=0))
    output["micro_recall"] = float(recall_score(y_true.reshape(-1), predicted.reshape(-1), zero_division=0))
    output["micro_f1"] = float(f1_score(y_true.reshape(-1), predicted.reshape(-1), zero_division=0))
    return output


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    """Compute a simple fixed-bin ECE; interpret cautiously under label noise."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (probabilities >= lower) & (probabilities < upper if upper < 1 else probabilities <= upper)
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(float(probabilities[in_bin].mean()) - float(y_true[in_bin].mean()))
    return ece


def patient_bootstrap_auroc(y_true: np.ndarray, probabilities: np.ndarray,
                            patient_ids: np.ndarray, replicates: int = 100,
                            seed: int = 42) -> dict[str, dict[str, float | int | None]]:
    """Percentile 95% intervals resampling whole patients, not images."""
    unique_patients = np.unique(patient_ids)
    rng = np.random.default_rng(seed)
    by_patient = {patient: np.flatnonzero(patient_ids == patient) for patient in unique_patients}
    distributions = {name: [] for name in FINDINGS}
    if len(unique_patients) < 2:
        return {name: {"low_95": None, "high_95": None, "valid_replicates": 0} for name in FINDINGS}
    for _ in range(replicates):
        sampled = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        indices = np.concatenate([by_patient[patient] for patient in sampled])
        for index, name in enumerate(FINDINGS):
            labels = y_true[indices, index]
            if len(np.unique(labels)) == 2:
                distributions[name].append(float(roc_auc_score(labels, probabilities[indices, index])))
    result = {}
    for name, scores in distributions.items():
        result[name] = {
            "low_95": float(np.percentile(scores, 2.5)) if scores else None,
            "high_95": float(np.percentile(scores, 97.5)) if scores else None,
            "valid_replicates": len(scores),
        }
    return result

