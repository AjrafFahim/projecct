# Evaluation Protocol

1. Split by patient ID before training. Ensure no patient ID occurs in more than one partition. The exported split manifest records metadata row numbers, not raw patient IDs or image paths.
2. Train and choose the checkpoint using training and validation partitions only.
3. Select one threshold per finding on validation data. The current baseline uses validation F1 as a transparent starting rule; later experiments may compare a predeclared sensitivity target.
4. Apply the selected thresholds once to the held-out test partition. Do not tune using test results.
5. Report AUROC, AUPRC, sensitivity, specificity, precision, recall, F1, Brier score, expected calibration error, and confusion counts per finding, plus macro/micro summaries where defined. State the positive and negative count for each class.
6. Represent undefined AUROC/AUPRC as unavailable when a split has insufficient class variation. Do not fabricate values or silently omit the issue.
7. Evaluate calibration separately before describing outputs as calibrated probabilities. A probability score is not a clinical diagnosis.
8. For generalization claims, evaluate on an independent dataset under compatible label definitions. NIH-only testing is not external validation.
9. Add 95% percentile intervals by resampling patients (not images) where feasible. The baseline uses 100 patient-level bootstrap replicates by default; increase this for final research reporting.
10. Treat Grad-CAM maps as explanatory visual aids; they do not prove anatomical localization or causal reasoning.

The training implementation writes thresholded per-class metrics, calibration measures, patient-level bootstrap AUROC intervals, ROC/PR plots, confusion matrices, and training curves. Independent external validation remains a separate research requirement.
