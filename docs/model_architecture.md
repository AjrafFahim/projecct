# Research Model Architecture

## Target task

Predict five radiographic findings independently from one frontal chest X-ray:

1. Pneumothorax
2. Pleural Effusion
3. Cardiomegaly
4. Atelectasis
5. Pulmonary Edema

An image can have more than one positive finding. The model therefore produces five logits rather than a mutually exclusive softmax distribution. Apply sigmoid to obtain per-finding scores. Class decisions and thresholds are per finding and must be selected using validation data only.

## Proposed research workflow

```text
Public dataset(s) + label/metadata adapters
    → integrity and label validation
    → patient-group train/validation/test split
    → deterministic evaluation transforms / conservative train-only transforms
    → DenseNet121 baseline (then ResNet50 and EfficientNet-B0)
    → five-logit multi-label head + BCEWithLogitsLoss
    → validation-only threshold selection and per-finding metrics
    → held-out evaluation, calibration, plots, and patient-level uncertainty estimates
    → checkpoint-backed inference and optional per-finding Grad-CAM
    → Streamlit research interface
```

## Training and evaluation boundaries

- Split by patient identifier before fitting or threshold selection. Never allow a patient's images to cross train, validation, or test partitions.
- Keep uncertain and missing labels distinct. Each dataset adapter must declare how uncertain labels are handled; do not silently convert unknowns to negatives.
- Train only on the training partition. Use validation data for early stopping, checkpoint choice, and thresholds. Evaluate the selected pipeline once on the held-out test partition.
- Report per-finding AUROC, AUPRC, sensitivity, specificity, precision, recall, F1, confusion matrix, and calibration, with undefined metrics represented explicitly. Include macro/micro summaries where valid.
- Use patient-level bootstrap resampling for confidence intervals when the available patient count permits it.
- Treat Grad-CAM as an interpretability aid; a heatmap does not establish localization or causal reasoning.

## Application boundary

The proposed Streamlit interface belongs to the research workspace and must show: **“Research prototype only. Not validated for clinical diagnosis or medical decision-making.”** It reports per-finding probabilities and configured thresholds without presenting them as calibrated clinical confidence unless calibration has been evaluated.

The current React/FastAPI application remains a separate Keras binary prototype during the research increments. It must not display predictions from the five-finding model until an explicit integration updates its model loader, API schema, inference path, reports, and interface together.
