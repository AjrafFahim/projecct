# PulmoAI Research Workspace

This directory contains the Kaggle-ready PyTorch multi-label research system. The updated six-finding experiment predicts pneumothorax, pleural effusion, cardiomegaly, atelectasis, pulmonary edema, and pneumonia. It is kept separate from the existing TensorFlow/Keras web backend and is for research only.

## Planned layout

```text
research/
  configs/                  # Versioned experiment and preprocessing settings
  kaggle/                   # Kaggle notebook and copy-paste training cell
  src/pulmoai_research/     # Data adapter, models, training, evaluation, inference
  tests/                    # Data, split, model, metrics, and transform checks
  app/                      # Streamlit research interface
```

No dataset is bundled. NIH ChestX-ray14 includes a `Pneumonia` label in its `Data_Entry_2017.csv` `Finding Labels` field; the label is report-mined and noisy, not an independently adjudicated clinical diagnosis. The six-output model must be trained from scratch with the updated code. Do not resume the old five-output checkpoint. The old five-finding Version 4 outputs remain a separate experiment.

See `../docs/dataset_setup.md`, `../docs/training_guide.md`, and `../docs/evaluation_protocol.md` for data, Kaggle, split, and metric details. Outputs include checkpoints, the patient-level split manifest, per-finding metrics, thresholds, plots, and a model comparison CSV.

## Kaggle run

1. Add NIH ChestX-ray14 as a Kaggle input after reviewing its terms.
2. Upload `pulmoai_research_bundle_pneumonia.zip` as a private Kaggle dataset and add it as a second notebook input.
3. Enable a GPU and notebook internet for the pretrained ImageNet backbone.
4. Run `kaggle/train_pneumonia_six_findings.py` in a fresh Kaggle version; it creates a new six-output model without loading the old five-output checkpoint.

## Local research interface

With the research dependencies installed, set `PYTHONPATH=src` from this directory, then run `streamlit run app/streamlit_app.py`. The interface is for research only and is not a clinical diagnostic product.
