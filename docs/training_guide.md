# Training Guide

## Kaggle

Use `research/kaggle/pulmoai_nih_multilabel.ipynb`. Attach NIH ChestX-ray14 and the research bundle ZIP as notebook inputs, enable a GPU, then run the notebook from the top. The code checks metadata and image integrity, saves a privacy-conscious patient-group split record, runs a two-image forward/backward smoke test, trains DenseNet121, selects the best checkpoint using validation macro AUROC, tunes per-finding thresholds on validation data, and evaluates the held-out test set once.

The first run defaults to image size 320, batch size 8, 12 epochs, AdamW, `BCEWithLogitsLoss`, capped positive-class weights, mixed precision when running on CUDA, and early stopping. These are starting settings; reduce batch size or image size if Kaggle reports an out-of-memory error. Keep split seed and manifest fixed when comparing architectures.

Set `model_name` to `resnet50` or `efficientnet_b0` in the notebook's runtime config for a separate run. Do not compare models on different train/validation/test partitions.

## Outputs

Training writes to `pulmoai/<model_name>/` under Kaggle's writable working directory, plus an aggregate comparison table in `pulmoai/`:

- `split_manifest.csv` — metadata row numbers, labels, and split assignments; raw patient IDs, image filenames, and image paths are omitted.
- `dataset_summary.json` — actual image/patient/split/target counts and label caveats.
- `runtime_environment.json` and `runtime_config.yaml` — exact runtime versions and effective settings.
- `smoke_test.json` — input/output shape, finite loss, and backward-step status for a real training batch.
- `training_history.csv` — epoch losses, validation macro AUROC, and learning rate.
- `best_model.pt` and `last_checkpoint.pt` — selected and latest resumable checkpoints.
- `validation_thresholds.json` — per-finding F1 thresholds selected on validation predictions.
- `test_metrics.json` — held-out metrics using those validation thresholds.
- `heldout_predictions.npz`, plots, and per-class metrics for research reporting.

## Resume

From a Kaggle notebook cell, call `train(runtime_config, resume='/kaggle/working/pulmoai/last_checkpoint.pt')`. Kaggle working storage is temporary, so download the checkpoint or save it to a Kaggle output version before ending the session.

## Local setup

Use a separate environment for `research`; do not install PyTorch into `backend/.venv`. Install a CUDA wheel from the official PyTorch selector and then install the remaining packages from `research/requirements.txt`. Kaggle normally includes torch and torchvision; the notebook prints their exact runtime versions for the record.
