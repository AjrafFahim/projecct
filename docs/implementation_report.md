# PulmoAI Research Implementation Report

## Increment 1: Repository, environment, and architecture

**Status:** completed as an environment and design increment. No dataset was downloaded, no model was trained, and no benchmark results were generated.

## Repository audit

- The existing project is a React/Vite/Tailwind frontend with a FastAPI backend.
- The backend currently loads a user-supplied TensorFlow/Keras binary classifier and expects `NORMAL` / `PNEUMONIA` outputs.
- `backend/models/` contains only `.gitkeep`; there is no supplied model to inspect or use.
- The project folder does not currently have Git repository metadata.
- Existing files and prediction code were left unchanged.

## Environment audit

| Item | Observed |
| --- | --- |
| Operating system | Windows 11, x64 |
| System Python | 3.14.7 (`C:\Python314\python.exe`) |
| Backend virtual environment | Python 3.14.7, isolated from system packages |
| CPU | Intel x64, 20 logical processors |
| System RAM | 31.61 GiB total; 18.20 GiB available during inspection |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory | 8,188 MiB total; 7,957 MiB free during inspection |
| NVIDIA driver | 566.07; `nvidia-smi` reports CUDA 12.7 support |

The existing backend environment has TensorFlow 2.21.0, NumPy 2.4.6, and Pillow 12.3.0. It does not have PyTorch, torchvision, scikit-learn, pandas, or Streamlit. The system Python has pandas 3.1.0 and NumPy 2.5.4 but not the PyTorch research stack. The research stack should therefore use its own isolated virtual environment.

Created an isolated `research/.venv` for local verification with Python 3.14.7, CPU-only PyTorch 2.14.0, torchvision 0.29.0, NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, Pillow 12.3.0, and Streamlit 1.66.1. The local environment intentionally uses CPU PyTorch for tests; it does not validate CUDA training. Kaggle's actual package versions and GPU are recorded by the training run.

The NVIDIA driver and GPU are visible to `nvidia-smi`. PyTorch is not installed in either inspected environment, so CUDA availability through `torch.cuda.is_available()` has **not** been verified. Verify it after installing the selected CUDA-enabled PyTorch wheel. The existing driver's reported CUDA level is 12.7; select a PyTorch CUDA 12.6 wheel initially and verify it locally before training.

The current PyTorch 2.14 release supports Python 3.14 and provides CUDA 12.6 wheels; its release notes identify torchvision 0.29 as ABI-compatible. This is a better initial match for the installed driver than the newer CUDA 13.2 default wheel. Recheck the official install selector when creating the environment, since wheel availability changes over time.

## Training configuration selected for the observed hardware

- Start with **DenseNet121** and ImageNet pretrained weights as the single-model validation baseline.
- Begin with 320 x 320 inputs, batch size 8, mixed precision, and at most 2 data-loader workers. The initial smoke run must confirm memory use; reduce to 256 x 256 or batch size 4 if necessary.
- Keep CPU support available for data checks and inference; use the GPU only after the PyTorch CUDA check succeeds.
- Compare ResNet50 and EfficientNet-B0 only after the baseline data and training path is validated.
- Use five independent logits with `BCEWithLogitsLoss`; this preserves the multi-label objective and permits simultaneous findings.

These are starting settings, not measured performance claims. No training or image processing has run.

## Architecture decision

Keep the existing web application intact while developing the new PyTorch research system in a separate `research/` workspace and environment. The research workspace will own dataset adapters, patient-group splits, training, evaluation, checkpoints, explainability, and reproducibility records. A lightweight Streamlit research interface can consume the research inference module. Any later integration with the existing React/FastAPI app should be a deliberate follow-up, because its current Keras prediction contract is binary and incompatible with the requested five-finding output.

## Kaggle model implementation and data limits

The new research code uses NIH ChestX-ray14 layout and target mappings. NIH is a practical Kaggle baseline because its metadata includes all five findings and patient IDs. Its labels are report-mined, not individually confirmed clinical negatives. The Kaggle user must review and accept the dataset source terms before attaching it; this project did not download the data. Dataset counts are calculated from the attached data at runtime.

Added a configurable PyTorch training path with DenseNet121 baseline and ResNet50/EfficientNet-B0 options, conservative augmentation, a patient-group split, BCEWithLogitsLoss, capped class weights, mixed precision on CUDA, early stopping, best/latest checkpoints, resume state, validation-only threshold selection, held-out metrics, patient-level bootstrap AUROC intervals, Grad-CAM, and a research-only Streamlit interface. The Kaggle notebook discovers the attached dataset and writes outputs under `/kaggle/working/pulmoai`.

No full training run has occurred. PyTorch is not installed in the inspected local environments, and Kaggle data/runtime are not available from this workspace. No trained weights, benchmark results, or performance claims are included. The implementation remains research-only and has not been externally validated.

## Increment 1 validation

- Confirmed the project path and inspected the README, backend requirements, model loader, prediction path, model directory, virtual environment, and source tree.
- Read CPU/RAM information with the local operating system and GPU/driver information with `nvidia-smi`.
- Confirmed no supplied binary model weights or chest X-ray dataset files are present.
- The Kaggle notebook JSON parses, and all research source, app, and test files pass Python syntax compilation.
- Research unit suite: **13 passed** on the isolated CPU environment. Coverage includes five-output model heads for all three architectures, BCE loss finiteness, checkpoint loading, metadata mapping, reproducible patient splits, export privacy, corrupt image rejection, metrics, and deterministic evaluation transforms.
- No full dataset smoke training was run because no dataset was downloaded or supplied. CUDA training, pretrained-weight retrieval, and Kaggle runtime behavior remain to be verified by the user in Kaggle.
