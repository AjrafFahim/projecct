"""Configurable PyTorch training entry point for NIH ChestX-ray14."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import random
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from .data import (FINDINGS, ChestXrayDataset, label_summary, load_nih_manifest,
                   safe_split_manifest, split_by_patient, verify_images)
from .metrics import evaluate_probabilities, patient_bootstrap_auroc, tune_thresholds
from .models import create_model
from .transforms import build_transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _device(config: dict) -> torch.device:
    if config.get("device", "auto") == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _loader(frame: pd.DataFrame, transform, config: dict, shuffle: bool, device):
    dataset = ChestXrayDataset(frame, transform)
    return DataLoader(
        dataset, batch_size=int(config["batch_size"]), shuffle=shuffle,
        num_workers=int(config.get("num_workers", 2)), pin_memory=device.type == "cuda",
        persistent_workers=int(config.get("num_workers", 2)) > 0,
    )


def _epoch(model, loader, criterion, optimizer, device, scaler=None, amp=False):
    training = optimizer is not None
    model.train(training)
    total_loss, total = 0.0, 0
    probabilities, labels = [], []
    for images, targets, _ in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += float(loss.detach()) * len(images)
        total += len(images)
        probabilities.append(torch.sigmoid(logits.detach()).float().cpu().numpy())
        labels.append(targets.detach().cpu().numpy())
    y_true = np.concatenate(labels)
    y_prob = np.concatenate(probabilities)
    auc_list = []
    for i in range(y_true.shape[1]):
        if len(np.unique(y_true[:, i])) == 2:
            auc_list.append(roc_auc_score(y_true[:, i], y_prob[:, i]))
    return total_loss / max(total, 1), float(np.mean(auc_list)) if auc_list else float("nan"), y_true, y_prob


def smoke_test(config_path: str | Path, batch_size: int = 2) -> dict:
    """Exercise a real training-partition batch before starting a full run."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = _device(config)
    manifest = load_nih_manifest(config["data_root"], config.get("metadata_filename", "Data_Entry_2017.csv"))
    manifest = split_by_patient(
        manifest, seed=seed,
        train_fraction=float(config.get("train_fraction", 0.8)),
        validation_fraction=float(config.get("validation_fraction", 0.1)),
        test_fraction=float(config.get("test_fraction", 0.1)),
    )
    train_frame = manifest.loc[manifest["split"] == "train"].head(batch_size).copy()
    train_transform, _ = build_transforms(int(config.get("image_size", 320)))
    loader_config = {**config, "batch_size": min(batch_size, int(config.get("batch_size", batch_size))), "num_workers": 0}
    loader = _loader(train_frame, train_transform, loader_config, False, device)
    model = create_model(str(config.get("model_name", "densenet121")), pretrained=False,
                         num_labels=len(FINDINGS)).to(device).train()
    images, targets, _ = next(iter(loader))
    images, targets = images.to(device), targets.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 1e-4)))
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = nn.BCEWithLogitsLoss()(logits, targets)
    if tuple(logits.shape) != (len(images), len(FINDINGS)) or not torch.isfinite(loss):
        raise RuntimeError("Smoke test failed: invalid model output shape or non-finite loss")
    loss.backward()
    optimizer.step()
    result = {"passed": True, "batch_size": len(images), "input_shape": list(images.shape),
              "output_shape": list(logits.shape), "finite_loss": True, "backward_step": True,
              "device": str(device), "pretrained_weights": False}
    smoke_output = Path(config["output_dir"])
    smoke_output.mkdir(parents=True, exist_ok=True)
    (smoke_output / "smoke_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model, optimizer, logits, loss, images, targets
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(json.dumps(result))
    return result


def _atomic_torch_save(payload: dict, path: Path):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def train(config_path: str | Path, resume: str | None = None) -> Path:
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    set_seed(int(config.get("seed", 42)))
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = _device(config)
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "logical_cpus": os.cpu_count(), "torch": torch.__version__,
        "torchvision": importlib.metadata.version("torchvision"), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": importlib.metadata.version("scikit-learn"),
        "device": str(device), "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": int(config.get("seed", 42)),
    }
    (out / "runtime_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    (out / "runtime_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    manifest = load_nih_manifest(config["data_root"], config.get("metadata_filename", "Data_Entry_2017.csv"))
    manifest = split_by_patient(
        manifest, seed=int(config.get("seed", 42)),
        train_fraction=float(config.get("train_fraction", 0.8)),
        validation_fraction=float(config.get("validation_fraction", 0.1)),
        test_fraction=float(config.get("test_fraction", 0.1)),
    )
    if config.get("verify_all_images", False):
        bad = verify_images(manifest["image_path"].tolist())
        if bad:
            raise ValueError(f"Found {len(bad)} unreadable image(s); resolve them before training")
    # Reusable split record contains no raw patient IDs, image names, or paths.
    safe_split_manifest(manifest).to_csv(out / "split_manifest.csv", index=False)
    (out / "dataset_summary.json").write_text(json.dumps({
        "patients": int(manifest["Patient ID"].nunique()),
        "images": int(len(manifest)),
        "split_images": {k: int(v) for k, v in manifest["split"].value_counts().to_dict().items()},
        "target_positive_labels": label_summary(manifest),
        "ignored_non_target_labels": manifest.attrs.get("ignored_non_target_labels", []),
        "label_source": manifest.attrs.get("label_source"),
        "label_caveat": "NIH labels are report-mined and are not adjudicated clinical negatives.",
    }, indent=2), encoding="utf-8")

    train_frame = manifest[manifest.split == "train"].copy()
    validation_frame = manifest[manifest.split == "validation"].copy()
    test_frame = manifest[manifest.split == "test"].copy()
    train_transform, eval_transform = build_transforms(int(config.get("image_size", 320)))
    train_loader = _loader(train_frame, train_transform, config, True, device)
    validation_loader = _loader(validation_frame, eval_transform, config, False, device)
    test_loader = _loader(test_frame, eval_transform, config, False, device)

    model_name = str(config.get("model_name", "densenet121"))
    model = create_model(model_name, pretrained=bool(config.get("pretrained", True)), num_labels=len(FINDINGS)).to(device)
    labels = train_frame.loc[:, list(FINDINGS)].to_numpy(dtype=np.float32)
    positives = labels.sum(axis=0)
    negatives = len(labels) - positives
    pos_weight = np.divide(negatives, positives, out=np.ones_like(positives), where=positives > 0)
    pos_weight = np.clip(pos_weight, 1.0, float(config.get("max_pos_weight", 20.0)))
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
        if config.get("class_weighted_loss", True) else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 1e-4)),
                                  weight_decay=float(config.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=2)
    use_amp = device.type == "cuda" and bool(config.get("use_amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best_auc, bad_epochs = 0, -np.inf, 0
    best_checkpoint = out / "best_model.pt"
    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        saved_findings = tuple(state.get("findings", ()))
        if saved_findings and saved_findings != FINDINGS:
            raise ValueError(
                f"Checkpoint labels {saved_findings} do not match current labels {FINDINGS}; "
                "a model with a new output class must be trained from scratch."
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_epoch, best_auc = int(state["epoch"]) + 1, float(state["best_macro_auroc"])
        bad_epochs = int(state.get("bad_epochs", 0))
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])
        if state.get("numpy_rng_state") is not None:
            np.random.set_state(state["numpy_rng_state"])
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])

    history_path = out / "training_history.csv"
    history = pd.read_csv(history_path).to_dict("records") if resume and history_path.exists() else []
    patience = int(config.get("patience", 4))
    for epoch in range(start_epoch, int(config.get("epochs", 12))):
        train_loss, _, _, _ = _epoch(model, train_loader, criterion, optimizer, device, scaler, use_amp)
        val_loss, val_auc, _, _ = _epoch(model, validation_loader, criterion, None, device, None, use_amp)
        if not np.isfinite(val_auc):
            raise ValueError("Validation split has no class with both positive and negative examples; inspect split manifest.")
        scheduler.step(val_auc)
        record = {"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": val_loss,
                  "validation_macro_auroc": val_auc, "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(record)
        pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
        improved = val_auc > best_auc
        next_best = val_auc if improved else best_auc
        next_bad_epochs = 0 if improved else bad_epochs + 1
        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                   "best_macro_auroc": next_best, "bad_epochs": next_bad_epochs,
                   "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
                   "torch_rng_state": torch.get_rng_state(),
                   "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                   "model_name": model_name, "findings": list(FINDINGS), "config": config}
        _atomic_torch_save(payload, out / "last_checkpoint.pt")
        print(json.dumps(record))
        if improved:
            best_auc, bad_epochs = val_auc, 0
            _atomic_torch_save(payload, best_checkpoint)
        else:
            best_auc, bad_epochs = next_best, next_bad_epochs
        if bad_epochs >= patience:
            print(f"Early stopping after {bad_epochs} non-improving validation epochs.")
            break

    chosen = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(chosen["model"])
    _, _, val_y, val_prob = _epoch(model, validation_loader, criterion, None, device, None, use_amp)
    thresholds = tune_thresholds(val_y, val_prob)
    _, _, test_y, test_prob = _epoch(model, test_loader, criterion, None, device, None, use_amp)
    test_metrics = evaluate_probabilities(test_y, test_prob, thresholds)
    test_metrics["model_name"] = model_name
    test_metrics["patient_bootstrap_auroc_95ci"] = patient_bootstrap_auroc(
        test_y, test_prob, test_frame["Patient ID"].to_numpy(),
        replicates=int(config.get("bootstrap_replicates", 100)),
        seed=int(config.get("seed", 42)),
    )
    np.savez_compressed(out / "heldout_predictions.npz", labels=test_y, probabilities=test_prob)
    (out / "validation_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2, allow_nan=False), encoding="utf-8")
    from .reporting import create_run_report
    create_run_report(out)
    print(f"Saved selected checkpoint: {best_checkpoint}")
    print("Test metrics were computed once using thresholds selected on validation data.")
    return best_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/nih_chestxray14.yaml")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    train(args.config, args.resume)


if __name__ == "__main__":
    main()

