"""Single-image inference helpers for a trained research checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from .data import FINDINGS
from .models import create_model
from .transforms import build_transforms


def load_checkpoint(checkpoint_path: str | Path, device: str | None = None):
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = torch.load(checkpoint_path, map_location=device_obj, weights_only=False)
    model_name = payload.get("model_name", payload.get("config", {}).get("model_name", "densenet121"))
    findings = tuple(payload.get("findings") or payload.get("config", {}).get("findings") or FINDINGS)
    model = create_model(model_name, pretrained=False, num_labels=len(findings))
    model.load_state_dict(payload["model"])
    model.to(device_obj).eval()
    # Keep old five-output checkpoints correctly labeled after Pneumonia is added.
    model._pulmoai_findings = findings
    return model, device_obj, payload


def load_thresholds(path: str | Path) -> dict[str, float]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {finding: float(value) for finding, value in raw.items()}


@torch.inference_mode()
def predict_image(model, image_path: str | Path, device: torch.device,
                  image_size: int = 320, thresholds: dict[str, float] | None = None) -> dict:
    path = Path(image_path)
    try:
        with Image.open(path) as source:
            image = source.convert("L").convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unsupported or corrupted image: {path}") from exc
    _, eval_transform = build_transforms(image_size)
    tensor = eval_transform(image).unsqueeze(0).to(device)
    probabilities = torch.sigmoid(model(tensor))[0].float().cpu().numpy()
    findings = tuple(getattr(model, "_pulmoai_findings", FINDINGS))
    threshold_map = {name: 0.5 for name in findings}
    if thresholds:
        threshold_map.update({name: float(value) for name, value in thresholds.items() if name in threshold_map})
    return {
        "research_only": True,
        "findings": {
            name: {"probability": float(probabilities[i]),
                   "threshold": float(threshold_map[name]),
                   "predicted_positive": bool(probabilities[i] >= threshold_map[name])}
            for i, name in enumerate(findings)
        },
        "probability_caveat": "Scores are not clinical diagnostic confidence; calibration must be evaluated.",
    }
