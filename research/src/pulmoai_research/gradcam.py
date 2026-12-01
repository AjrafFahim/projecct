"""Grad-CAM visualization for the selected finding in one image."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageOps

from .data import FINDINGS
from .transforms import build_transforms


def _target_layer(model, model_name: str):
    if model_name == "densenet121":
        return model.features.norm5
    if model_name == "resnet50":
        return model.layer4[-1]
    if model_name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Grad-CAM target is not configured for {model_name}")


def save_gradcam(model, model_name: str, image_path: str, finding: str,
                 output_path: str, device: torch.device, image_size: int = 320,
                 alpha: float = 0.38) -> str:
    if finding not in FINDINGS:
        raise ValueError(f"Select a finding from {FINDINGS}")
    original = Image.open(image_path).convert("RGB")
    _, eval_transform = build_transforms(image_size)
    tensor = eval_transform(original).unsqueeze(0).to(device)
    layer = _target_layer(model, model_name)
    captured = {}

    def capture(_module, _inputs, output):
        captured["activation"] = output
        output.retain_grad()

    handle = layer.register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        class_index = FINDINGS.index(finding)
        logits[0, class_index].backward()
        activation = captured["activation"]
        gradient = activation.grad
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(image_size, image_size), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().float().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
    finally:
        handle.remove()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colormaps
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    base = ImageOps.pad(original, (image_size, image_size), method=Image.Resampling.BILINEAR,
                        color=0, centering=(0.5, 0.5))
    overlay = Image.blend(base, Image.fromarray(heat), alpha=alpha)
    overlay.save(output_path)
    return output_path

