"""Load and inspect the exported six-finding Keras model."""
from dataclasses import dataclass
from typing import Any
import json
import tensorflow as tf
from .config import MODEL_PATH, MODEL_VERSION, FINDINGS, FINDINGS_PATH, THRESHOLDS, METRICS_PATH

@dataclass
class ModelState:
    model: Any = None
    error: str | None = None
    input_shape: list | None = None
    output_shape: list | None = None
    architecture: str | None = None
    gradcam_layer: str | None = None

state = ModelState()

def _last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None

def load_model() -> ModelState:
    if not MODEL_PATH.is_file():
        state.error = f"Model file not found: {MODEL_PATH}"
        return state
    try:
        if FINDINGS_PATH.exists():
            metadata = json.loads(FINDINGS_PATH.read_text(encoding="utf-8"))
            names = metadata.get("outputs_in_order", [])
            if names != FINDINGS:
                raise ValueError(f"Finding order mismatch: {names}")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        if model.output_shape[-1] != len(FINDINGS):
            raise ValueError(f"Expected {len(FINDINGS)} outputs, got {model.output_shape}")
        state.model = model
        state.error = None
        state.input_shape = list(model.input_shape)
        state.output_shape = list(model.output_shape)
        state.architecture = model.__class__.__name__
        state.gradcam_layer = _last_conv_layer(model)
        print(f"Loaded {MODEL_VERSION}: {state.input_shape} -> {state.output_shape}")
    except Exception as exc:
        state.error = "Keras model could not be loaded; verify TensorFlow compatibility and the exported model."
        print(f"Model loading error: {exc}")
    return state

def model_info():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    return {
        "available": state.model is not None, "error": state.error,
        "model_type": "Keras multi-label research model",
        "task": "Six independent chest X-ray finding scores", "findings": FINDINGS,
        "thresholds": THRESHOLDS, "input_shape": state.input_shape,
        "output_shape": state.output_shape, "architecture": state.architecture,
        "gradcam_layer": state.gradcam_layer, "model_version": MODEL_VERSION,
        "evaluation": metrics,
        "notice": "Research prototype; NIH report-derived labels. Not validated for clinical diagnosis."
    }
