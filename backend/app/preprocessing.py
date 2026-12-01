"""Match exported Kaggle preprocessing: RGB, centered square pad, 320 px, raw 0-255.
The Keras model itself contains Rescaling and ImageNet normalization layers.
"""
import numpy as np
from PIL import Image, ImageOps
from .model_loader import state

def preprocess_image(image: Image.Image):
    if state.model is None or not state.input_shape:
        raise ValueError("Model is unavailable")
    _, height, width, channels = state.input_shape
    if not height or not width or not channels:
        raise ValueError("Model requires fixed image dimensions")
    converted = image.convert("RGB" if channels == 3 else "L")
    fitted = ImageOps.pad(converted, (width, height), method=Image.Resampling.BILINEAR,
                          color=0, centering=(0.5, 0.5))
    array = np.asarray(fitted, dtype=np.float32)
    if channels == 1:
        array = array[..., None]
    return np.expand_dims(array, 0), fitted
