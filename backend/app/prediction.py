import time
import numpy as np
from PIL import Image
from .model_loader import state
from .preprocessing import preprocess_image
from .gradcam import create_gradcam
from .config import FINDINGS, THRESHOLDS, MODEL_VERSION

def analyze(image: Image.Image):
    tensor, fitted = preprocess_image(image)
    started = time.perf_counter()
    raw = np.asarray(state.model.predict(tensor, verbose=0)).reshape(-1)
    elapsed = time.perf_counter() - started
    if len(raw) != len(FINDINGS):
        raise ValueError(f"Expected six model scores, received {len(raw)}")
    scores = {name: float(np.clip(score, 0.0, 1.0)) for name, score in zip(FINDINGS, raw)}
    thresholds = {name: float(THRESHOLDS.get(name, 0.5)) for name in FINDINGS}
    flags = {name: scores[name] >= thresholds[name] for name in FINDINGS}
    target = int(np.argmax(raw))
    cam = create_gradcam(tensor, fitted, target)
    return {"finding_scores": scores, "thresholds": thresholds, "threshold_flags": flags,
            "inference_time": round(elapsed, 4), "model_version": MODEL_VERSION,
            "gradcam_target": FINDINGS[target], **(cam or {})}
