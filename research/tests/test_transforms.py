import numpy as np
from PIL import Image

from pulmoai_research.transforms import build_transforms


def test_evaluation_transform_is_deterministic_and_sized():
    _, evaluation = build_transforms(224)
    image = Image.fromarray(np.zeros((180, 320), dtype=np.uint8), mode="L").convert("RGB")
    first = evaluation(image)
    second = evaluation(image)
    assert tuple(first.shape) == (3, 224, 224)
    assert (first == second).all()

