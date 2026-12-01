import cv2
import numpy as np
from PIL import Image

def assess_image_quality(image: Image.Image):
    gray = np.asarray(image.convert("L"))
    warnings = []
    if min(image.size) < 224: warnings.append("Low image resolution may reduce technical analysis quality.")
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 25: warnings.append("Image appears blurry.")
    if gray.std() < 18: warnings.append("Image has low contrast.")
    if gray.mean() < 20 or gray.mean() > 235: warnings.append("Image brightness is unusually low or high.")
    return {"acceptable": not warnings, "warnings": warnings, "resolution": list(image.size), "technical_notice": "Technical check only; this does not assess clinical image adequacy."}
