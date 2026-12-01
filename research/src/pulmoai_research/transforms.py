"""Conservative, deterministic-at-evaluation chest X-ray transforms."""

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class ResizePad:
    """Preserve aspect ratio and pad to a square without cropping anatomy."""
    def __init__(self, size: int):
        self.size = size

    def __call__(self, image):
        return ImageOps.pad(image, (self.size, self.size), method=Image.Resampling.BILINEAR,
                            color=0, centering=(0.5, 0.5))


def build_transforms(image_size: int):
    common = [
        ResizePad(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
    train = transforms.Compose([
        ResizePad(image_size),
        transforms.RandomAffine(degrees=5, translate=(0.02, 0.02), interpolation=InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.05, contrast=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return train, transforms.Compose(common)

