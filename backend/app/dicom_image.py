"""Convert a single-frame chest X-ray DICOM to a metadata-free display image."""
from io import BytesIO

import numpy as np
import pydicom
from PIL import Image
from pydicom.pixels import apply_modality_lut, apply_voi_lut


class DicomImageError(ValueError):
    pass


def dicom_to_image(data: bytes) -> tuple[Image.Image, bytes]:
    """Decode one CR/DX grayscale image; return RGB pixels and sanitized PNG bytes.

    DICOM headers are intentionally not copied into the returned PNG. The app's
    existing history may store this rendered image, but not the original DICOM.
    """
    try:
        ds = pydicom.dcmread(BytesIO(data), force=False)
        if "PixelData" not in ds:
            raise DicomImageError("This DICOM file has no image pixel data.")
        modality = str(getattr(ds, "Modality", "")).upper()
        if modality and modality not in {"CR", "DX", "XR"}:
            raise DicomImageError("Upload a CR or DX chest X-ray DICOM file.")
        if int(getattr(ds, "NumberOfFrames", 1)) != 1:
            raise DicomImageError("Only single-frame DICOM X-rays are supported.")
        if int(getattr(ds, "SamplesPerPixel", 1)) != 1:
            raise DicomImageError("Only grayscale DICOM X-rays are supported.")
        rows, columns = int(ds.Rows), int(ds.Columns)
        if rows <= 0 or columns <= 0 or rows * columns > 20_000_000:
            raise DicomImageError("DICOM image dimensions are invalid or too large to process.")

        pixels = np.asarray(ds.pixel_array)
        if pixels.ndim != 2:
            raise DicomImageError("This DICOM file is not a single grayscale image.")

        pixels = apply_modality_lut(pixels, ds)
        if "VOILUTSequence" in ds or ("WindowCenter" in ds and "WindowWidth" in ds):
            pixels = apply_voi_lut(pixels, ds)
        pixels = np.asarray(pixels, dtype=np.float64)
        finite = np.isfinite(pixels)
        if not finite.any():
            raise DicomImageError("The DICOM image contains no usable pixel values.")

        low, high = np.percentile(pixels[finite], [0.5, 99.5])
        if high <= low:
            raise DicomImageError("The DICOM image has no visible contrast.")
        display = np.clip((pixels - low) / (high - low), 0.0, 1.0)
        display[~finite] = 0.0
        if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
            display = 1.0 - display

        gray = np.round(display * 255).astype(np.uint8)
        image = Image.fromarray(gray, mode="L").convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return image, buffer.getvalue()
    except DicomImageError:
        raise
    except Exception as exc:
        raise DicomImageError(
            "Could not decode this DICOM image. It may use an unsupported compression format."
        ) from exc
