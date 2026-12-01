"""NIH ChestX-ray14 metadata, patient splits, and image dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

FINDINGS = ("Pneumothorax", "Pleural Effusion", "Cardiomegaly", "Atelectasis", "Pulmonary Edema", "Pneumonia")
NIH_LABELS = {
    "Pneumothorax": "Pneumothorax",
    "Pleural Effusion": "Effusion",
    "Cardiomegaly": "Cardiomegaly",
    "Atelectasis": "Atelectasis",
    "Pulmonary Edema": "Edema",
    "Pneumonia": "Pneumonia",
}


def _find_metadata(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {root}. Attach the NIH ChestX-ray14 "
            "dataset to the notebook and set DATA_ROOT to its mounted directory."
        )
    if len(matches) > 1:
        preferred = [p for p in matches if "Data_Entry_2017" in p.name]
        if len(preferred) == 1:
            return preferred[0]
        raise ValueError(f"Found multiple {filename} files under {root}: {matches[:5]}")
    return matches[0]


def _image_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicate_names: list[str] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            if path.name in index:
                duplicate_names.append(path.name)
            else:
                index[path.name] = path
    if duplicate_names:
        raise ValueError(f"{len(set(duplicate_names))} duplicate image filenames make metadata mapping ambiguous")
    return index


def _parse_label_string(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    return {part.strip() for part in str(value).split("|") if part.strip() and part.strip() != "No Finding"}


def load_nih_manifest(data_root: str | Path, metadata_filename: str = "Data_Entry_2017.csv",
                      check_files: bool = True) -> pd.DataFrame:
    """Load the NIH metadata CSV and map each row to a real image path.

    NIH labels are report-mined. An unlisted finding is represented as 0 to
    match the dataset's multi-hot convention, not as an independently confirmed
    clinical negative.
    """
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist or is not a directory: {root}")
    metadata_path = _find_metadata(root, metadata_filename)
    frame = pd.read_csv(metadata_path)
    required = {"Image Index", "Finding Labels", "Patient ID"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"Metadata contains no records: {metadata_path}")
    if frame["Image Index"].isna().any() or frame["Patient ID"].isna().any():
        raise ValueError("Image Index and Patient ID must be present for every row")
    frame["Image Index"] = frame["Image Index"].astype(str)
    frame["Patient ID"] = frame["Patient ID"].astype(str)
    frame["metadata_row"] = np.arange(len(frame), dtype=np.int64)
    if frame["Image Index"].duplicated().any():
        duplicate_count = int(frame["Image Index"].duplicated().sum())
        raise ValueError(f"Metadata contains {duplicate_count} duplicate image identifiers")

    image_paths = _image_index(root) if check_files else {}
    if check_files:
        frame["image_path"] = frame["Image Index"].map(lambda name: str(image_paths[name]) if name in image_paths else None)
        absent = frame["image_path"].isna()
        if absent.any():
            raise FileNotFoundError(f"{int(absent.sum())} metadata images were not found under the selected dataset root")
    else:
        frame["image_path"] = frame["Image Index"].map(lambda name: str(root / name))

    parsed = frame["Finding Labels"].map(_parse_label_string)
    unknown = sorted(set().union(*parsed.tolist()) - set(NIH_LABELS.values())) if len(parsed) else []
    # Other findings are expected in NIH; they are outside these six targets.
    for output_name, nih_name in NIH_LABELS.items():
        frame[output_name] = parsed.map(lambda labels, n=nih_name: np.float32(n in labels))
    frame.attrs["metadata_path"] = str(metadata_path)
    frame.attrs["ignored_non_target_labels"] = unknown
    frame.attrs["label_source"] = "NIH ChestX-ray14 report-mined labels"
    return frame


def split_by_patient(frame: pd.DataFrame, seed: int = 42, train_fraction: float = 0.8,
                     validation_fraction: float = 0.1, test_fraction: float = 0.1) -> pd.DataFrame:
    """Assign whole patients to splits; never split images from one patient."""
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(x <= 0 for x in fractions) or not np.isclose(sum(fractions), 1.0):
        raise ValueError("Train, validation, and test fractions must be positive and sum to 1")
    if "Patient ID" not in frame.columns:
        raise ValueError("Patient ID column is required for leakage-safe splitting")
    patients = frame["Patient ID"].drop_duplicates().to_numpy(copy=True)
    if len(patients) < 3:
        raise ValueError("At least three distinct patients are required for three-way splitting")
    rng = np.random.default_rng(seed)
    patients = rng.permutation(patients)
    n = len(patients)
    n_train = max(1, int(round(n * train_fraction)))
    n_validation = max(1, int(round(n * validation_fraction)))
    if n_train + n_validation >= n:
        n_train = max(1, n - max(2, int(round(n * (validation_fraction + test_fraction)))) )
        n_validation = max(1, int(round((n - n_train) * validation_fraction / (validation_fraction + test_fraction))))
    train = set(patients[:n_train])
    validation = set(patients[n_train:n_train + n_validation])
    assignments = np.select(
        [frame["Patient ID"].isin(train), frame["Patient ID"].isin(validation)],
        ["train", "validation"], default="test",
    )
    result = frame.copy()
    result["split"] = assignments
    assert_no_patient_leakage(result)
    return result


def assert_no_patient_leakage(frame: pd.DataFrame) -> None:
    required = {"Patient ID", "split"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Split manifest must contain {sorted(required)}")
    overlap = {}
    split_sets = {name: set(frame.loc[frame["split"] == name, "Patient ID"]) for name in ("train", "validation", "test")}
    for i, left in enumerate(split_sets):
        for right in list(split_sets)[i + 1:]:
            shared = split_sets[left] & split_sets[right]
            if shared:
                overlap[f"{left}/{right}"] = len(shared)
    if overlap:
        raise ValueError(f"Patient leakage detected between splits: {overlap}")


def label_summary(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {
        split: {
            finding: int(frame.loc[frame["split"] == split, finding].sum())
            for finding in FINDINGS
        }
        for split in sorted(frame["split"].unique())
    }


def safe_split_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only row ordinals, labels, and split names for export."""
    columns = ["metadata_row", "split", *FINDINGS]
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Cannot export split record; missing fields: {sorted(missing)}")
    return frame.loc[:, columns].copy()


def verify_images(paths: Iterable[str | Path]) -> list[str]:
    """Return paths that fail image decoding; does not edit or discard records."""
    invalid = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            with Image.open(path) as image:
                image.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            invalid.append(str(path))
    return invalid


class ChestXrayDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        required = {"image_path", *FINDINGS}
        missing = required.difference(self.frame.columns)
        if missing:
            raise ValueError(f"Dataset frame is missing columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        path = Path(row["image_path"])
        try:
            with Image.open(path) as source:
                image = source.convert("L").convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise RuntimeError(f"Could not read chest X-ray image {path}") from exc
        if self.transform is not None:
            image = self.transform(image)
        labels = row.loc[list(FINDINGS)].to_numpy(dtype=np.float32)
        import torch
        return image, torch.from_numpy(labels), str(path)


