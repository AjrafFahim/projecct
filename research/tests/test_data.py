import pandas as pd
import pytest

from pulmoai_research.data import (FINDINGS, assert_no_patient_leakage,
                                   load_nih_manifest, split_by_patient,
                                   safe_split_manifest, verify_images)


def _metadata(root):
    frame = pd.DataFrame({
        "Image Index": [f"image_{i}.png" for i in range(12)],
        "Finding Labels": ["No Finding", "Pneumothorax", "Effusion|Edema|Pneumonia"] * 4,
        "Patient ID": [f"patient_{i}" for i in range(6) for _ in range(2)],
    })
    frame.to_csv(root / "Data_Entry_2017.csv", index=False)


def test_target_mapping_and_group_split(tmp_path):
    _metadata(tmp_path)
    frame = load_nih_manifest(tmp_path, check_files=False)
    assert tuple(FINDINGS) == ("Pneumothorax", "Pleural Effusion", "Cardiomegaly", "Atelectasis", "Pulmonary Edema", "Pneumonia")
    assert frame.loc[1, "Pneumothorax"] == 1
    assert frame.loc[2, "Pleural Effusion"] == 1
    assert frame.loc[2, "Pulmonary Edema"] == 1
    assert frame.loc[2, "Pneumonia"] == 1
    split = split_by_patient(frame, seed=7)
    assert_no_patient_leakage(split)
    assert set(split["split"]) == {"train", "validation", "test"}
    exported = safe_split_manifest(split)
    assert "Patient ID" not in exported.columns
    assert "Image Index" not in exported.columns
    assert "image_path" not in exported.columns


def test_patient_split_is_reproducible(tmp_path):
    _metadata(tmp_path)
    frame = load_nih_manifest(tmp_path, check_files=False)
    left = split_by_patient(frame, seed=42)[["Patient ID", "split"]]
    right = split_by_patient(frame, seed=42)[["Patient ID", "split"]]
    assert left.equals(right)


def test_missing_patient_id_is_rejected(tmp_path):
    frame = pd.DataFrame({"Image Index": ["a.png"], "Finding Labels": ["No Finding"], "Patient ID": [None]})
    frame.to_csv(tmp_path / "Data_Entry_2017.csv", index=False)
    with pytest.raises(ValueError, match="Patient ID"):
        load_nih_manifest(tmp_path, check_files=False)


def test_corrupt_image_is_reported_not_silently_dropped(tmp_path):
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a real image")
    assert verify_images([corrupt]) == [str(corrupt)]


