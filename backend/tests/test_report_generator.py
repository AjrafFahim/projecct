import tempfile
import unittest
from pathlib import Path

from PIL import Image

from app import report_generator


FINDINGS = [
    "Pneumothorax",
    "Pleural Effusion",
    "Cardiomegaly",
    "Atelectasis",
    "Pulmonary Edema",
    "Pneumonia",
]


class ReportGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.original_reports_dir = report_generator.REPORTS_DIR
        report_generator.REPORTS_DIR = self.root / "reports"
        self.image_path = self.root / "xray.png"
        self.overlay_path = self.root / "overlay.png"
        Image.new("RGB", (480, 320), "gray").save(self.image_path)
        Image.new("RGB", (480, 320), "red").save(self.overlay_path)
        self.scores = dict(zip(FINDINGS, [0.2, 0.9, 0.4, 0.7, 0.1, 0.5]))

    def tearDown(self):
        report_generator.REPORTS_DIR = self.original_reports_dir
        self.temporary_directory.cleanup()

    def generate(self, gradcam_path):
        return report_generator.generate_report(
            image_path=self.image_path,
            gradcam_path=gradcam_path,
            probs=self.scores,
            class_names=FINDINGS,
            patient_info={"name": "Test Case", "patient_id": None, "age": "45", "sex": "Other"},
            model_name="test-model",
            input_size="320x320",
        )

    def test_creates_unique_pdf_with_and_without_gradcam(self):
        with_overlay = self.generate(self.overlay_path)
        without_overlay = self.generate(None)
        broken_overlay = self.root / "broken-overlay.png"
        broken_overlay.write_text("not an image", encoding="utf-8")
        with_broken_overlay = self.generate(broken_overlay)

        self.assertNotEqual(with_overlay, without_overlay)
        self.assertNotEqual(without_overlay, with_broken_overlay)
        for pdf_path in (with_overlay, without_overlay, with_broken_overlay):
            self.assertTrue(pdf_path.is_file())
            self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))

    def test_missing_original_image_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            report_generator.generate_report(
                image_path=self.root / "missing.png",
                gradcam_path=None,
                probs=self.scores,
                class_names=FINDINGS,
                patient_info={},
                model_name="test-model",
                input_size="320x320",
            )

    def test_requires_scores_for_all_six_findings(self):
        with self.assertRaises(ValueError):
            report_generator.generate_report(
                image_path=self.image_path,
                gradcam_path=None,
                probs={"Pneumothorax": 0.5},
                class_names=FINDINGS,
                patient_info={},
                model_name="test-model",
                input_size="320x320",
            )


if __name__ == "__main__":
    unittest.main()
