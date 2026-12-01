import tempfile
import unittest
from pathlib import Path

from app import database


class HistoryDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.original_values = (
            database.HISTORY_DIR,
            database.HISTORY_IMAGES_DIR,
            database.HISTORY_DB_PATH,
            database.REPORTS_DIR,
        )
        database.HISTORY_DIR = self.root / "history"
        database.HISTORY_IMAGES_DIR = database.HISTORY_DIR / "images"
        database.HISTORY_DB_PATH = database.HISTORY_DIR / "history.sqlite3"
        database.REPORTS_DIR = self.root / "reports"
        database.initialize_history()

    def tearDown(self):
        (
            database.HISTORY_DIR,
            database.HISTORY_IMAGES_DIR,
            database.HISTORY_DB_PATH,
            database.REPORTS_DIR,
        ) = self.original_values
        self.temporary_directory.cleanup()

    def make_record(self, number):
        original = f"xray-{number}.png"
        gradcam = f"gradcam-{number}.png"
        pdf = f"report-{number}.pdf"
        database.resolve_image_path(original).write_bytes(b"xray")
        database.resolve_image_path(gradcam).write_bytes(b"gradcam")
        database.resolve_report_path(pdf).write_bytes(b"pdf")
        return {
            "report_id": f"report-id-{number}",
            "patient_name": None,
            "patient_id": f"case-{number}",
            "age": None,
            "sex": None,
            "created_at": "2026-01-01T00:00:00+00:00",
            "predicted_class": "Pneumonia",
            "confidence": 0.75,
            "all_probabilities": {"Pneumonia": 0.75},
            "original_image_path": original,
            "gradcam_path": gradcam,
            "pdf_path": pdf,
            "model_name": "test-model",
            "input_size": "320x320",
        }

    def test_retains_only_twenty_newest_and_removes_expired_files(self):
        expired = []
        for number in range(21):
            _, removed = database.create_patient(self.make_record(number))
            expired.extend(removed)

        database.delete_record_files_many(expired)
        records = database.list_patients()

        self.assertEqual(len(records), 20)
        self.assertEqual(records[0]["patient_id"], "case-20")
        self.assertEqual(records[-1]["patient_id"], "case-1")
        self.assertFalse(database.resolve_image_path("xray-0.png").exists())
        self.assertFalse(database.resolve_report_path("report-0.pdf").exists())

    def test_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            database.resolve_image_path("../outside.png")
        with self.assertRaises(ValueError):
            database.resolve_report_path("..\\outside.pdf")


if __name__ == "__main__":
    unittest.main()
