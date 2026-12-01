import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .config import HISTORY_DIR, HISTORY_IMAGES_DIR, HISTORY_DB_PATH, REPORTS_DIR

MAX_HISTORY_RECORDS = 20


def _connect() -> sqlite3.Connection:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(HISTORY_DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_history() -> list[dict[str, Any]]:
    HISTORY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with closing(_connect()) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_id TEXT NOT NULL UNIQUE,
                patient_name TEXT,
                patient_id TEXT,
                age INTEGER,
                sex TEXT,
                created_at TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                all_probabilities TEXT NOT NULL,
                original_image_path TEXT NOT NULL,
                gradcam_path TEXT,
                pdf_path TEXT NOT NULL,
                model_name TEXT NOT NULL,
                input_size TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS patients_created_at_idx ON patients(created_at DESC, id DESC)"
        )
        overflow = connection.execute(
            """
            SELECT * FROM patients
            ORDER BY created_at DESC, id DESC
            LIMIT -1 OFFSET ?
            """,
            (MAX_HISTORY_RECORDS,),
        ).fetchall()
        if overflow:
            connection.executemany(
                "DELETE FROM patients WHERE id = ?",
                [(int(row["id"]),) for row in overflow],
            )
    return [dict(row) for row in overflow]


def _record_from_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    record = dict(row)
    record["all_probabilities"] = json.loads(record["all_probabilities"])
    return record


def create_patient(record: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    with closing(_connect()) as connection, connection:
        cursor = connection.execute(
            """
            INSERT INTO patients (
                report_id, patient_name, patient_id, age, sex, created_at,
                predicted_class, confidence, all_probabilities, original_image_path,
                gradcam_path, pdf_path, model_name, input_size
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["report_id"],
                record.get("patient_name"),
                record.get("patient_id"),
                record.get("age"),
                record.get("sex"),
                record["created_at"],
                record["predicted_class"],
                record["confidence"],
                json.dumps(record["all_probabilities"], separators=(",", ":")),
                record["original_image_path"],
                record.get("gradcam_path"),
                record["pdf_path"],
                record["model_name"],
                record["input_size"],
            ),
        )
        patient_id = int(cursor.lastrowid)
        overflow = connection.execute(
            """
            SELECT * FROM patients
            ORDER BY created_at DESC, id DESC
            LIMIT -1 OFFSET ?
            """,
            (MAX_HISTORY_RECORDS,),
        ).fetchall()
        if overflow:
            connection.executemany(
                "DELETE FROM patients WHERE id = ?",
                [(int(row["id"]),) for row in overflow],
            )
    return patient_id, [dict(row) for row in overflow]


def list_patients() -> list[dict[str, Any]]:
    with closing(_connect()) as connection, connection:
        rows = connection.execute(
            """
            SELECT * FROM patients
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (MAX_HISTORY_RECORDS,),
        ).fetchall()
    return [_record_from_row(row) for row in rows if row is not None]


def get_patient(patient_id: int) -> dict[str, Any] | None:
    with closing(_connect()) as connection, connection:
        row = connection.execute(
            "SELECT * FROM patients WHERE id = ?",
            (patient_id,),
        ).fetchone()
    return _record_from_row(row)


def delete_patient(patient_id: int) -> dict[str, Any] | None:
    with closing(_connect()) as connection, connection:
        row = connection.execute(
            "SELECT * FROM patients WHERE id = ?",
            (patient_id,),
        ).fetchone()
        if row is None:
            return None
        connection.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
    return dict(row)


def clear_patients() -> list[dict[str, Any]]:
    with closing(_connect()) as connection, connection:
        rows = connection.execute("SELECT * FROM patients").fetchall()
        connection.execute("DELETE FROM patients")
    return [dict(row) for row in rows]


def _resolve_path(root: Path, relative_path: str | None) -> Path:
    if not relative_path:
        raise ValueError("No stored file path is available.")
    candidate = Path(relative_path)
    if candidate.is_absolute() or candidate.drive or ".." in candidate.parts:
        raise ValueError("Stored file path is not a safe relative path.")
    resolved_root = root.resolve()
    resolved_path = (resolved_root / candidate).resolve()
    if resolved_path == resolved_root or resolved_root not in resolved_path.parents:
        raise ValueError("Stored file path escapes its storage directory.")
    return resolved_path


def resolve_image_path(relative_path: str | None) -> Path:
    return _resolve_path(HISTORY_IMAGES_DIR, relative_path)


def resolve_report_path(relative_path: str | None) -> Path:
    return _resolve_path(REPORTS_DIR, relative_path)


def delete_record_files(record: dict[str, Any]) -> None:
    for root, relative_path in (
        (HISTORY_IMAGES_DIR, record.get("original_image_path")),
        (HISTORY_IMAGES_DIR, record.get("gradcam_path")),
        (REPORTS_DIR, record.get("pdf_path")),
    ):
        if not relative_path:
            continue
        try:
            path = _resolve_path(root, relative_path)
            path.unlink(missing_ok=True)
        except (OSError, ValueError):
            logging.warning("Could not safely remove a stored history file: %s", relative_path)


def delete_record_files_many(records: list[dict[str, Any]]) -> None:
    for record in records:
        delete_record_files(record)
