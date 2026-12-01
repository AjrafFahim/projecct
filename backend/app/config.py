from pathlib import Path
import json
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
load_dotenv(PROJECT_ROOT / ".env")
MODEL_PATH = ROOT / os.getenv("MODEL_PATH", "models/model.keras")
MODEL_VERSION = os.getenv("MODEL_VERSION", "six-finding-v5")
FINDINGS = [
    "Pneumothorax",
    "Pleural Effusion",
    "Cardiomegaly",
    "Atelectasis",
    "Pulmonary Edema",
    "Pneumonia",
]
FINDINGS_PATH = ROOT / "models" / "findings.json"
THRESHOLDS_PATH = ROOT / "models" / "validation_thresholds.json"
METRICS_PATH = ROOT / "models" / "test_metrics.json"
REPORTS_DIR = ROOT / "reports"
HISTORY_DIR = ROOT / "history"
HISTORY_IMAGES_DIR = HISTORY_DIR / "images"
HISTORY_DB_PATH = HISTORY_DIR / "history.sqlite3"
THRESHOLDS = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8")) if THRESHOLDS_PATH.exists() else {}
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
MONGODB_URI = os.getenv("MONGODB_URI", "")
CORS_ORIGINS = [
    x.strip()
    for x in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://localhost:5174,http://127.0.0.1:5173,http://127.0.0.1:5174",
    ).split(",")
    if x.strip()
]
