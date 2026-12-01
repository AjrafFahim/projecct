import base64
import binascii
import logging
import sqlite3
import tempfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Path as PathParam
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from reportlab.platypus.doctemplate import LayoutError

from . import database
from .dicom_image import DicomImageError, dicom_to_image
from .config import (
    CORS_ORIGINS,
    FINDINGS,
    MAX_UPLOAD_BYTES,
    MODEL_VERSION,
)
from .image_quality import assess_image_quality
from .model_loader import load_model, model_info, state
from .prediction import analyze
from .report_generator import generate_report
from .schemas import PredictionResponse

allowed_origins = list(
    dict.fromkeys(
        [
            *(CORS_ORIGINS if isinstance(CORS_ORIGINS, (list, tuple, set)) else [CORS_ORIGINS]),
            "http://localhost:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:5174",
        ]
    )
)

app = FastAPI(title="PulmoAI Research Prototype", version="5.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin for origin in allowed_origins if origin],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    try:
        expired_records = database.initialize_history()
        database.delete_record_files_many(expired_records)
    except (OSError, sqlite3.Error):
        logging.exception("History database could not be initialized.")
    load_model()


def image_from_upload(file, data):
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image exceeds the upload size limit.")
    filename = (file.filename or "").lower()
    is_dicom = filename.endswith((".dcm", ".dicom")) or file.content_type == "application/dicom"
    if is_dicom:
        try:
            image, clean_png = dicom_to_image(data)
            # Store only the rendered pixels, never the original DICOM header/metadata.
            return image, clean_png, "image/png"
        except DicomImageError as exc:
            raise HTTPException(400, str(exc)) from exc
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(415, "Upload a JPG, PNG, or single-frame CR/DX DICOM chest X-ray.")
    try:
        image = Image.open(BytesIO(data))
        image.verify()
        return Image.open(BytesIO(data)), data, file.content_type
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Please upload a valid, non-corrupted image.")


def _patient_info(
    patient_name: str | None,
    patient_id: str | None,
    age: str | None,
    sex: str | None,
) -> dict:
    name = patient_name.strip() if patient_name else ""
    case_id = patient_id.strip() if patient_id else ""
    if len(name) > 200 or len(case_id) > 200:
        raise HTTPException(422, "Name and patient/case ID must be 200 characters or fewer.")

    parsed_age = None
    if age and age.strip():
        try:
            parsed_age = int(age)
        except ValueError as exc:
            raise HTTPException(422, "Age must be a whole number between 0 and 120.") from exc
        if not 0 <= parsed_age <= 120:
            raise HTTPException(422, "Age must be a whole number between 0 and 120.")

    normalized_sex = sex.strip() if sex else ""
    if len(normalized_sex) > 50:
        raise HTTPException(422, "Sex value must be 50 characters or fewer.")
    return {
        "name": name or None,
        "patient_id": case_id or None,
        "age": parsed_age,
        "sex": normalized_sex or None,
    }


def _decode_gradcam(result: dict) -> bytes | None:
    data_uri = result.get("gradcam_image")
    if not data_uri:
        return None
    try:
        encoded_image = data_uri.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded_image, validate=True)
        with Image.open(BytesIO(image_bytes)) as gradcam:
            gradcam.verify()
        return image_bytes
    except (IndexError, ValueError, binascii.Error, UnidentifiedImageError, OSError):
        logging.warning("Grad-CAM image could not be decoded; saving this record without it.")
        return None


def _input_size() -> str:
    input_shape = state.input_shape or []
    return "x".join(str(dimension) for dimension in input_shape[1:3]) or "Unavailable"


def _save_prediction_history(
    result: dict,
    image_bytes: bytes,
    content_type: str,
    patient_info: dict,
) -> dict:
    report_id = uuid4().hex.upper()
    image_extension = ".jpg" if content_type == "image/jpeg" else ".png"
    original_relative_path = f"xray-{uuid4().hex}{image_extension}"
    gradcam_bytes = _decode_gradcam(result)
    gradcam_relative_path = (
        f"gradcam-{uuid4().hex}.png" if gradcam_bytes is not None else None
    )
    pdf_relative_path = f"pulmoai-report-{report_id}.pdf"
    scores = result["finding_scores"]
    predicted_class = max(FINDINGS, key=lambda finding: scores[finding])
    model_name = MODEL_VERSION
    input_size = _input_size()

    record = {
        "report_id": report_id,
        "patient_name": patient_info["name"],
        "patient_id": patient_info["patient_id"],
        "age": patient_info["age"],
        "sex": patient_info["sex"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "predicted_class": predicted_class,
        "confidence": scores[predicted_class],
        "all_probabilities": scores,
        "original_image_path": original_relative_path,
        "gradcam_path": gradcam_relative_path,
        "pdf_path": pdf_relative_path,
        "model_name": model_name,
        "input_size": input_size,
    }

    try:
        original_path = database.resolve_image_path(original_relative_path)
        original_path.parent.mkdir(parents=True, exist_ok=True)
        original_path.write_bytes(image_bytes)
        if gradcam_relative_path and gradcam_bytes:
            gradcam_path = database.resolve_image_path(gradcam_relative_path)
            gradcam_path.parent.mkdir(parents=True, exist_ok=True)
            gradcam_path.write_bytes(gradcam_bytes)
        history_id, expired_records = database.create_patient(record)
    except (OSError, sqlite3.Error, ValueError):
        logging.exception("Prediction completed, but history could not be saved.")
        database.delete_record_files(record)
        return {
            "history_saved": False,
            "report_available": False,
            "history_error": "Prediction completed, but it could not be saved to history.",
        }

    database.delete_record_files_many(expired_records)
    original_path = database.resolve_image_path(original_relative_path)
    gradcam_path = (
        database.resolve_image_path(gradcam_relative_path)
        if gradcam_relative_path
        else None
    )
    try:
        pdf_path = generate_report(
            image_path=original_path,
            gradcam_path=gradcam_path,
            probs=scores,
            class_names=FINDINGS,
            patient_info={
                "name": patient_info["name"],
                "patient_id": patient_info["patient_id"],
                "age": str(patient_info["age"]) if patient_info["age"] is not None else None,
                "sex": patient_info["sex"],
            },
            model_name=model_name,
            input_size=input_size,
            report_id=report_id,
            generated_at=datetime.fromisoformat(record["created_at"]),
        )
    except (OSError, ValueError, RuntimeError, LayoutError):
        logging.exception("History record was saved, but its PDF could not be generated.")
        database.delete_record_files(
            {
                "original_image_path": None,
                "gradcam_path": None,
                "pdf_path": pdf_relative_path,
            }
        )
        return {
            "history_id": history_id,
            "report_id": report_id,
            "history_saved": True,
            "report_available": False,
            "history_error": (
                "The diagnosis was saved, but its PDF could not be generated yet. "
                "It can be regenerated from History."
            ),
        }

    return {
        "history_id": history_id,
        "report_id": report_id,
        "history_saved": True,
        "report_available": pdf_path.is_file(),
    }


def _history_record(record_id: int) -> dict:
    try:
        record = database.get_patient(record_id)
    except (sqlite3.Error, ValueError):
        logging.exception("Could not read the requested history record.")
        raise HTTPException(503, "History storage is unavailable or contains invalid data.")
    if record is None:
        raise HTTPException(404, "History record not found.")
    return record


def _history_summary(record: dict) -> dict:
    return {
        "id": record["id"],
        "report_id": record["report_id"],
        "patient_name": record["patient_name"],
        "patient_id": record["patient_id"],
        "age": record["age"],
        "sex": record["sex"],
        "created_at": record["created_at"],
        "predicted_class": record["predicted_class"],
        "confidence": record["confidence"],
        "report_available": bool(
            _safe_history_path(record["pdf_path"], report=True).is_file()
        ),
    }


def _safe_history_path(relative_path: str | None, *, report: bool = False) -> Path:
    try:
        if report:
            return database.resolve_report_path(relative_path)
        return database.resolve_image_path(relative_path)
    except ValueError as exc:
        logging.error("Unsafe stored history path: %s", relative_path)
        raise HTTPException(500, "Stored history file path is invalid.") from exc


@app.get("/api/health")
def health():
    return {
        "status": "ok" if state.model else "degraded",
        "model_available": state.model is not None,
        "error": state.error,
    }


@app.get("/api/model-info")
def info():
    return model_info()


@app.get("/api/history")
@app.get("/history")
def history():
    try:
        return [_history_summary(record) for record in database.list_patients()]
    except (sqlite3.Error, ValueError):
        logging.exception("Could not list prediction history.")
        raise HTTPException(503, "History storage is unavailable or contains invalid data.")


@app.get("/history/{record_id}")
def history_detail(record_id: int = PathParam(..., gt=0)):
    record = _history_record(record_id)
    original_path = _safe_history_path(record["original_image_path"])
    gradcam_path = (
        _safe_history_path(record["gradcam_path"]) if record["gradcam_path"] else None
    )
    return {
        "id": record["id"],
        "report_id": record["report_id"],
        "patient_name": record["patient_name"],
        "patient_id": record["patient_id"],
        "age": record["age"],
        "sex": record["sex"],
        "created_at": record["created_at"],
        "predicted_class": record["predicted_class"],
        "confidence": record["confidence"],
        "all_probabilities": record["all_probabilities"],
        "model_name": record["model_name"],
        "input_size": record["input_size"],
        "original_image_url": f"/history/{record_id}/original",
        "original_image_available": original_path.is_file(),
        "gradcam_url": f"/history/{record_id}/gradcam" if gradcam_path else None,
        "gradcam_available": bool(gradcam_path and gradcam_path.is_file()),
        "report_url": f"/history/{record_id}/report",
        "report_available": _safe_history_path(record["pdf_path"], report=True).is_file(),
    }


def _history_image_response(record_id: int, field: str, media_type: str):
    record = _history_record(record_id)
    relative_path = record.get(field)
    if not relative_path:
        raise HTTPException(404, "This history record has no Grad-CAM image.")
    image_path = _safe_history_path(relative_path)
    if not image_path.is_file():
        raise HTTPException(404, "Stored image is missing.")
    return FileResponse(path=image_path, media_type=media_type)


@app.get("/history/{record_id}/original")
def history_original_image(record_id: int = PathParam(..., gt=0)):
    record = _history_record(record_id)
    media_type = (
        "image/jpeg" if record["original_image_path"].lower().endswith(".jpg") else "image/png"
    )
    return _history_image_response(record_id, "original_image_path", media_type)


@app.get("/history/{record_id}/gradcam")
def history_gradcam_image(record_id: int = PathParam(..., gt=0)):
    return _history_image_response(record_id, "gradcam_path", "image/png")


@app.get("/history/{record_id}/report")
def history_report(record_id: int = PathParam(..., gt=0)):
    record = _history_record(record_id)
    pdf_path = _safe_history_path(record["pdf_path"], report=True)
    if not pdf_path.is_file():
        original_path = _safe_history_path(record["original_image_path"])
        if not original_path.is_file():
            raise HTTPException(404, "The original image is missing; the report cannot be regenerated.")
        gradcam_path = (
            _safe_history_path(record["gradcam_path"]) if record["gradcam_path"] else None
        )
        try:
            pdf_path = generate_report(
                image_path=original_path,
                gradcam_path=gradcam_path,
                probs=record["all_probabilities"],
                class_names=FINDINGS,
                patient_info={
                    "name": record["patient_name"],
                    "patient_id": record["patient_id"],
                    "age": str(record["age"]) if record["age"] is not None else None,
                    "sex": record["sex"],
                },
                model_name=record["model_name"],
                input_size=record["input_size"],
                report_id=record["report_id"],
                generated_at=datetime.fromisoformat(record["created_at"]),
            )
        except (OSError, ValueError, RuntimeError, LayoutError):
            logging.exception("Could not regenerate PDF for history record %s.", record_id)
            raise HTTPException(500, "The PDF report could not be regenerated.")
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=pdf_path.name,
    )


@app.delete("/history/{record_id}")
def delete_history_record(record_id: int = PathParam(..., gt=0)):
    try:
        record = database.delete_patient(record_id)
    except sqlite3.Error:
        logging.exception("Could not delete history record %s.", record_id)
        raise HTTPException(503, "History storage is unavailable.")
    if record is None:
        raise HTTPException(404, "History record not found.")
    database.delete_record_files(record)
    return {"deleted": True}


@app.delete("/history")
def clear_history():
    try:
        records = database.clear_patients()
    except sqlite3.Error:
        logging.exception("Could not clear prediction history.")
        raise HTTPException(503, "History storage is unavailable.")
    database.delete_record_files_many(records)
    return {"deleted": len(records)}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    patient_name: str | None = Form(None),
    patient_id: str | None = Form(None),
    age: str | None = Form(None),
    sex: str | None = Form(None),
):
    if state.model is None:
        raise HTTPException(503, "Research model unavailable. Check backend startup logs.")
    patient_info = _patient_info(patient_name, patient_id, age, sex)
    image_bytes = await file.read()
    image, safe_image_bytes, safe_content_type = image_from_upload(file, image_bytes)
    result = analyze(image)
    result["image_quality"] = assess_image_quality(image)
    result.update(_save_prediction_history(result, safe_image_bytes, safe_content_type, patient_info))
    return result


@app.post("/download-report")
@app.post("/api/report")
async def report(
    file: UploadFile = File(...),
    patient_name: str | None = Form(None),
    patient_id: str | None = Form(None),
    age: str | None = Form(None),
    sex: str | None = Form(None),
):
    if state.model is None:
        raise HTTPException(503, "Research model unavailable.")
    patient_info = _patient_info(patient_name, patient_id, age, sex)
    image_bytes = await file.read()
    image, safe_image_bytes, safe_content_type = image_from_upload(file, image_bytes)
    result = analyze(image)
    history_result = _save_prediction_history(
        result,
        safe_image_bytes,
        safe_content_type,
        patient_info,
    )
    if history_result.get("history_saved") and history_result.get("report_available"):
        pdf_path = database.resolve_report_path(
            f"pulmoai-report-{history_result['report_id']}.pdf"
        )
        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=pdf_path.name,
        )

    with tempfile.TemporaryDirectory() as temporary_directory:
        original_path = Path(temporary_directory) / "original-xray.png"
        image.save(original_path, format="PNG")

        gradcam_path = None
        gradcam_bytes = _decode_gradcam(result)
        if gradcam_bytes:
            gradcam_path = Path(temporary_directory) / "gradcam-overlay.png"
            gradcam_path.write_bytes(gradcam_bytes)

        pdf_path = generate_report(
            image_path=original_path,
            gradcam_path=gradcam_path,
            probs=result["finding_scores"],
            class_names=FINDINGS,
            patient_info={
                "name": patient_info["name"],
                "patient_id": patient_info["patient_id"],
                "age": str(patient_info["age"]) if patient_info["age"] is not None else None,
                "sex": patient_info["sex"],
            },
            model_name=MODEL_VERSION,
            input_size=_input_size(),
        )

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=pdf_path.name,
    )
