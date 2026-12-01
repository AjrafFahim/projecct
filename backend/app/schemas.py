from pydantic import BaseModel

class PredictionResponse(BaseModel):
    finding_scores: dict[str, float]
    thresholds: dict[str, float]
    threshold_flags: dict[str, bool]
    image_quality: dict
    inference_time: float
    model_version: str
    gradcam_target: str
    gradcam_image: str | None = None
    heatmap_image: str | None = None
    history_id: int | None = None
    report_id: str | None = None
    history_saved: bool = False
    report_available: bool = False
    history_error: str | None = None
