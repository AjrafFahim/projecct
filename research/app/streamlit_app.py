"""Lightweight research-only interface for a trained model checkpoint."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from pulmoai_research.data import FINDINGS
from pulmoai_research.gradcam import save_gradcam
from pulmoai_research.inference import load_checkpoint, load_thresholds, predict_image

st.set_page_config(page_title="PulmoAI Research", page_icon="🩻", layout="wide")
st.title("PulmoAI · Chest X-ray Research Prototype")
st.error("Research prototype only. Not validated for clinical diagnosis or medical decision-making.")
st.caption("This tool reports model outputs trained against research dataset labels. It is not medical advice.")

checkpoint = st.sidebar.text_input("Checkpoint path", "outputs/best_model.pt")
threshold_path = st.sidebar.text_input("Validation thresholds (optional)", "outputs/validation_thresholds.json")
uploaded = st.file_uploader("Upload a chest X-ray", type=["png", "jpg", "jpeg"])
show_cam = st.checkbox("Generate Grad-CAM for a selected finding", value=False)
selected_finding = st.selectbox("Finding for Grad-CAM", FINDINGS)

if uploaded:
    try:
        with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as tmp:
            tmp.write(uploaded.getvalue())
            image_path = tmp.name
        image = Image.open(image_path).convert("RGB")
        st.image(image, caption=uploaded.name, width=420)
        if st.button("Run research inference"):
            model, device, payload = load_checkpoint(checkpoint)
            thresholds = load_thresholds(threshold_path) if Path(threshold_path).is_file() else None
            result = predict_image(model, image_path, device,
                                   int(payload.get("config", {}).get("image_size", 320)), thresholds)
            rows = [{"finding": key, **value} for key, value in result["findings"].items()]
            st.dataframe(rows, use_container_width=True)
            st.download_button("Download JSON", json.dumps(result, indent=2),
                               file_name="pulmoai_research_prediction.json", mime="application/json")
            import csv, io
            csv_buffer = io.StringIO()
            writer = csv.DictWriter(csv_buffer, fieldnames=["finding", "probability", "threshold", "predicted_positive"])
            writer.writeheader(); writer.writerows(rows)
            st.download_button("Download CSV", csv_buffer.getvalue(),
                               file_name="pulmoai_research_prediction.csv", mime="text/csv")
            if show_cam:
                output = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
                model_name = payload.get("model_name", "densenet121")
                save_gradcam(model, model_name, image_path, selected_finding, output, device,
                             int(payload.get("config", {}).get("image_size", 320)))
                st.image(output, caption=f"Grad-CAM: {selected_finding} (interpretability aid only)")
    except Exception as exc:
        st.error(f"Could not analyze this image: {exc}")

