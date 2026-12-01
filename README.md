# PulmoAI

PulmoAI is an academic chest X-ray research prototype. The web app uses the supplied six-output Keras model exported from Kaggle.

## Six model outputs

Pneumothorax, Pleural Effusion, Cardiomegaly, Atelectasis, Pulmonary Edema, and Pneumonia. These are independent scores, not a Normal-versus-Pneumonia classifier. A score below threshold does not rule out disease.

## Model files installed

- `backend/models/model.keras` — exported Keras model
- `backend/models/findings.json` — class order and preprocessing metadata
- `backend/models/validation_thresholds.json` — validation-selected thresholds
- `backend/models/test_metrics.json` — held-out research metrics displayed in the website

The app pads images to the model's 320×320 RGB input. Model-embedded layers perform pixel rescaling and ImageNet normalization.

## Run on Windows

Use 64-bit Python 3.12. TensorFlow's supported Python range currently ends at 3.12; the previous Python 3.14 environment in this project cannot load the TensorFlow native runtime. Install the latest Microsoft Visual C++ x64 Redistributable if it is not already installed.

From the project folder, in PowerShell:

    cd backend
    py -3.12 -m venv .venv312
    .\.venv312\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    uvicorn app.main:app --reload

In a second PowerShell window:

    cd frontend
    npm install
    npm run dev

Open http://localhost:5173. API documentation is available at http://localhost:8000/docs.

If Python 3.12 is unavailable or TensorFlow still cannot load on Windows, run the backend in Linux/WSL2 or Docker instead. Native Windows TensorFlow is CPU-only for these versions.

## Patient history and PDF reports

Each prediction is saved automatically with optional patient/case details, the uploaded image, the Grad-CAM overlay when available, all six scores, and a PDF report. SQLite data is stored in `backend/history/history.sqlite3`; image files are stored under `backend/history/images/`, and PDFs under `backend/reports/`. The backend keeps the newest 20 records and removes older records and their associated files. These directories are also persisted when using Docker.

Open **History** in the website to view a diagnosis, download or regenerate its PDF, delete a record, or clear all history. The API also provides `GET /history`, `GET /history/{id}`, `GET /history/{id}/report`, `DELETE /history/{id}`, and `DELETE /history`.

The PDF includes the uploaded image, Grad-CAM overlay when available, ranked model scores, a score chart, model metadata, and the research disclaimer. Patient details and images are persisted with these reports; do not upload identifiable patient data to a public or shared deployment.

The six outputs are independent finding scores, not calibrated clinical probabilities. The report ranks and labels them as model scores to preserve their meaning.

To test the download endpoint from PowerShell, start the backend, then run:

    curl.exe -X POST http://localhost:8000/download-report -F "file=@C:\path\to\xray.jpg" -F "patient_name=Test Case" --output report.pdf

Open `report.pdf` and verify the corresponding uniquely named PDF was created under `backend/reports/`. The same feature is available from the results page in the browser.

Run backend history and report tests from `backend/` with:

    python -m unittest discover -s tests

To test end to end, run the app, analyze a JPG/PNG with optional patient details, open **History**, view the saved diagnosis, download its PDF, then delete a record or clear history. New predictions should appear at the top; after more than 20 predictions, only the newest 20 remain.

## Research and safety limits

The training labels came from NIH ChestX-ray14 radiology report text and are noisy research labels. The metrics are from one held-out dataset split, not independent clinical validation. This software is not a medical device and must not be used for diagnosis or treatment decisions. Do not upload identifiable patient images to a public or shared deployment.

## Kaggle research code

[Research workspace](research/README.md) contains the PyTorch training code and Kaggle guide for the NIH research experiments. The six-finding Keras export is bundled under `backend/models/`.

## DICOM uploads

The website accepts single-frame grayscale CR/DX DICOM files ending in `.dcm` or `.dicom`, in addition to JPG and PNG. The backend converts DICOM pixel data to a display image and discards DICOM header metadata before history storage. The converted image is still saved by the existing history feature. Multi-frame and color DICOM files are not supported. Compressed DICOM support depends on the optional pydicom decoder packages listed in `backend/requirements.txt`; reinstall requirements after updating.
