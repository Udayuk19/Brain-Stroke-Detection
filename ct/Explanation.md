# Brain Stroke Detection System

This document explains how the project is organized, the technologies used, the design choices, and how each major file/module contributes to the system.

**Quick orientation**
- **Repo root**: high-level docs, Docker, requirements and `models/` (pretrained artifacts).
- **Core code**: `src/` contains application and model code.
- **Web UI**: `src/webapp` is the Flask UI used during demos and integration.
- **Models**: `models/brain_stroke.h5` and `models/unet_segmentation.pth` are the pre-trained artifacts used at runtime.

**What I built (high level)**
- An end-to-end inference and reporting system for brain CT/MRI stroke detection including:
  - Image preprocessing and validation pipeline.
  - A 5-class classifier (VGG-based) for diagnosis.
  - A U-Net segmenter for lesion localization.
  - Explainability (Grad-CAM) and uncertainty estimation.
  - Metadata fusion utilities to combine clinical metadata with image features.
  - A Flask web application for uploads, visualization and PDF/HTML reporting.
  - Integration adapters for PACS/EMR and monitoring/validation tooling for production readiness.

**Training data**
- The models were trained on a labeled brain CT/MRI dataset obtained from Kaggle. The repository includes the trained artifacts in `models/` but not the raw dataset; training and validation were done off-repo using that Kaggle dataset as the source of labeled examples.

**Tech stack / libraries**
- Python 3.8+.
- Numerical & image processing: `numpy`, `opencv-python`, `scikit-image`, `Pillow`.
- Deep learning: supports both TensorFlow/Keras (`tensorflow`) and PyTorch (`torch`, `torchvision`) models.
- Web: `Flask`.
- DICOM / PACS: `pydicom`, `pynetdicom` (integration code supports graceful fallback if not installed).
- Reporting: `reportlab` and `pdfkit` (optional) for PDF generation.
- CI/test: `pytest` tests under `tests/`.

**How the system was created (development steps and decisions)**
- Designed components as replaceable modules: `ct_system` package contains small, testable modules (preprocessing, classifier, unet, gradcam, uncertainty, metadata_fusion).
- Chose to support both TF/Keras and PyTorch model formats so team can swap or update model implementations without rewriting the serving code.
- Web UI built in Flask to keep the demo and integration simple; PDF generation uses `reportlab` for deterministic results, with `pdfkit` (wkhtmltopdf) as optional enhancement.
- Integration components (PACS/EMR) are written to work in both real environments and in test/mocked modes — to make development and demos robust without hospital access.

**Project layout (important files and roles)**
- `README.md` — high-level project overview, install/run guidance.
- `requirements.txt` & `deployment_requirements.txt` — Python dependencies (core + deployment extras).
- `Dockerfile`, `docker-compose.yml` — containerized deployment.
- `models/` — pretrained models used by the system (`brain_stroke.h5`, `unet_segmentation.pth`).

- `src/ct_system/`
  - `preprocessing.py`: image loaders (DICOM + standard formats), extensive preprocessing pipelines and validators (`load_image`, `advanced_preprocess`, `preprocess_for_both_models`, `is_brain_ct_scan`). Key development notes:
    - Robust DICOM reading with fallbacks for malformed pixel buffers and bit-depth handling.
    - Crop, equalize_hist (CLAHE), resize and normalization pipelines for both segmentation (224×224) and classification (250×250).
    - `is_brain_ct_scan` implements heuristic checks (edges, aspect ratio, intensity statistics) to reject wrong uploads.

  - `image_classifier.py`: wrapper for the 5-class VGG-based classifier. Key points:
    - Tries to load TensorFlow/Keras `.h5` model; supports PyTorch `.pth` variant using `torchvision` VGG19 with a custom classifier head.
    - `VGGClassifier.predict_image(img)` returns a dict `{label, prob, class_probs, predicted_class}`. Includes a deterministic fallback for development if no model is present.

  - `unet.py`: U-Net implementation and `UNetSegmenter` wrapper.
    - Implements a full U-Net (encoder/decoder, DoubleConv, Up/Down blocks).
    - `UNetSegmenter._load_model` tries to load `models/unet_segmentation.pth` and falls back to a safe placeholder that returns a soft center blob for demos/tests.

  - `gradcam.py`: explainability utilities.
    - Provides a self-contained Grad-CAM/Grad-CAM++ implementation with fallbacks when `torch` is unavailable.
    - `explain(...)` and `heatmap_to_base64(...)` produce overlay images encoded as base64 for embedding in the web UI and PDFs.

  - `uncertainty.py`: uncertainty estimators.
    - Supports MC-Dropout when `torch` is available; otherwise bootstrap/ensemble fallbacks.
    - `estimate_uncertainty(model_callable, inputs, ...)` returns mean, std, samples and confidence intervals.

  - `metadata_fusion.py`: merges numeric image-derived features with clinical metadata (age, hypertension, diabetes, gender).
    - Produces normalized, interaction and polynomial features used by downstream fusion or re-training.

- `src/webapp/app.py` — Flask application and the main demo/service.
  - Loads `UNetSegmenter()` and `VGGClassifier()` on start (singletons), exposes endpoints:
    - `/` — dashboard HTML (`templates/index.html`).
    - `/predict` (POST) — main inference endpoint that:
      - Validates uploaded file, reads metadata fields, saves to `tmp/`.
      - Calls `preprocessing.preprocess_for_both_models` to obtain images for classification and segmentation.
      - Runs segmentation (`SEG.predict`) and classification (`VGG.predict_image`).
      - Computes feature fusion, uncertainty (via `uncertainty.estimate_uncertainty`), Grad-CAM, segmentation visualizations, and returns a JSON response with embedded base64 visualizations.
    - `/generate_report/<prediction_id>` and `/export_html/<prediction_id>` provide PDF/HTML report generation (ReportLab and optional `pdfkit`).
    - `/health` health-check endpoint used by Docker health checks and tests.
  - The app includes helpers for: segmentation visualizations, feature visualizations, model comparison plots, and a background temporary-file cleanup thread.

- `src/integration/pacs_emr_integration.py` — PACS/EMR integration adapter.
  - `PACSInterface`: uses `pynetdicom` when available; falls back to a mock implementation for development.
  - `EMRInterface`: wraps RESTful EMR APIs (configurable `api_url`, `api_key`), includes `push_diagnosis_report`, `get_patient_demographics`, `update_patient_record`.
  - Written so integration tests and demos work even without hospital systems.

- `src/monitoring/model_monitor.py` — monitoring and alerting service.
  - Tracks predictions in an SQLite DB, computes rolling performance metrics and data drift, and writes alerts to the DB/log.
  - Designed to run as a periodic process (`--continuous`) or single-run check.

- `src/validation/validate_models.py` — validators and evaluation harness.
  - `ModelValidator` loads models and computes classification & segmentation metrics on an organized dataset (directory per class).
  - Produces confusion matrices, saves `validation_report.json` and diagnostic plots.

- `tests/` — automated tests
  - `test_basic.py` — unit-style test that runs preprocessing and the U-Net placeholder.
  - `test_deployment.py` — a suite that exercises `app.health`, Dockerfile presence, importability of validation/monitoring/integration modules (contains a few expectations that may be intentionally strict; used as a smoke-test for demos).
  - `test_pacs_emr.py`, `test_predict.py` — additional tests (refer to test files for details).

**Development notes / rationale**
- Modularity: each responsibility is a separate module so you can iterate on models (retrain in TF/PyTorch), swap the classifier, or replace preprocessing with minimal changes.
- Robustness: code anticipates missing optional libraries (e.g., `pydicom`, `pynetdicom`, `torch`, `tensorflow`) and falls back to safe behaviors so demos and CI do not fail catastrophically.
- Reproducible reporting: `reportlab` is used for deterministic PDFs; `pdfkit` is optional for visually richer HTML->PDF conversion.

**How to run locally (dev/demo)**
- Create and activate virtual env (Windows PowerShell):

  - Command to prepare environment: `python -m venv venv` then `& venv\Scripts\Activate.ps1`
  - Install dependencies: `pip install -r requirements.txt`

- Start the webapp (dev): `cd src/webapp` then `python app.py`.

- Health check: `curl http://localhost:5000/health` (or use browser to inspect `/`).



**Testing and validation**
- Unit tests in `tests/` provide a smoke test for important components. Run them with: `python -m pytest tests/`.

- Validation flow (for a labeled dataset): `python src/validation/validate_models.py --dataset <path> --output validation_report.json`.

**Appendix: per-file quick map**
- `README.md` — overview & run instructions.
- `DEPLOYMENT_GUIDE.md` — deployment checklist and environment variables.
- `Dockerfile`, `docker-compose.yml` — containerization.
- `src/webapp/app.py` — app, endpoints, visualization + PDF generation.
- `src/ct_system/preprocessing.py` — loading, DICOM fallback, validators, pipelines.
- `src/ct_system/image_classifier.py` — VGG wrapper, TF/PyTorch compatibility.
- `src/ct_system/unet.py` — U-Net implementation and wrapper.
- `src/ct_system/gradcam.py` — explainability.
- `src/ct_system/uncertainty.py` — uncertainty estimation utilities.
- `src/ct_system/metadata_fusion.py` — feature enrichment from metadata.
- `src/integration/pacs_emr_integration.py` — PACS/EMR adapters (real + mock).
- `src/monitoring/model_monitor.py` — DB-backed monitor and data drift detection.
- `src/validation/validate_models.py` — validation & reporting harness.
- `tests/*` — automated tests and deployment smoke tests.

