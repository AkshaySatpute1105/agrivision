# AgriVision AI module

This is an independent AI module. It does not modify the existing React frontend, Express backend, MongoDB models, or the existing `ai-service` directory.

## Dataset

Download the PlantVillage dataset separately and place it under:

```text
AI/dataset/plantvillage/
```

The scanner automatically finds image files, derives crop and disease labels from folder names, skips unreadable images, removes duplicates by SHA-256 hash, and writes `AI/outputs/dataset_report.json`. It creates a stratified 70/15/15 split and writes the manifest to `AI/outputs/dataset_manifest.json`.

Use this layout so all five sources can be merged without changing code:

```text
AI/dataset/plantvillage/                 # existing Tomato + Potato PlantVillage folders
AI/dataset/paddy_doctor/                 # Paddy Doctor / Rice images
AI/dataset/wfd2020/                      # WFD2020 / Wheat images
AI/dataset/cotton_plant_disease/         # Cotton Plant Disease Dataset images
```

Recommended sources are [Paddy Doctor on Kaggle](https://www.kaggle.com/c/paddy-disease-classification), [WFD2020](https://wfd.sysbio.ru/index.html), and the [Cotton Plant Disease Dataset](https://www.kaggle.com/datasets/dhamur/cotton-plant-disease). WFD2020 requires completing its access form. Downloaded files must be placed locally because Kaggle authentication and dataset licenses are user-specific.

## Install

```bash
cd AI
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Train and evaluate

```bash
python -m AI.train
python -m AI.evaluation
```

The training pipeline uses EfficientNetB0 with ImageNet weights, a frozen-backbone stage, AdamW, augmentation only for training, caching, prefetching, early stopping, checkpointing, reduce-on-plateau, TensorBoard, and a fine-tuning stage.

Generated model artifacts:

```text
AI/models/model.keras
AI/models/class_names.json
AI/models/training_history.json
AI/models/model_summary.txt
AI/outputs/confusion_matrix.png
AI/outputs/accuracy_curves.png
AI/outputs/loss_curves.png
AI/outputs/classification_report.json
AI/outputs/dataset_report.json
AI/outputs/<crop>_evaluation.json
AI/outputs/<crop>_roc_curves.png
```

## FastAPI

Run from the project root:

```bash
uvicorn AI.api.main:app --host 0.0.0.0 --port 8010
```

Endpoints:

- `GET /health`
- `GET /model-info`
- `POST /predict` with multipart field `file`
- `GET /gradcam/{filename}`

Example response:

```json
{
  "crop": "Tomato",
  "disease": "tomato_late_blight",
  "confidence": 98.72,
  "top_predictions": [],
  "prediction_time_ms": 42.1,
  "grad_cam_path": "AI/outputs/heatmaps/heatmap_123.jpg"
}
```

To integrate later, point the existing gateway's AI service URL to this FastAPI service. No frontend or Express changes are required for the module itself.
