from __future__ import annotations
import logging, time
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from ..config import SETTINGS, ensure_directories
from ..predict import Predictor
from ..utils.logging_config import configure_logging

ensure_directories(SETTINGS)
logger = configure_logging(SETTINGS.log_dir)
app = FastAPI(title="AgriVision AI", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
_predictor: Predictor | None = None

def predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor(SETTINGS)
    return _predictor

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_available": SETTINGS.model_path.exists(), "model_path": str(SETTINGS.model_path)}

@app.get("/model-info")
def model_info() -> dict:
    if not SETTINGS.class_names_path.exists():
        return {"model_available": False, "classes": [], "image_size": SETTINGS.image_size}
    import json
    return {"model_available": SETTINGS.model_path.exists(), "model_path": str(SETTINGS.model_path), "classes": json.loads(SETTINGS.class_names_path.read_text(encoding="utf-8")), "image_size": SETTINGS.image_size}

@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if file.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, WEBP, or BMP image")
    if not SETTINGS.model_path.exists():
        raise HTTPException(status_code=503, detail="Model is not trained yet")
    raw = await file.read()
    try:
        image = Image.open(__import__("io").BytesIO(raw)).convert("RGB")
        logger.info("Prediction request: %s", file.filename)
        result = predictor().predict(image)
        return result
    except Exception as exc:
        logger.exception("Prediction error")
        raise HTTPException(status_code=400, detail="Unable to process image") from exc

@app.get("/gradcam/{filename}")
def gradcam(filename: str):
    path = SETTINGS.heatmap_dir / Path(filename).name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Heatmap not found")
    return FileResponse(path)
