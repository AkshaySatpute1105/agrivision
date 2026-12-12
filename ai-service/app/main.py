"""AgriVision AI + IoT service.

The model loader is intentionally lazy: the API can run in a development/mock
mode without TensorFlow weights, while the same contract is ready for a trained
EfficientNetB0 checkpoint in production.
"""
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import os, uuid
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from PIL import Image

from .inference import CropDiseaseModel
from .risk import calculate_risk
from .severity import estimate_severity

BASE_DIR = Path(__file__).resolve().parent.parent
MEDIA_DIR = BASE_DIR / "media"
MEDIA_DIR.mkdir(exist_ok=True)
app = FastAPI(title="AgriVision AI Service", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
model = CropDiseaseModel()
history: list[dict] = []
sensor_history: list[dict] = []

class SensorPayload(BaseModel):
    device_id: str = "esp32-cam-01"
    temperature: float = Field(..., ge=-20, le=80)
    humidity: float = Field(..., ge=0, le=100)
    light: float = Field(..., ge=0)
    soil_moisture: float = Field(..., ge=0, le=100)
    crop: str = "tomato"
    timestamp: Optional[datetime] = None

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model.loaded, "mock_mode": not model.loaded}

@app.post("/sensor")
def sensor(payload: SensorPayload):
    item = payload.model_dump()
    item["light_intensity"] = item.pop("light")
    item["recorded_at"] = (payload.timestamp or datetime.now(timezone.utc)).isoformat()
    risk = calculate_risk(item, history)
    item["risk"] = risk["level"]
    sensor_history.append(item)
    del sensor_history[:-500]
    return {"sensor": item, "risk": risk}

@app.post("/predict")
async def predict(file: UploadFile = File(...), crop: str = Form("tomato"), temperature: float = Form(28.0), humidity: float = Form(65.0), light: float = Form(8000.0), soil_moisture: float = Form(60.0)):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(415, "Upload a JPEG, PNG, or WEBP crop image")
    raw = await file.read()
    try:
        image = Image.open(__import__("io").BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, "Invalid image") from exc
    image_id = f"{uuid.uuid4().hex}_{file.filename or 'crop.jpg'}"
    image_path = MEDIA_DIR / image_id
    image.save(image_path)
    prediction = model.predict(image, crop.lower())
    severity = estimate_severity(prediction["confidence"], prediction["disease_probability"], image)
    sensor = {"temperature": temperature, "humidity": humidity, "light_intensity": light, "soil_moisture": soil_moisture}
    risk = calculate_risk(sensor, history)
    result = {"id": uuid.uuid4().hex, "crop": crop.lower(), "image": f"/media/{image_id}", "disease": prediction["disease"], "confidence": round(prediction["confidence"] * 100, 2), "severity": severity["label"], "infection_percentage": severity["infection_percentage"], "risk": risk["level"], "risk_score": risk["score"], "health_score": severity["health_score"], "recommendation": severity["recommendation"], "grad_cam": prediction["grad_cam"], "mock": not model.loaded, "timestamp": datetime.now(timezone.utc).isoformat()}
    history.append(result)
    del history[:-500]
    return result

@app.get("/history")
def get_history(limit: int = 50):
    return {"data": history[-limit:][::-1]}

@app.get("/latest")
def latest():
    return {"prediction": history[-1] if history else None, "sensor": sensor_history[-1] if sensor_history else None}

@app.get("/media/{filename}")
def media(filename: str):
    path = MEDIA_DIR / Path(filename).name
    if not path.exists(): raise HTTPException(404, "Image not found")
    return FileResponse(path)
