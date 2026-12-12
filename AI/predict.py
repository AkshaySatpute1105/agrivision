from __future__ import annotations
import json, time
from pathlib import Path
from PIL import Image
import numpy as np
import tensorflow as tf
from .config import SETTINGS, Settings, ensure_directories
from .gradcam import generate_gradcam

class Predictor:
    def __init__(self, settings: Settings = SETTINGS):
        ensure_directories(settings)
        if not settings.model_path.exists():
            raise FileNotFoundError(f"Model not found at {settings.model_path}. Run training first.")
        self.settings = settings
        self.model = tf.keras.models.load_model(settings.model_path)
        self.class_names = json.loads(settings.class_names_path.read_text(encoding="utf-8"))

    def predict(self, image: Image.Image, save_heatmap: bool = True) -> dict:
        started = time.perf_counter()
        prepared = np.asarray(image.convert("RGB").resize(self.settings.image_size), dtype=np.float32) / 255.0
        probabilities = self.model.predict(np.expand_dims(prepared, axis=0), verbose=0)[0]
        ranking = np.argsort(probabilities)[::-1][:3]
        top_predictions = [{"disease": self.class_names[int(index)], "confidence": round(float(probabilities[index]) * 100, 2)} for index in ranking]
        class_index = int(ranking[0])
        heatmap = None
        if save_heatmap:
            heatmap_path = self.settings.heatmap_dir / f"heatmap_{int(time.time() * 1000)}.jpg"
            heatmap = str(generate_gradcam(self.model, image, class_index, heatmap_path))
        return {"crop": self.class_names[class_index].split("_")[0].title(), "disease": self.class_names[class_index], "confidence": top_predictions[0]["confidence"], "top_predictions": top_predictions, "prediction_time_ms": round((time.perf_counter() - started) * 1000, 2), "grad_cam_path": heatmap}

def predict_file(path: str | Path, settings: Settings = SETTINGS) -> dict:
    return Predictor(settings).predict(Image.open(path))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run AgriVision prediction")
    parser.add_argument("image")
    args = parser.parse_args()
    print(json.dumps(predict_file(args.image), indent=2))
