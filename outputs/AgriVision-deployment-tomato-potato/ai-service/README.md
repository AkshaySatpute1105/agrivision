# AgriVision AI service

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Set `AGRIVISION_MODEL_PATH` to a trained EfficientNetB0 Keras checkpoint to enable real inference. Without it, the service stays online in deterministic development mode. A production Grad-CAM implementation should target the final convolutional layer of that checkpoint.
