# AgriVision

Premium IoT crop monitoring dashboard with a mock-ready disease detection flow.

## Run locally

```bash
cd client && npm install && npm run dev
cd server && npm install && npm run dev
```

## AI and IoT services

Start the services in three terminals:

```bash
cd ai-service
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

cd server
npm install
npm run dev

cd client
npm install
npm run dev
```

The React dashboard polls the Node gateway for the latest sensor and prediction state every 30 seconds. Node forwards image inference and telemetry to FastAPI, then persists prediction history and sensor readings to MongoDB. Set `AGRIVISION_MODEL_PATH` to a trained EfficientNetB0 Keras checkpoint; without it, FastAPI runs in deterministic development mode with `mock: true`.

## Deploy with Docker

1. Copy `.env.example` to `.env` and set `MONGO_URI` and `JWT_SECRET`.
2. Optionally place the trained Keras checkpoint at `ai-service/models/agrivision.keras`.
3. Run:

```bash
docker compose up -d --build
```

The dashboard is served on port 80. Nginx serves the React build and proxies `/api` to Node. Node connects to FastAPI over the internal Compose network and FastAPI stores uploaded media in the `ai-media` volume.
