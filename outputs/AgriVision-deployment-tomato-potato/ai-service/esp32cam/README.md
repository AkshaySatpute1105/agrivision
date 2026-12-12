# ESP32-CAM integration contract

The device can send telemetry to the Node gateway:

`POST http://<gateway>/api/iot/sensor`

```json
{
  "device_id": "esp32-cam-01",
  "temperature": 28.4,
  "humidity": 68,
  "light": 8400,
  "soil_moisture": 62,
  "crop": "tomato"
}
```

For image capture, send a multipart request to the gateway:

`POST http://<gateway>/api/prediction`

Fields: `image`, `crop`, `temperature`, `humidity`, `light`, `soil_moisture`, and `field`.

The gateway forwards the image to FastAPI, persists the response in MongoDB, and returns disease, confidence, severity, infection percentage, risk, health score, and Grad-CAM metadata.
