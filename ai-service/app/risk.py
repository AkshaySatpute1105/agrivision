def calculate_risk(sensor: dict, history: list[dict]):
    score = 0
    temp = float(sensor.get("temperature", 28)); humidity = float(sensor.get("humidity", 65)); moisture = float(sensor.get("soil_moisture", 60))
    if temp > 32 or temp < 15: score += 25
    if 70 <= humidity <= 95: score += 25
    if moisture < 35: score += 25
    if any(item.get("severity") in {"Medium", "High"} for item in history[-5:]): score += 25
    level = "High" if score >= 60 else "Medium" if score >= 30 else "Low"
    return {"level": level, "score": score}
