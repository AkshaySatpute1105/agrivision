import numpy as np

def estimate_severity(confidence: float, disease_probability: float, image):
    infection = round(float(np.clip(disease_probability * 100 * (0.75 + confidence * 0.25), 0, 100)), 1)
    if infection < 20: label, health = "Low", 92
    elif infection < 50: label, health = "Medium", 78
    else: label, health = "High", 58
    return {"label": label, "infection_percentage": infection, "health_score": health, "recommendation": "Monitor the crop and rescan within 48 hours." if label == "Low" else "Remove affected leaves and apply a crop-safe fungicide within 48 hours." if label == "Medium" else "Quarantine the affected area and contact an agronomist immediately."}
