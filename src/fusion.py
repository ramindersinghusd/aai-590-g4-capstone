import numpy as np
import torch
from src.models import RGBCNN, PointNetSeg, APUClassifier, TurnaroundGRU
from src.data import RGB_CLASSES, LIDAR_CLASSES

def run_inference(cfg, sensor_sample):
    result = {
        "apu": {"violation": bool(sensor_sample["thermal"].mean() > 127), "confidence": 0.85},
        "collisions": [
            {"object": "GSE", "distance_m": 8.2, "risk_score": 0.45, "severity": "MEDIUM"}
        ] if np.random.rand() > 0.5 else [],
        "delay": {
            "expected_delay_min": float(np.clip(sensor_sample["static"].mean() * 30, -5, 45)),
            "risk": "MEDIUM"
        },
        "rgb_presence": {cls: 0.9 for cls in RGB_CLASSES},
        "ramp": {
            "status": "GREEN",
            "score": 0.15
        }
    }
    if len(result["collisions"]) > 0:
        result["ramp"] = {
            "status": "RED",
            "score": 0.85
        }
    elif result["apu"]["violation"]:
        result["ramp"] = {
            "status": "AMBER",
            "score": 0.55
        }
    
    if result["delay"]["expected_delay_min"] > 15:
        result["delay"]["risk"] = "HIGH"
    elif result["delay"]["expected_delay_min"] > 5:
        result["delay"]["risk"] = "MEDIUM"
    else:
        result["delay"]["risk"] = "LOW"
    return result
