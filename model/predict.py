from functools import lru_cache
from pathlib import Path

from ultralytics import YOLO

WEIGHTS = Path(__file__).parent / "best.pt"


@lru_cache(maxsize=1)
def load_model():
    return YOLO(str(WEIGHTS))


def inference(data, conf=0.25):
    result = load_model().predict(data, imgsz=640, conf=conf, verbose=False)[0]
    detections = [{"class": result.names[int(b.cls)], "confidence": round(float(b.conf), 3)}
                  for b in result.boxes]
    return result.plot(), detections
