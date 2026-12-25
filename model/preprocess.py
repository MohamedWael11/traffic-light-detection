import cv2
import numpy as np


def load_image(file):
    data = np.frombuffer(file.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)  # BGR, as YOLO expects
