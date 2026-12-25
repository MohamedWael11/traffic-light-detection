# Traffic Light Detection

Detects traffic lights and their state from images, camera photos and videos using YOLOv8n.

**Demo:** add the deployed app link here (optional).

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Dataset
LISA Traffic Lights (Roboflow, version 2, CC BY 4.0), 14 classes.

## Training
YOLOv8n, 640 px, 30% of the training data, up to 15 epochs (limited free GPU).

## Results
| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validation | 0.621 | 0.299 | 0.311 | 0.189 |
| Test | 0.626 | 0.332 | 0.336 | 0.208 |

## Limitations
Low recall: many lights are missed. Not for real driving decisions.
