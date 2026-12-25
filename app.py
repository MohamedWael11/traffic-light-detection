import tempfile
from pathlib import Path

import cv2
import streamlit as st

from model.predict import inference
from model.preprocess import load_image

st.set_page_config(page_title="Traffic Light Detection")
st.title("Traffic Light Detection")
conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
mode = st.radio("Input", ["Image", "Camera", "Video"], horizontal=True)

if mode in ("Image", "Camera"):
    file = (st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
            if mode == "Image" else st.camera_input("Take a photo"))
    if file:
        annotated, detections = inference(load_image(file), conf)
        st.image(annotated, channels="BGR")
        if detections:
            st.dataframe(detections)
        else:
            st.info("No traffic lights detected.")
else:
    file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    step = st.number_input("Process every Nth frame", 1, 30, 5)
    if file and st.button("Run detection"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.name).suffix) as tmp:
            tmp.write(file.getvalue())
        video = cv2.VideoCapture(tmp.name)
        frame_slot, table_slot = st.empty(), st.empty()
        index = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if index % step == 0:
                annotated, detections = inference(frame, conf)
                frame_slot.image(annotated, channels="BGR")
                table_slot.dataframe(detections)
            index += 1
        video.release()
        Path(tmp.name).unlink()
        st.success("Done")
