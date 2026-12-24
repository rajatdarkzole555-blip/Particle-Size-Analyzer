import streamlit as sl
import cv2 as cv
import pandas as pd
import numpy as np
from src.segmentation import cvseg
from src.yolo_segmentation import yoloseg

sl.title("Particle Size And Object Analyzer")
uploaded_file = sl.sidebar.file_uploader("Choose an Image", type = ['png','jpg','jpeg'])
method = sl.sidebar.radio("Detection Method", ["Watershed", "YOLOv8-seg"])

if method == "Watershed":
    fg_ratio = sl.sidebar.slider(
        "Watershed Foreground Threshold", 0.1, 0.9, 0.7, 0.05
    )

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv.imdecode(file_bytes, cv.IMREAD_COLOR)

    if img is None:
        sl.error("Could not decode the uploaded image. Please try another file.")
    else:
        if method == "Watershed":
            light_bg = sl.sidebar.checkbox("Light background (dark objects)", value=True)
            processed_img, df = cvseg(img, dist_ratio=fg_ratio, light_bg=light_bg)
        else:
            with sl.spinner("Running YOLOv8-seg..."):
                processed_img, df = yoloseg(img)

        col1, col2 = sl.columns(2)
        with col1:
            sl.subheader("Original Image")
            sl.image(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        with col2:
            sl.subheader(f"Segmented ({method})")
            sl.image(cv.cvtColor(processed_img, cv.COLOR_BGR2RGB))

        if not df.empty:
            m1, m2, m3 = sl.columns(3)
            m1.metric("Objects Detected", len(df))
            m2.metric("Mean Eq Diameter (px)", f"{df['Eq Diameter (px)'].mean():.2f}")
            m3.metric("Mean Area (px²)", f"{df['Area (px²)'].mean():.1f}")

            sl.subheader("Measurements")
            sl.dataframe(df)

            csv_data = df.to_csv(index=False).encode("utf-8")
            sl.download_button(
                label="Download CSV",
                data=csv_data,
                file_name=f"measurements_{method.lower()}.csv",
                mime="text/csv",
            )
        else:
            sl.warning("No objects were detected. Try adjusting the threshold or switching methods.")
else:
    sl.info("Upload an image from the sidebar to get started.")

