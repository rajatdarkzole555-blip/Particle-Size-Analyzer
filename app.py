import streamlit as sl
import cv2 as cv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.segmentation import cvseg
from src.yolo_segmentation import yoloseg
from src.PSD import compute_psd_metrics, plot_psd_figure
from src.calibration import compute_scale_from_reference, apply_calibration

sl.title("Particle Size And Object Analyzer")

# --- 1. Sidebar: Upload & Detection Controls ---
uploaded_file = sl.sidebar.file_uploader("Choose an Image", type=["png", "jpg", "jpeg"])
method = sl.sidebar.radio("Detection Method", ["Watershed", "YOLOv8-seg"])

if method == "Watershed":
    fg_ratio = sl.sidebar.slider("Watershed Foreground Threshold", 0.1, 0.9, 0.7, 0.05)
    light_bg = sl.sidebar.checkbox("Light background (dark objects)", value=True)

exclude_edges = sl.sidebar.checkbox("Exclude border-touching objects", value=True)

# --- 2. Sidebar: Calibration Mode Selection ---
sl.sidebar.subheader("Spatial Calibration")
cal_mode = sl.sidebar.radio(
    "Calibration Mode",
    ["Pixels (Uncalibrated)", "Known Scale (µm/px or mm/px)", "Reference Object"],
)

unit = "px"
unit_per_px = None
exclude_ref_id = None

if cal_mode == "Known Scale (µm/px or mm/px)":
    unit = sl.sidebar.selectbox("Unit", ["µm", "mm"])
    scale_method = sl.sidebar.radio("Input via", ["Direct factor", "Scale bar"])
    if scale_method == "Direct factor":
        unit_per_px = sl.sidebar.number_input(
            f"{unit} per pixel", min_value=0.0001, value=1.0, format="%.4f"
        )
    else:
        bar_real = sl.sidebar.number_input(f"Scale bar length ({unit})", min_value=0.01, value=100.0)
        bar_px = sl.sidebar.number_input("Scale bar length (pixels)", min_value=1.0, value=200.0)
        unit_per_px = bar_real / bar_px

# --- 3. Main Pipeline (only runs when an image is uploaded) ---
if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv.imdecode(file_bytes, cv.IMREAD_COLOR)

    if img is None:
        sl.error("Could not decode the uploaded image. Please try another file.")
        sl.stop()

    # Run Segmentation
    if method == "Watershed":
        processed_img, raw_df, excluded_count = cvseg(
            img, dist_ratio=fg_ratio, light_bg=light_bg, exclude_edges=exclude_edges
        )
    else:
        with sl.spinner("Running YOLOv8-seg..."):
            processed_img, raw_df, excluded_count = yoloseg(img, exclude_edges=exclude_edges)

    # Display Original vs Segmented
    col1, col2 = sl.columns(2)
    with col1:
        sl.subheader("Original Image")
        sl.image(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    with col2:
        sl.subheader(f"Segmented ({method})")
        sl.image(cv.cvtColor(processed_img, cv.COLOR_BGR2RGB))

    if raw_df.empty:
        sl.warning("No valid objects were detected. Try adjusting the threshold or unchecking border exclusion.")
        sl.stop()

    # Reference Object Calibration
    if cal_mode == "Reference Object":
        ID_COL = "ID"
        DIAM_COL = "Eq Diameter (px)"

        unit = sl.sidebar.selectbox("Unit", ["mm", "µm"])
        ref_id = sl.sidebar.selectbox(
            "Reference Object ID (shown on overlay)", raw_df[ID_COL].tolist()
        )
        known_size = sl.sidebar.number_input(
            f"True diameter of Object #{ref_id} ({unit})", min_value=0.001, value=24.26, format="%.3f"
        )
        drop_ref = sl.sidebar.checkbox("Exclude reference object from stats", value=True)
        unit_per_px = compute_scale_from_reference(
            raw_df, ref_id, known_size, id_col=ID_COL, diam_col=DIAM_COL
        )
        exclude_ref_id = ref_id if drop_ref else None
        sl.sidebar.caption(f"Computed scale: **{unit_per_px:.4f} {unit}/px**")

    # Apply Calibration
    output_df = apply_calibration(raw_df, unit_per_px, unit, exclude_ref_id=exclude_ref_id)

    if output_df.empty:
        sl.warning("No particles remaining after excluding the reference object.")
        sl.stop()

    # --- 4. PSD Metrics & Chart ---
    sl.subheader("Particle Size Distribution (PSD)")
    weighting = sl.radio("PSD Weighting", ["number", "volume"], horizontal=True)
    metrics = compute_psd_metrics(output_df["diameter"].values, weighting=weighting)

    c1, c2, c3, c4, c5 = sl.columns(5)
    c1.metric(
        "Valid Particles",
        f"{metrics['count']}",
        delta=f"-{excluded_count} border" if excluded_count else None,
        delta_color="off",
    )
    c2.metric("D10", f"{metrics['d10']:.2f} {unit}")
    c3.metric("D50 (Median)", f"{metrics['d50']:.2f} {unit}")
    c4.metric("D90", f"{metrics['d90']:.2f} {unit}")
    c5.metric("Span", f"{metrics['span']:.2f}")

    fig = plot_psd_figure(output_df["diameter"].values, metrics, unit=unit, weighting=weighting)
    sl.pyplot(fig)
    plt.close(fig)

    # --- 5. Calibrated Summary, Table & CSV Download ---
    m1, m2 = sl.columns(2)
    m1.metric(f"Mean Eq Diameter ({unit})", f"{output_df['diameter'].mean():.2f}")
    m2.metric(f"Mean Area ({unit}²)", f"{output_df['area'].mean():.2f}")

    sl.subheader("Measurements")
    sl.dataframe(output_df)

    csv_data = output_df.to_csv(index=False).encode("utf-8")
    sl.download_button(
        label="Download CSV",
        data=csv_data,
        file_name=f"measurements_{method.lower()}_{unit}.csv",
        mime="text/csv",
    )
else:
    sl.info("Upload an image from the sidebar to get started.")