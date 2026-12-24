import math
import os
import cv2 as cv
import pandas as pd
from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")

def yoloseg(img, um_per_pixel = None):
    assert img is not None, f"Could not load image"
    # Replace with your calibrated scale, e.g. 0.42 micrometers per pixel.
    # Leave as None to report pixel measurements only.

    result = model.predict(img, retina_masks=True, verbose=False)[0]
    rows = []

    if result.masks is not None:
        for i, mask_tensor in enumerate(result.masks.data):
            mask = mask_tensor.cpu().numpy().astype(bool)
            ys, xs = mask.nonzero()

            if len(xs) == 0:
                continue

            area_px2 = len(xs)
            width_px = xs.max() - xs.min() + 1
            height_px = ys.max() - ys.min() + 1
            aspect_ratio = max(width_px, height_px) / min(width_px, height_px)
            equiv_diameter_px = 2 * math.sqrt(area_px2 / math.pi)

            row = {
                "object_id": i + 1,
                "class": result.names[int(result.boxes.cls[i])],
                "confidence": float(result.boxes.conf[i]),
                "Area (px²)": area_px2,
                "Eq Diameter (px)": equiv_diameter_px,
                "Width (px)": width_px,
                "Height (px)": height_px,
                "Aspect Ratio": aspect_ratio,
            }

            if um_per_pixel is not None:
                row["area_um2"] = area_px2 * um_per_pixel**2
                row["Eq Diameter (px)"] = equiv_diameter_px * um_per_pixel
                row["Width (px)"] = width_px * um_per_pixel
                row["Height (px)"] = height_px * um_per_pixel

            rows.append(row)

    df = pd.DataFrame(rows)
    plotted = result.plot()
    return plotted, df