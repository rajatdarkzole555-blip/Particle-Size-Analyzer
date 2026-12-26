import math
import cv2 as cv
import pandas as pd
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")


def touches_border(mask: np.ndarray, margin: int = 2) -> bool:
    """Return True if any foreground pixel lies within `margin` pixels of the edge."""
    return bool(
        np.any(mask[:margin, :])
        or np.any(mask[-margin:, :])
        or np.any(mask[:, :margin])
        or np.any(mask[:, -margin:])
    )


def yoloseg(img, exclude_edges=True):
    assert img is not None, "Could not load image"

    result = model.predict(img, retina_masks=True, verbose=False)[0]
    rows = []
    plotted = result.plot()
    excluded_count = 0

    if result.masks is not None:
        for i, mask_tensor in enumerate(result.masks.data):
            mask = mask_tensor.cpu().numpy().astype(bool)
            ys, xs = mask.nonzero()

            if len(xs) == 0:
                continue

            if exclude_edges and touches_border(mask, margin=2):
                excluded_count += 1
                continue

            obj_id = len(rows) + 1
            area_px2 = len(xs)
            width_px = int(xs.max() - xs.min() + 1)
            height_px = int(ys.max() - ys.min() + 1)
            aspect_ratio = round(width_px / height_px, 2) if height_px > 0 else 0.0
            equiv_diameter_px = round(2 * math.sqrt(area_px2 / math.pi), 2)

            # Label object ID at centroid for Reference Object mode
            cx, cy = int(xs.mean()), int(ys.mean())
            cv.putText(plotted, f"#{obj_id}", (cx - 10, cy + 5), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv.LINE_AA)
            cv.putText(plotted, f"#{obj_id}", (cx - 10, cy + 5), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)

            row = {
                "ID": obj_id,
                "Class": result.names[int(result.boxes.cls[i])],
                "Confidence": round(float(result.boxes.conf[i]), 2),
                "Area (px²)": area_px2,
                "Eq Diameter (px)": equiv_diameter_px,
                "Width (px)": width_px,
                "Height (px)": height_px,
                "Aspect Ratio": aspect_ratio,
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    return plotted, df, excluded_count