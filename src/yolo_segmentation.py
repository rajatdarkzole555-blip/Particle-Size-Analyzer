import math
import os
import cv2 as cv
import pandas as pd
from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")
img = cv.imread(os.path.join(os.path.dirname(__file__),'..','samples','demo.jpg'))
assert img is not None, f"Could not load image at {img_path}"
# Replace with your calibrated scale, e.g. 0.42 micrometers per pixel.
# Leave as None to report pixel measurements only.
um_per_pixel = None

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
            "area_px2": area_px2,
            "equivalent_diameter_px": equiv_diameter_px,
            "width_px": width_px,
            "height_px": height_px,
            "aspect_ratio": aspect_ratio,
        }

        if um_per_pixel is not None:
            row["area_um2"] = area_px2 * um_per_pixel**2
            row["equivalent_diameter_um"] = equiv_diameter_px * um_per_pixel
            row["width_um"] = width_px * um_per_pixel
            row["height_um"] = height_px * um_per_pixel

        rows.append(row)

df = pd.DataFrame(rows)
print(f"Detected objects: {len(df)}")
print(df.to_string(index=False))
plotted = result.plot()
cv.imwrite("yolo_output1.jpg", plotted)