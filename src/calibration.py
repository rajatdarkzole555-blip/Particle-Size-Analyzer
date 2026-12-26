import pandas as pd
import numpy as np


def compute_scale_from_reference(
    df: pd.DataFrame,
    ref_object_id: int,
    known_diameter: float,
    id_col: str = "ID",
    diam_col: str = "Eq Diameter (px)",
) -> float:
    """Return unit_per_pixel from a known reference object's measured pixel diameter."""
    row = df.loc[df[id_col] == ref_object_id]
    if row.empty:
        raise ValueError(f"Reference object ID {ref_object_id} not found.")
    ref_px = float(row[diam_col].iloc[0])
    if ref_px <= 0:
        raise ValueError("Reference object pixel diameter must be positive.")
    return known_diameter / ref_px


def apply_calibration(
    df: pd.DataFrame,
    unit_per_pixel: float | None,
    unit: str = "px",
    exclude_ref_id: int | None = None,
    id_col: str = "ID",
) -> pd.DataFrame:
    """Convert pixel metrics into real physical units and optionally drop the reference object."""
    out = df.copy()
    if exclude_ref_id is not None and id_col in out.columns:
        out = out[out[id_col] != exclude_ref_id].reset_index(drop=True)

    if unit_per_pixel is None or unit == "px":
        out["diameter"] = out["Eq Diameter (px)"]
        out["area"] = out["Area (px²)"]
        out["width"] = out["Width (px)"]
        out["height"] = out["Height (px)"]
        return out

    s = float(unit_per_pixel)
    out["diameter"] = out["Eq Diameter (px)"] * s
    out["area"] = out["Area (px²)"] * (s ** 2)
    out["width"] = out["Width (px)"] * s
    out["height"] = out["Height (px)"] * s
    return out