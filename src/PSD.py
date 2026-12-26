import numpy as np
import matplotlib.pyplot as plt


def weighted_percentiles(values: np.ndarray, weights: np.ndarray, percentiles=(10, 50, 90)) -> np.ndarray:
    """Compute exact weighted percentiles via linear interpolation on cumulative weights."""
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    cum_w = np.cumsum(w)
    if cum_w[-1] == 0:
        return np.array([np.nan] * len(percentiles))
    cum_pct = 100.0 * (cum_w - 0.5 * w) / cum_w[-1]
    return np.interp(percentiles, cum_pct, v)


def compute_psd_metrics(diameters: np.ndarray, weighting: str = "number") -> dict:
    """Compute D10, D50, D90, Span, Mean, and Std Dev."""
    d = np.asarray(diameters, dtype=float)
    d = d[np.isfinite(d) & (d > 0)]
    if len(d) == 0:
        return {"count": 0, "d10": np.nan, "d50": np.nan, "d90": np.nan, "span": np.nan, "mean": np.nan, "std": np.nan}

    if weighting == "volume":
        weights = d ** 3
        d10, d50, d90 = weighted_percentiles(d, weights, (10, 50, 90))
    else:
        d10, d50, d90 = np.percentile(d, [10, 50, 90])

    span = (d90 - d10) / d50 if d50 > 0 else np.nan
    return {
        "count": int(len(d)),
        "d10": float(d10),
        "d50": float(d50),
        "d90": float(d90),
        "span": float(span),
        "mean": float(np.mean(d)),
        "std": float(np.std(d)),
    }


def plot_psd_figure(diameters: np.ndarray, metrics: dict, unit: str = "µm", weighting: str = "number"):
    """Generate a publication-style dual-axis PSD histogram + cumulative undersize curve."""
    d = np.sort(np.asarray(diameters, dtype=float))
    weights = (d ** 3) if weighting == "volume" else np.ones_like(d)
    weights_pct = 100.0 * weights / np.sum(weights)
    cum_pct = np.cumsum(weights_pct)

    plt.rcParams["font.family"] = "serif"
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8), dpi=150)

    # Frequency histogram (left axis)
    bins = max(8, min(30, int(np.sqrt(len(d)) * 1.5)))
    ax1.hist(
        d,
        bins=bins,
        weights=weights_pct,
        color="#1B365D",       # Navy
        alpha=0.78,
        edgecolor="white",
        linewidth=0.8,
        label=f"{weighting.title()}-Weighted Frequency (%)",
    )
    ax1.set_xlabel(f"Equivalent Particle Diameter ({unit})", fontsize=11, fontweight="bold")
    ax1.set_ylabel(f"{weighting.title()} Frequency (%)", color="#1B365D", fontsize=11, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#1B365D")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Cumulative undersize curve (right axis)
    ax2 = ax1.twinx()
    ax2.plot(d, cum_pct, color="#008080", linewidth=2.2, label="Cumulative Undersize (%)")
    ax2.set_ylabel("Cumulative Undersize (%)", color="#008080", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="y", labelcolor="#008080")

    # D10 / D50 / D90 reference markers
    for pct, key in [(10, "d10"), (50, "d50"), (90, "d90")]:
        val = metrics[key]
        ax2.axvline(val, color="#CC5500", linestyle=":", linewidth=1.3, alpha=0.85)
        ax2.scatter([val], [pct], color="#CC5500", zorder=5, s=36)
        ax2.annotate(
            f"{key.upper()}={val:.2f}",
            xy=(val, pct),
            xytext=(6, -12 if pct == 90 else 6),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#CC5500",
        )

    ax1.set_title(
        f"Particle Size Distribution ({weighting.title()}-Weighted, n = {metrics['count']})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    return fig