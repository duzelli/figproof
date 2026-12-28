"""Shared deterministic Matplotlib/Pillow figure generators for tests."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def render_categorical_plot(
    out_path: Path,
    colors: list[str],
    *,
    dpi: int = 300,
    width_mm: float = 89.0,
    height_mm: float = 65.0,
    font_pt: float = 7.0,
) -> Path:
    """Render a clean categorical multi-series bar/line figure to PNG or PDF."""
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4), dpi=dpi)
    x = np.arange(4)
    bar_w = 0.72 / len(colors)
    rng = np.random.default_rng(42)
    for idx, color in enumerate(colors):
        vals = rng.uniform(2.0, 9.0, size=4)
        ax.bar(x + idx * bar_w, vals, width=bar_w, color=color, label=f"Group {idx + 1}")
    ax.set_xlabel("Condition", fontsize=font_pt)
    ax.set_ylabel("Response (a.u.)", fontsize=font_pt)
    ax.tick_params(labelsize=font_pt)
    ax.legend(fontsize=font_pt, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def render_heatmap(
    out_path: Path,
    cmap: str,
    *,
    dpi: int = 300,
    width_mm: float = 89.0,
    height_mm: float = 70.0,
    font_pt: float = 7.0,
) -> Path:
    """Render a smooth 2D scalar-field heatmap with colorbar using the specified Matplotlib cmap."""
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4), dpi=dpi)
    yy, xx = np.mgrid[0:100, 0:100]
    data = np.sin(xx / 18.0) * np.cos(yy / 22.0) + (xx + yy) / 140.0
    im = ax.imshow(data, cmap=cmap, aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=font_pt)
    ax.set_xlabel("X (mm)", fontsize=font_pt)
    ax.set_ylabel("Y (mm)", fontsize=font_pt)
    ax.tick_params(labelsize=font_pt)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def load_rgb_array(path: Path) -> np.ndarray:
    """Load a raster image file as an (H, W, 3) uint8 RGB NumPy array."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)
