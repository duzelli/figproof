"""Generate realistic 'good' and 'broken' scientific figures for demonstrating figproof."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def generate_demo_figures(out_dir: Path) -> list[Path]:
    """Create 3 representative figures: 1 compliant Nature PDF and 2 flawed figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["pdf.fonttype"] = 42  # Embed TrueType fonts cleanly in PDF
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    created: list[Path] = []
    rng = np.random.default_rng(7)

    # 1. Compliant Nature single-column PDF (89 mm wide, 6.5 pt font, Okabe-Ito palette)
    fig, ax = plt.subplots(figsize=(89 / 25.4, 64 / 25.4))
    x = np.arange(4)
    ax.bar(x - 0.18, rng.uniform(4, 9, 4), width=0.34, color="#0072B2", label="Control")
    ax.bar(x + 0.18, rng.uniform(5, 11, 4), width=0.34, color="#E69F00", label="Treatment")
    ax.set_xticks(x, ["Day 1", "Day 3", "Day 7", "Day 14"])
    ax.set_ylabel("Fold Expression", fontsize=6.5)
    ax.set_title("Compliant Nature Single-Column Figure", fontsize=7.0)
    ax.tick_params(labelsize=6.0)
    ax.legend(fontsize=6.0, frameon=False)
    fig.tight_layout()
    p1 = out_dir / "fig1_compliant_nature.pdf"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # 2. Flawed categorical chart: red-green collision + low DPI PNG
    fig, ax = plt.subplots(figsize=(89 / 25.4, 64 / 25.4), dpi=110)
    ax.bar(x - 0.18, rng.uniform(3, 8, 4), width=0.34, color="#D62728", label="Wild-Type")
    ax.bar(x + 0.18, rng.uniform(4, 9, 4), width=0.34, color="#2CA02C", label="Knockout")
    ax.set_xticks(x, ["0 h", "6 h", "12 h", "24 h"])
    ax.set_ylabel("Activity (U/mL)", fontsize=7.0)
    ax.set_title("Red-Green Collision + Low DPI (110 DPI)", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    p2 = out_dir / "fig2_redgreen_lowdpi.png"
    fig.savefig(p2, dpi=110)
    plt.close(fig)
    created.append(p2)

    # 3. Flawed heatmap: perceptually distorting 'jet' rainbow colormap
    fig, ax = plt.subplots(figsize=(89 / 25.4, 68 / 25.4), dpi=300)
    yy, xx = np.mgrid[0:100, 0:100]
    field = np.sin(xx / 16.0) * np.cos(yy / 20.0) + (xx + yy) / 140.0
    im = ax.imshow(field, cmap="jet", aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=6.0)
    ax.set_title("Rainbow ('jet') Colormap Distortion", fontsize=7.0)
    ax.set_xlabel("Position X (µm)", fontsize=6.5)
    ax.set_ylabel("Position Y (µm)", fontsize=6.5)
    ax.tick_params(labelsize=6.0)
    fig.tight_layout()
    p3 = out_dir / "fig3_jet_rainbow.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    created.append(p3)

    return created


if __name__ == "__main__":
    paths = generate_demo_figures(Path("examples/demo_figures"))
    for p in paths:
        print(f"Generated {p}")
