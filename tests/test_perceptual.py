"""Empirical vision-science tests on real Matplotlib scientific figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from figproof.models import CVDType, Severity
from figproof.perceptual import analyze_perceptual, detect_rainbow_colormap
from tests.conftest import load_rgb_array, render_categorical_plot, render_heatmap

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
BAD_RED_GREEN = ["#D62728", "#2CA02C"]


def test_red_green_bar_chart_fails_deuteranopia_and_protanopia(tmp_path: Path) -> None:
    fig_path = render_categorical_plot(tmp_path / "bad_rg.png", BAD_RED_GREEN, dpi=150)
    summary = analyze_perceptual(load_rgb_array(fig_path))

    assert len(summary.palette) >= 2
    fail_cvds = {c.cvd_type for c in summary.collisions if c.severity == Severity.FAIL}
    assert CVDType.DEUTAN in fail_cvds or CVDType.PROTAN in fail_cvds
    assert summary.rainbow is not None
    assert summary.rainbow.detected is False


def test_okabe_ito_bar_chart_passes_cvd_checks(tmp_path: Path) -> None:
    fig_path = render_categorical_plot(tmp_path / "good_oi.png", OKABE_ITO, dpi=150)
    summary = analyze_perceptual(load_rgb_array(fig_path))

    assert len(summary.palette) >= 3
    fails = [c for c in summary.collisions if c.severity == Severity.FAIL]
    assert fails == []
    assert summary.rainbow is not None
    assert summary.rainbow.detected is False


@pytest.mark.parametrize("bad_cmap", ["jet", "rainbow", "hsv", "gist_rainbow", "turbo"])
def test_rainbow_heatmaps_are_detected(tmp_path: Path, bad_cmap: str) -> None:
    fig_path = render_heatmap(tmp_path / f"heatmap_{bad_cmap}.png", bad_cmap, dpi=150)
    analysis = detect_rainbow_colormap(load_rgb_array(fig_path))
    assert analysis.detected is True, f"Expected {bad_cmap} to be flagged: {analysis}"


@pytest.mark.parametrize(
    "good_cmap", ["viridis", "cividis", "magma", "plasma", "inferno", "RdBu", "coolwarm"]
)
def test_scientific_colormaps_have_zero_rainbow_false_positives(
    tmp_path: Path,
    good_cmap: str,
) -> None:
    fig_path = render_heatmap(tmp_path / f"heatmap_{good_cmap}.png", good_cmap, dpi=150)
    analysis = detect_rainbow_colormap(load_rgb_array(fig_path))
    assert analysis.detected is False, f"False positive on {good_cmap}: {analysis}"


def test_pure_grayscale_figure_has_no_false_positives() -> None:
    # Synthetic white canvas with black/gray bars
    canvas = np.full((200, 300, 3), 255, dtype=np.uint8)
    canvas[50:180, 40:100] = 30
    canvas[80:180, 140:200] = 130
    summary = analyze_perceptual(canvas)
    assert summary.palette == ()
    assert summary.collisions == ()
    assert summary.rainbow is not None and summary.rainbow.detected is False


def test_vector_only_palette_fallback() -> None:
    summary = analyze_perceptual(None, vector_colors_rgb=((214, 39, 40), (44, 160, 44)))
    assert len(summary.palette) == 2
    assert any(c.severity == Severity.FAIL for c in summary.collisions)
