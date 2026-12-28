"""Regression tests covering PDF, microscopy TIFF, SVG, and perceptual edge cases."""

from __future__ import annotations

import io
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
import pytest
from PIL import Image
from typer.testing import CliRunner

from figproof import CVDType, Severity, audit_figure, audit_path
from figproof.cli import app
from figproof.exceptions import InspectionError, ProfileError
from figproof.inspect_pdf import inspect_pdf
from figproof.inspect_raster import inspect_raster
from figproof.inspect_svg import inspect_svg
from figproof.perceptual import analyze_perceptual, detect_rainbow_colormap
from figproof.profiles import load_custom_profile
from figproof.report import render_html_report
from tests.conftest import load_rgb_array, render_categorical_plot, render_heatmap

runner = CliRunner()


def test_p0_password_protected_pdf_raises_clean_inspection_error(tmp_path: Path) -> None:
    pdf_path = tmp_path / "encrypted.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=252, height=180)
    page.insert_text((20, 40), "Secret figure", fontsize=8)
    doc.save(
        pdf_path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner",
    )
    doc.close()

    with pytest.raises(InspectionError, match="password-protected"):
        inspect_pdf(pdf_path)

    res = runner.invoke(app, ["check", str(pdf_path)])
    assert res.exit_code == 2


def test_p0_16bit_and_float32_microscopy_tiffs_not_clipped_to_blank(tmp_path: Path) -> None:
    # 16-bit grayscale TIFF (standard Fiji/ImageJ microscopy/Western blot range 1000..60000)
    arr16 = np.linspace(1000, 60000, 200 * 300, dtype=np.uint16).reshape(200, 300)
    t16 = tmp_path / "micro_16bit.tif"
    Image.fromarray(arr16).save(t16, dpi=(300, 300))

    meta16, rgb16 = inspect_raster(t16)
    assert meta16.high_bit_depth is True
    assert rgb16.min() < 20 and rgb16.max() > 220  # NOT clipped solid white!
    rep16 = audit_figure(t16, journal="nature", column="single")
    assert any(c.rule_id == "FMT-003" and c.severity == Severity.WARN for c in rep16.checks)

    # 32-bit float TIFF in [0, 1]
    arrf = np.linspace(0.0, 1.0, 150 * 200, dtype=np.float32).reshape(150, 200)
    tf = tmp_path / "micro_f32.tif"
    Image.fromarray(arrf, mode="F").save(tf, dpi=(300, 300))
    _, rgbf = inspect_raster(tf)
    assert rgbf.max() > 240 and rgbf.min() == 0  # NOT truncated solid black!


def test_p0_res001_no_catch22_on_300dpi_midwidth_figure(tmp_path: Path) -> None:
    # 144 mm wide @ 300 DPI (between Nature's 120 mm 1.5-col and 183 mm double-col).
    # Must PASS both DIM-001 and RES-001 under --column auto!
    px_w = int(round(144.0 / 25.4 * 300))
    px_h = int(round(90.0 / 25.4 * 300))
    p = tmp_path / "valid_144mm_300dpi.png"
    Image.new("RGB", (px_w, px_h), (255, 255, 255)).save(p, dpi=(300, 300))

    report = audit_figure(p, journal="nature", column="auto")
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["DIM-001"] == Severity.PASS
    assert rules["RES-001"] == Severity.PASS


@pytest.mark.parametrize("cmap", ["viridis", "plasma", "magma", "inferno", "cividis"])
def test_p0_scientific_colormaps_pass_acc001_and_acc003(tmp_path: Path, cmap: str) -> None:
    p = render_heatmap(tmp_path / f"cmap_{cmap}.png", cmap, dpi=300, width_mm=89.0)
    report = audit_figure(p, journal="nature", column="single")
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["ACC-001"] == Severity.PASS, f"{cmap} failed ACC-001: {report.checks}"
    assert rules["ACC-003"] == Severity.PASS, f"{cmap} failed ACC-003"


def test_p0_matplotlib_svg_viewbox_font_scaling_accurate(tmp_path: Path) -> None:
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(89 / 25.4, 60 / 25.4))
    ax.plot([0, 1, 2], [1, 3, 2], color="#0072B2")
    ax.set_xlabel("Time (s)", fontsize=6.0)
    ax.set_ylabel("Signal", fontsize=6.0)
    ax.tick_params(labelsize=6.0)
    svg_path = tmp_path / "mpl_6pt.svg"
    fig.savefig(svg_path)
    plt.close(fig)

    meta, _ = inspect_svg(svg_path)
    assert len(meta.fonts) >= 1
    min_pt = min(f.min_size_pt for f in meta.fonts)
    assert min_pt == pytest.approx(6.0, abs=0.25)  # Was erroneously 4.5 pt before fix!

    report = audit_figure(svg_path, journal="nature", column="single")
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["TYP-001"] == Severity.PASS


def test_p1_svg_css_style_blocks_and_transform_scale(tmp_path: Path) -> None:
    svg_path = tmp_path / "styled.svg"
    svg_path.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="89mm" height="60mm" viewBox="0 0 890 600">
  <style>
    .series-a { fill: crimson; }
    .series-b { fill: forestgreen; }
    .small { font-size: 30; font-family: Arial; }
  </style>
  <rect class="series-a" x="10" y="10" width="100" height="200"/>
  <rect class="series-b" x="150" y="10" width="100" height="200"/>
  <g transform="scale(0.5)">
    <text class="small" x="20" y="500">Tiny scaled text</text>
  </g>
</svg>""",
        encoding="utf-8",
    )
    meta, _ = inspect_svg(svg_path)
    assert len(meta.vector_colors_rgb) == 2
    assert len(meta.fonts) == 1
    # 30 user units in 89mm/890 -> 3.0 mm = 8.50 pt, times scale(0.5) -> 4.25 pt!
    assert meta.fonts[0].min_size_pt == pytest.approx(4.25, abs=0.15)


def test_p1_pdf_rotated_embedded_image_and_cropbox_filtering(tmp_path: Path) -> None:
    img_buf = io.BytesIO()
    Image.new("RGB", (900, 300), (0, 114, 178)).save(img_buf, format="PNG")
    low_buf = io.BytesIO()
    Image.new("RGB", (30, 30), (200, 0, 0)).save(low_buf, format="PNG")

    pdf_path = tmp_path / "rotated_crop.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    # 900x300 px rotated 90 deg into a 1 in x 3 in box -> exact 300 x 300 DPI!
    page.insert_image(pymupdf.Rect(10, 10, 82, 226), stream=img_buf.getvalue(), rotate=90)
    # Tiny 30x30 px image placed OUTSIDE the CropBox at x=300..390 -> must be ignored!
    page.insert_image(pymupdf.Rect(300, 10, 390, 100), stream=low_buf.getvalue())
    page.set_cropbox(pymupdf.Rect(0, 0, 250, 250))
    doc.save(pdf_path)
    doc.close()

    meta, _ = inspect_pdf(pdf_path)
    assert len(meta.embedded_images) == 1
    assert meta.embedded_images[0].min_effective_dpi == pytest.approx(300.0, abs=2.0)


def test_p1_pdf_subscripts_do_not_fail_typ001(tmp_path: Path) -> None:
    pdf_path = tmp_path / "subscripts.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=252, height=180)
    page.insert_text((20, 40), "MoSe", fontsize=8.0)
    page.insert_text((44, 43), "2", fontsize=4.5)  # chemical subscript
    page.insert_text((20, 80), "Temperature (K)", fontsize=8.0)
    page.insert_text((20, 100), "Intensity (a.u.)", fontsize=8.0)
    doc.save(pdf_path)
    doc.close()

    report = audit_figure(pdf_path, journal="nature", column="single")
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["TYP-001"] == Severity.PASS


def test_p1_sparse_red_in_green_dominant_confocal_is_detected() -> None:
    # Simulate 9-panel confocal IF: 55% black background, 40% green Fshr, 3% bright red GFAP!
    canvas = np.zeros((300, 300, 3), dtype=np.uint8)
    canvas[20:280, 20:160] = (0, 175, 0)  # Large green signal
    canvas[60:115, 190:245] = (235, 10, 10)  # Smaller bright red signal (~3.3%)
    summary = analyze_perceptual(canvas)

    assert summary.is_dark_background is True
    assert summary.background_rgb == (0, 0, 0)
    assert any(c.severity == Severity.FAIL for c in summary.collisions)


def test_p1_random_rgb_noise_and_multipanel_categorical_not_flagged_as_rainbow() -> None:
    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, size=(240, 240, 3), dtype=np.uint8)
    assert detect_rainbow_colormap(noise).detected is False

    # Discrete multi-panel figure with 6 separate flat color blocks spanning the hue circle
    blocks = np.full((300, 300, 3), 255, dtype=np.uint8)
    colors = [
        (220, 30, 30),
        (235, 140, 20),
        (230, 220, 20),
        (30, 170, 50),
        (20, 170, 210),
        (40, 60, 220),
    ]
    for i, col in enumerate(colors):
        r, c = divmod(i, 3)
        blocks[r * 140 + 20 : r * 140 + 110, c * 95 + 15 : c * 95 + 85] = col
    assert detect_rainbow_colormap(blocks).detected is False


def test_p1_jpeg_disguised_as_png_and_1bit_lineart_and_multiframe_tiff(tmp_path: Path) -> None:
    # JPEG renamed to .png -> MUST still FAIL FMT-002!
    spoofed = tmp_path / "spoofed.png"
    Image.new("RGB", (1050, 750), (255, 255, 255)).save(spoofed, format="JPEG", dpi=(300, 300))
    rep_spoof = audit_figure(spoofed, journal="nature", column="single")
    assert any(c.rule_id == "FMT-002" and c.severity == Severity.FAIL for c in rep_spoof.checks)

    # 1-bit monochrome line art at 300 DPI -> MUST FAIL Nature (requires 1000 DPI line art)!
    lineart = tmp_path / "lineart_300.tif"
    Image.new("1", (1050, 750), 1).save(lineart, dpi=(300, 300))
    rep_line = audit_figure(lineart, journal="nature", column="single")
    assert any(c.rule_id == "RES-001" and c.severity == Severity.FAIL for c in rep_line.checks)

    # Multi-frame Z-stack TIFF -> MUST WARN FMT-004!
    zstack = tmp_path / "zstack.tif"
    f1 = Image.new("L", (1050, 750), 200)
    f2 = Image.new("L", (1050, 750), 100)
    f1.save(zstack, save_all=True, append_images=[f2], dpi=(300, 300))
    rep_z = audit_figure(zstack, journal="nature", column="single")
    assert any(c.rule_id == "FMT-004" and c.severity == Severity.WARN for c in rep_z.checks)


def test_p1_severity_does_not_dilute_grayscale_and_html_speed_and_rich_escape(
    tmp_path: Path,
) -> None:
    # Red-green image checked at severity=0.5 must STILL detect full grayscale collapse!
    rg_path = render_categorical_plot(tmp_path / "rg.png", ["#D62728", "#2CA02C"], dpi=150)
    s_full = analyze_perceptual(load_rgb_array(rg_path), severity=1.0)
    s_half = analyze_perceptual(load_rgb_array(rg_path), severity=0.5)
    g_full = [c for c in s_full.collisions if c.cvd_type == CVDType.GRAYSCALE]
    g_half = [c for c in s_half.collisions if c.cvd_type == CVDType.GRAYSCALE]
    assert len(g_full) == len(g_half)

    # Fast HTML rendering on a huge 4000x3000 raster (< 2.0 seconds instead of 12.8s!)
    huge = np.full((3000, 4000, 3), 255, dtype=np.uint8)
    huge[400:2600, 500:1800] = (0, 114, 178)
    rep = audit_figure(rg_path, journal="nature")
    t0 = time.perf_counter()
    html_out = render_html_report([(rep, huge)], journal_display="Nature", cvd_severity=0.8)
    assert time.perf_counter() - t0 < 2.5
    assert "Deuteranopia" in html_out

    # Rich markup in custom profile display_name must NOT crash CLI!
    bad_markup_prof = tmp_path / "markup.yaml"
    bad_markup_prof.write_text(
        """
name: testj
display_name: "Journal [/bold] Crash [red]Test"
publisher: Test
columns:
  single_mm: 89.0
  double_mm: 183.0
  max_height_mm: 240.0
""",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["check", str(rg_path), "--profile", str(bad_markup_prof)])
    assert res.exit_code in (0, 1)  # Did NOT crash with MarkupError!

    # Cross-field validation rejects impossible profile bounds
    inv_prof = tmp_path / "invalid.yaml"
    inv_prof.write_text(
        """
name: bad
display_name: Bad
publisher: Bad
columns:
  single_mm: 200.0
  double_mm: 80.0
  max_height_mm: 200.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ProfileError):
        load_custom_profile(inv_prof)

    # Batch audit continues past corrupt file instead of aborting!
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    Image.new("RGB", (1050, 750), (255, 255, 255)).save(batch_dir / "a_good.png", dpi=(300, 300))
    (batch_dir / "b_corrupt.png").write_bytes(b"")
    Image.new("RGB", (1050, 750), (255, 255, 255)).save(batch_dir / "c_good.png", dpi=(300, 300))

    batch = audit_path(batch_dir, journal="nature")
    assert len(batch.reports) == 2
    assert len(batch.errors) == 1
