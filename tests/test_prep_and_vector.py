"""Tests for VEC-001 hairlines, DIM-003 margins, FMT-005 LZW, EPS inspection, and figproof prep."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
import pytest
from PIL import Image
from typer.testing import CliRunner

from figproof import Severity, audit_figure, prepare_figure
from figproof.cli import app
from figproof.exceptions import FigproofError, InspectionError
from figproof.inspect_eps import find_ghostscript
from tests.conftest import render_categorical_plot

runner = CliRunner()


def test_vec001_catches_hairline_strokes_in_pdf_and_svg(tmp_path: Path) -> None:
    # Hairline 0.10 pt stroke in PDF -> MUST FAIL VEC-001!
    pdf_hair = tmp_path / "hairline.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=252, height=180)
    page.draw_line((20, 90), (220, 90), color=(0, 0, 0), width=0.10)
    page.insert_text((20, 40), "Axis", fontsize=7.0)
    doc.save(pdf_hair)
    doc.close()

    rep_hair = audit_figure(pdf_hair, journal="nature", column="single")
    rules_hair = {c.rule_id: c.severity for c in rep_hair.checks}
    assert rules_hair["VEC-001"] == Severity.FAIL

    # 0.35 pt stroke -> PASS Nature (min 0.25 pt), WARN Science (min 0.50 pt)!
    pdf_mid = tmp_path / "mid_stroke.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=252, height=180)
    page.draw_line((20, 90), (220, 90), color=(0, 0, 0), width=0.35)
    page.insert_text((20, 40), "Axis", fontsize=7.0)
    doc.save(pdf_mid)
    doc.close()

    assert {c.rule_id: c.severity for c in audit_figure(pdf_mid, journal="nature").checks}[
        "VEC-001"
    ] == Severity.PASS
    assert {c.rule_id: c.severity for c in audit_figure(pdf_mid, journal="science").checks}[
        "VEC-001"
    ] == Severity.WARN

    # Hairline 0.12 pt stroke in SVG -> MUST FAIL VEC-001!
    svg_hair = tmp_path / "hairline.svg"
    svg_hair.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="89mm" height="60mm">
  <line x1="5mm" y1="30mm" x2="80mm" y2="30mm" stroke="#000000" stroke-width="0.12pt"/>
  <text x="5mm" y="15mm" font-family="Arial" font-size="7pt">Label</text>
</svg>""",
        encoding="utf-8",
    )
    rep_svg = audit_figure(svg_hair, journal="nature", column="single")
    assert {c.rule_id: c.severity for c in rep_svg.checks}["VEC-001"] == Severity.FAIL


def test_dim003_catches_excess_outer_whitespace_margins(tmp_path: Path) -> None:
    # 1050x750 white canvas with content occupying only the central 40% -> >80% empty border area!
    canvas = np.full((750, 1050, 3), 255, dtype=np.uint8)
    canvas[250:500, 350:700] = (0, 114, 178)
    padded = tmp_path / "excess_margins.png"
    Image.fromarray(canvas).save(padded, dpi=(300, 300))

    rep = audit_figure(padded, journal="nature", column="single")
    rules = {c.rule_id: c.severity for c in rep.checks}
    assert rules["DIM-003"] == Severity.WARN
    assert rep.metadata.whitespace_margin_fraction is not None
    assert rep.metadata.whitespace_margin_fraction > 0.7


def test_fmt005_flags_uncompressed_bloated_tiff(tmp_path: Path) -> None:
    # Uncompressed 1500x1000 RGB TIFF is ~4.5 MB (> 3 MB threshold) -> MUST WARN FMT-005!
    arr = np.full((1000, 1500, 3), 255, dtype=np.uint8)
    arr[100:900, 100:600] = (0, 114, 178)
    raw_tif = tmp_path / "bloated_raw.tif"
    Image.fromarray(arr).save(raw_tif, format="TIFF", compression="raw", dpi=(300, 300))

    rep_raw = audit_figure(raw_tif, journal="nature", column="double")
    assert any(c.rule_id == "FMT-005" and c.severity == Severity.WARN for c in rep_raw.checks)


@pytest.mark.skipif(find_ghostscript() is None, reason="Ghostscript not installed")
def test_eps_figure_inspection_via_ghostscript(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4))
    ax.bar([0, 1], [3, 5], color=["#0072B2", "#E69F00"])
    ax.set_xlabel("Group", fontsize=7.0)
    ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    eps_path = tmp_path / "chart.eps"
    fig.savefig(eps_path, format="eps")
    plt.close(fig)

    rep = audit_figure(eps_path, journal="nature", column="single")
    assert rep.metadata.format.value == "eps"
    assert rep.fail_count == 0
    assert rep.metadata.width_mm == pytest.approx(89.0, abs=2.0)


def test_eps_missing_ghostscript_raises_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("figproof.inspect_eps.find_ghostscript", lambda: None)
    dummy = tmp_path / "dummy.eps"
    dummy.write_text("%!PS-Adobe-3.0 EPSF-3.0\n", encoding="utf-8")
    with pytest.raises(InspectionError, match="Ghostscript"):
        audit_figure(dummy)


def test_prep_vector_pdf_and_messy_tiff_and_guards(tmp_path: Path) -> None:
    # 1. Vector PDF -> submission-ready 300 DPI flattened LZW PLOS TIFF
    pdf_path = render_categorical_plot(
        tmp_path / "src_chart.pdf",
        ["#0072B2", "#E69F00"],
        width_mm=89.0,
        height_mm=65.0,
        font_pt=7.0,
    )
    out_tif = tmp_path / "plos_ready.tif"
    res = prepare_figure(pdf_path, out_tif, journal="plos", column="single", dpi=300)
    assert out_tif.is_file()
    assert res.after_report.fail_count == 0
    assert res.after_report.metadata.has_alpha is False
    assert res.after_report.metadata.tiff_compression == "tiff_lzw"

    # 2. Bloated RGBA uncompressed TIFF with excess margins -> flattened LZW trimmed TIFF!
    canvas = np.full((1200, 1600, 4), (255, 255, 255, 255), dtype=np.uint8)
    canvas[350:850, 450:1150] = (0, 114, 178, 255)
    messy_tif = tmp_path / "messy_rgba.tif"
    Image.fromarray(canvas, mode="RGBA").save(
        messy_tif, format="TIFF", compression="raw", dpi=(300, 300)
    )
    clean_tif = tmp_path / "clean_lzw.tif"
    res2 = prepare_figure(
        messy_tif,
        clean_tif,
        journal="nature",
        column="single",
        dpi=300,
        trim_margins=True,
        allow_upscale=True,
    )
    assert res2.trimmed is True
    assert res2.after_bytes < res2.before_bytes * 0.2  # LZW + trim shrinks dramatically!
    assert res2.after_report.metadata.has_alpha is False
    assert not any(c.rule_id == "DIM-003" for c in res2.after_report.checks)

    # 3. Guard: refuses to overwrite source file
    with pytest.raises(FigproofError, match="Refusing to overwrite"):
        prepare_figure(messy_tif, messy_tif)

    # 4. Guard: refuses to fake-upscale blurry 100-DPI PNG
    blurry = tmp_path / "blurry_100dpi.png"
    Image.new("RGB", (350, 250), (255, 255, 255)).save(blurry, dpi=(100, 100))
    with pytest.raises(FigproofError, match="Refusing to fake-upscale"):
        prepare_figure(blurry, tmp_path / "fake.tif", journal="nature", column="single", dpi=300)

    # 5. CLI `figproof prep` end-to-end
    cli_out = tmp_path / "cli_ready.tif"
    cli_res = runner.invoke(
        app,
        ["prep", str(pdf_path), "-o", str(cli_out), "--journal", "nature", "--column", "single"],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert cli_out.is_file()


def test_prep_rgba_backdrop_height_clamp_and_midwidth(tmp_path: Path) -> None:
    # 1. White-canvas R/ggplot2 PNG with transparent bottom strip MUST flatten to WHITE, not black!
    rgba = np.full((600, 1200, 4), (255, 255, 255, 255), dtype=np.uint8)
    rgba[540:, :, :] = (0, 0, 0, 0)  # 10% transparent bottom strip
    rgba[560:580, 400:800, :] = (10, 10, 10, 255)  # black x-axis title inside strip
    p_rgba = tmp_path / "ggplot_strip.png"
    Image.fromarray(rgba, mode="RGBA").save(p_rgba, dpi=(300, 300))

    out_flat = tmp_path / "ggplot_flat.tif"
    prepare_figure(p_rgba, out_flat, journal="plos", dpi=300)
    with Image.open(out_flat) as img:
        arr = np.asarray(img.convert("RGB"))
    # Bottom transparent strip must be white (> 230 mean), NOT black!
    assert float(arr[540:555, :, :].mean()) > 240.0

    # 2. Tall portrait figure MUST be clamped to max_height_mm so post-prep passes DIM-002!
    tall = np.full((3400, 2400, 3), 255, dtype=np.uint8)
    tall[100:3300, 100:2300] = (0, 114, 178)
    p_tall = tmp_path / "tall_portrait.tif"
    Image.fromarray(tall).save(p_tall, format="TIFF", dpi=(400, 400))
    out_tall = tmp_path / "tall_plos.tif"
    res_tall = prepare_figure(p_tall, out_tall, journal="plos", dpi=300)
    assert res_tall.after_report.fail_count == 0
    assert res_tall.after_report.metadata.height_mm is not None
    assert res_tall.after_report.metadata.height_mm <= 222.5

    # 3. Wide headerless raster (1774 px = 150 mm @ 300 DPI) under --column auto stays crisp!
    wide = np.full((887, 1774, 3), 255, dtype=np.uint8)
    wide[100:780, 100:1670] = (0, 114, 178)
    p_wide = tmp_path / "wide_nodpi.png"
    Image.fromarray(wide).save(p_wide)
    out_wide = tmp_path / "wide_plos.tif"
    res_wide = prepare_figure(p_wide, out_wide, journal="plos", dpi=300)
    assert res_wide.output_width_px == 1774  # NOT crushed down to 789 px!
    assert res_wide.after_report.fail_count == 0
