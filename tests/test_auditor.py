"""End-to-end tests for the unified scientific figure preflight auditor."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from figproof import Severity, audit_figure, audit_path
from figproof.exceptions import UnsupportedFormatError
from tests.conftest import render_categorical_plot, render_heatmap


def test_compliant_nature_single_column_pdf_passes_all_hard_checks(tmp_path: Path) -> None:
    pdf_path = render_categorical_plot(
        tmp_path / "good_nature.pdf",
        ["#0072B2", "#E69F00"],
        width_mm=89.0,
        height_mm=65.0,
        font_pt=6.5,
    )
    report = audit_figure(pdf_path, journal="nature", column="single")
    assert report.fail_count == 0
    assert report.target_column == "single"
    assert report.scale_factor == 1.0
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["DIM-001"] == Severity.PASS
    assert rules["DIM-002"] == Severity.PASS
    assert rules["TYP-001"] == Severity.PASS
    assert rules["ACC-001"] == Severity.PASS
    assert rules["ACC-003"] == Severity.PASS


def test_oversized_pdf_catches_width_and_downscaled_tiny_font(tmp_path: Path) -> None:
    # 178 mm figure forced into Nature single column (89 mm) -> 0.5x scale!
    # Raw 6.0 pt text shrinks to 3.0 pt effective -> MUST FAIL DIM-001 AND TYP-001.
    pdf_path = render_categorical_plot(
        tmp_path / "shrunk_font.pdf",
        ["#0072B2", "#E69F00"],
        width_mm=178.0,
        height_mm=100.0,
        font_pt=6.0,
    )
    report = audit_figure(pdf_path, journal="nature", column="single")
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["DIM-001"] == Severity.FAIL
    assert rules["TYP-001"] == Severity.FAIL
    assert report.scale_factor == pytest.approx(0.5, abs=0.01)


def test_pdf_with_embedded_low_dpi_raster_fails_res_002(tmp_path: Path) -> None:
    img_buf = io.BytesIO()
    Image.new("RGB", (120, 120), (0, 114, 178)).save(img_buf, format="PNG")
    pdf_path = tmp_path / "sneaky_lowres.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=252, height=180)
    page.insert_image(pymupdf.Rect(10, 10, 154, 154), stream=img_buf.getvalue())  # 2 in -> 60 DPI
    doc.save(pdf_path)
    doc.close()

    report = audit_figure(pdf_path, journal="nature", column="single")
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["RES-002"] == Severity.FAIL


def test_broken_jet_heatmap_and_low_dpi_jpeg_fail_multiple_rules(tmp_path: Path) -> None:
    # Low-res JPEG using jet colormap
    png_path = render_heatmap(tmp_path / "jet.png", "jet", dpi=96, width_mm=89.0, height_mm=65.0)
    jpg_path = tmp_path / "jet_bad.jpg"
    with Image.open(png_path) as img:
        img.convert("RGB").save(jpg_path, format="JPEG", dpi=(96, 96))

    report = audit_figure(jpg_path, journal="nature", column="single")
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["RES-001"] == Severity.FAIL
    assert rules["FMT-002"] == Severity.FAIL
    assert rules["ACC-003"] == Severity.FAIL


def test_tiff_alpha_channel_fails_plos(tmp_path: Path) -> None:
    tiff_path = tmp_path / "plos_alpha.tiff"
    Image.new("RGBA", (1050, 750), (0, 114, 178, 255)).save(tiff_path, dpi=(300, 300))
    report = audit_figure(tiff_path, journal="plos", column="double")
    rules = {c.rule_id: c.severity for c in report.checks}
    assert rules["FMT-003"] == Severity.FAIL


def test_svg_red_green_fails_cvd_and_batch_directory_audit(tmp_path: Path) -> None:
    svg_path = tmp_path / "rg.svg"
    svg_path.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="85mm" height="60mm">
  <rect x="0" y="0" width="20" height="40" fill="#D62728"/>
  <rect x="25" y="0" width="20" height="40" fill="#2CA02C"/>
  <text x="5" y="55" font-family="Arial" font-size="7pt">Label</text>
</svg>""",
        encoding="utf-8",
    )
    good_png = render_heatmap(tmp_path / "viridis.png", "viridis", dpi=300, width_mm=85.0)

    batch = audit_path(tmp_path, journal="cell", column="auto")
    assert len(batch.reports) == 2
    assert batch.passed is False  # rg.svg fails ACC-001
    by_name = {r.metadata.file_name: r for r in batch.reports}
    assert by_name[good_png.name].fail_count == 0
    assert by_name["rg.svg"].fail_count >= 1

    with pytest.raises(UnsupportedFormatError):
        bad = tmp_path / "notes.txt"
        bad.write_text("hi")
        audit_figure(bad)
