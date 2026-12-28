"""Tests for PDF, raster (PNG/TIFF/JPEG), and SVG scientific figure inspectors."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from figproof.exceptions import InspectionError, UnsupportedFormatError
from figproof.inspect_pdf import inspect_pdf
from figproof.inspect_raster import inspect_raster
from figproof.inspect_svg import inspect_svg
from figproof.models import FigureFormat
from tests.conftest import render_categorical_plot


def test_pdf_inspector_extracts_mm_dimensions_and_fonts(tmp_path: Path) -> None:
    pdf_path = render_categorical_plot(
        tmp_path / "nature_single.pdf",
        ["#0072B2", "#E69F00"],
        width_mm=89.0,
        height_mm=65.0,
        font_pt=7.0,
    )
    meta, rgb = inspect_pdf(pdf_path)

    assert meta.format == FigureFormat.PDF
    assert meta.width_mm == pytest.approx(89.0, abs=0.5)
    assert meta.height_mm == pytest.approx(65.0, abs=0.5)
    assert meta.page_count == 1
    assert len(meta.fonts) >= 1
    min_pt = min(f.min_size_pt for f in meta.fonts)
    assert min_pt == pytest.approx(7.0, abs=0.2)
    assert rgb.ndim == 3 and rgb.shape[2] == 3


def test_pdf_inspector_catches_embedded_low_dpi_raster(tmp_path: Path) -> None:
    # Create a tiny 100x100 px image and place it into a 2-inch x 2-inch PDF box -> 50 DPI!
    img_buf = io.BytesIO()
    Image.new("RGB", (100, 100), (200, 50, 50)).save(img_buf, format="PNG")

    pdf_path = tmp_path / "embedded_lowres.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=252, height=180)  # 88.9 mm x 63.5 mm
    page.insert_image(pymupdf.Rect(20, 20, 164, 164), stream=img_buf.getvalue())  # 144 pt = 2 in
    page.insert_text((20, 15), "Panel a", fontsize=6.5)
    doc.save(pdf_path)
    doc.close()

    meta, _ = inspect_pdf(pdf_path)
    assert len(meta.embedded_images) == 1
    assert meta.embedded_images[0].effective_dpi_x == pytest.approx(50.0, abs=1.0)
    assert meta.embedded_images[0].effective_dpi_y == pytest.approx(50.0, abs=1.0)


def test_raster_inspector_png_tiff_alpha_and_missing_dpi(tmp_path: Path) -> None:
    # 300 DPI TIFF with alpha channel (PLOS/Nature forbid unflattened alpha in TIFF)
    tiff_path = tmp_path / "alpha.tiff"
    Image.new("RGBA", (1050, 750), (0, 114, 178, 255)).save(tiff_path, dpi=(300, 300))
    meta, rgb = inspect_raster(tiff_path)
    assert meta.format == FigureFormat.TIFF
    assert meta.has_alpha is True
    assert meta.dpi_declared is True
    assert meta.dpi_x == pytest.approx(300.0, abs=0.5)
    assert meta.width_mm == pytest.approx(88.9, abs=0.5)
    assert rgb.shape == (750, 1050, 3)

    # PNG with no DPI metadata
    nodpi_path = tmp_path / "nodpi.png"
    Image.new("RGB", (600, 400), (255, 255, 255)).save(nodpi_path)
    meta2, _ = inspect_raster(nodpi_path)
    assert meta2.dpi_declared is False
    assert meta2.min_dpi is None
    assert meta2.width_mm is None

    with pytest.raises(UnsupportedFormatError):
        inspect_raster(tmp_path / "foo.bmp")


def test_svg_inspector_dimensions_fonts_colors_and_embedded_raster(tmp_path: Path) -> None:
    img_buf = io.BytesIO()
    Image.new("RGB", (100, 100), (10, 20, 30)).save(img_buf, format="PNG")
    b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")

    svg_path = tmp_path / "plot.svg"
    svg_path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="89mm" height="60mm" viewBox="0 0 89 60">
  <rect x="5" y="5" width="20" height="40" fill="#D62728" />
  <rect x="30" y="10" width="20" height="35" style="fill:#2CA02C;stroke:none" />
  <text x="5" y="55" font-family="Arial" font-size="6pt">Axis label</text>
  <image x="55" y="5" width="25.4mm" height="25.4mm" href="data:image/png;base64,{b64}" />
</svg>
""",
        encoding="utf-8",
    )

    meta, rgb = inspect_svg(svg_path)
    assert rgb is None
    assert meta.format == FigureFormat.SVG
    assert meta.width_mm == pytest.approx(89.0, abs=0.1)
    assert meta.height_mm == pytest.approx(60.0, abs=0.1)
    assert len(meta.fonts) == 1
    assert meta.fonts[0].family == "Arial"
    assert meta.fonts[0].min_size_pt == pytest.approx(6.0, abs=0.1)
    assert (214, 39, 40) in meta.vector_colors_rgb
    assert (44, 160, 44) in meta.vector_colors_rgb
    assert len(meta.embedded_images) == 1
    assert meta.embedded_images[0].effective_dpi_x == pytest.approx(100.0, abs=1.0)


def test_corrupt_files_raise_inspection_error(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"not a pdf")
    with pytest.raises(InspectionError):
        inspect_pdf(bad_pdf)

    bad_png = tmp_path / "bad.png"
    bad_png.write_bytes(b"not a png")
    with pytest.raises(InspectionError):
        inspect_raster(bad_png)

    bad_svg = tmp_path / "bad.svg"
    bad_svg.write_text("<svg><unclosed>", encoding="utf-8")
    with pytest.raises(InspectionError):
        inspect_svg(bad_svg)
