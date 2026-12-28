"""Non-destructive journal-ready figure preparation ('local offline PACE').

Converts vector PDFs/EPS or messy rasters (16-bit TIFF, CMYK, RGBA with alpha, uncompressed
bloated TIFF, excess margins) into flattened 8-bit sRGB LZW-compressed TIFF or PNG files at
verified journal dimensions and DPI — never overwriting original source files, always clamping
both width AND height to journal limits, and refusing to fake-upscale blurry low-DPI rasters.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from numpy.typing import NDArray
from PIL import Image

from figproof.auditor import audit_figure, audit_figure_with_image
from figproof.exceptions import FigproofError
from figproof.inspect_eps import convert_eps_to_pdf
from figproof.models import FigureFormat, FigureReport, JournalProfile
from figproof.profiles import get_profile

_PYMUPDF: Any = pymupdf


@dataclass(frozen=True)
class PrepResult:
    """Summary of a non-destructive figure preparation run."""

    input_path: Path
    output_path: Path
    before_bytes: int
    after_bytes: int
    output_width_px: int
    output_height_px: int
    output_dpi: float
    trimmed: bool
    actions: tuple[str, ...]
    after_report: FigureReport


def _trim_outer_margins(
    rgb: NDArray[np.uint8],
    bg_rgb: tuple[int, int, int],
    *,
    pad_px: int = 12,
    tolerance: int = 14,
) -> tuple[NDArray[np.uint8], bool]:
    """Crop empty outer canvas borders while retaining uniform breathing room."""
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return rgb, False

    bg = np.array(bg_rgb, dtype=np.int16)
    ink = np.max(np.abs(rgb.astype(np.int16) - bg), axis=2) > tolerance
    ys, xs = np.where(ink)
    if ys.size == 0:
        return rgb, False

    y0 = max(0, int(np.min(ys)) - pad_px)
    y1 = min(h, int(np.max(ys)) + 1 + pad_px)
    x0 = max(0, int(np.min(xs)) - pad_px)
    x1 = min(w, int(np.max(xs)) + 1 + pad_px)

    if y0 == 0 and y1 == h and x0 == 0 and x1 == w:
        return rgb, False
    return rgb[y0:y1, x0:x1, :3].copy(), True


def _render_vector_to_rgb(
    pdf_path: Path,
    *,
    target_width_mm: float,
    max_height_mm: float,
    dpi: float,
    page_number: int = 1,
) -> tuple[NDArray[np.uint8], int]:
    """Rasterize a PDF page cleanly at target DPI, clamping BOTH width and max page height."""
    doc = _PYMUPDF.open(pdf_path)
    try:
        total_pages = len(doc)
        if page_number < 1 or page_number > total_pages:
            raise FigproofError(
                f"Requested --page {page_number}, but {pdf_path.name} has {total_pages} page(s)."
            )
        page = doc[page_number - 1]
        actual_w_mm = max(float(page.rect.width) * (25.4 / 72.0), 1e-3)
        actual_h_mm = max(float(page.rect.height) * (25.4 / 72.0), 1e-3)

        # Fit within BOTH target_width_mm and max_height_mm without ever upscaling vector boxes
        # beyond their natural width unless height requires downscaling.
        scale = min(1.0, target_width_mm / actual_w_mm, max_height_mm / actual_h_mm)
        render_w_mm = actual_w_mm * scale
        target_px = max(1, int(round((render_w_mm / 25.4) * dpi)))
        zoom = target_px / max(float(page.rect.width), 1.0)
        pix = page.get_pixmap(
            matrix=_PYMUPDF.Matrix(zoom, zoom), colorspace=_PYMUPDF.csRGB, alpha=False
        )
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        return arr, total_pages
    finally:
        doc.close()


def prepare_figure(
    input_path: str | Path,
    output_path: str | Path,
    *,
    journal: str | JournalProfile = "generic",
    column: str = "auto",
    dpi: float | None = None,
    trim_margins: bool = False,
    pad_mm: float = 1.5,
    page: int = 1,
    allow_upscale: bool = False,
) -> PrepResult:
    """Create a submission-ready flattened 8-bit sRGB LZW TIFF or PNG copy of a figure."""
    src = Path(input_path)
    dst = Path(output_path)

    if not src.is_file():
        raise FileNotFoundError(f"Input figure not found: {src}")
    if src.resolve() == dst.resolve():
        raise FigproofError(
            "Refusing to overwrite the original figure file. Specify a distinct output path."
        )

    out_ext = dst.suffix.lower()
    if out_ext not in (".tif", ".tiff", ".png"):
        raise FigproofError(
            f"Unsupported output extension {out_ext!r}. Export to .tif, .tiff, or .png."
        )

    prof = journal if isinstance(journal, JournalProfile) else get_profile(journal)
    before_report, rgb = audit_figure_with_image(src, journal=prof, column=column)
    meta = before_report.metadata

    target_dpi = float(dpi) if dpi is not None else prof.min_dpi_photo
    if prof.max_dpi is not None and dpi is None:
        target_dpi = min(target_dpi, prof.max_dpi)
    max_height_mm = prof.columns.max_height_mm
    actions: list[str] = []

    if meta.format == FigureFormat.SVG:
        raise FigproofError(
            "Direct SVG rasterization is not supported; export PDF or PNG from your plotting tool "
            "or Inkscape first."
        )

    # Resolve target print width: for --column auto on headerless wide rasters, never crush
    # a 150 mm figure down to single-column 67 mm when it already fits cleanly in double column!
    if column != "auto":
        target_width_mm = prof.columns.width_for(column)
    elif meta.format in (FigureFormat.PDF, FigureFormat.EPS):
        target_width_mm = before_report.target_width_mm
    else:
        target_width_mm = prof.columns.double_mm

    if meta.format == FigureFormat.PDF:
        work_rgb, total_pages = _render_vector_to_rgb(
            src,
            target_width_mm=target_width_mm,
            max_height_mm=max_height_mm,
            dpi=target_dpi,
            page_number=page,
        )
        actions.append(f"Rasterized vector PDF page {page}/{total_pages} at {target_dpi:.0f} DPI")
        if total_pages > 1:
            actions.append(
                f"Note: source PDF has {total_pages} pages; exported page {page} only "
                "(pass --page N to export another page)"
            )
    elif meta.format == FigureFormat.EPS:
        with tempfile.TemporaryDirectory(prefix="figproof_prep_") as tmp_dir:
            tmp_pdf = Path(tmp_dir) / f"{src.stem}.pdf"
            convert_eps_to_pdf(src, tmp_pdf)
            work_rgb, _ = _render_vector_to_rgb(
                tmp_pdf,
                target_width_mm=target_width_mm,
                max_height_mm=max_height_mm,
                dpi=target_dpi,
                page_number=1,
            )
        actions.append(f"Rasterized EPS via Ghostscript at {target_dpi:.0f} DPI")
    else:
        assert rgb is not None
        work_rgb = rgb.copy()
        if meta.has_alpha:
            actions.append("Flattened alpha transparency onto solid backdrop")
        if meta.color_mode.upper() == "CMYK":
            actions.append("Converted CMYK to 8-bit sRGB")
        if meta.high_bit_depth:
            actions.append(f"Normalized {meta.color_mode} high-bit-depth raster to 8-bit RGB")
        if meta.page_count > 1:
            actions.append(
                f"Note: multi-frame TIFF has {meta.page_count} frames; exported frame 1 only"
            )

    trimmed = False
    if trim_margins:
        bg_rgb = (
            before_report.perceptual.background_rgb
            if before_report.perceptual is not None
            else (255, 255, 255)
        )
        pad_px = max(4, int(round((pad_mm / 25.4) * target_dpi)))
        work_rgb, trimmed = _trim_outer_margins(work_rgb, bg_rgb, pad_px=pad_px)
        if trimmed:
            actions.append(f"Trimmed excess outer borders (kept {pad_mm:.1f} mm padding)")

    cur_h, cur_w = work_rgb.shape[:2]
    max_w_px = int(round((target_width_mm / 25.4) * target_dpi))
    max_h_px = int(round((max_height_mm / 25.4) * target_dpi))

    # For raster inputs, check genuine pixel density and clamp BOTH width and max page height!
    if meta.format not in (FigureFormat.PDF, FigureFormat.EPS):
        native_w_mm_at_dpi = (cur_w / target_dpi) * 25.4
        min_valid_w_mm = prof.columns.single_mm if column == "auto" else target_width_mm
        min_needed_px = int(round((min_valid_w_mm / 25.4) * target_dpi))

        # Only trigger anti-upscale guard when native pixels cannot reach target_dpi even at the
        # minimum requested/valid column width (never falsely reject a 151 mm @ 300 DPI figure!).
        if cur_w < min_needed_px - 2:
            if not allow_upscale:
                actual_dpi = cur_w / (min_valid_w_mm / 25.4)
                raise FigproofError(
                    f"Refusing to fake-upscale blurry raster: {src.name} has {cur_w} px "
                    f"({actual_dpi:.0f} DPI at {min_valid_w_mm:.1f} mm; "
                    f"only {native_w_mm_at_dpi:.1f} mm at {target_dpi:.0f} DPI). "
                    "Re-export at higher resolution from source "
                    "software (or pass --allow-upscale to override)."
                )
            up_scale = min(min_needed_px / cur_w, max_h_px / cur_h)
            new_w = max(1, int(round(cur_w * up_scale)))
            new_h = max(1, int(round(cur_h * up_scale)))
            pil_up = Image.fromarray(work_rgb, mode="RGB").resize(
                (new_w, new_h), Image.Resampling.LANCZOS
            )
            work_rgb = np.asarray(pil_up, dtype=np.uint8)
            cur_h, cur_w = work_rgb.shape[:2]
            actions.append(
                f"Upscaled raster {up_scale:.2f}x (--allow-upscale) to {new_w}x{new_h} px"
            )

        # Downsample cleanly if image exceeds EITHER target width OR max journal page height!
        if cur_w > max_w_px + 2 or cur_h > max_h_px + 2:
            down_scale = min(max_w_px / cur_w, max_h_px / cur_h)
            new_w = max(1, int(round(cur_w * down_scale)))
            new_h = max(1, int(round(cur_h * down_scale)))
            pil_down = Image.fromarray(work_rgb, mode="RGB").resize(
                (new_w, new_h), Image.Resampling.LANCZOS
            )
            work_rgb = np.asarray(pil_down, dtype=np.uint8)
            final_w_mm = (new_w / target_dpi) * 25.4
            final_h_mm = (new_h / target_dpi) * 25.4
            actions.append(
                f"Fitted cleanly within journal bounds: {final_w_mm:.1f}x{final_h_mm:.1f} mm "
                f"@ {target_dpi:.0f} DPI ({new_w}x{new_h} px)"
            )

    dst.parent.mkdir(parents=True, exist_ok=True)
    out_img = Image.fromarray(work_rgb, mode="RGB")
    dpi_tuple = (target_dpi, target_dpi)
    if out_ext in (".tif", ".tiff"):
        out_img.save(dst, format="TIFF", compression="tiff_lzw", dpi=dpi_tuple)
        actions.append(f"Saved lossless LZW-compressed 8-bit RGB TIFF ({target_dpi:.0f} DPI)")
    else:
        out_img.save(dst, format="PNG", optimize=True, dpi=dpi_tuple)
        actions.append(f"Saved optimized 8-bit RGB PNG ({target_dpi:.0f} DPI)")

    after_report = audit_figure(dst, journal=prof, column=column)
    return PrepResult(
        input_path=src,
        output_path=dst,
        before_bytes=src.stat().st_size,
        after_bytes=dst.stat().st_size,
        output_width_px=out_img.width,
        output_height_px=out_img.height,
        output_dpi=target_dpi,
        trimmed=trimmed,
        actions=tuple(actions),
        after_report=after_report,
    )
