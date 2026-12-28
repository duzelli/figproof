"""PDF scientific figure inspector powered by PyMuPDF."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from numpy.typing import NDArray

from figproof.exceptions import InspectionError
from figproof.models import EmbeddedImageInfo, FigureFormat, FigureMetadata, FontInfo

_PYMUPDF: Any = pymupdf

PT_TO_MM = 25.4 / 72.0
_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")


def _clean_font_name(raw_name: str) -> str:
    """Strip 6-letter PDF font-subset prefix (e.g., 'ABCDEF+ArialMT' -> 'ArialMT')."""
    return _SUBSET_PREFIX_RE.sub("", raw_name.strip())


def inspect_pdf(
    path: Path,
    *,
    render_dpi: int = 200,
    max_render_px: int = 1800,
) -> tuple[FigureMetadata, NDArray[np.uint8]]:
    """Extract technical metadata and rendered RGB array from a PDF figure."""
    try:
        doc = _PYMUPDF.open(path)
    except Exception as exc:
        raise InspectionError(f"Failed to open PDF {path}: {exc}") from exc

    try:
        if getattr(doc, "needs_pass", False):
            raise InspectionError(
                f"PDF is password-protected and cannot be audited without decryption: {path.name}"
            )

        page_count = len(doc)
        if page_count == 0:
            raise InspectionError(f"PDF has zero pages: {path}")

        page = doc[0]
        rect = page.rect
        width_mm = float(rect.width) * PT_TO_MM
        height_mm = float(rect.height) * PT_TO_MM

        # Map cleaned font name -> (embedded_status, is_type3) from PDF font table.
        embedded_by_name: dict[str, bool] = {}
        type3_by_name: dict[str, bool] = {}
        for font_tuple in page.get_fonts(full=True):
            # Tuple: (xref, ext, ftype, basefont, name, encoding)
            ext = str(font_tuple[1]).strip().lower()
            ftype = str(font_tuple[2]).strip()
            basefont = _clean_font_name(str(font_tuple[3]))
            is_type3 = ftype == "Type3"
            is_embedded = (ext not in ("", "n/a")) or is_type3
            if basefont:
                embedded_by_name[basefont] = embedded_by_name.get(basefont, True) and is_embedded
                type3_by_name[basefont] = type3_by_name.get(basefont, False) or is_type3

        # Collect all text spans along with line context to distinguish subscripts/superscripts.
        raw_spans: list[tuple[str, float, str, bool]] = []
        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                line_spans = [
                    sp
                    for sp in line.get("spans", [])
                    if str(sp.get("text", "")).strip() and float(sp.get("size", 0.0)) > 0.0
                ]
                if not line_spans:
                    continue
                line_dir = line.get("dir", (1.0, 0.0))
                is_vertical_line = abs(float(line_dir[1])) > abs(float(line_dir[0]))
                line_max_size = max(float(sp["size"]) for sp in line_spans)
                for span in line_spans:
                    text = str(span["text"]).strip()
                    fname = _clean_font_name(str(span.get("font", "unknown")))
                    fsize = float(span["size"])
                    # Ghostscript/PostScript Type 3 fonts often apply a 0.1x FontMatrix so
                    # raw Tf size reads ~0.7 pt while the rendered bbox is ~7 pt. Use the axis
                    # perpendicular to the line direction so rotated y-axis labels measure height,
                    # not string length!
                    is_t3_span = type3_by_name.get(fname, False) or fname.startswith("Type3")
                    if fname.startswith("Type3"):
                        fname = "Type3"
                        type3_by_name["Type3"] = True
                        embedded_by_name["Type3"] = True
                    sbbox = span.get("bbox")
                    if is_t3_span and sbbox and fsize < 2.5:
                        span_w = abs(float(sbbox[2]) - float(sbbox[0]))
                        span_h = abs(float(sbbox[3]) - float(sbbox[1]))
                        rendered_em = span_w if is_vertical_line else span_h
                        if rendered_em > fsize * 2.0:
                            fsize = rendered_em * 0.82
                    flags = int(span.get("flags", 0))
                    # Ignore pure geometric plot marker glyphs (e.g., Mathematica scatter dots ●)
                    # and short subscript/superscript spans from body minimum checks.
                    has_alnum = any(ch.isalnum() for ch in text)
                    is_script = (
                        (not has_alnum)
                        or bool(flags & 1)
                        or (
                            len(text) <= 4 and len(line_spans) > 1 and fsize <= 0.78 * line_max_size
                        )
                    )
                    raw_spans.append((fname, fsize, text, is_script))

        # Global body reference size (median across non-script spans) catches standalone
        # positioned subscripts/superscripts exported as separate text objects by Illustrator/TeX.
        all_non_script = [sz for _, sz, _, sc in raw_spans if not sc]
        median_body_pt = float(np.median(all_non_script)) if all_non_script else 0.0

        font_all_sizes: dict[str, list[float]] = {}
        font_body_sizes: dict[str, list[float]] = {}
        for fname, fsize, text, is_script in raw_spans:
            font_all_sizes.setdefault(fname, []).append(fsize)
            isolated_script = (
                len(text) <= 4
                and median_body_pt > 0.0
                and fsize <= 0.72 * median_body_pt
                and fsize >= 0.45 * median_body_pt
            )
            if not is_script and not isolated_script:
                font_body_sizes.setdefault(fname, []).append(fsize)

        fonts: list[FontInfo] = []
        for fname, sizes in sorted(font_all_sizes.items()):
            body_sizes = font_body_sizes.get(fname)
            fonts.append(
                FontInfo(
                    family=fname,
                    min_size_pt=round(min(sizes), 2),
                    body_min_size_pt=round(min(body_sizes), 2) if body_sizes else None,
                    max_size_pt=round(max(sizes), 2),
                    embedded=embedded_by_name.get(fname),
                    is_type3=type3_by_name.get(fname, False),
                    span_count=len(sizes),
                )
            )

        # Inspect embedded raster images visible within the CropBox (page.rect),
        # computing exact displayed dimensions from the affine transform matrix (handles rotation!).
        embedded_images: list[EmbeddedImageInfo] = []
        for info in page.get_image_info(xrefs=True):
            img_w = int(info.get("width", 0))
            img_h = int(info.get("height", 0))
            bbox = info.get("bbox")
            if img_w <= 0 or img_h <= 0 or not bbox:
                continue
            img_rect = _PYMUPDF.Rect(bbox)
            if not img_rect.intersects(rect):
                continue

            transform = info.get("transform")
            if transform and len(transform) >= 4:
                a, b, c, d = (
                    float(transform[0]),
                    float(transform[1]),
                    float(transform[2]),
                    float(transform[3]),
                )
                disp_w_in = max(math.hypot(a, b) / 72.0, 1e-6)
                disp_h_in = max(math.hypot(c, d) / 72.0, 1e-6)
            else:
                disp_w_in = max(abs(float(bbox[2]) - float(bbox[0])) / 72.0, 1e-6)
                disp_h_in = max(abs(float(bbox[3]) - float(bbox[1])) / 72.0, 1e-6)

            eff_x = img_w / disp_w_in
            eff_y = img_h / disp_h_in
            cs_name = str(info.get("cs-name", "unknown"))
            embedded_images.append(
                EmbeddedImageInfo(
                    width_px=img_w,
                    height_px=img_h,
                    effective_dpi_x=round(eff_x, 1),
                    effective_dpi_y=round(eff_y, 1),
                    color_space=cs_name,
                )
            )

        # Inspect vector stroke widths (pt) to catch hairlines (< 0.25-0.5 pt).
        stroke_widths: list[float] = []
        for drawing in page.get_drawings():
            w_pt = drawing.get("width")
            stroke_col = drawing.get("color")
            fill_col = drawing.get("fill")
            # Ignore same-color outlines on filled polygons (Excel/Illustrator export thick curves
            # and scatter markers as filled shapes with a ~0.03 pt same-color border).
            if fill_col is not None and fill_col == stroke_col:
                continue
            if (
                w_pt is not None
                and float(w_pt) > 0.0
                and stroke_col is not None
                and float(drawing.get("stroke_opacity") or 1.0) > 0.05
            ):
                d_rect = drawing.get("rect")
                # Use inclusive bounds (PyMuPDF Rect.intersects returns False for horizontal/
                # vertical axis lines whose height or width is 0!).
                if d_rect is None or (
                    float(d_rect.x1) >= float(rect.x0)
                    and float(d_rect.x0) <= float(rect.x1)
                    and float(d_rect.y1) >= float(rect.y0)
                    and float(d_rect.y0) <= float(rect.y1)
                ):
                    stroke_widths.append(float(w_pt))
        min_stroke_pt = round(min(stroke_widths), 3) if stroke_widths else None

        # Render page 0 to RGB for perceptual checks, bounding max pixel dimension.
        max_pt = max(float(rect.width), float(rect.height), 1.0)
        zoom = min(render_dpi / 72.0, max_render_px / max_pt)
        mat = _PYMUPDF.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, colorspace=_PYMUPDF.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()

        color_mode = "Vector"
        if any("CMYK" in img.color_space.upper() for img in embedded_images):
            color_mode = "Vector+CMYK"
        elif embedded_images:
            color_mode = "Vector+RGB"

        metadata = FigureMetadata(
            path=str(path),
            file_name=path.name,
            format=FigureFormat.PDF,
            file_size_bytes=path.stat().st_size,
            width_mm=round(width_mm, 2),
            height_mm=round(height_mm, 2),
            width_px=int(pix.width),
            height_px=int(pix.height),
            dpi_x=None,
            dpi_y=None,
            dpi_declared=True,
            color_mode=color_mode,
            has_alpha=False,
            min_stroke_pt=min_stroke_pt,
            page_count=page_count,
            fonts=tuple(fonts),
            embedded_images=tuple(embedded_images),
        )
        return metadata, rgb
    except InspectionError:
        raise
    except Exception as exc:
        raise InspectionError(f"Failed to inspect PDF {path}: {exc}") from exc
    finally:
        doc.close()
