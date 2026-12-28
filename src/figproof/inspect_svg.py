"""SVG scientific figure inspector powered by lxml."""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path

from lxml import etree
from PIL import Image, ImageColor

from figproof.exceptions import InspectionError
from figproof.models import EmbeddedImageInfo, FigureFormat, FigureMetadata, FontInfo

# Physical unit conversion factors to millimeters.
_PHYSICAL_UNIT_TO_MM: dict[str, float] = {
    "mm": 1.0,
    "cm": 10.0,
    "in": 25.4,
    "pt": 25.4 / 72.0,
    "pc": 25.4 / 6.0,
}

_PHYSICAL_UNIT_TO_PT: dict[str, float] = {
    "pt": 1.0,
    "mm": 72.0 / 25.4,
    "cm": 720.0 / 25.4,
    "in": 72.0,
    "pc": 12.0,
}

_CSS_PX_TO_MM = 25.4 / 96.0
_MM_TO_PT = 72.0 / 25.4

_LEN_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*([a-z%]*)\s*$", re.IGNORECASE)
_RGB_PCT_RE = re.compile(
    r"^rgba?\(\s*([0-9.]+)%\s*,\s*([0-9.]+)%\s*,\s*([0-9.]+)%(?:\s*,\s*[0-9.]+%?)?\s*\)$",
    re.IGNORECASE,
)
_RGBA_RE = re.compile(
    r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$",
    re.IGNORECASE,
)
_DATA_IMG_RE = re.compile(r"^data:image/[^;]+;base64,(.+)$", re.IGNORECASE | re.DOTALL)
_CSS_RULE_RE = re.compile(r"([^{]+)\{([^}]*)\}", re.DOTALL)
_SCALE_RE = re.compile(
    r"scale\(\s*([+-]?\d+(?:\.\d+)?)(?:[\s,]+([+-]?\d+(?:\.\d+)?))?\s*\)",
    re.IGNORECASE,
)
_MATRIX_RE = re.compile(
    r"matrix\(\s*([+-]?\d+(?:\.\d+)?)[\s,]+([+-]?\d+(?:\.\d+)?)[\s,]+"
    r"([+-]?\d+(?:\.\d+)?)[\s,]+([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _parse_length_with_unit(raw: str | None) -> tuple[float, str] | None:
    if not raw:
        return None
    m = _LEN_RE.match(raw)
    if not m:
        return None
    return float(m.group(1)), m.group(2).lower()


def _parse_root_length_mm(raw: str | None) -> float | None:
    parsed = _parse_length_with_unit(raw)
    if parsed is None:
        return None
    val, unit = parsed
    if unit in _PHYSICAL_UNIT_TO_MM:
        return val * _PHYSICAL_UNIT_TO_MM[unit]
    if unit in ("px", ""):
        return val * _CSS_PX_TO_MM
    return None


def _parse_user_length_mm(raw: str | None, mm_per_unit: float) -> float | None:
    """Convert an inner SVG length (physical unit or viewBox user unit) to millimeters."""
    parsed = _parse_length_with_unit(raw)
    if parsed is None:
        return None
    val, unit = parsed
    if unit in _PHYSICAL_UNIT_TO_MM:
        return val * _PHYSICAL_UNIT_TO_MM[unit]
    if unit in ("px", ""):
        return val * mm_per_unit
    return None


def _parse_font_size_pt(
    raw: str | None,
    *,
    pt_per_user_unit: float,
    parent_pt: float = 12.0,
) -> float | None:
    """Convert SVG/CSS font-size (pt, px, unitless, mm, em, rem, %) to physical points."""
    parsed = _parse_length_with_unit(raw)
    if parsed is None:
        return None
    val, unit = parsed
    if val <= 0:
        return None
    if unit in _PHYSICAL_UNIT_TO_PT:
        return val * _PHYSICAL_UNIT_TO_PT[unit]
    if unit in ("px", ""):
        # In SVG, 'px' and unitless font-size are defined in current user coordinate units!
        return val * pt_per_user_unit
    if unit == "em":
        return val * parent_pt
    if unit == "rem":
        return val * 12.0
    if unit == "%":
        return (val / 100.0) * parent_pt
    return None


def _parse_style(style_attr: str | None) -> dict[str, str]:
    props: dict[str, str] = {}
    if not style_attr:
        return props
    for item in style_attr.split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            props[k.strip().lower()] = v.strip()
    return props


def _parse_stylesheet(root: etree._Element) -> dict[str, dict[str, str]]:
    """Parse simple selector -> property maps from <style> blocks inside SVG."""
    rules: dict[str, dict[str, str]] = {}
    for elem in root.iter():
        if isinstance(elem.tag, str) and etree.QName(elem).localname == "style":
            css_text = re.sub(r"/\*.*?\*/", "", "".join(elem.itertext()), flags=re.DOTALL)
            for match in _CSS_RULE_RE.finditer(css_text):
                selectors = [s.strip() for s in match.group(1).split(",") if s.strip()]
                decls = _parse_style(match.group(2))
                for sel in selectors:
                    rules.setdefault(sel, {}).update(decls)
    return rules


def _parse_transform_scale(transform: str | None) -> float:
    """Extract isotropic scale factor from SVG transform attribute (scale() or matrix())."""
    if not transform:
        return 1.0
    scale = 1.0
    for m in _SCALE_RE.finditer(transform):
        sx = abs(float(m.group(1)))
        sy = abs(float(m.group(2))) if m.group(2) is not None else sx
        scale *= min(sx, sy)
    for m in _MATRIX_RE.finditer(transform):
        a, b, c, d = (float(m.group(i)) for i in range(1, 5))
        sx = (a * a + b * b) ** 0.5
        sy = (c * c + d * d) ** 0.5
        if sx > 0 and sy > 0:
            scale *= min(sx, sy)
    return scale


def _parse_svg_color(raw: str | None) -> tuple[int, int, int] | None:
    if not raw:
        return None
    val = raw.strip().lower()
    if val in ("none", "transparent", "inherit", "currentcolor") or val.startswith("url("):
        return None

    m_rgba = _RGBA_RE.match(val)
    if m_rgba:
        alpha = float(m_rgba.group(4)) if m_rgba.group(4) is not None else 1.0
        if alpha <= 0.05:
            return None
        return (
            min(255, int(m_rgba.group(1))),
            min(255, int(m_rgba.group(2))),
            min(255, int(m_rgba.group(3))),
        )

    m_pct = _RGB_PCT_RE.match(val)
    if m_pct:
        return (
            min(255, int(round(float(m_pct.group(1)) * 2.55))),
            min(255, int(round(float(m_pct.group(2)) * 2.55))),
            min(255, int(round(float(m_pct.group(3)) * 2.55))),
        )

    # Full CSS3 named colors, #rgb, #rrggbb, hsl(...) via Pillow's ImageColor.
    try:
        rgb = ImageColor.getrgb(val)
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    except ValueError:
        return None


def _effective_css_props(
    elem: etree._Element,
    tag: str,
    stylesheet: dict[str, dict[str, str]],
) -> dict[str, str]:
    """Merge matching <style> CSS rules, element XML attributes, and inline style=."""
    merged: dict[str, str] = {}
    if tag in stylesheet:
        merged.update(stylesheet[tag])
    for cls_name in (elem.get("class") or "").split():
        key = f".{cls_name}"
        if key in stylesheet:
            merged.update(stylesheet[key])
    elem_id = elem.get("id")
    if elem_id and f"#{elem_id}" in stylesheet:
        merged.update(stylesheet[f"#{elem_id}"])

    for attr in ("fill", "stroke", "stroke-width", "font-size", "font-family"):
        val = elem.get(attr)
        if val is not None:
            merged[attr] = val

    merged.update(_parse_style(elem.get("style")))
    return merged


def inspect_svg(path: Path) -> tuple[FigureMetadata, None]:
    """Extract physical dimensions, fonts, vector colors, and embedded rasters from an SVG."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    try:
        tree = etree.parse(str(path), parser=parser)
        root = tree.getroot()
    except Exception as exc:
        raise InspectionError(f"Failed to parse SVG {path}: {exc}") from exc

    width_mm = _parse_root_length_mm(root.get("width"))
    height_mm = _parse_root_length_mm(root.get("height"))

    viewbox_raw = root.get("viewBox") or root.get("viewbox")
    vb_w: float | None = None
    vb_h: float | None = None
    if viewbox_raw:
        parts = re.split(r"[\s,]+", viewbox_raw.strip())
        if len(parts) == 4:
            try:
                vb_w, vb_h = float(parts[2]), float(parts[3])
            except ValueError:
                vb_w = vb_h = None

    if width_mm is None and vb_w is not None and vb_w > 0:
        width_mm = vb_w * _CSS_PX_TO_MM
    if height_mm is None and vb_h is not None and vb_h > 0:
        height_mm = vb_h * _CSS_PX_TO_MM

    # Exact conversion from SVG user units (viewBox coordinates) to physical mm & pt!
    mm_per_unit_x = (width_mm / vb_w) if (width_mm and vb_w and vb_w > 0) else _CSS_PX_TO_MM
    mm_per_unit_y = (height_mm / vb_h) if (height_mm and vb_h and vb_h > 0) else _CSS_PX_TO_MM
    pt_per_user_unit = min(mm_per_unit_x, mm_per_unit_y) * _MM_TO_PT

    stylesheet = _parse_stylesheet(root)
    font_sizes: dict[str, list[float]] = {}
    stroke_widths_pt: list[float] = []
    vector_colors: list[tuple[int, int, int]] = []
    seen_colors: set[tuple[int, int, int]] = set()
    embedded_images: list[EmbeddedImageInfo] = []

    def _walk(
        elem: etree._Element,
        cum_scale: float,
        inherited_font_pt: float,
        inherited_font_fam: str,
    ) -> None:
        if not isinstance(elem.tag, str):
            return
        tag = etree.QName(elem).localname
        if tag in ("defs", "style", "metadata", "title", "desc"):
            return

        local_scale = cum_scale * _parse_transform_scale(elem.get("transform"))
        props = _effective_css_props(elem, tag, stylesheet)

        # Update inherited font properties.
        cur_font_pt = inherited_font_pt
        if "font-size" in props:
            parsed_pt = _parse_font_size_pt(
                props["font-size"],
                pt_per_user_unit=pt_per_user_unit,
                parent_pt=inherited_font_pt,
            )
            if parsed_pt is not None:
                cur_font_pt = parsed_pt
        cur_font_fam = (
            props["font-family"].split(",")[0].strip().strip("'\"")
            if "font-family" in props
            else inherited_font_fam
        )

        # Collect vector colors from fill and stroke.
        for attr in ("fill", "stroke"):
            col = _parse_svg_color(props.get(attr))
            if col is not None and col not in seen_colors:
                seen_colors.add(col)
                vector_colors.append(col)

        # Collect vector stroke widths (pt) on stroked geometric elements.
        if tag in ("path", "line", "polyline", "polygon", "rect", "circle", "ellipse"):
            stroke_col = props.get("stroke")
            if stroke_col and stroke_col.strip().lower() not in ("none", "transparent"):
                sw_raw = props.get("stroke-width")
                sw_pt = (
                    _parse_font_size_pt(sw_raw, pt_per_user_unit=pt_per_user_unit)
                    if sw_raw
                    else pt_per_user_unit
                )
                if sw_pt is not None and sw_pt > 0:
                    eff_sw = sw_pt * local_scale
                    if eff_sw > 0:
                        stroke_widths_pt.append(eff_sw)

        # Collect typography on <text>/<tspan> nodes carrying direct visible text.
        if tag in ("text", "tspan"):
            direct_txt = (elem.text or "").strip()
            has_child_tspan = any(
                isinstance(ch.tag, str) and etree.QName(ch).localname == "tspan" for ch in elem
            )
            visible_txt = direct_txt or (
                "" if has_child_tspan else "".join(elem.itertext()).strip()
            )
            if visible_txt and cur_font_pt > 0:
                eff_pt = cur_font_pt * local_scale
                if eff_pt > 0:
                    font_sizes.setdefault(cur_font_fam, []).append(eff_pt)

        # Inspect embedded base64 raster images inside SVG.
        if tag == "image":
            href = (
                elem.get("{http://www.w3.org/1999/xlink}href") or elem.get("href") or ""
            ).strip()
            m_data = _DATA_IMG_RE.match(href)
            if m_data:
                try:
                    raw_bytes = base64.b64decode(m_data.group(1))
                    with Image.open(io.BytesIO(raw_bytes)) as img:
                        img_w, img_h = img.size
                        img_mode = img.mode
                    ew_mm = _parse_user_length_mm(elem.get("width"), mm_per_unit_x)
                    eh_mm = _parse_user_length_mm(elem.get("height"), mm_per_unit_y)
                    # Per SVG spec, omitted width/height defaults to intrinsic px in user units.
                    if ew_mm is None:
                        ew_mm = img_w * mm_per_unit_x
                    if eh_mm is None:
                        eh_mm = img_h * mm_per_unit_y
                    ew_mm *= local_scale
                    eh_mm *= local_scale
                    if ew_mm > 0 and eh_mm > 0:
                        embedded_images.append(
                            EmbeddedImageInfo(
                                width_px=img_w,
                                height_px=img_h,
                                effective_dpi_x=round(img_w / (ew_mm / 25.4), 1),
                                effective_dpi_y=round(img_h / (eh_mm / 25.4), 1),
                                color_space=img_mode,
                            )
                        )
                except Exception:
                    pass

        for child in elem:
            _walk(child, local_scale, cur_font_pt, cur_font_fam)

    _walk(root, 1.0, 12.0, "sans-serif")

    fonts = tuple(
        FontInfo(
            family=fam,
            min_size_pt=round(min(sizes), 2),
            body_min_size_pt=round(min(sizes), 2),
            max_size_pt=round(max(sizes), 2),
            embedded=None,
            span_count=len(sizes),
        )
        for fam, sizes in sorted(font_sizes.items())
    )

    metadata = FigureMetadata(
        path=str(path),
        file_name=path.name,
        format=FigureFormat.SVG,
        file_size_bytes=path.stat().st_size,
        width_mm=round(width_mm, 2) if width_mm is not None else None,
        height_mm=round(height_mm, 2) if height_mm is not None else None,
        color_mode="Vector SVG",
        has_alpha=False,
        min_stroke_pt=round(min(stroke_widths_pt), 3) if stroke_widths_pt else None,
        page_count=1,
        fonts=fonts,
        embedded_images=tuple(embedded_images),
        vector_colors_rgb=tuple(vector_colors),
    )
    return metadata, None
