"""Unified scientific figure preflight auditor combining technical and perceptual checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from figproof.exceptions import UnsupportedFormatError
from figproof.inspect_eps import inspect_eps
from figproof.inspect_pdf import inspect_pdf
from figproof.inspect_raster import inspect_raster
from figproof.inspect_svg import inspect_svg
from figproof.models import (
    BatchReport,
    CheckResult,
    CVDType,
    FigureFormat,
    FigureMetadata,
    FigureReport,
    JournalProfile,
    PerceptualSummary,
    Severity,
)
from figproof.perceptual import analyze_perceptual
from figproof.profiles import get_profile

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".eps", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".svg"}
)

# Math & symbol fonts standard in LaTeX/scientific plotting (never flag as non-preferred).
_MATH_FONT_TOKENS: tuple[str, ...] = (
    "cmsy",
    "cmmi",
    "cmr",
    "cmex",
    "cmti",
    "stix",
    "symbol",
    "cambriamath",
    "dejavumath",
    "math",
    "msam",
    "msbm",
    "eufm",
    "lmm",
)


def _resolve_profile(journal: str | JournalProfile) -> JournalProfile:
    if isinstance(journal, JournalProfile):
        return journal
    return get_profile(journal)


def _inspect_file(path: Path) -> tuple[FigureMetadata, NDArray[np.uint8] | None]:
    if not path.is_file():
        raise FileNotFoundError(f"Figure file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported figure extension {suffix!r} for {path.name}. Supported: {supported}"
        )
    if suffix == ".pdf":
        return inspect_pdf(path)
    if suffix == ".eps":
        return inspect_eps(path)
    if suffix == ".svg":
        return inspect_svg(path)
    return inspect_raster(path)


def _measure_whitespace_margin(
    rgb: NDArray[np.uint8],
    bg_rgb: tuple[int, int, int],
) -> tuple[float, float]:
    """Return (max_axis_margin_frac, wasted_area_frac) of empty outer canvas padding."""
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return 0.0, 0.0
    step = max(1, max(h, w) // 512)
    small = rgb[::step, ::step, :3].astype(np.int16)
    sh, sw = small.shape[:2]
    bg = np.array(bg_rgb, dtype=np.int16)
    ink = np.max(np.abs(small - bg), axis=2) > 14
    ys, xs = np.where(ink)
    if ys.size == 0:
        return 0.0, 0.0
    ink_h = int(np.max(ys)) - int(np.min(ys)) + 1
    ink_w = int(np.max(xs)) - int(np.min(xs)) + 1
    max_axis = max(1.0 - ink_w / sw, 1.0 - ink_h / sh)
    wasted_area = 1.0 - (ink_w * ink_h) / (sw * sh)
    return max(0.0, max_axis), max(0.0, wasted_area)


def _select_target_column(
    meta: FigureMetadata,
    profile: JournalProfile,
    column: str,
) -> tuple[str, float]:
    """Resolve target column name and width (mm), supporting 'auto', 'single', '1.5', 'double'."""
    if column != "auto":
        return profile.columns.resolve_column(column)

    avail = profile.columns.available_widths()
    tol = profile.width_tolerance_mm

    if meta.width_mm is not None:
        for col_name, col_mm in sorted(avail.items(), key=lambda kv: kv[1]):
            if meta.width_mm <= col_mm + tol:
                return col_name, col_mm
        return "double", profile.columns.double_mm

    # Headerless raster: pick the largest column width at which pixel width still reaches min DPI,
    # or fall back to single/double heuristic if pixel count is very low.
    if meta.width_px is not None:
        max_300_mm = (meta.width_px / profile.min_dpi_photo) * 25.4
        fitting = [
            (col_name, col_mm) for col_name, col_mm in avail.items() if col_mm <= max_300_mm + tol
        ]
        if fitting:
            return max(fitting, key=lambda kv: kv[1])
        if meta.width_px >= 1600:
            return "double", profile.columns.double_mm
    return "single", profile.columns.single_mm


def _font_matches_preferred(family: str, preferred: tuple[str, ...]) -> bool:
    low = family.lower().replace(" ", "")
    if any(tok in low for tok in _MATH_FONT_TOKENS):
        return True
    for pref in preferred:
        p = pref.lower().replace(" ", "")
        if p in low:
            return True
        if p == "helvetica" and any(
            k in low for k in ("helv", "nimbussan", "texgyreheros", "arial")
        ):
            return True
        if p == "arial" and any(
            k in low for k in ("arial", "liberationsans", "dejavusans", "helv")
        ):
            return True
        if p == "times" and any(
            k in low for k in ("times", "nimbusrom", "texgyretermes", "liberationserif")
        ):
            return True
    return False


def _run_technical_checks(
    meta: FigureMetadata,
    profile: JournalProfile,
    target_column: str,
    target_width_mm: float,
    scale_factor: float,
) -> list[CheckResult]:
    checks: list[CheckResult] = []
    tol = profile.width_tolerance_mm

    # DIM-001: Width vs target column specification.
    if meta.width_mm is not None:
        if meta.width_mm > target_width_mm + tol:
            # Minor overages (scale >= 0.85, e.g. 187.5 mm vs 184 mm) are routine in LaTeX -> WARN;
            # substantial mismatches (< 0.85x) risk illegible typography -> FAIL.
            sev = Severity.WARN if scale_factor >= 0.85 else Severity.FAIL
            checks.append(
                CheckResult(
                    rule_id="DIM-001",
                    category="dimensions",
                    title="Figure width vs. journal column",
                    severity=sev,
                    measured=f"{meta.width_mm:.1f} mm",
                    expected=f"<= {target_width_mm:.1f} mm ({target_column})",
                    message=(
                        f"Figure width ({meta.width_mm:.1f} mm) exceeds {profile.display_name} "
                        f"{target_column}-column width ({target_width_mm:.1f} mm); "
                        f"production will downscale by {scale_factor:.2f}x."
                    ),
                    recommendation=(
                        f"Re-export figure directly at {target_width_mm:.1f} mm width so text "
                        "and stroke weights render at intended final size."
                    ),
                )
            )
        else:
            checks.append(
                CheckResult(
                    rule_id="DIM-001",
                    category="dimensions",
                    title="Figure width vs. journal column",
                    severity=Severity.PASS,
                    measured=f"{meta.width_mm:.1f} mm",
                    expected=f"<= {target_width_mm:.1f} mm ({target_column})",
                    message=f"Fits within {profile.display_name} {target_column}-column width.",
                )
            )
    else:
        max_300_mm = (
            (meta.width_px / profile.min_dpi_photo) * 25.4 if meta.width_px is not None else 0.0
        )
        checks.append(
            CheckResult(
                rule_id="DIM-001",
                category="dimensions",
                title="Physical width metadata",
                severity=Severity.WARN,
                measured=f"{meta.width_px} px (no DPI header)",
                expected=f"Declared DPI at <= {target_width_mm:.1f} mm",
                message=(
                    f"Raster has no DPI header; achieves {profile.min_dpi_photo:.0f} DPI up to "
                    f"{max_300_mm:.1f} mm print width."
                ),
                recommendation="Save raster files with explicit >= 300 DPI metadata.",
            )
        )

    # DIM-002: Height vs max page height.
    if meta.height_mm is not None:
        eff_h = meta.height_mm * scale_factor
        max_h = profile.columns.max_height_mm
        if eff_h > max_h + tol:
            checks.append(
                CheckResult(
                    rule_id="DIM-002",
                    category="dimensions",
                    title="Figure height vs. page limit",
                    severity=Severity.FAIL,
                    measured=f"{eff_h:.1f} mm (effective)",
                    expected=f"<= {max_h:.1f} mm",
                    message=(
                        f"Effective figure height ({eff_h:.1f} mm) exceeds "
                        f"{profile.display_name} page limit ({max_h:.1f} mm)."
                    ),
                    recommendation="Reduce vertical aspect ratio or split into panels.",
                )
            )
        else:
            checks.append(
                CheckResult(
                    rule_id="DIM-002",
                    category="dimensions",
                    title="Figure height vs. page limit",
                    severity=Severity.PASS,
                    measured=f"{eff_h:.1f} mm",
                    expected=f"<= {max_h:.1f} mm",
                    message="Within maximum journal page height.",
                )
            )

    # RES-001: Raster effective DPI check (PNG/TIFF/JPEG).
    if meta.format in (FigureFormat.PNG, FigureFormat.TIFF, FigureFormat.JPEG):
        assert meta.width_px is not None
        # Never assume a journal upscales a figure that already declares physical width <= target!
        effective_print_mm = (
            min(meta.width_mm, target_width_mm)
            if (meta.dpi_declared and meta.width_mm is not None)
            else target_width_mm
        )
        eff_dpi = meta.width_px / (effective_print_mm / 25.4)
        is_lineart_1bit = meta.color_mode == "1"
        min_req = profile.min_dpi_lineart if is_lineart_1bit else profile.min_dpi_photo
        dpi_label = "1-bit line art" if is_lineart_1bit else "raster"

        if eff_dpi < min_req - 0.5:
            max_ok_mm = (meta.width_px / min_req) * 25.4
            checks.append(
                CheckResult(
                    rule_id="RES-001",
                    category="resolution",
                    title=f"Effective {dpi_label} resolution",
                    severity=Severity.FAIL,
                    measured=f"{eff_dpi:.0f} DPI at {effective_print_mm:.1f} mm",
                    expected=f">= {min_req:.0f} DPI",
                    message=(
                        f"At {effective_print_mm:.1f} mm print width, {meta.width_px} px yields "
                        f"only {eff_dpi:.0f} DPI (minimum {min_req:.0f} DPI; "
                        f"meets {min_req:.0f} DPI only up to {max_ok_mm:.1f} mm)."
                    ),
                    recommendation=(
                        f"Re-export as vector PDF/SVG or rasterize at >= {int(min_req)} DPI "
                        f"(at least {int(round(effective_print_mm / 25.4 * min_req))} px wide)."
                    ),
                )
            )
        elif meta.min_dpi is not None and meta.min_dpi < min_req - 0.5:
            checks.append(
                CheckResult(
                    rule_id="RES-001",
                    category="resolution",
                    title="Declared raster DPI metadata",
                    severity=Severity.WARN,
                    measured=f"{meta.min_dpi:.0f} DPI header ({eff_dpi:.0f} DPI eff.)",
                    expected=f">= {min_req:.0f} DPI",
                    message=(
                        f"File has enough pixels for {eff_dpi:.0f} DPI at "
                        f"{effective_print_mm:.1f} mm, but its DPI header says "
                        f"{meta.min_dpi:.0f} DPI."
                    ),
                    recommendation=f"Rewrite DPI metadata to >= {int(min_req)} DPI.",
                )
            )
        elif profile.max_dpi is not None and eff_dpi > profile.max_dpi + 1.0:
            checks.append(
                CheckResult(
                    rule_id="RES-001",
                    category="resolution",
                    title="Maximum raster resolution",
                    severity=Severity.WARN,
                    measured=f"{eff_dpi:.0f} DPI",
                    expected=f"<= {profile.max_dpi:.0f} DPI",
                    message=(
                        f"Effective resolution ({eff_dpi:.0f} DPI) exceeds "
                        f"{profile.display_name}'s upper guideline ({profile.max_dpi:.0f} DPI)."
                    ),
                    recommendation=f"Export at 300-{int(profile.max_dpi)} DPI to keep size lean.",
                )
            )
        else:
            checks.append(
                CheckResult(
                    rule_id="RES-001",
                    category="resolution",
                    title=f"Effective {dpi_label} resolution",
                    severity=Severity.PASS,
                    measured=f"{eff_dpi:.0f} DPI at {effective_print_mm:.1f} mm",
                    expected=f">= {min_req:.0f} DPI",
                    message="Meets journal minimum print resolution.",
                )
            )

    # RES-002: Embedded raster images inside vector PDF/SVG.
    if meta.embedded_images:
        worst_eff = min(img.min_effective_dpi / scale_factor for img in meta.embedded_images)
        min_req = profile.min_dpi_photo
        if worst_eff < min_req - 0.5:
            checks.append(
                CheckResult(
                    rule_id="RES-002",
                    category="resolution",
                    title="Embedded raster resolution inside vector figure",
                    severity=Severity.FAIL,
                    measured=f"{worst_eff:.0f} DPI (lowest of {len(meta.embedded_images)} images)",
                    expected=f">= {min_req:.0f} DPI",
                    message=(
                        f"Vector file embeds a low-resolution raster image ({worst_eff:.0f} DPI "
                        f"effective; journal minimum is {min_req:.0f} DPI)."
                    ),
                    recommendation="Replace embedded raster panel with >= 300 DPI source image.",
                )
            )
        else:
            checks.append(
                CheckResult(
                    rule_id="RES-002",
                    category="resolution",
                    title="Embedded raster resolution inside vector figure",
                    severity=Severity.PASS,
                    measured=f"{worst_eff:.0f} DPI (min across {len(meta.embedded_images)} images)",
                    expected=f">= {min_req:.0f} DPI",
                    message="All embedded raster images meet minimum print DPI.",
                )
            )

    # TYP-001 / TYP-002 / TYP-003: Typography checks (and explicit INFO for rasters).
    if meta.fonts:
        body_mins = [
            f.body_min_size_pt if f.body_min_size_pt is not None else f.min_size_pt
            for f in meta.fonts
        ]
        raw_body_min_pt = min(body_mins)
        raw_abs_min_pt = min(f.min_size_pt for f in meta.fonts)
        raw_max_pt = max(f.max_size_pt for f in meta.fonts)

        eff_body_min_pt = raw_body_min_pt * scale_factor
        eff_abs_min_pt = raw_abs_min_pt * scale_factor
        eff_max_pt = raw_max_pt * scale_factor

        script_floor = max(2.8, profile.min_font_pt * 0.52)

        if eff_body_min_pt < profile.min_font_pt - 0.15:
            scale_note = (
                f" (raw {raw_body_min_pt:.1f} pt scaled by {scale_factor:.2f}x)"
                if scale_factor < 0.999
                else ""
            )
            checks.append(
                CheckResult(
                    rule_id="TYP-001",
                    category="typography",
                    title="Effective minimum body font size",
                    severity=Severity.FAIL,
                    measured=f"{eff_body_min_pt:.1f} pt{scale_note}",
                    expected=f">= {profile.min_font_pt:.1f} pt",
                    message=(
                        f"Smallest label/body text renders at {eff_body_min_pt:.1f} pt after "
                        f"fitting to {target_column} column "
                        f"(below {profile.min_font_pt:.1f} pt min)."
                    ),
                    recommendation=(
                        f"Increase axis/tick labels so final printed text is "
                        f"{profile.min_font_pt:.0f}-{profile.max_font_pt:.0f} pt."
                    ),
                )
            )
        elif eff_abs_min_pt < script_floor:
            checks.append(
                CheckResult(
                    rule_id="TYP-001",
                    category="typography",
                    title="Effective subscript/superscript size",
                    severity=Severity.WARN,
                    measured=f"{eff_abs_min_pt:.1f} pt (body min {eff_body_min_pt:.1f} pt)",
                    expected=f">= {script_floor:.1f} pt for subscripts/superscripts",
                    message=(
                        f"Body labels pass ({eff_body_min_pt:.1f} pt), but very small "
                        f"subscripts/superscripts shrink to {eff_abs_min_pt:.1f} pt."
                    ),
                    recommendation="Check whether tiny subscripts remain legible in print.",
                )
            )
        elif eff_max_pt > max(profile.max_font_pt + 4.0, 14.0):
            checks.append(
                CheckResult(
                    rule_id="TYP-001",
                    category="typography",
                    title="Effective font size range",
                    severity=Severity.WARN,
                    measured=f"{eff_body_min_pt:.1f}-{eff_max_pt:.1f} pt",
                    expected=f"{profile.min_font_pt:.1f}-{profile.max_font_pt:.1f} pt",
                    message=(
                        f"Largest text ({eff_max_pt:.1f} pt) is notably larger than typical "
                        f"{profile.display_name} sizing ({profile.max_font_pt:.1f} pt)."
                    ),
                    recommendation="Check whether oversized titles/labels match journal style.",
                )
            )
        else:
            sub_note = (
                f" (subscripts down to {eff_abs_min_pt:.1f} pt)"
                if eff_abs_min_pt < eff_body_min_pt - 0.3
                else ""
            )
            checks.append(
                CheckResult(
                    rule_id="TYP-001",
                    category="typography",
                    title="Effective font size range",
                    severity=Severity.PASS,
                    measured=f"{eff_body_min_pt:.1f}-{eff_max_pt:.1f} pt{sub_note}",
                    expected=f">= {profile.min_font_pt:.1f} pt",
                    message="All body and axis labels remain legible at target print width.",
                )
            )

        unembedded = [f.family for f in meta.fonts if f.embedded is False]
        type3_fonts = [f.family for f in meta.fonts if f.is_type3]
        if unembedded:
            checks.append(
                CheckResult(
                    rule_id="TYP-002",
                    category="typography",
                    title="PDF font embedding",
                    severity=Severity.FAIL,
                    measured=", ".join(unembedded),
                    expected="All fonts embedded or subsetted",
                    message=f"Unembedded PDF fonts detected: {', '.join(unembedded)}.",
                    recommendation=(
                        "Re-export with embedded fonts (e.g., Matplotlib pdf.fonttype=42) "
                        "so symbols and minus signs never substitute in production."
                    ),
                )
            )
        elif type3_fonts:
            checks.append(
                CheckResult(
                    rule_id="TYP-002",
                    category="typography",
                    title="PDF Type 3 fonts",
                    severity=Severity.WARN,
                    measured=", ".join(type3_fonts),
                    expected="TrueType/OpenType embedded fonts (Type 42 / CFF)",
                    message=(
                        f"Type 3 fonts detected ({', '.join(type3_fonts)}); these often render as "
                        "uneditable glyphs in Illustrator or journal production systems."
                    ),
                    recommendation="In Matplotlib, set plt.rcParams['pdf.fonttype'] = 42.",
                )
            )
        elif meta.format == FigureFormat.PDF:
            checks.append(
                CheckResult(
                    rule_id="TYP-002",
                    category="typography",
                    title="PDF font embedding",
                    severity=Severity.PASS,
                    measured=f"{len(meta.fonts)} font(s) embedded",
                    expected="All fonts embedded",
                    message="All PDF fonts are embedded.",
                )
            )

        non_pref = [
            f.family
            for f in meta.fonts
            if not _font_matches_preferred(f.family, profile.preferred_fonts)
        ]
        if non_pref:
            checks.append(
                CheckResult(
                    rule_id="TYP-003",
                    category="typography",
                    title="Preferred journal font family",
                    severity=Severity.WARN,
                    measured=", ".join(non_pref),
                    expected=", ".join(profile.preferred_fonts),
                    message=(
                        f"Non-standard font(s) detected ({', '.join(non_pref)}); "
                        f"{profile.display_name} prefers {', '.join(profile.preferred_fonts)}."
                    ),
                    recommendation=f"Consider switching text to {profile.preferred_fonts[0]}.",
                )
            )
    else:
        reason = (
            "Raster format (text is flattened into pixels)"
            if meta.format in (FigureFormat.PNG, FigureFormat.TIFF, FigureFormat.JPEG)
            else "No text spans found (text may be converted to vector outlines/paths)"
        )
        checks.append(
            CheckResult(
                rule_id="TYP-001",
                category="typography",
                title="Typography check coverage",
                severity=Severity.INFO,
                measured="Not inspectable",
                expected=f">= {profile.min_font_pt:.1f} pt (vector text required)",
                message=f"{reason}; verify label readability manually or export vector PDF/SVG.",
            )
        )

    # VEC-001: Minimum vector stroke / hairline width after scaling (PDF, EPS, SVG).
    if meta.min_stroke_pt is not None:
        eff_stroke = meta.min_stroke_pt * scale_factor
        min_req_stroke = profile.min_stroke_pt
        if eff_stroke < min_req_stroke - 0.005:
            scale_note = (
                f" (raw {meta.min_stroke_pt:.2f} pt scaled by {scale_factor:.2f}x)"
                if scale_factor < 0.999
                else ""
            )
            checks.append(
                CheckResult(
                    rule_id="VEC-001",
                    category="vector",
                    title="Minimum vector line weight (hairline check)",
                    severity=Severity.FAIL if eff_stroke < 0.2 else Severity.WARN,
                    measured=f"{eff_stroke:.2f} pt{scale_note}",
                    expected=f">= {min_req_stroke:.2f} pt",
                    message=(
                        f"Thinnest vector stroke renders at {eff_stroke:.2f} pt "
                        f"(below {profile.display_name}'s {min_req_stroke:.2f} pt minimum); "
                        "hairline strokes can disappear in print."
                    ),
                    recommendation=(
                        f"Set axes, ticks, and plot lines to at least {min_req_stroke:.2f} pt "
                        "at final print width."
                    ),
                )
            )
        else:
            checks.append(
                CheckResult(
                    rule_id="VEC-001",
                    category="vector",
                    title="Minimum vector line weight (hairline check)",
                    severity=Severity.PASS,
                    measured=f"{eff_stroke:.2f} pt",
                    expected=f">= {min_req_stroke:.2f} pt",
                    message="All vector strokes meet minimum print line weight.",
                )
            )

    # FMT-001: File size check.
    if meta.file_size_mb > profile.max_file_size_mb:
        checks.append(
            CheckResult(
                rule_id="FMT-001",
                category="format",
                title="File size limit",
                severity=Severity.FAIL,
                measured=f"{meta.file_size_mb:.2f} MB",
                expected=f"<= {profile.max_file_size_mb:.1f} MB",
                message=f"File exceeds {profile.display_name}'s {profile.max_file_size_mb} MB cap.",
                recommendation="Use LZW compression for TIFF or downsample embedded rasters.",
            )
        )
    else:
        checks.append(
            CheckResult(
                rule_id="FMT-001",
                category="format",
                title="File size limit",
                severity=Severity.PASS,
                measured=f"{meta.file_size_mb:.2f} MB",
                expected=f"<= {profile.max_file_size_mb:.1f} MB",
                message="Within journal file-size limit.",
            )
        )

    # FMT-002: Lossy JPEG format & extension spoofing.
    if meta.format == FigureFormat.JPEG and not profile.allow_jpeg:
        ext_note = f" ({meta.extension_mismatch})" if meta.extension_mismatch else ""
        checks.append(
            CheckResult(
                rule_id="FMT-002",
                category="format",
                title="Lossy JPEG format",
                severity=Severity.FAIL,
                measured="JPEG (lossy)",
                expected="Vector PDF/SVG or lossless TIFF/PNG",
                message=(
                    "JPEG compression introduces artifacts around axes, text, and sharp edges"
                    f"{ext_note}."
                ),
                recommendation="Export charts as PDF/SVG or lossless TIFF/PNG instead of JPEG.",
            )
        )
    elif meta.extension_mismatch:
        checks.append(
            CheckResult(
                rule_id="FMT-002",
                category="format",
                title="Container format mismatch",
                severity=Severity.WARN,
                measured=meta.format.value.upper(),
                expected="Matching file extension",
                message=meta.extension_mismatch,
                recommendation="Rename file to match its true image format.",
            )
        )

    # FMT-003: Color space, alpha channel, and high bit-depth checks.
    if meta.format == FigureFormat.TIFF and meta.has_alpha and not profile.allow_alpha_tiff:
        checks.append(
            CheckResult(
                rule_id="FMT-003",
                category="format",
                title="TIFF alpha channel",
                severity=Severity.FAIL,
                measured=f"TIFF ({meta.color_mode}, alpha present)",
                expected="Flattened RGB or Grayscale TIFF (no alpha)",
                message="Unflattened alpha channel in TIFF frequently causes black boxes in print.",
                recommendation="Flatten transparency onto a solid background before saving TIFF.",
            )
        )
    elif meta.color_mode.upper() == "CMYK" and not profile.allow_cmyk:
        checks.append(
            CheckResult(
                rule_id="FMT-003",
                category="format",
                title="CMYK color space",
                severity=Severity.WARN,
                measured="CMYK",
                expected="RGB (digital-first journal standard)",
                message=(
                    f"Figure uses CMYK color space; {profile.display_name} prefers RGB for "
                    "consistent online and print color reproduction."
                ),
                recommendation=(
                    "Export figures in sRGB color space unless print CMYK was requested."
                ),
            )
        )
    elif meta.high_bit_depth:
        checks.append(
            CheckResult(
                rule_id="FMT-003",
                category="format",
                title="High bit-depth raster",
                severity=Severity.WARN,
                measured=f"Mode {meta.color_mode} (16/32-bit)",
                expected="8-bit RGB or Grayscale for publication",
                message=(
                    f"Image uses high-bit-depth mode ({meta.color_mode}); many journal pipelines "
                    "clip or misrender 16-bit/float TIFFs."
                ),
                recommendation=(
                    "Adjust contrast/LUT in Fiji/ImageJ and export as 8-bit RGB or L TIFF."
                ),
            )
        )

    # FMT-004: Multi-page PDF / multi-frame Z-stack TIFF.
    if meta.page_count > 1:
        unit = "pages" if meta.format == FigureFormat.PDF else "frames/slices"
        checks.append(
            CheckResult(
                rule_id="FMT-004",
                category="format",
                title=f"Single-{unit[:-1]} figure file",
                severity=Severity.WARN,
                measured=f"{meta.page_count} {unit}",
                expected=f"1 {unit[:-1]} per figure file",
                message=(f"File contains {meta.page_count} {unit}; only the first was audited."),
                recommendation="Submit each figure as a single-page/single-frame flattened file.",
            )
        )

    # FMT-005: Uncompressed bloated TIFF check.
    if (
        meta.format == FigureFormat.TIFF
        and meta.file_size_mb > 3.0
        and meta.tiff_compression in (None, "raw", "none")
    ):
        checks.append(
            CheckResult(
                rule_id="FMT-005",
                category="format",
                title="TIFF lossless LZW compression",
                severity=Severity.WARN,
                measured=f"{meta.file_size_mb:.2f} MB (uncompressed)",
                expected="Lossless LZW compression",
                message=(
                    f"Uncompressed TIFF ({meta.file_size_mb:.2f} MB) wastes upload quota; "
                    "lossless LZW typically cuts file size by 5-20x with zero quality loss."
                ),
                recommendation="Run `figproof prep` to save a lossless LZW-compressed TIFF.",
            )
        )

    return checks


def _run_perceptual_checks(perceptual: PerceptualSummary) -> list[CheckResult]:
    checks: list[CheckResult] = []

    cvd_collisions = [c for c in perceptual.collisions if c.cvd_type != CVDType.GRAYSCALE]
    gray_collisions = [c for c in perceptual.collisions if c.cvd_type == CVDType.GRAYSCALE]
    cvd_fails = [c for c in cvd_collisions if c.severity == Severity.FAIL]

    # ACC-001: Colorblindness (Protanopia / Deuteranopia / Tritanopia) distinguishability.
    if cvd_fails:
        top = cvd_fails[0]
        checks.append(
            CheckResult(
                rule_id="ACC-001",
                category="accessibility",
                title="Colorblind palette distinguishability (Machado 2009)",
                severity=Severity.FAIL,
                measured=(
                    f"{top.color_a_hex} vs {top.color_b_hex}: "
                    f"ΔE00 {top.delta_e_normal:.1f} → {top.delta_e_simulated:.1f} "
                    f"({top.cvd_type.value})"
                ),
                expected="ΔE00 >= 11.0 under Protanopia & Deuteranopia",
                message=(
                    f"Found {len(cvd_fails)} severe colorblind collision(s); "
                    f"{top.color_a_hex} and {top.color_b_hex} become nearly indistinguishable "
                    f"under {top.cvd_type.value}."
                ),
                recommendation=(
                    "Switch to a colorblind-safe palette (e.g., Okabe-Ito, Tol Bright, "
                    "Magenta/Green→Magenta/Cyan, or Viridis) and pair colors with distinct shapes."
                ),
            )
        )
    elif cvd_collisions:
        top = cvd_collisions[0]
        checks.append(
            CheckResult(
                rule_id="ACC-001",
                category="accessibility",
                title="Colorblind palette distinguishability (Machado 2009)",
                severity=Severity.WARN,
                measured=(
                    f"{top.color_a_hex} vs {top.color_b_hex}: "
                    f"ΔE00 {top.delta_e_normal:.1f} → {top.delta_e_simulated:.1f} "
                    f"({top.cvd_type.value})"
                ),
                expected="ΔE00 >= 15.0 under CVD simulation",
                message=(
                    f"Found {len(cvd_collisions)} moderate color separation drop(s) "
                    f"under {top.cvd_type.value}."
                ),
                recommendation="Increase luminance separation or add distinct symbols/hatching.",
            )
        )
    else:
        checks.append(
            CheckResult(
                rule_id="ACC-001",
                category="accessibility",
                title="Colorblind palette distinguishability (Machado 2009)",
                severity=Severity.PASS,
                measured=f"{len(perceptual.palette)} dominant data color(s) checked",
                expected="No severe CVD collisions",
                message="Distinct data colors remain distinguishable across CVD simulations.",
            )
        )

    # ACC-002: Grayscale print legibility.
    if gray_collisions:
        top = gray_collisions[0]
        checks.append(
            CheckResult(
                rule_id="ACC-002",
                category="accessibility",
                title="Black-and-white print legibility",
                severity=Severity.WARN,
                measured=(
                    f"{top.color_a_hex} vs {top.color_b_hex}: "
                    f"ΔE00 {top.delta_e_normal:.1f} → {top.delta_e_simulated:.1f} (grayscale)"
                ),
                expected="ΔE00 >= 8.5 in grayscale",
                message=(
                    f"{len(gray_collisions)} color pair(s) collapse to nearly identical gray "
                    "shades when printed in black-and-white."
                ),
                recommendation="Vary brightness (L*) across series or add patterns/line dashes.",
            )
        )
    else:
        checks.append(
            CheckResult(
                rule_id="ACC-002",
                category="accessibility",
                title="Black-and-white print legibility",
                severity=Severity.PASS,
                measured="Distinct luminance preserved",
                expected="ΔE00 >= 8.5 in grayscale",
                message="Palette remains distinguishable in grayscale print.",
            )
        )

    # ACC-003: Rainbow / jet colormap check (Crameri et al. 2020).
    if perceptual.rainbow is not None:
        rb = perceptual.rainbow
        if rb.detected:
            checks.append(
                CheckResult(
                    rule_id="ACC-003",
                    category="accessibility",
                    title="Perceptually uniform colormap check (Crameri 2020)",
                    severity=Severity.FAIL,
                    measured=(
                        f"{rb.hue_coverage_deg:.0f}° hue sweep, "
                        f"lightness reversal={rb.lightness_reversal_score:.1f}"
                    ),
                    expected="Perceptually uniform (monotonic lightness)",
                    message=rb.reason,
                    recommendation=(
                        "Replace rainbow/jet colormap with a perceptually uniform scientific map "
                        "(e.g., viridis, cividis, magma, batlow, or roma)."
                    ),
                )
            )
        else:
            checks.append(
                CheckResult(
                    rule_id="ACC-003",
                    category="accessibility",
                    title="Perceptually uniform colormap check (Crameri 2020)",
                    severity=Severity.PASS,
                    measured="No rainbow/jet signature",
                    expected="No rainbow/jet colormap",
                    message=rb.reason,
                )
            )

    # ACC-004: Ink-to-background contrast (categorical charts only, polarity-aware).
    if (
        not perceptual.is_continuous_tone
        and perceptual.min_ink_contrast_ratio is not None
        and perceptual.min_ink_contrast_ratio < 2.0
    ):
        rec = (
            "Brighten dim channels or adjust LUT contrast against the dark canvas."
            if perceptual.is_dark_background
            else (
                "Darken pale series colors (such as bright yellow on white) or add dark outlines."
            )
        )
        checks.append(
            CheckResult(
                rule_id="ACC-004",
                category="accessibility",
                title="Data-to-background luminance contrast",
                severity=Severity.WARN,
                measured=f"{perceptual.min_ink_contrast_ratio:.2f}:1",
                expected=">= 2.0:1 against background",
                message=(
                    f"A dominant data color has low contrast "
                    f"({perceptual.min_ink_contrast_ratio:.2f}:1) against the figure background."
                ),
                recommendation=rec,
            )
        )

    return checks


def audit_figure_with_image(
    path: str | Path,
    *,
    journal: str | JournalProfile = "generic",
    column: str = "auto",
    cvd_severity: float = 1.0,
) -> tuple[FigureReport, NDArray[np.uint8] | None]:
    """Audit a single figure and return both the structured report and rendered RGB image."""
    fig_path = Path(path)
    profile = _resolve_profile(journal)
    meta, rgb = _inspect_file(fig_path)

    target_col, target_width_mm = _select_target_column(meta, profile, column)
    scale_factor = 1.0
    if meta.width_mm is not None and meta.width_mm > target_width_mm + profile.width_tolerance_mm:
        scale_factor = target_width_mm / meta.width_mm

    tech_checks = _run_technical_checks(meta, profile, target_col, target_width_mm, scale_factor)
    perceptual = analyze_perceptual(
        rgb,
        vector_colors_rgb=meta.vector_colors_rgb,
        severity=cvd_severity,
    )

    # DIM-003: Excess empty outer border margin check (requires >= 6 mm absolute waste if known).
    margin_checks: list[CheckResult] = []
    if rgb is not None and rgb.size > 0:
        max_axis_margin, wasted_area = _measure_whitespace_margin(rgb, perceptual.background_rgb)
        meta = meta.model_copy(update={"whitespace_margin_fraction": round(wasted_area, 3)})
        abs_waste_ok = True
        if meta.width_mm is not None and meta.height_mm is not None:
            abs_waste_mm = max(meta.width_mm, meta.height_mm) * max_axis_margin
            abs_waste_ok = abs_waste_mm >= 6.0
        if max_axis_margin >= 0.22 and wasted_area >= 0.30 and abs_waste_ok:
            margin_label = (
                "outer dark border" if perceptual.is_dark_background else "outer whitespace"
            )
            margin_checks.append(
                CheckResult(
                    rule_id="DIM-003",
                    category="dimensions",
                    title=f"Excess {margin_label} margins",
                    severity=Severity.WARN,
                    measured=f"{wasted_area * 100:.0f}% empty border area",
                    expected="< 30% outer margin waste",
                    message=(
                        f"About {wasted_area * 100:.0f}% of the figure canvas is empty outer "
                        "margin, wasting column width and shrinking readable text."
                    ),
                    recommendation=(
                        "Crop tight to the figure bounding box (e.g., `bbox_inches='tight'` "
                        "or `figproof prep --trim`)."
                    ),
                )
            )

    perc_checks = _run_perceptual_checks(perceptual)

    report = FigureReport(
        journal=profile.name,
        target_column=target_col,
        target_width_mm=round(target_width_mm, 2),
        scale_factor=round(scale_factor, 4),
        metadata=meta,
        perceptual=perceptual,
        checks=tuple(tech_checks + margin_checks + perc_checks),
    )
    return report, rgb


def audit_figure(
    path: str | Path,
    *,
    journal: str | JournalProfile = "generic",
    column: str = "auto",
    cvd_severity: float = 1.0,
) -> FigureReport:
    """Audit a single scientific figure file against a journal profile and perceptual standards."""
    report, _ = audit_figure_with_image(
        path,
        journal=journal,
        column=column,
        cvd_severity=cvd_severity,
    )
    return report


def discover_figures(target: str | Path) -> list[Path]:
    """Resolve a single figure file or recursively discover supported figures in a directory."""
    p = Path(target)
    if p.is_file():
        return [p]
    if p.is_dir():
        found = [
            f
            for f in sorted(p.rglob("*"))
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        return found
    raise FileNotFoundError(f"Path not found: {p}")


def audit_path(
    target: str | Path,
    *,
    journal: str | JournalProfile = "generic",
    column: str = "auto",
    cvd_severity: float = 1.0,
) -> BatchReport:
    """Audit a single figure file or all supported figures in a directory."""
    profile = _resolve_profile(journal)
    files = discover_figures(target)
    reports: list[FigureReport] = []
    errors: list[str] = []
    for f in files:
        try:
            reports.append(
                audit_figure(f, journal=profile, column=column, cvd_severity=cvd_severity)
            )
        except Exception as exc:
            errors.append(f"{f.name}: {exc}")
    return BatchReport(journal=profile.name, reports=tuple(reports), errors=tuple(errors))
