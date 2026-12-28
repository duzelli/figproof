"""Raster scientific figure inspector (PNG, TIFF, JPEG) powered by Pillow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from figproof.exceptions import InspectionError, UnsupportedFormatError
from figproof.models import FigureFormat, FigureMetadata

_EXT_FORMAT_MAP: dict[str, FigureFormat] = {
    ".png": FigureFormat.PNG,
    ".tif": FigureFormat.TIFF,
    ".tiff": FigureFormat.TIFF,
    ".jpg": FigureFormat.JPEG,
    ".jpeg": FigureFormat.JPEG,
}

_PIL_FORMAT_MAP: dict[str, FigureFormat] = {
    "PNG": FigureFormat.PNG,
    "TIFF": FigureFormat.TIFF,
    "JPEG": FigureFormat.JPEG,
    "MPO": FigureFormat.JPEG,
}

_HIGH_BIT_MODES: frozenset[str] = frozenset({"I;16", "I;16L", "I;16B", "I;16N", "I", "F"})


def _high_bit_to_rgb_uint8(img: Image.Image) -> NDArray[np.uint8]:
    """Safely normalize 16-bit/32-bit grayscale/float scientific rasters to 8-bit RGB.

    Pillow's default `.convert("RGB")` clips values > 255 to white on `I;16` microscopy TIFFs
    and truncates normalized `0..1` float TIFFs to black. This preserves full dynamic range.
    """
    arr = np.asarray(img, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        gray = np.zeros(arr.shape[:2], dtype=np.uint8)
        return np.stack([gray, gray, gray], axis=-1)

    lo = float(np.min(finite))
    hi = float(np.max(finite))

    if img.mode == "F":
        if lo >= 0.0 and hi <= 1.0:
            scaled = np.clip(arr * 255.0, 0.0, 255.0)
        elif hi > lo:
            scaled = np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0)
        else:
            scaled = np.zeros_like(arr)
    elif hi <= 4095.0 and hi > 255.0:
        # 12-bit camera/microscopy data stored inside a 16-bit container.
        scaled = np.clip((arr / 4095.0) * 255.0, 0.0, 255.0)
    elif hi > 255.0:
        # Standard 16-bit full-range unsigned data (0..65535).
        scaled = np.clip((arr / 65535.0) * 255.0, 0.0, 255.0)
    else:
        scaled = np.clip(arr, 0.0, 255.0)

    gray = np.rint(np.nan_to_num(scaled, nan=0.0)).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def inspect_raster(path: Path) -> tuple[FigureMetadata, NDArray[np.uint8]]:
    """Extract technical metadata and RGB array from a PNG, TIFF, or JPEG figure."""
    suffix = path.suffix.lower()
    if suffix not in _EXT_FORMAT_MAP:
        raise UnsupportedFormatError(f"Unsupported raster format: {suffix}")

    try:
        with Image.open(path) as img:
            img.load()
            width_px, height_px = img.size
            color_mode = img.mode
            high_bit_depth = color_mode in _HIGH_BIT_MODES
            has_alpha = ("A" in color_mode) or ("transparency" in img.info)

            # Trust actual container format (catches lossy JPEGs renamed to .png!).
            ext_format = _EXT_FORMAT_MAP[suffix]
            pil_fmt = (img.format or "").upper()
            actual_format = _PIL_FORMAT_MAP.get(pil_fmt, ext_format)
            extension_mismatch: str | None = None
            if actual_format != ext_format:
                extension_mismatch = (
                    f"File extension is {suffix!r} but actual image container is "
                    f"{actual_format.value.upper()}."
                )

            raw_dpi = img.info.get("dpi")
            dpi_x: float | None = None
            dpi_y: float | None = None
            dpi_declared = False

            if isinstance(raw_dpi, tuple) and len(raw_dpi) >= 2:
                dx, dy = float(raw_dpi[0]), float(raw_dpi[1])
                if dx > 1.0 and dy > 1.0:
                    dpi_x, dpi_y = round(dx, 1), round(dy, 1)
                    dpi_declared = True

            width_mm: float | None = None
            height_mm: float | None = None
            if dpi_x is not None and dpi_y is not None:
                width_mm = round((width_px / dpi_x) * 25.4, 2)
                height_mm = round((height_px / dpi_y) * 25.4, 2)

            has_semitransparent = False
            if high_bit_depth:
                rgb = _high_bit_to_rgb_uint8(img)
            elif has_alpha:
                rgba = img.convert("RGBA")
                rgba_arr = np.asarray(rgba, dtype=np.uint8)
                alpha_ch = rgba_arr[:, :, 3]
                has_semitransparent = bool(np.any(alpha_ch < 250))

                # Default to white print backdrop; ONLY composite onto black for genuinely
                # transparent dark-mode graphics (mostly transparent + bright ink, no dark text).
                opaque_mask = alpha_ch >= 200
                opaque_frac = float(np.mean(opaque_mask))
                bg_val = 255
                if has_semitransparent and 0.0 < opaque_frac < 0.25:
                    opaque_rgb = rgba_arr[opaque_mask, :3]
                    opaque_lum = np.mean(opaque_rgb, axis=1)
                    dark_ink_frac = float(np.mean(opaque_lum < 80.0))
                    if float(np.mean(opaque_lum)) > 205.0 and dark_ink_frac < 0.03:
                        bg_val = 0
                backdrop = Image.new("RGBA", rgba.size, (bg_val, bg_val, bg_val, 255))
                composited = Image.alpha_composite(backdrop, rgba).convert("RGB")
                rgb = np.array(composited, dtype=np.uint8)
            else:
                rgb = np.array(img.convert("RGB"), dtype=np.uint8)

            raw_comp = img.info.get("compression")
            tiff_compression = (
                str(raw_comp) if (actual_format == FigureFormat.TIFF and raw_comp) else None
            )

            metadata = FigureMetadata(
                path=str(path),
                file_name=path.name,
                format=actual_format,
                file_size_bytes=path.stat().st_size,
                width_mm=width_mm,
                height_mm=height_mm,
                width_px=width_px,
                height_px=height_px,
                dpi_x=dpi_x,
                dpi_y=dpi_y,
                dpi_declared=dpi_declared,
                color_mode=color_mode,
                high_bit_depth=high_bit_depth,
                has_alpha=has_alpha,
                has_semitransparent_pixels=has_semitransparent,
                extension_mismatch=extension_mismatch,
                tiff_compression=tiff_compression,
                page_count=getattr(img, "n_frames", 1),
            )
            return metadata, rgb
    except UnsupportedFormatError:
        raise
    except Exception as exc:
        raise InspectionError(f"Failed to inspect raster image {path}: {exc}") from exc
