"""EPS scientific figure inspector via Ghostscript (-dSAFER -dEPSCrop) + PyMuPDF."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from figproof.exceptions import InspectionError
from figproof.inspect_pdf import inspect_pdf
from figproof.models import FigureFormat, FigureMetadata


def find_ghostscript() -> str | None:
    """Locate Ghostscript executable on PATH."""
    for candidate in ("gs", "gswin64c", "gswin32c"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def convert_eps_to_pdf(eps_path: Path, pdf_out: Path) -> Path:
    """Safely convert an EPS file to a cropped temporary PDF using Ghostscript (-dSAFER)."""
    gs = find_ghostscript()
    if gs is None:
        raise InspectionError(
            "Ghostscript ('gs') is required to inspect EPS files. "
            "Install it via `brew install ghostscript` (macOS) or `apt install ghostscript`."
        )

    cmd = [
        gs,
        "-dSAFER",
        "-dBATCH",
        "-dNOPAUSE",
        "-dEPSCrop",
        "-sDEVICE=pdfwrite",
        "-dPDFSETTINGS=/prepress",
        f"-sOutputFile={pdf_out}",
        str(eps_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    except subprocess.TimeoutExpired as exc:
        raise InspectionError(f"Ghostscript timed out converting EPS {eps_path.name}.") from exc
    except Exception as exc:
        raise InspectionError(f"Failed executing Ghostscript on {eps_path.name}: {exc}") from exc

    if proc.returncode != 0 or not pdf_out.is_file() or pdf_out.stat().st_size == 0:
        detail = (proc.stderr or proc.stdout or "unknown Ghostscript error").strip()[:300]
        raise InspectionError(f"Ghostscript failed to convert EPS {eps_path.name}: {detail}")
    return pdf_out


def inspect_eps(
    path: Path,
    *,
    render_dpi: int = 200,
    max_render_px: int = 1800,
) -> tuple[FigureMetadata, NDArray[np.uint8]]:
    """Inspect an EPS figure by converting it safely via Ghostscript to a cropped PDF."""
    with tempfile.TemporaryDirectory(prefix="figproof_eps_") as tmp_dir:
        tmp_pdf = Path(tmp_dir) / f"{path.stem}.pdf"
        convert_eps_to_pdf(path, tmp_pdf)
        pdf_meta, rgb = inspect_pdf(tmp_pdf, render_dpi=render_dpi, max_render_px=max_render_px)

    metadata = pdf_meta.model_copy(
        update={
            "path": str(path),
            "file_name": path.name,
            "format": FigureFormat.EPS,
            "file_size_bytes": path.stat().st_size,
        }
    )
    return metadata, rgb
