"""figproof: Offline scientific figure preflight & perceptual accessibility linter."""

from __future__ import annotations

from figproof.auditor import audit_figure, audit_path, discover_figures
from figproof.color import ciede2000, simulate_cvd_uint8
from figproof.models import (
    BatchReport,
    CheckResult,
    ColorCollision,
    CVDType,
    FigureMetadata,
    FigureReport,
    JournalProfile,
    Severity,
)
from figproof.prep import PrepResult, prepare_figure
from figproof.profiles import get_profile, list_profiles, load_custom_profile

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BatchReport",
    "CVDType",
    "CheckResult",
    "ColorCollision",
    "FigureMetadata",
    "FigureReport",
    "JournalProfile",
    "PrepResult",
    "Severity",
    "audit_figure",
    "audit_path",
    "ciede2000",
    "discover_figures",
    "get_profile",
    "list_profiles",
    "load_custom_profile",
    "prepare_figure",
    "simulate_cvd_uint8",
]
