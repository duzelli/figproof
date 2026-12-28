"""Typed domain models for figproof journal profiles, inspection data, and audit reports."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Severity(StrEnum):
    """Check outcome severity."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    INFO = "INFO"


class FigureFormat(StrEnum):
    """Supported figure file formats."""

    PDF = "pdf"
    EPS = "eps"
    PNG = "png"
    TIFF = "tiff"
    JPEG = "jpeg"
    SVG = "svg"


class CVDType(StrEnum):
    """Supported color vision deficiency and print simulation modes."""

    PROTAN = "protanopia"
    DEUTAN = "deuteranopia"
    TRITAN = "tritanopia"
    GRAYSCALE = "grayscale"


class ColumnSpec(BaseModel):
    """Allowed physical figure widths for a journal (in millimeters)."""

    model_config = ConfigDict(frozen=True)

    single_mm: float = Field(gt=0)
    one_half_mm: float | None = Field(default=None, gt=0)
    double_mm: float = Field(gt=0)
    max_height_mm: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate_column_ordering(self) -> ColumnSpec:
        if self.single_mm > self.double_mm:
            raise ValueError(
                f"single_mm ({self.single_mm}) cannot exceed double_mm ({self.double_mm})."
            )
        if self.one_half_mm is not None and not (
            self.single_mm <= self.one_half_mm <= self.double_mm
        ):
            raise ValueError(
                f"one_half_mm ({self.one_half_mm}) must lie between "
                f"single_mm ({self.single_mm}) and double_mm ({self.double_mm})."
            )
        return self

    def resolve_column(self, column: str) -> tuple[str, float]:
        """Return (resolved_column_name, width_mm) for 'single', '1.5', or 'double'."""
        if column == "single":
            return "single", self.single_mm
        if column == "1.5":
            if self.one_half_mm is None:
                return "double", self.double_mm
            return "1.5", self.one_half_mm
        if column == "double":
            return "double", self.double_mm
        raise ValueError(f"Unknown column specification: {column!r}")

    def width_for(self, column: str) -> float:
        """Return target width in mm for 'single', '1.5', or 'double'."""
        return self.resolve_column(column)[1]

    def available_widths(self) -> dict[str, float]:
        """Return mapping of named column presets to widths in mm."""
        widths: dict[str, float] = {"single": self.single_mm}
        if self.one_half_mm is not None:
            widths["1.5"] = self.one_half_mm
        widths["double"] = self.double_mm
        return widths


class JournalProfile(BaseModel):
    """Declarative technical specification for a scientific journal."""

    model_config = ConfigDict(frozen=True)

    name: str
    display_name: str
    publisher: str
    columns: ColumnSpec
    min_dpi_photo: float = Field(default=300.0, gt=0)
    min_dpi_lineart: float = Field(default=600.0, gt=0)
    max_dpi: float | None = Field(default=None, gt=0)
    min_font_pt: float = Field(default=6.0, gt=0)
    max_font_pt: float = Field(default=12.0, gt=0)
    min_stroke_pt: float = Field(default=0.25, gt=0)
    preferred_fonts: tuple[str, ...] = ("Arial", "Helvetica")
    allow_alpha_tiff: bool = False
    allow_jpeg: bool = False
    allow_cmyk: bool = False
    max_file_size_mb: float = Field(default=15.0, gt=0)
    width_tolerance_mm: float = Field(default=2.0, ge=0)
    reference_url: str = ""

    @field_validator("name")
    @classmethod
    def _normalize_name(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not cleaned:
            raise ValueError("Journal profile name cannot be empty.")
        return cleaned

    @model_validator(mode="after")
    def _validate_bounds(self) -> JournalProfile:
        if self.min_font_pt > self.max_font_pt:
            raise ValueError(
                f"min_font_pt ({self.min_font_pt}) cannot exceed max_font_pt ({self.max_font_pt})."
            )
        if self.max_dpi is not None and self.min_dpi_photo > self.max_dpi:
            raise ValueError(
                f"min_dpi_photo ({self.min_dpi_photo}) cannot exceed max_dpi ({self.max_dpi})."
            )
        return self


class FontInfo(BaseModel):
    """Font metadata extracted from a PDF or SVG figure."""

    model_config = ConfigDict(frozen=True)

    family: str
    min_size_pt: float
    body_min_size_pt: float | None = None
    max_size_pt: float
    embedded: bool | None = None
    is_type3: bool = False
    span_count: int = 1


class EmbeddedImageInfo(BaseModel):
    """Raster image embedded inside a vector PDF or SVG document."""

    model_config = ConfigDict(frozen=True)

    width_px: int
    height_px: int
    effective_dpi_x: float
    effective_dpi_y: float
    color_space: str = "unknown"

    @property
    def min_effective_dpi(self) -> float:
        return min(self.effective_dpi_x, self.effective_dpi_y)


class FigureMetadata(BaseModel):
    """Unified technical metadata extracted from any supported figure format."""

    model_config = ConfigDict(frozen=True)

    path: str
    file_name: str
    format: FigureFormat
    file_size_bytes: int
    width_mm: float | None = None
    height_mm: float | None = None
    width_px: int | None = None
    height_px: int | None = None
    dpi_x: float | None = None
    dpi_y: float | None = None
    dpi_declared: bool = True
    color_mode: str = "unknown"
    high_bit_depth: bool = False
    has_alpha: bool = False
    has_semitransparent_pixels: bool = False
    extension_mismatch: str | None = None
    tiff_compression: str | None = None
    min_stroke_pt: float | None = None
    whitespace_margin_fraction: float | None = None
    page_count: int = 1
    fonts: tuple[FontInfo, ...] = ()
    embedded_images: tuple[EmbeddedImageInfo, ...] = ()
    vector_colors_rgb: tuple[tuple[int, int, int], ...] = ()

    @property
    def file_size_mb(self) -> float:
        return self.file_size_bytes / (1024 * 1024)

    @property
    def min_dpi(self) -> float | None:
        if self.dpi_x is None or self.dpi_y is None:
            return None
        return min(self.dpi_x, self.dpi_y)


class PaletteColor(BaseModel):
    """A dominant chromatic data color extracted from a figure."""

    model_config = ConfigDict(frozen=True)

    rgb: tuple[int, int, int]
    hex: str
    pixel_share: float = Field(ge=0.0, le=1.0)
    lab: tuple[float, float, float]


class ColorCollision(BaseModel):
    """A pair of distinct normal-vision colors that collapse under CVD or grayscale."""

    model_config = ConfigDict(frozen=True)

    color_a_hex: str
    color_b_hex: str
    color_a_rgb: tuple[int, int, int]
    color_b_rgb: tuple[int, int, int]
    cvd_type: CVDType
    delta_e_normal: float
    delta_e_simulated: float
    severity: Severity


class RainbowAnalysis(BaseModel):
    """Result of rainbow / jet colormap detection (Crameri et al. 2020)."""

    model_config = ConfigDict(frozen=True)

    detected: bool
    hue_coverage_deg: float
    median_chroma: float
    lightness_reversal_score: float
    chromatic_pixel_fraction: float
    reason: str


class PerceptualSummary(BaseModel):
    """Summary of perceptual and accessibility analysis for a figure."""

    model_config = ConfigDict(frozen=True)

    palette: tuple[PaletteColor, ...] = ()
    collisions: tuple[ColorCollision, ...] = ()
    rainbow: RainbowAnalysis | None = None
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    is_dark_background: bool = False
    is_continuous_tone: bool = False
    min_ink_contrast_ratio: float | None = None


class CheckResult(BaseModel):
    """A single technical or perceptual preflight check result."""

    model_config = ConfigDict(frozen=True)

    rule_id: str
    category: Literal["dimensions", "resolution", "typography", "vector", "format", "accessibility"]
    title: str
    severity: Severity
    measured: str
    expected: str
    message: str
    recommendation: str = ""


class FigureReport(BaseModel):
    """Complete preflight report for a single scientific figure."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "figproof/v1"
    journal: str
    target_column: str
    target_width_mm: float
    scale_factor: float | None = None
    metadata: FigureMetadata
    perceptual: PerceptualSummary | None = None
    checks: tuple[CheckResult, ...] = ()

    @property
    def status(self) -> Severity:
        if any(c.severity == Severity.FAIL for c in self.checks):
            return Severity.FAIL
        if any(c.severity == Severity.WARN for c in self.checks):
            return Severity.WARN
        return Severity.PASS

    @property
    def fail_count(self) -> int:
        return sum(1 for c in self.checks if c.severity == Severity.FAIL)

    @property
    def warn_count(self) -> int:
        return sum(1 for c in self.checks if c.severity == Severity.WARN)

    @property
    def pass_count(self) -> int:
        return sum(1 for c in self.checks if c.severity == Severity.PASS)


class BatchReport(BaseModel):
    """Aggregate report across one or more audited figures."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "figproof/v1"
    journal: str
    reports: tuple[FigureReport, ...]
    errors: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0 and all(r.fail_count == 0 for r in self.reports)

    @property
    def total_fails(self) -> int:
        return sum(r.fail_count for r in self.reports)

    @property
    def total_warns(self) -> int:
        return sum(r.warn_count for r in self.reports)
