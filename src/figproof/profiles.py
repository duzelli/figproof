"""Verified built-in scientific journal figure profiles and custom YAML/JSON loader."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from figproof.exceptions import ProfileError
from figproof.models import ColumnSpec, JournalProfile

BUILTIN_PROFILES: dict[str, JournalProfile] = {
    "nature": JournalProfile(
        name="nature",
        display_name="Nature Portfolio",
        publisher="Springer Nature",
        columns=ColumnSpec(single_mm=89.0, one_half_mm=120.0, double_mm=183.0, max_height_mm=247.0),
        min_dpi_photo=300.0,
        min_dpi_lineart=1000.0,
        min_font_pt=5.0,
        max_font_pt=7.0,
        min_stroke_pt=0.25,
        preferred_fonts=("Arial", "Helvetica"),
        allow_alpha_tiff=False,
        allow_jpeg=False,
        max_file_size_mb=10.0,
        reference_url="https://www.nature.com/nature/for-authors/final-submission",
    ),
    "science": JournalProfile(
        name="science",
        display_name="Science (AAAS)",
        publisher="AAAS",
        columns=ColumnSpec(single_mm=57.0, one_half_mm=121.0, double_mm=184.0, max_height_mm=235.0),
        min_dpi_photo=300.0,
        min_dpi_lineart=600.0,
        min_font_pt=5.5,
        max_font_pt=8.0,
        min_stroke_pt=0.5,
        preferred_fonts=("Helvetica", "Arial"),
        allow_alpha_tiff=False,
        allow_jpeg=False,
        max_file_size_mb=15.0,
        reference_url="https://www.science.org/content/page/instructions-preparing-initial-manuscript",
    ),
    "cell": JournalProfile(
        name="cell",
        display_name="Cell Press",
        publisher="Elsevier / Cell Press",
        columns=ColumnSpec(single_mm=85.0, one_half_mm=114.0, double_mm=174.0, max_height_mm=230.0),
        min_dpi_photo=300.0,
        min_dpi_lineart=1000.0,
        min_font_pt=6.0,
        max_font_pt=8.0,
        min_stroke_pt=0.5,
        preferred_fonts=("Arial",),
        allow_alpha_tiff=False,
        allow_jpeg=False,
        max_file_size_mb=20.0,
        reference_url="https://www.cell.com/figureguidelines",
    ),
    "plos": JournalProfile(
        name="plos",
        display_name="PLOS Journals",
        publisher="PLOS",
        columns=ColumnSpec(single_mm=66.8, one_half_mm=None, double_mm=190.5, max_height_mm=222.25),
        min_dpi_photo=300.0,
        min_dpi_lineart=300.0,
        max_dpi=600.0,
        min_font_pt=8.0,
        max_font_pt=12.0,
        preferred_fonts=("Arial", "Times", "Symbol"),
        allow_alpha_tiff=False,
        allow_jpeg=False,
        max_file_size_mb=10.0,
        reference_url="https://journals.plos.org/plosone/s/figures",
    ),
    "pnas": JournalProfile(
        name="pnas",
        display_name="PNAS",
        publisher="National Academy of Sciences",
        columns=ColumnSpec(single_mm=87.0, one_half_mm=114.0, double_mm=178.0, max_height_mm=225.0),
        min_dpi_photo=300.0,
        min_dpi_lineart=1000.0,
        min_font_pt=6.0,
        max_font_pt=12.0,
        min_stroke_pt=0.5,
        preferred_fonts=("Arial", "Helvetica"),
        allow_alpha_tiff=False,
        allow_jpeg=False,
        max_file_size_mb=10.0,
        reference_url="https://www.pnas.org/author-center/submitting-your-manuscript",
    ),
    "ieee": JournalProfile(
        name="ieee",
        display_name="IEEE Transactions & Journals",
        publisher="IEEE",
        columns=ColumnSpec(single_mm=88.9, one_half_mm=None, double_mm=182.0, max_height_mm=235.0),
        min_dpi_photo=300.0,
        min_dpi_lineart=600.0,
        min_font_pt=8.0,
        max_font_pt=10.0,
        preferred_fonts=("Helvetica", "Times", "Arial", "Cambria", "Symbol"),
        allow_alpha_tiff=False,
        allow_jpeg=False,
        max_file_size_mb=10.0,
        reference_url="https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/",
    ),
    "elife": JournalProfile(
        name="elife",
        display_name="eLife",
        publisher="eLife Sciences",
        columns=ColumnSpec(single_mm=85.0, one_half_mm=None, double_mm=180.0, max_height_mm=230.0),
        min_dpi_photo=300.0,
        min_dpi_lineart=600.0,
        min_font_pt=6.0,
        max_font_pt=12.0,
        min_stroke_pt=0.5,
        preferred_fonts=("Arial", "Helvetica"),
        allow_alpha_tiff=False,
        allow_jpeg=False,
        max_file_size_mb=20.0,
        reference_url="https://reviewer.elifesciences.org/author-guide/full",
    ),
    "generic": JournalProfile(
        name="generic",
        display_name="Generic Scientific Journal",
        publisher="Standard",
        columns=ColumnSpec(single_mm=89.0, one_half_mm=120.0, double_mm=183.0, max_height_mm=240.0),
        min_dpi_photo=300.0,
        min_dpi_lineart=600.0,
        min_font_pt=6.0,
        max_font_pt=12.0,
        min_stroke_pt=0.5,
        preferred_fonts=("Arial", "Helvetica"),
        allow_alpha_tiff=False,
        allow_jpeg=False,
        max_file_size_mb=20.0,
    ),
}


def list_profiles() -> list[JournalProfile]:
    """Return all built-in journal profiles sorted by name."""
    return [BUILTIN_PROFILES[k] for k in sorted(BUILTIN_PROFILES)]


def get_profile(name: str) -> JournalProfile:
    """Look up a built-in journal profile by case-insensitive name."""
    key = name.strip().lower()
    if key not in BUILTIN_PROFILES:
        valid = ", ".join(sorted(BUILTIN_PROFILES))
        raise ProfileError(f"Unknown journal profile {name!r}. Available profiles: {valid}")
    return BUILTIN_PROFILES[key]


def load_custom_profile(path: str | Path) -> JournalProfile:
    """Load and validate a custom journal profile from a YAML or JSON file."""
    profile_path = Path(path)
    if not profile_path.is_file():
        raise ProfileError(f"Custom profile file not found: {profile_path}")

    raw_text = profile_path.read_text(encoding="utf-8")
    try:
        data = (
            json.loads(raw_text)
            if profile_path.suffix.lower() == ".json"
            else yaml.safe_load(raw_text)
        )
    except Exception as exc:
        raise ProfileError(f"Failed to parse profile file {profile_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ProfileError(f"Profile file {profile_path} must define a mapping/object.")

    try:
        return JournalProfile.model_validate(data)
    except ValidationError as exc:
        raise ProfileError(f"Invalid journal profile in {profile_path}: {exc}") from exc
