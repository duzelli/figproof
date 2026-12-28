"""Tests for built-in and custom journal profiles."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from figproof.exceptions import ProfileError
from figproof.profiles import get_profile, list_profiles, load_custom_profile


def test_builtin_profiles_exist_and_valid() -> None:
    profiles = list_profiles()
    names = {p.name for p in profiles}
    assert {"nature", "science", "cell", "plos", "pnas", "ieee", "elife", "generic"} <= names

    nature = get_profile("NATURE")
    assert nature.columns.single_mm == 89.0
    assert nature.columns.double_mm == 183.0
    assert nature.min_font_pt == 5.0
    assert nature.columns.width_for("single") == 89.0
    assert nature.columns.width_for("1.5") == 120.0
    assert nature.columns.width_for("double") == 183.0

    plos = get_profile("plos")
    assert plos.columns.width_for("1.5") == plos.columns.double_mm
    assert set(plos.columns.available_widths()) == {"single", "double"}


def test_unknown_profile_raises() -> None:
    with pytest.raises(ProfileError, match="Unknown journal profile"):
        get_profile("nonexistent_journal")


def test_custom_yaml_and_json_profile(tmp_path: Path) -> None:
    yaml_file = tmp_path / "my_journal.yaml"
    yaml_file.write_text(
        """
name: MyJournal
display_name: My Custom Journal
publisher: Custom Press
columns:
  single_mm: 80.0
  double_mm: 165.0
  max_height_mm: 210.0
min_dpi_photo: 300
min_font_pt: 7.0
""",
        encoding="utf-8",
    )
    prof = load_custom_profile(yaml_file)
    assert prof.name == "myjournal"
    assert prof.columns.single_mm == 80.0
    assert prof.min_font_pt == 7.0

    json_file = tmp_path / "my_journal.json"
    json_file.write_text(json.dumps(prof.model_dump()), encoding="utf-8")
    prof2 = load_custom_profile(json_file)
    assert prof2 == prof


def test_invalid_custom_profile_errors(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="not found"):
        load_custom_profile(tmp_path / "missing.yaml")

    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("- not-a-dict\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="mapping"):
        load_custom_profile(bad_file)

    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text("name: ''\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="Invalid journal profile"):
        load_custom_profile(incomplete)
