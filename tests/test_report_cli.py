"""Tests for HTML/JSON reporting and the Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from figproof.cli import app
from tests.conftest import render_categorical_plot, render_heatmap

runner = CliRunner()


def test_cli_profiles_command() -> None:
    result = runner.invoke(app, ["profiles"])
    assert result.exit_code == 0
    assert "nature" in result.stdout.lower()
    assert "science" in result.stdout.lower()
    assert "plos" in result.stdout.lower()


def test_cli_check_pass_and_outputs_html_and_json(tmp_path: Path) -> None:
    good_pdf = render_categorical_plot(
        tmp_path / "fig1_good.pdf",
        ["#0072B2", "#E69F00"],
        width_mm=89.0,
        height_mm=65.0,
        font_pt=6.5,
    )
    html_file = tmp_path / "proof.html"
    json_file = tmp_path / "audit.json"

    result = runner.invoke(
        app,
        [
            "check",
            str(good_pdf),
            "--journal",
            "nature",
            "--column",
            "single",
            "--html",
            str(html_file),
            "--json",
            str(json_file),
        ],
    )
    assert result.exit_code == 0, result.output
    assert html_file.is_file()
    html_text = html_file.read_text(encoding="utf-8")
    assert "Deuteranopia" in html_text
    assert "data:image/png;base64," in html_text
    assert "fig1_good.pdf" in html_text

    data = json.loads(json_file.read_text(encoding="utf-8"))
    assert data["schema_version"] == "figproof/v1"
    assert data["journal"] == "nature"
    assert len(data["reports"]) == 1


def test_cli_check_fail_exit_code_and_html_collision_table(tmp_path: Path) -> None:
    bad_png = render_categorical_plot(
        tmp_path / "fig2_redgreen.png",
        ["#D62728", "#2CA02C"],
        dpi=100,
        width_mm=89.0,
    )
    html_file = tmp_path / "fail_proof.html"

    result = runner.invoke(
        app,
        [
            "check",
            str(bad_png),
            "--journal",
            "nature",
            "--column",
            "single",
            "--html",
            str(html_file),
        ],
    )
    assert result.exit_code == 1
    html_text = html_file.read_text(encoding="utf-8")
    assert "Perceptual Color Collisions" in html_text
    assert "FAIL" in html_text


def test_cli_simulate_exports_five_vision_modes(tmp_path: Path) -> None:
    fig_path = render_heatmap(tmp_path / "heat.png", "viridis", dpi=150)
    out_dir = tmp_path / "sim_out"
    result = runner.invoke(app, ["simulate", str(fig_path), "-o", str(out_dir)])
    assert result.exit_code == 0
    for suffix in ("normal", "protanopia", "deuteranopia", "tritanopia", "grayscale"):
        assert (out_dir / f"heat_{suffix}.png").is_file()


def test_cli_invalid_inputs_return_exit_code_2(tmp_path: Path) -> None:
    res_missing = runner.invoke(app, ["check", str(tmp_path / "nope.pdf")])
    assert res_missing.exit_code == 2

    res_col = runner.invoke(app, ["check", str(tmp_path), "--column", "triple"])
    assert res_col.exit_code == 2

    res_empty = runner.invoke(app, ["check", str(tmp_path)])
    assert res_empty.exit_code == 2
