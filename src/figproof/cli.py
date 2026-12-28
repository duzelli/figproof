"""Command-line interface for figproof."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from numpy.typing import NDArray
from PIL import Image
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from figproof.auditor import audit_figure_with_image, discover_figures
from figproof.color import simulate_cvd_uint8
from figproof.exceptions import FigproofError
from figproof.models import BatchReport, CVDType, FigureReport, JournalProfile, Severity
from figproof.prep import prepare_figure
from figproof.profiles import get_profile, list_profiles, load_custom_profile
from figproof.report import write_html_report, write_json_report

app = typer.Typer(
    name="figproof",
    help="Offline scientific figure preflight & perceptual accessibility linter.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)

_SEVERITY_STYLE: dict[Severity, str] = {
    Severity.PASS: "bold green",
    Severity.WARN: "bold yellow",
    Severity.FAIL: "bold red",
    Severity.INFO: "bold cyan",
}


def _print_figure_report(report: FigureReport) -> None:
    meta = report.metadata
    status_style = _SEVERITY_STYLE[report.status]
    safe_name = rich_escape(meta.file_name)
    console.print(
        f"\n[bold]{safe_name}[/bold] "
        f"({meta.format.value.upper()}, target={report.target_column} "
        f"{report.target_width_mm:.1f} mm) — "
        f"[{status_style}]{report.status.value}[/{status_style}]"
    )

    table = Table(show_header=True, header_style="bold dim", box=None, pad_edge=False)
    table.add_column("Rule", width=8)
    table.add_column("Status", width=7)
    table.add_column("Check", min_width=24)
    table.add_column("Measured", min_width=18)
    table.add_column("Details")

    for chk in report.checks:
        style = _SEVERITY_STYLE[chk.severity]
        detail = rich_escape(chk.message)
        if chk.recommendation and chk.severity in (Severity.WARN, Severity.FAIL):
            detail = f"{detail}\n[dim]Fix: {rich_escape(chk.recommendation)}[/dim]"
        table.add_row(
            rich_escape(chk.rule_id),
            f"[{style}]{chk.severity.value}[/{style}]",
            rich_escape(chk.title),
            rich_escape(chk.measured),
            detail,
        )
    console.print(table)


@app.command("check")
def check_command(
    target: Annotated[Path, typer.Argument(help="Figure file or directory of figures to audit.")],
    journal: Annotated[
        str,
        typer.Option("--journal", "-j", help="Built-in journal profile (e.g. nature, science)."),
    ] = "generic",
    profile_file: Annotated[
        Path | None,
        typer.Option("--profile", "-p", help="Path to a custom YAML or JSON journal profile."),
    ] = None,
    column: Annotated[
        str,
        typer.Option("--column", "-c", help="Target column width: auto, single, 1.5, or double."),
    ] = "auto",
    html_out: Annotated[
        Path | None,
        typer.Option("--html", help="Write self-contained visual HTML proofing report."),
    ] = None,
    json_out: Annotated[
        Path | None,
        typer.Option("--json", help="Write machine-readable JSON audit report."),
    ] = None,
    severity: Annotated[
        float,
        typer.Option("--severity", min=0.0, max=1.0, help="CVD simulation severity (0.0-1.0)."),
    ] = 1.0,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit with code 1 on warnings as well as failures."),
    ] = False,
) -> None:
    """Audit one or more scientific figure files against journal and accessibility rules."""
    if column not in ("auto", "single", "1.5", "double"):
        err_console.print(
            f"[red]Invalid --column value {rich_escape(repr(column))}. "
            "Use auto, single, 1.5, double.[/red]"
        )
        raise typer.Exit(code=2)

    try:
        prof: JournalProfile = (
            load_custom_profile(profile_file) if profile_file is not None else get_profile(journal)
        )
        files = discover_figures(target)
    except (FigproofError, FileNotFoundError) as exc:
        err_console.print(f"[red]Error:[/red] {rich_escape(str(exc))}")
        raise typer.Exit(code=2) from exc

    if not files:
        err_console.print(
            f"[yellow]No supported figure files found in {rich_escape(str(target))}.[/yellow]"
        )
        raise typer.Exit(code=2)

    items: list[tuple[FigureReport, NDArray[np.uint8] | None]] = []
    errors: list[str] = []
    for fpath in files:
        try:
            report, rgb = audit_figure_with_image(
                fpath, journal=prof, column=column, cvd_severity=severity
            )
        except FigproofError as exc:
            err_msg = f"{fpath.name}: {exc}"
            errors.append(err_msg)
            err_console.print(
                f"[red]Failed inspecting {rich_escape(str(fpath))}:[/red] {rich_escape(str(exc))}"
            )
            # Single-file invocation still exits immediately with code 2; batch keeps going.
            if len(files) == 1:
                raise typer.Exit(code=2) from exc
            continue
        items.append((report, rgb))
        _print_figure_report(report)

    batch = BatchReport(
        journal=prof.name,
        reports=tuple(r for r, _ in items),
        errors=tuple(errors),
    )

    if json_out is not None:
        write_json_report(batch, json_out)
        console.print(f"\n[green]JSON report written:[/green] {rich_escape(str(json_out))}")

    if html_out is not None:
        write_html_report(items, html_out, journal_display=prof.display_name, cvd_severity=severity)
        console.print(
            f"[green]HTML visual proof sheet written:[/green] {rich_escape(str(html_out))}"
        )

    err_suffix = f", [red]{len(errors)} ERROR[/red]" if errors else ""
    console.print(
        f"\n[bold]Summary ({rich_escape(prof.display_name)}):[/bold] "
        f"{len(batch.reports)} figure(s) — "
        f"[red]{batch.total_fails} FAIL[/red], [yellow]{batch.total_warns} WARN[/yellow]"
        f"{err_suffix}"
    )

    if errors and not items:
        raise typer.Exit(code=2)
    if errors or batch.total_fails > 0 or (strict and batch.total_warns > 0):
        raise typer.Exit(code=1)


@app.command("profiles")
def profiles_command() -> None:
    """List all built-in scientific journal figure profiles."""
    table = Table(title="Built-in Journal Profiles", show_lines=False)
    table.add_column("ID", style="bold cyan")
    table.add_column("Journal")
    table.add_column("Widths (mm)", justify="right")
    table.add_column("Max H (mm)", justify="right")
    table.add_column("Min DPI", justify="right")
    table.add_column("Font (pt)", justify="right")
    table.add_column("Max MB", justify="right")

    for p in list_profiles():
        w_parts = [f"{p.columns.single_mm:.0f}"]
        if p.columns.one_half_mm is not None:
            w_parts.append(f"{p.columns.one_half_mm:.0f}")
        w_parts.append(f"{p.columns.double_mm:.0f}")
        table.add_row(
            rich_escape(p.name),
            rich_escape(p.display_name),
            " / ".join(w_parts),
            f"{p.columns.max_height_mm:.0f}",
            f"{p.min_dpi_photo:.0f}",
            f"{p.min_font_pt:.1f}-{p.max_font_pt:.1f}",
            f"{p.max_file_size_mb:.0f}",
        )
    console.print(table)


@app.command("simulate")
def simulate_command(
    figure: Annotated[Path, typer.Argument(help="PDF or raster figure file to simulate.")],
    out_dir: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output directory for CVD & grayscale preview PNGs."),
    ] = Path("figproof_sim"),
    severity: Annotated[
        float,
        typer.Option("--severity", min=0.0, max=1.0, help="CVD simulation severity (0.0-1.0)."),
    ] = 1.0,
) -> None:
    """Export normal, colorblind (Machado 2009), and grayscale preview PNGs for a figure."""
    try:
        _, rgb = audit_figure_with_image(figure, cvd_severity=severity)
    except (FigproofError, FileNotFoundError) as exc:
        err_console.print(f"[red]Error:[/red] {rich_escape(str(exc))}")
        raise typer.Exit(code=2) from exc

    if rgb is None:
        err_console.print(
            "[red]Error:[/red] Raster preview is not available for SVG files; export PNG/PDF first."
        )
        raise typer.Exit(code=2)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = figure.stem
    Image.fromarray(rgb, mode="RGB").save(out_dir / f"{stem}_normal.png")
    for cvd in CVDType:
        sim = simulate_cvd_uint8(rgb, cvd, severity=1.0 if cvd == CVDType.GRAYSCALE else severity)
        Image.fromarray(sim, mode="RGB").save(out_dir / f"{stem}_{cvd.value}.png")

    console.print(f"[green]Exported 5 vision simulations to:[/green] {rich_escape(str(out_dir))}")


@app.command("prep")
def prep_command(
    figure: Annotated[Path, typer.Argument(help="Source figure file (PDF, EPS, PNG, TIFF, JPG).")],
    out_file: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output submission-ready .tif or .png path."),
    ],
    journal: Annotated[
        str,
        typer.Option("--journal", "-j", help="Target journal profile (e.g. plos, nature, cell)."),
    ] = "generic",
    profile_file: Annotated[
        Path | None,
        typer.Option("--profile", "-p", help="Custom YAML/JSON journal profile."),
    ] = None,
    column: Annotated[
        str,
        typer.Option("--column", "-c", help="Target column width: auto, single, 1.5, or double."),
    ] = "auto",
    dpi: Annotated[
        float | None,
        typer.Option(
            "--dpi", min=72.0, max=1200.0, help="Target output DPI (default: journal min)."
        ),
    ] = None,
    trim: Annotated[
        bool,
        typer.Option("--trim", help="Crop excess empty outer whitespace margins cleanly."),
    ] = False,
    page: Annotated[
        int,
        typer.Option(
            "--page", min=1, help="Page number to export from a multi-page PDF (1-based)."
        ),
    ] = 1,
    allow_upscale: Annotated[
        bool,
        typer.Option("--allow-upscale", help="Override guard against upscaling low-DPI rasters."),
    ] = False,
) -> None:
    """Create a flattened, LZW-compressed, journal-ready TIFF/PNG copy (never edits source)."""
    if column not in ("auto", "single", "1.5", "double"):
        err_console.print(
            f"[red]Invalid --column value {rich_escape(repr(column))}. "
            "Use auto, single, 1.5, double.[/red]"
        )
        raise typer.Exit(code=2)

    try:
        prof = (
            load_custom_profile(profile_file) if profile_file is not None else get_profile(journal)
        )
        res = prepare_figure(
            figure,
            out_file,
            journal=prof,
            column=column,
            dpi=dpi,
            trim_margins=trim,
            page=page,
            allow_upscale=allow_upscale,
        )
    except (FigproofError, FileNotFoundError) as exc:
        err_console.print(f"[red]Error:[/red] {rich_escape(str(exc))}")
        raise typer.Exit(code=2) from exc

    console.print(
        f"[green]Prepared submission figure:[/green] {rich_escape(str(res.output_path))} "
        f"({res.output_width_px}x{res.output_height_px} px @ {res.output_dpi:.0f} DPI, "
        f"{res.before_bytes / 1024:.1f} KB -> {res.after_bytes / 1024:.1f} KB)"
    )
    for act in res.actions:
        console.print(f"  - {rich_escape(act)}")
    _print_figure_report(res.after_report)
    if res.after_report.fail_count > 0:
        raise typer.Exit(code=1)
