"""Self-contained zero-CDN HTML visual proofing sheet and JSON exporter."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from figproof.color import rgb_to_hex, simulate_cvd_uint8
from figproof.models import BatchReport, CVDType, FigureReport, Severity

_BADGE_CSS: dict[Severity, str] = {
    Severity.PASS: "badge-pass",
    Severity.WARN: "badge-warn",
    Severity.FAIL: "badge-fail",
    Severity.INFO: "badge-info",
}


def _resize_preview_array(rgb: NDArray[np.uint8], max_width: int = 440) -> NDArray[np.uint8]:
    """Downscale once BEFORE CVD simulation (~200x faster & 200x less RAM on large rasters)."""
    img = Image.fromarray(rgb, mode="RGB")
    if img.width > max_width:
        ratio = max_width / img.width
        new_size = (max_width, max(1, int(round(img.height * ratio))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _encode_preview_png(rgb: NDArray[np.uint8]) -> str:
    """Encode a pre-resized RGB uint8 array as a compact inline base64 PNG data URI."""
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_preview_strip(rgb: NDArray[np.uint8], severity: float = 1.0) -> str:
    thumb = _resize_preview_array(rgb, max_width=440)
    panels = [
        ("Normal Vision", thumb),
        ("Deuteranopia (Red-Green)", simulate_cvd_uint8(thumb, CVDType.DEUTAN, severity)),
        ("Protanopia (Red-Green)", simulate_cvd_uint8(thumb, CVDType.PROTAN, severity)),
        ("Tritanopia (Blue-Yellow)", simulate_cvd_uint8(thumb, CVDType.TRITAN, severity)),
        ("Grayscale Print (BT.709)", simulate_cvd_uint8(thumb, CVDType.GRAYSCALE, 1.0)),
    ]
    cards = []
    for label, arr in panels:
        uri = _encode_preview_png(arr)
        cards.append(
            f'<figure class="preview-card">'
            f'<img src="{uri}" alt="{html.escape(label)}" />'
            f"<figcaption>{html.escape(label)}</figcaption>"
            f"</figure>"
        )
    return '<div class="preview-grid">' + "".join(cards) + "</div>"


def _render_palette_section(report: FigureReport, *, severity: float = 1.0) -> str:
    if not report.perceptual or not report.perceptual.palette:
        return ""

    swatches = []
    for color in report.perceptual.palette:
        hx = html.escape(color.hex)
        pct = f"{color.pixel_share * 100:.1f}%"
        swatches.append(
            f'<span class="swatch-pill">'
            f'<span class="swatch-dot" style="background:{hx}"></span>'
            f"<code>{hx}</code> <small>({pct})</small>"
            f"</span>"
        )

    collision_html = ""
    if report.perceptual.collisions:
        rows = []
        for col in report.perceptual.collisions[:12]:
            eff_sev = 1.0 if col.cvd_type == CVDType.GRAYSCALE else severity
            sim_a_arr = simulate_cvd_uint8(
                np.array(col.color_a_rgb, dtype=np.uint8), col.cvd_type, severity=eff_sev
            )
            sim_b_arr = simulate_cvd_uint8(
                np.array(col.color_b_rgb, dtype=np.uint8), col.cvd_type, severity=eff_sev
            )
            sim_a = rgb_to_hex((int(sim_a_arr[0]), int(sim_a_arr[1]), int(sim_a_arr[2])))
            sim_b = rgb_to_hex((int(sim_b_arr[0]), int(sim_b_arr[1]), int(sim_b_arr[2])))
            badge = _BADGE_CSS[col.severity]
            rows.append(
                "<tr>"
                f'<td><span class="swatch-dot" style="background:{col.color_a_hex}"></span>'
                f"<code>{col.color_a_hex}</code> vs "
                f'<span class="swatch-dot" style="background:{col.color_b_hex}"></span>'
                f"<code>{col.color_b_hex}</code></td>"
                f'<td><span class="swatch-dot" style="background:{sim_a}"></span> vs '
                f'<span class="swatch-dot" style="background:{sim_b}"></span></td>'
                f"<td>{html.escape(col.cvd_type.value)}</td>"
                f"<td>{col.delta_e_normal:.1f} &rarr; "
                f"<strong>{col.delta_e_simulated:.1f}</strong></td>"
                f'<td><span class="badge {badge}">{col.severity.value}</span></td>'
                "</tr>"
            )
        collision_html = (
            "<h4>Perceptual Color Collisions (&Delta;E<sub>00</sub>)</h4>"
            '<table class="data-table"><thead><tr>'
            "<th>Original Pair</th><th>Simulated Appearance</th><th>Mode</th>"
            "<th>&Delta;E<sub>00</sub> (Normal &rarr; Sim)</th><th>Status</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )

    return (
        '<div class="section-block">'
        "<h4>Dominant Data Colors</h4>"
        f'<div class="swatch-row">{"".join(swatches)}</div>'
        f"{collision_html}"
        "</div>"
    )


def _render_figure_card(
    report: FigureReport,
    rgb: NDArray[np.uint8] | None,
    *,
    severity: float = 1.0,
) -> str:
    meta = report.metadata
    status_badge = _BADGE_CSS[report.status]
    dim_str = (
        f"{meta.width_mm:.1f} &times; {meta.height_mm:.1f} mm"
        if meta.width_mm is not None and meta.height_mm is not None
        else f"{meta.width_px} &times; {meta.height_px} px (no DPI)"
    )
    scale_str = (
        f"scale {report.scale_factor:.2f}&times;"
        if report.scale_factor is not None and report.scale_factor < 0.999
        else "1:1"
    )

    check_rows = []
    for chk in report.checks:
        badge = _BADGE_CSS[chk.severity]
        rec = (
            f'<div class="rec">Fix: {html.escape(chk.recommendation)}</div>'
            if chk.recommendation
            else ""
        )
        check_rows.append(
            "<tr>"
            f"<td><code>{html.escape(chk.rule_id)}</code></td>"
            f'<td><span class="badge {badge}">{chk.severity.value}</span></td>'
            f"<td><strong>{html.escape(chk.title)}</strong>"
            f'<div class="msg">{html.escape(chk.message)}</div>{rec}</td>'
            f"<td>{html.escape(chk.measured)}</td>"
            f"<td>{html.escape(chk.expected)}</td>"
            "</tr>"
        )

    preview_html = (
        _render_preview_strip(rgb, severity=severity)
        if rgb is not None and rgb.size > 0
        else '<p class="muted">Vector SVG audited directly from XML/CSS (no raster preview).</p>'
    )

    return (
        '<section class="figure-card">'
        '<div class="figure-header">'
        f"<div><h2>{html.escape(meta.file_name)}</h2>"
        f'<div class="meta-pills">'
        f"<span>{html.escape(meta.format.value.upper())}</span>"
        f"<span>{dim_str}</span>"
        f"<span>Target: {html.escape(report.target_column)} "
        f"({report.target_width_mm:.1f} mm, {scale_str})</span>"
        f"<span>{meta.file_size_mb:.2f} MB</span>"
        f"<span>{html.escape(meta.color_mode)}</span>"
        f"</div></div>"
        f'<span class="badge badge-lg {status_badge}">{report.status.value}</span>'
        "</div>"
        f"{preview_html}"
        f"{_render_palette_section(report, severity=severity)}"
        '<div class="section-block">'
        "<h4>Preflight Audit Checks</h4>"
        '<table class="data-table"><thead><tr>'
        "<th>Rule</th><th>Status</th><th>Check &amp; Guidance</th>"
        "<th>Measured</th><th>Expected</th>"
        "</tr></thead><tbody>" + "".join(check_rows) + "</tbody></table></div>"
        "</section>"
    )


def render_html_report(
    items: list[tuple[FigureReport, NDArray[np.uint8] | None]],
    *,
    journal_display: str,
    cvd_severity: float = 1.0,
) -> str:
    """Render a self-contained, zero-CDN HTML visual proofing sheet."""
    total_figs = len(items)
    total_fails = sum(r.fail_count for r, _ in items)
    total_warns = sum(r.warn_count for r, _ in items)
    total_passes = sum(r.pass_count for r, _ in items)
    overall = (
        Severity.FAIL if total_fails > 0 else (Severity.WARN if total_warns > 0 else Severity.PASS)
    )

    body_cards = "".join(
        _render_figure_card(report, rgb, severity=cvd_severity) for report, rgb in items
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>figproof — Scientific Figure Preflight Report ({html.escape(journal_display)})</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569; --border: #e2e8f0;
    --pass-bg: #dcfce7; --pass-fg: #166534;
    --warn-bg: #fef3c7; --warn-fg: #92400e;
    --fail-bg: #fee2e2; --fail-fg: #991b1b;
    --info-bg: #e0f2fe; --info-fg: #075985;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1220px; margin: 0 auto; }}
  header.topbar {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 24px; margin-bottom: 24px; display: flex; justify-content: space-between;
    align-items: center; flex-wrap: wrap; gap: 16px;
  }}
  header.topbar h1 {{ margin: 0; font-size: 1.4rem; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .summary-pills {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  .figure-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 22px 24px; margin-bottom: 24px;
  }}
  .figure-header {{
    display: flex; justify-content: space-between; align-items: flex-start;
    gap: 12px; margin-bottom: 16px;
  }}
  .figure-header h2 {{ margin: 0 0 6px; font-size: 1.2rem; }}
  .meta-pills {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .meta-pills span {{
    font-size: 0.78rem; color: var(--muted); background: #f1f5f9;
    padding: 3px 8px; border-radius: 6px;
  }}
  .preview-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px; margin: 16px 0;
  }}
  .preview-card {{
    margin: 0; background: #f8fafc; border: 1px solid var(--border);
    border-radius: 8px; padding: 8px; text-align: center;
  }}
  .preview-card img {{
    max-width: 100%; height: auto; display: block; margin: 0 auto;
    border-radius: 4px; background: #ffffff;
  }}
  .preview-card figcaption {{
    margin-top: 6px; font-size: 0.78rem; font-weight: 600; color: var(--muted);
  }}
  .section-block {{ margin-top: 18px; }}
  .section-block h4 {{ margin: 0 0 8px; font-size: 0.95rem; color: var(--ink); }}
  .swatch-row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
  .swatch-pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 8px;
    border: 1px solid var(--border); border-radius: 6px; font-size: 0.82rem; background: #fff;
  }}
  .swatch-dot {{
    display: inline-block; width: 13px; height: 13px; border-radius: 3px;
    border: 1px solid rgba(15, 23, 42, 0.25); vertical-align: middle;
  }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  .data-table th, .data-table td {{
    border-bottom: 1px solid var(--border); padding: 9px 10px;
    text-align: left; vertical-align: top;
  }}
  .data-table th {{ background: #f8fafc; font-weight: 600; color: var(--muted); }}
  .msg {{ color: var(--muted); margin-top: 2px; font-size: 0.83rem; }}
  .rec {{ color: #1d4ed8; margin-top: 3px; font-size: 0.82rem; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 0.75rem; font-weight: 700; letter-spacing: 0.02em;
  }}
  .badge-lg {{ font-size: 0.85rem; padding: 4px 12px; }}
  .badge-pass {{ background: var(--pass-bg); color: var(--pass-fg); }}
  .badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
  .badge-fail {{ background: var(--fail-bg); color: var(--fail-fg); }}
  .badge-info {{ background: var(--info-bg); color: var(--info-fg); }}
  .muted {{ color: var(--muted); font-size: 0.85rem; }}
  footer {{
    margin-top: 24px; text-align: center; color: var(--muted); font-size: 0.8rem;
  }}
</style>
</head>
<body>
<div class="container">
  <header class="topbar">
    <div>
      <h1>figproof — Scientific Figure Preflight Report</h1>
      <div class="subtitle">
        Journal profile: <strong>{html.escape(journal_display)}</strong> &middot;
        {total_figs} figure(s) audited locally offline &middot;
        Machado (2009) CVD &amp; CIEDE2000 (&Delta;E<sub>00</sub>)
      </div>
    </div>
    <div class="summary-pills">
      <span class="badge badge-pass">{total_passes} PASS</span>
      <span class="badge badge-warn">{total_warns} WARN</span>
      <span class="badge badge-fail">{total_fails} FAIL</span>
      <span class="badge badge-lg {_BADGE_CSS[overall]}">OVERALL: {overall.value}</span>
    </div>
  </header>
  {body_cards}
  <footer>
    Generated offline by <code>figproof</code>. References:
    Machado et al. (2009) <em>IEEE TVCG</em>;
    Sharma et al. (2005) <em>Color Res. Appl.</em>;
    Crameri et al. (2020) <em>Nature Communications</em>.
  </footer>
</div>
</body>
</html>
"""


def write_json_report(batch: BatchReport, out_path: str | Path) -> Path:
    """Serialize a BatchReport to formatted UTF-8 JSON."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(batch.model_dump_json(indent=2), encoding="utf-8")
    return target


def write_html_report(
    items: list[tuple[FigureReport, NDArray[np.uint8] | None]],
    out_path: str | Path,
    *,
    journal_display: str,
    cvd_severity: float = 1.0,
) -> Path:
    """Write a self-contained HTML proofing report to disk."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    html_str = render_html_report(items, journal_display=journal_display, cvd_severity=cvd_severity)
    target.write_text(html_str, encoding="utf-8")
    return target
