# Contributing to `figproof`

Contributions are welcome — especially new verified journal profiles, edge-case regression tests from real scientific figures, and perceptual accessibility improvements.

## Development Setup

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (plus optional Ghostscript `gs` for `.eps` tests):

```bash
uv sync --all-extras
uv run pytest --cov=figproof --cov-report=term-missing
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy src
```

## Adding a Built-In Journal Profile

1. Verify official author guidelines directly from the publisher's current documentation (column widths in mm, max height, minimum raster & line-art DPI, font size range, minimum vector stroke width, preferred fonts, file-size cap).
2. Add the profile to `BUILTIN_PROFILES` in `src/figproof/profiles.py`, including the official `reference_url`.
3. Add or update unit tests in `tests/test_profiles.py`.

## Code & Scientific Standards

- Keep all figure analysis **100% local and offline** (never send user figures to external services).
- Color vision deficiency transforms must operate strictly in **linear RGB** (Machado et al., 2009) and color differences must use **CIEDE2000** validated against Sharma et al. (2005).
- Every bug fix should include a focused regression test in `tests/`.
- All PRs must pass `ruff check`, `ruff format --check`, `mypy src`, and `pytest`.
