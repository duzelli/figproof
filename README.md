# `figproof`

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPLv3-blue.svg)](LICENSE)

An offline tool to check scientific figures (`.pdf`, `.eps`, `.png`, `.tiff`, `.svg`, `.jpg`) for journal formatting rules and color-vision accessibility before submission.

It runs locally on your computer. Your figures are never uploaded anywhere, and `figproof` never edits your original files. It works on finished figure files from R, Python, GraphPad Prism, MATLAB, BioRender, or Illustrator.

## Why `figproof`

There are two reasons I thought this made sense and hoped it might be helpful.

1. **Visual accessibility.** From a neuroscience perspective, visual differences are easy to overlook. You cannot experience how someone else sees color, and perception is shaped differently in every person over time. Some accessibility problems are hard to fix, but colorblindness in figures is something we can actually test for with clear math, so it makes sense to include it.
2. **Technical figure rejections.** I have heard from researchers that getting a manuscript returned for small figure issues (wrong column width, unreadable downscaled text, low DPI hidden inside a PDF, or an unflattened TIFF alpha channel) is a common headache.

Documentation also matters in science, so the checks, references, and limits are written down here.

This is `v0.1.0`. I tested it locally on synthetic test cases and open-access papers across several fields, and I would appreciate feedback from people using it on real figures.

## What It Checks

### Journal formatting
Built-in profiles cover **Nature**, **Science**, **Cell**, **PLOS**, **PNAS**, **IEEE**, **eLife**, and **generic**. You can also pass a custom YAML or JSON profile with `--profile`.

| Rule | What it checks |
|---|---|
| `DIM-001`, `DIM-002`, `DIM-003` | Width and height against journal column limits, downscale factor, and large empty outer borders (`>= 30%` area and `>= 6 mm`). |
| `RES-001`, `RES-002` | Effective print DPI at target column width (including 1-bit line art) and effective DPI of raster images embedded inside PDF, EPS, and SVG files. |
| `TYP-001`, `TYP-002`, `TYP-003` | Vector font sizes in PDF, EPS, and SVG after downscaling (ignoring short subscripts/superscripts), font embedding and Type 3 warnings, and preferred font families. |
| `VEC-001` | Minimum vector line weight after scaling (`>= 0.25 pt` for Nature; `>= 0.50 pt` for Science, Cell, and PNAS). Ignores filled shapes with same-color outlines. |
| `FMT-001` to `FMT-005` | File size caps, lossy JPEGs (even renamed to `.png`), TIFF alpha channels, CMYK and 16-bit/32-bit float rasters, multi-page PDFs or Z-stack TIFFs, and uncompressed TIFFs over 3 MB. |

### Color and visual accessibility
| Rule | What it checks |
|---|---|
| `ACC-001` | Extracts main data colors, simulates protanopia, deuteranopia, and tritanopia in linear RGB (Machado et al., 2009), and flags color pairs whose CIEDE2000 ($\Delta E_{00}$) distance drops too low locally. Includes equalized-luminance red/green checks for dark-background fluorescence images. |
| `ACC-002` | Black-and-white print contrast using ITU-R BT.709 luminance. |
| `ACC-003` | Detects rainbow / `jet` colormaps (Crameri et al., 2020) via local hue continuity and lightness reversal. Does not flag `viridis`, `cividis`, `magma`, `plasma`, `inferno`, `RdBu`, or `coolwarm`. |
| `ACC-004` | Contrast between data colors and background on discrete charts. |

## Installation

Requires Python 3.11+.

Install directly from GitHub with `pip`:
```bash
pip install git+https://github.com/duzelli/figproof.git
```

Or install as a standalone CLI tool with `uv`:
```bash
uv tool install git+https://github.com/duzelli/figproof.git
```

For local development:
```bash
git clone https://github.com/duzelli/figproof.git
cd figproof
uv sync --all-extras
```

## Usage

### Check figures (`check`)
```bash
# Check one figure against Nature single-column rules
figproof check figure1.pdf --journal nature --column single

# Check a folder and write an HTML visual preview + JSON report
figproof check figures/ --journal science --html proof_report.html --json audit.json

# Fail with exit code 1 on warnings too
figproof check figures/ --journal cell --strict
```

### Export a submission-ready copy (`prep`)
Writes a new 8-bit sRGB LZW-compressed TIFF or PNG without touching your original file (refuses to overwrite the source path, even through a symlink).

- Rasterizes vector PDF or EPS files at 300 to 600 DPI, clamped to both journal width and max page height.
- Flattens alpha transparency, converts CMYK and 12-bit/16-bit/32-bit float microscopy TIFFs to 8-bit sRGB, and optionally trims outer borders (`--trim`).
- Refuses to fake-upscale blurry low-DPI rasters unless you pass `--allow-upscale`.

```bash
figproof prep figure1.pdf -o submission/figure1_plos.tif --journal plos --dpi 300 --trim
```

### Export vision simulations (`simulate`)
```bash
figproof simulate figure1.pdf -o previews/
```

### List or customize journal profiles (`profiles`)
```bash
figproof profiles
figproof check figure1.pdf --profile my_journal.yaml
```

Example `my_journal.yaml`:
```yaml
name: myjournal
display_name: Journal of Example Neuroscience
publisher: Example Society
columns:
  single_mm: 85.0
  double_mm: 175.0
  max_height_mm: 230.0
min_dpi_photo: 300
min_font_pt: 6.0
max_font_pt: 10.0
min_stroke_pt: 0.25
preferred_fonts: [Arial, Helvetica]
```

### Python API
```python
from figproof import audit_figure, prepare_figure

report = audit_figure("figure1.pdf", journal="nature", column="single")
print(report.status, report.fail_count, report.warn_count)

result = prepare_figure("figure1.pdf", "submission/fig1.tif", journal="plos", dpi=300, trim_margins=True)
```

## Known Limits

These are the limits I ran into during testing:

- **Raster text (`TYP-001`):** Font size can only be read from vector text in PDF, EPS, and SVG files. For PNG, TIFF, JPEG, or outlined vector text, `figproof` reports `TYP-001 INFO (Not inspectable)`.
- **Dense multi-panel raster figures:** `figproof` checks whether two colors appear near each other before failing `ACC-001`, but colors right across a shared panel border in a flat image can still be compared together. Full panel-box segmentation is not implemented.
- **Small or skewed rainbow insets:** A skewed `jet` heatmap whose red pixels sit only inside a narrow colorbar, or a small rainbow inset next to muted panels, can sometimes pass `ACC-003`.
- **3-channel RGB fluorescence overlap:** Additive blending of red, green, and blue channels on black creates yellow, cyan, and magenta gradients that can trigger `ACC-003` alongside red-green overlap.
- **EPS files:** Reading or converting `.eps` requires [Ghostscript](https://www.ghostscript.com/) (`gs`) installed on your system (`brew install ghostscript` or `apt install ghostscript`). All other formats need no external binaries.
- **Journal rules change:** Built-in profiles reflect published guidelines at the time of writing. Check your journal's current instructions and override anything with `--profile`.

## Demo

Generate three sample figures (one compliant Nature PDF, one low-DPI red-green PNG, and one `jet` heatmap) and run a local HTML proof report:

```bash
uv run python examples/generate_demo_figures.py
uv run figproof check examples/demo_figures --journal nature --column single --html examples/demo_proof_report.html
```

Open `examples/demo_proof_report.html` in a browser to see the normal, colorblind, and grayscale views side-by-side.

## References

1. **Machado, G. M., Oliveira, M. M., & Fernandes, L. A. F. (2009).** *A Physiologically-based Model for Simulation of Color Vision Deficiency.* IEEE Transactions on Visualization and Computer Graphics, 15(6), 1291-1298. [10.1109/TVCG.2009.113](https://doi.org/10.1109/TVCG.2009.113)
   Derives linear-RGB $3\times 3$ matrices from retinal cone-response data to simulate protanopia, deuteranopia, and tritanopia. Used in `src/figproof/color.py`.

2. **Sharma, G., Wu, W., & Dalal, E. N. (2005).** *The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations.* Color Research & Application, 30(1), 21-30. [10.1002/col.20070](https://doi.org/10.1002/col.20070)
   Defines the CIEDE2000 ($\Delta E_{00}$) color-difference formula and reference test pairs. `tests/test_color.py` checks our implementation against Table I to `< 1e-4`.

3. **Crameri, F., Shephard, G. E., & Heron, P. J. (2020).** *The misuse of colour in science communication.* Nature Communications, 11, 5444. [10.1038/s41467-020-19160-7](https://doi.org/10.1038/s41467-020-19160-7)
   Shows how rainbow colormaps like `jet` create false visual boundaries through lightness reversals and fail for colorblind readers. Basis for `ACC-003`.

4. **Jambor, H., Antonietti, A., Alicea, B., Audisio, T. L., Auer, S., Bhardwaj, V., et al. (2021).** *Creating clear and informative image-based figures for scientific publications.* PLOS Biology, 19(3), e3001161. [10.1371/journal.pbio.3001161](https://doi.org/10.1371/journal.pbio.3001161)
   Audited 580 published papers in physiology, cell biology, and plant sciences and found 2% to 16% met all basic visual clarity and color-accessibility criteria.

5. **Angerbauer, K., Rodrigues, N., Cutura, R., Öney, Ş., Pathmanathan, N., Morariu, C., Weiskopf, D., & Sedlmair, M. (2022).** *Accessibility for Color Vision Deficiencies: Challenges and Findings of a Large Scale Study on Paper Figures.* Proceedings of the 2022 CHI Conference on Human Factors in Computing Systems (CHI '22). [10.1145/3491102.3502133](https://doi.org/10.1145/3491102.3502133)
   Large-scale study of published scientific figures finding that roughly 40% still pose accessibility barriers for colorblind readers.

## License

GNU AGPLv3 ([LICENSE](LICENSE))
