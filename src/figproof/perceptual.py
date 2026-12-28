"""Perceptual accessibility: palette extraction, CVD collisions, and localized rainbow detection.

References
----------
- Crameri, F., Shephard, G. E., & Heron, P. J. (2020).
  The misuse of colour in science communication. Nature Communications, 11, 5444.
- Machado, G. M., Oliveira, M. M., & Fernandes, L. A. F. (2009).
  IEEE Transactions on Visualization and Computer Graphics, 15(6), 1291-1298.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from figproof.color import (
    ciede2000,
    contrast_ratio,
    relative_luminance,
    rgb_to_hex,
    rgb_uint8_to_lab,
    simulate_cvd_uint8,
)
from figproof.models import (
    ColorCollision,
    CVDType,
    PaletteColor,
    PerceptualSummary,
    RainbowAnalysis,
    Severity,
)

# Perceptual thresholds (CIEDE2000 units)
MIN_NORMAL_DISTINCTION_DE = 24.0
MIN_CONTINUOUS_DISTINCTION_DE = 42.0
CVD_FAIL_DE = 11.0
CVD_WARN_DE = 15.0
TRITAN_WARN_DE = 8.5
GRAYSCALE_WARN_DE = 8.5
MERGE_CLUSTER_DE = 18.0
MIN_CHROMA_FOR_DATA = 20.0
MIN_LIGHTNESS_FOR_DATA = 16.0


def _dense_sample(rgb: NDArray[np.uint8], max_short_side: int = 800) -> NDArray[np.uint8]:
    """Subsample using small integer stride (<= 3 on typical figures) to preserve thin lines."""
    h, w = rgb.shape[:2]
    short_side = min(h, w)
    step = max(1, min(3, short_side // max_short_side))
    if max(h // step, w // step) > 1600:
        step = max(step, max(h, w) // 1600)
    return rgb[::step, ::step, :3]


def estimate_background_rgb(rgb: NDArray[np.uint8]) -> tuple[int, int, int]:
    """Estimate canvas background RGB via the dominant achromatic (low-chroma) gray mode.

    Avoids border contamination from full-bleed microscopy panels or decorative frames.
    """
    sampled = _dense_sample(rgb, max_short_side=320)
    flat = sampled.reshape(-1, 3)
    if flat.shape[0] == 0:
        return (255, 255, 255)

    spread = flat.max(axis=1).astype(np.int16) - flat.min(axis=1).astype(np.int16)
    achromatic = flat[spread <= 18]

    if achromatic.shape[0] < max(20, int(0.02 * flat.shape[0])):
        # Fallback to border median if the figure has virtually no neutral pixels.
        h, w = sampled.shape[:2]
        b = min(2, h, w)
        border = np.concatenate(
            [
                sampled[:b, :, :].reshape(-1, 3),
                sampled[-b:, :, :].reshape(-1, 3),
                sampled[:, :b, :].reshape(-1, 3),
                sampled[:, -b:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        med = np.median(border, axis=0)
        return (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))

    # Quantize achromatic pixels into 6-bit luminance buckets to find the dominant canvas tone.
    gray = np.mean(achromatic, axis=1)
    buckets = np.clip((gray / 4.0).astype(np.int32), 0, 63)
    counts = np.bincount(buckets, minlength=64)

    # Prefer pure white (>= 244) or pure black (<= 16) when strongly present (>= 12% of image).
    white_cnt = int(counts[61:].sum())
    black_cnt = int(counts[:5].sum())
    total_px = flat.shape[0]
    if white_cnt >= 0.12 * total_px and white_cnt >= black_cnt:
        return (255, 255, 255)
    if black_cnt >= 0.12 * total_px and black_cnt > white_cnt:
        return (0, 0, 0)

    best_bucket = int(np.argmax(counts))
    chosen = achromatic[buckets == best_bucket]
    med = np.median(chosen, axis=0)
    return (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))


def _detect_continuous_tone(sampled: NDArray[np.uint8]) -> bool:
    """Distinguish continuous-gradient heatmaps/microscopy/photos from flat categorical charts."""
    h, w = sampled.shape[:2]
    if h < 4 or w < 4:
        return False

    arr = sampled.astype(np.int16)
    spread = arr.max(axis=2) - arr.min(axis=2)
    chrom = (spread >= 24) & (arr.max(axis=2) >= 40)
    chrom_count = int(chrom.sum())
    if chrom_count < 200:
        return False

    # Measure neighbor RGB jumps among pairs of adjacent chromatic pixels.
    dh = np.max(np.abs(arr[:, 1:, :] - arr[:, :-1, :]), axis=2)
    dv = np.max(np.abs(arr[1:, :, :] - arr[:-1, :, :]), axis=2)
    ch_h = chrom[:, 1:] & chrom[:, :-1]
    ch_v = chrom[1:, :] & chrom[:-1, :]

    pair_diffs = np.concatenate([dh[ch_h], dv[ch_v]])
    if pair_diffs.size < 100:
        return False

    smooth_frac = float(np.mean((pair_diffs >= 2) & (pair_diffs <= 30)))

    # Count distinct 5-bit chromatic bins among non-edge chromatic pixels.
    flat_c = sampled[chrom]
    quant = (flat_c >> 3).astype(np.int32)
    keys = (quant[:, 0] << 10) | (quant[:, 1] << 5) | quant[:, 2]
    _, counts = np.unique(keys, return_counts=True)
    significant_bins = int(np.sum(counts >= max(3, int(0.001 * chrom_count))))

    return smooth_frac >= 0.30 and significant_bins >= 35


def extract_dominant_palette(
    rgb: NDArray[np.uint8],
    *,
    background_rgb: tuple[int, int, int] | None = None,
    max_colors: int = 8,
) -> tuple[PaletteColor, ...]:
    """Extract distinct chromatic data colors using hue-stratified, AA-resistant clustering.

    Filters near-black shadow/camera noise (L* < 16) and anti-aliasing fringes while preserving
    sparse vivid channels (such as red GFAP/NeuN cells inside a green-dominant confocal image).
    """
    sampled = _dense_sample(rgb)
    bg = background_rgb if background_rgb is not None else estimate_background_rgb(sampled)

    h, w = sampled.shape[:2]
    total_pixels = h * w
    if total_pixels == 0:
        return ()

    arr16 = sampled.astype(np.int16)
    max_ch = arr16.max(axis=2)
    min_ch = arr16.min(axis=2)
    spread = max_ch - min_ch

    # Reject near-neutral gray and dark shadow/camera noise early.
    chrom_mask = (spread >= 26) & (max_ch >= 45)
    if not np.any(chrom_mask):
        return ()

    # Estimate local RGB gradient to separate clean interiors from anti-aliasing halos.
    grad = np.zeros((h, w), dtype=np.int16)
    if h >= 3 and w >= 3:
        dx = np.max(np.abs(arr16[:, 1:, :] - arr16[:, :-1, :]), axis=2)
        dy = np.max(np.abs(arr16[1:, :, :] - arr16[:-1, :, :]), axis=2)
        grad[:, 1:] = np.maximum(grad[:, 1:], dx)
        grad[:, :-1] = np.maximum(grad[:, :-1], dx)
        grad[1:, :] = np.maximum(grad[1:, :], dy)
        grad[:-1, :] = np.maximum(grad[:-1, :], dy)

    # Keep interior chromatic pixels PLUS very vivid thin-line/scatter pixels (spread >= 85).
    clean_mask = chrom_mask & ((grad <= 38) | (spread >= 85))
    use_mask = clean_mask if int(clean_mask.sum()) >= 30 else chrom_mask

    flat = sampled[use_mask]
    total_chromatic = flat.shape[0]
    if total_chromatic == 0:
        return ()

    # Quantize into 5-bit/channel bins and compute exact bin centroids.
    quant = (flat >> 3).astype(np.int32)
    keys = (quant[:, 0] << 10) | (quant[:, 1] << 5) | quant[:, 2]
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)

    sum_r = np.bincount(inverse, weights=flat[:, 0].astype(np.float64))
    sum_g = np.bincount(inverse, weights=flat[:, 1].astype(np.float64))
    sum_b = np.bincount(inverse, weights=flat[:, 2].astype(np.float64))
    mean_rgb = np.rint(np.stack([sum_r / counts, sum_g / counts, sum_b / counts], axis=-1)).astype(
        np.uint8
    )

    bin_lab = rgb_uint8_to_lab(mean_rgb)
    chroma = np.hypot(bin_lab[:, 1], bin_lab[:, 2])
    bg_lab = rgb_uint8_to_lab(np.array(bg, dtype=np.uint8))
    de_bg = ciede2000(bin_lab, bg_lab)

    valid = (
        (bin_lab[:, 0] >= MIN_LIGHTNESS_FOR_DATA)
        & (chroma >= MIN_CHROMA_FOR_DATA)
        & (de_bg >= 15.0)
    )
    if not np.any(valid):
        return ()

    cand_rgb = mean_rgb[valid]
    cand_lab = bin_lab[valid]
    cand_chroma = chroma[valid]
    cand_counts = counts[valid]
    valid_chromatic_total = int(cand_counts.sum())
    if valid_chromatic_total == 0:
        return ()

    # Hue-stratified selection (12 sectors x 30 deg) prevents one huge channel (e.g., 55% GFP)
    # from filling all slots and erasing a sparser opposing channel (e.g., 2% bright RFP).
    hues = np.degrees(np.arctan2(cand_lab[:, 2], cand_lab[:, 1])) % 360.0
    sectors = np.clip((hues / 30.0).astype(np.int32), 0, 11)

    sector_reps: list[tuple[NDArray[np.uint8], NDArray[np.float64], int, float]] = []
    for sec in range(12):
        idx = np.where(sectors == sec)[0]
        if idx.size == 0:
            continue
        sec_counts = cand_counts[idx]
        sec_total = int(sec_counts.sum())
        chrom_share = sec_total / valid_chromatic_total
        tot_share = sec_total / total_pixels
        # Keep any distinct hue sector with >= 0.4% of chromatic pixels & >= 0.015% of image.
        if chrom_share < 0.004 or tot_share < 0.00015:
            continue
        # Within the sector, pick the vivid high-support mode (beats washed-out AA fringes).
        scores = sec_counts.astype(np.float64) * ((cand_chroma[idx] / 40.0) ** 1.5)
        best_local = idx[int(np.argmax(scores))]
        sector_reps.append(
            (cand_rgb[best_local], cand_lab[best_local], sec_total, float(cand_chroma[best_local]))
        )

    # Sort strongest sectors first, then greedily merge adjacent-sector near-duplicates.
    sector_reps.sort(key=lambda item: item[2], reverse=True)
    merged_rgb: list[NDArray[np.uint8]] = []
    merged_lab: list[NDArray[np.float64]] = []
    merged_cnt: list[int] = []

    for rgb_val, lab_val, cnt, _ in sector_reps:
        combined = False
        for i, rep_lab in enumerate(merged_lab):
            if float(ciede2000(lab_val, rep_lab)) < MERGE_CLUSTER_DE:
                merged_cnt[i] += cnt
                combined = True
                break
        if not combined:
            merged_rgb.append(rgb_val)
            merged_lab.append(lab_val)
            merged_cnt.append(cnt)

    ranked = sorted(
        zip(merged_rgb, merged_lab, merged_cnt, strict=True),
        key=lambda item: item[2],
        reverse=True,
    )

    # Filter anti-aliasing fringe halos that lie collinearly on the RGB segment between a
    # stronger, more saturated parent ink color and the canvas background (e.g., #7F7FFF
    # between #0000FF blue lines and #FFFFFF white paper).
    bg_vec = np.array(bg, dtype=np.float64)
    filtered_ranked: list[tuple[NDArray[np.uint8], NDArray[np.float64], int]] = []
    for rgb_val, lab_val, cnt in ranked:
        c_vec = rgb_val.astype(np.float64)
        c_chroma = float(np.hypot(lab_val[1], lab_val[2]))
        is_aa_halo = False
        for p_rgb, p_lab, p_cnt in ranked:
            if p_cnt <= cnt:
                continue
            p_chroma = float(np.hypot(p_lab[1], p_lab[2]))
            if p_chroma <= c_chroma * 1.15:
                continue
            seg = p_rgb.astype(np.float64) - bg_vec
            seg_len_sq = float(np.dot(seg, seg))
            if seg_len_sq < 400.0:
                continue
            t = float(np.dot(c_vec - bg_vec, seg) / seg_len_sq)
            if 0.12 <= t <= 0.88:
                proj = bg_vec + t * seg
                perp_dist = float(np.linalg.norm(c_vec - proj))
                if perp_dist <= 16.0:
                    is_aa_halo = True
                    break
        if not is_aa_halo:
            filtered_ranked.append((rgb_val, lab_val, cnt))

    palette: list[PaletteColor] = []
    for rgb_val, lab_val, cnt in filtered_ranked[:max_colors]:
        rgb_tuple = (int(rgb_val[0]), int(rgb_val[1]), int(rgb_val[2]))
        palette.append(
            PaletteColor(
                rgb=rgb_tuple,
                hex=rgb_to_hex(rgb_tuple),
                pixel_share=round(min(1.0, cnt / valid_chromatic_total), 4),
                lab=(
                    round(float(lab_val[0]), 2),
                    round(float(lab_val[1]), 2),
                    round(float(lab_val[2]), 2),
                ),
            )
        )
    return tuple(palette)


def palette_from_rgb_list(
    colors: tuple[tuple[int, int, int], ...],
    *,
    background_rgb: tuple[int, int, int] = (255, 255, 255),
) -> tuple[PaletteColor, ...]:
    """Build a deduplicated chromatic PaletteColor tuple directly from vector RGB colors."""
    if not colors:
        return ()
    arr = np.array(colors, dtype=np.uint8)
    labs = rgb_uint8_to_lab(arr)
    bg_lab = rgb_uint8_to_lab(np.array(background_rgb, dtype=np.uint8))
    chroma = np.hypot(labs[:, 1], labs[:, 2])
    de_bg = ciede2000(labs, bg_lab)

    kept_rgb: list[tuple[int, int, int]] = []
    kept_lab: list[NDArray[np.float64]] = []
    for idx in range(len(colors)):
        if (
            float(labs[idx, 0]) < MIN_LIGHTNESS_FOR_DATA
            or float(chroma[idx]) < MIN_CHROMA_FOR_DATA
            or float(de_bg[idx]) < 15.0
        ):
            continue
        if any(float(ciede2000(labs[idx], prev)) < MERGE_CLUSTER_DE for prev in kept_lab):
            continue
        kept_rgb.append(colors[idx])
        kept_lab.append(labs[idx])

    if not kept_rgb:
        return ()
    share = round(1.0 / len(kept_rgb), 4)
    return tuple(
        PaletteColor(
            rgb=c,
            hex=rgb_to_hex(c),
            pixel_share=share,
            lab=(round(float(lab[0]), 2), round(float(lab[1]), 2), round(float(lab[2]), 2)),
        )
        for c, lab in zip(kept_rgb, kept_lab, strict=True)
    )


def _compute_spatial_cooccurrence(
    rgb: NDArray[np.uint8] | None,
    palette: tuple[PaletteColor, ...],
) -> tuple[dict[tuple[int, int], bool], dict[tuple[int, int], bool]]:
    """Return (cooccurs, dark_local) maps over palette index pairs (i, j).

    Uses a 4x4 grid with 1-cell adjacency (~35% figure span) so colors that only exist in
    separate panels of a multi-panel figure are downgraded to WARN rather than hard FAIL,
    while dark-panel fluorescence microscopy pairs are identified cleanly.
    """
    n = len(palette)
    if rgb is None or rgb.size == 0 or n < 2:
        all_true = {(i, j): True for i in range(n) for j in range(i + 1, n)}
        all_false = {(i, j): False for i in range(n) for j in range(i + 1, n)}
        return all_true, all_false

    step = max(1, max(rgb.shape[:2]) // 320)
    small = rgb[::step, ::step, :3].astype(np.int16)
    h, w = small.shape[:2]
    if h < 16 or w < 16:
        all_true = {(i, j): True for i in range(n) for j in range(i + 1, n)}
        all_false = {(i, j): False for i in range(n) for j in range(i + 1, n)}
        return all_true, all_false

    grid = 4
    presence = np.zeros((n, grid, grid), dtype=np.bool_)
    dark_cell = np.zeros((grid, grid), dtype=np.bool_)

    for gy in range(grid):
        y0, y1 = (gy * h) // grid, ((gy + 1) * h) // grid
        for gx in range(grid):
            x0, x1 = (gx * w) // grid, ((gx + 1) * w) // grid
            cell = small[y0:y1, x0:x1]
            cell_px = cell.shape[0] * cell.shape[1]
            if cell_px == 0:
                continue
            dark_cell[gy, gx] = float(np.mean(cell.max(axis=2) <= 22)) >= 0.15
            for idx, col in enumerate(palette):
                target = np.array(col.rgb, dtype=np.int16)
                dist = np.max(np.abs(cell - target), axis=2)
                if int(np.sum(dist <= 45)) >= max(3, int(0.001 * cell_px)):
                    presence[idx, gy, gx] = True

    cooccurs: dict[tuple[int, int], bool] = {}
    dark_local: dict[tuple[int, int], bool] = {}
    for i in range(n):
        for j in range(i + 1, n):
            shared = False
            shared_dark = False
            for gy in range(grid):
                for gx in range(grid):
                    if not presence[i, gy, gx]:
                        continue
                    ny0, ny1 = max(0, gy - 1), min(grid, gy + 2)
                    nx0, nx1 = max(0, gx - 1), min(grid, gx + 2)
                    if bool(np.any(presence[j, ny0:ny1, nx0:nx1])):
                        shared = True
                        if bool(np.any(dark_cell[ny0:ny1, nx0:nx1])):
                            shared_dark = True
            cooccurs[(i, j)] = shared
            dark_local[(i, j)] = shared_dark
    return cooccurs, dark_local


def detect_color_collisions(
    palette: tuple[PaletteColor, ...],
    *,
    severity: float = 1.0,
    is_continuous_tone: bool = False,
    rgb: NDArray[np.uint8] | None = None,
) -> tuple[ColorCollision, ...]:
    """Detect pairs of distinct data colors that collapse under CVD or grayscale print."""
    if len(palette) < 2:
        return ()

    rgb_arr = np.array([c.rgb for c in palette], dtype=np.uint8)
    lab_normal = rgb_uint8_to_lab(rgb_arr)
    chromas = np.hypot(lab_normal[:, 1], lab_normal[:, 2])
    hues = np.degrees(np.arctan2(lab_normal[:, 2], lab_normal[:, 1])) % 360.0
    cooccurs, dark_local = _compute_spatial_cooccurrence(rgb, palette)

    # Grayscale print simulation always runs at full severity=1.0 regardless of CVD severity!
    sim_labs: dict[CVDType, NDArray[np.float64]] = {
        cvd: rgb_uint8_to_lab(
            simulate_cvd_uint8(
                rgb_arr,
                cvd,
                severity=1.0 if cvd == CVDType.GRAYSCALE else severity,
            )
        )
        for cvd in CVDType
    }

    min_normal_de = (
        MIN_CONTINUOUS_DISTINCTION_DE if is_continuous_tone else MIN_NORMAL_DISTINCTION_DE
    )

    collisions: list[ColorCollision] = []
    n = len(palette)
    for i in range(n):
        for j in range(i + 1, n):
            # On continuous-tone images (heatmaps/photos), ignore muted natural tones
            # (like tree foliage vs stonework) so only vivid opposing data channels fail.
            if is_continuous_tone and (float(chromas[i]) < 34.0 or float(chromas[j]) < 34.0):
                continue

            de_norm = float(ciede2000(lab_normal[i], lab_normal[j]))
            if de_norm < min_normal_de:
                continue

            is_local = cooccurs.get((i, j), True)
            is_dark_pair = dark_local.get((i, j), False)

            for cvd in CVDType:
                de_sim = float(ciede2000(sim_labs[cvd][i], sim_labs[cvd][j]))
                ratio = de_sim / de_norm

                # In dark-background fluorescence microscopy, red & green channels ramp from
                # 0->peak independently, so comparing a dimmer red peak (L*=32) against a neon
                # green peak (L*=87) hides chromaticity collapse! Check equalized chromaticity
                # when vivid red & green channels co-occur in a dark panel.
                eff_de_sim = de_sim
                if (
                    cvd in (CVDType.PROTAN, CVDType.DEUTAN)
                    and is_local
                    and is_dark_pair
                    and float(chromas[i]) >= 45.0
                    and float(chromas[j]) >= 45.0
                ):
                    hi, hj = float(hues[i]), float(hues[j])
                    is_rg_pair = ((hi <= 45.0 or hi >= 335.0) and (100.0 <= hj <= 165.0)) or (
                        (hj <= 45.0 or hj >= 335.0) and (100.0 <= hi <= 165.0)
                    )
                    if is_rg_pair:
                        eq_a = np.array([60.0, sim_labs[cvd][i, 1], sim_labs[cvd][i, 2]])
                        eq_b = np.array([60.0, sim_labs[cvd][j, 1], sim_labs[cvd][j, 2]])
                        chroma_de = float(ciede2000(eq_a, eq_b))
                        if chroma_de < CVD_FAIL_DE:
                            eff_de_sim = min(eff_de_sim, chroma_de)
                            ratio = min(ratio, eff_de_sim / de_norm)

                sev: Severity | None = None
                if cvd in (CVDType.PROTAN, CVDType.DEUTAN):
                    if eff_de_sim < CVD_FAIL_DE and ratio < (0.35 if is_continuous_tone else 0.48):
                        sev = Severity.FAIL if is_local else Severity.WARN
                    elif not is_continuous_tone and eff_de_sim < CVD_WARN_DE and ratio < 0.45:
                        sev = Severity.WARN
                elif cvd == CVDType.TRITAN:
                    if (
                        not is_continuous_tone
                        and is_local
                        and de_norm >= 35.0
                        and eff_de_sim < TRITAN_WARN_DE
                        and ratio < 0.35
                    ):
                        sev = Severity.WARN
                elif (
                    cvd == CVDType.GRAYSCALE
                    and is_local
                    and de_norm >= 35.0
                    and eff_de_sim < GRAYSCALE_WARN_DE
                    and ratio < 0.30
                ):
                    sev = Severity.WARN

                if sev is not None:
                    collisions.append(
                        ColorCollision(
                            color_a_hex=palette[i].hex,
                            color_b_hex=palette[j].hex,
                            color_a_rgb=palette[i].rgb,
                            color_b_rgb=palette[j].rgb,
                            cvd_type=cvd,
                            delta_e_normal=round(de_norm, 2),
                            delta_e_simulated=round(eff_de_sim, 2),
                            severity=sev,
                        )
                    )

    collisions.sort(key=lambda c: (0 if c.severity == Severity.FAIL else 1, c.delta_e_simulated))
    return tuple(collisions)


def _analyze_rainbow_region(
    region_rgb: NDArray[np.uint8],
    *,
    min_chrom_fraction: float = 0.04,
) -> tuple[bool, float, float, float, float]:
    """Evaluate a single image or local tile for a smooth continuous rainbow/jet colormap.

    Returns (detected, hue_coverage_deg, median_chroma, reversal_score, chrom_fraction).
    Requires spatial hue-stepping continuity so discrete multi-panel categorical palettes
    and random RGB noise are rejected while skewed heatmaps and small rainbow insets are caught.
    """
    h, w = region_rgb.shape[:2]
    total_pixels = h * w
    if h < 12 or w < 12 or total_pixels == 0:
        return False, 0.0, 0.0, 0.0, 0.0

    lab = rgb_uint8_to_lab(region_rgb)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    chrom_mask = (chroma >= 28.0) & (lab[:, :, 0] >= 15.0)
    chrom_count = int(chrom_mask.sum())
    chrom_frac = chrom_count / total_pixels

    if chrom_count < 80 or chrom_frac < min_chrom_fraction:
        med_c = float(np.median(chroma[chrom_mask])) if chrom_count else 0.0
        return False, 0.0, med_c, 0.0, chrom_frac

    hues = np.degrees(np.arctan2(lab[:, :, 2], lab[:, :, 1])) % 360.0
    n_bins = 18  # 20-degree sectors
    bins = np.clip((hues / 20.0).astype(np.int32), 0, n_bins - 1)

    chrom_bins = bins[chrom_mask]
    bin_counts = np.bincount(chrom_bins, minlength=n_bins)
    min_bin_px = max(6, int(0.005 * chrom_count))
    occupied = bin_counts >= min_bin_px
    occupied_count = int(occupied.sum())
    hue_cov = occupied_count * 20.0

    chrom_c = chroma[chrom_mask]
    median_chroma = float(np.median(chrom_c))

    # Measure spatial spectral continuity across adjacent chromatic pixel pairs.
    def _pair_stats(
        m1: NDArray[np.bool_],
        m2: NDArray[np.bool_],
        h1: NDArray[np.float64],
        h2: NDArray[np.float64],
        l1: NDArray[np.float64],
        l2: NDArray[np.float64],
        b1: NDArray[np.int32],
    ) -> tuple[int, int, NDArray[np.int32]]:
        both = m1 & m2
        if not np.any(both):
            return 0, 0, np.empty(0, dtype=np.int32)
        raw_dh = np.abs(h1[both] - h2[both])
        dh = np.minimum(raw_dh, 360.0 - raw_dh)
        de_euclid = np.linalg.norm(l1[both] - l2[both], axis=-1)
        # Smooth hue stepping along a continuous colormap gradient:
        smooth = (dh >= 2.0) & (dh <= 38.0) & (de_euclid <= 28.0)
        # Chaotic jumps (random RGB noise or sharp categorical boundaries):
        chaotic = (dh > 45.0) & (de_euclid > 40.0)
        return int(smooth.sum()), int(chaotic.sum()), b1[both][smooth]

    sh, ch, sb_h = _pair_stats(
        chrom_mask[:, :-1],
        chrom_mask[:, 1:],
        hues[:, :-1],
        hues[:, 1:],
        lab[:, :-1],
        lab[:, 1:],
        bins[:, :-1],
    )
    sv, cv, sb_v = _pair_stats(
        chrom_mask[:-1, :],
        chrom_mask[1:, :],
        hues[:-1, :],
        hues[1:, :],
        lab[:-1, :],
        lab[1:, :],
        bins[:-1, :],
    )
    smooth_pairs = sh + sv
    chaotic_pairs = ch + cv
    smooth_ratio = smooth_pairs / max(1, smooth_pairs + chaotic_pairs)

    smooth_bins_all = np.concatenate([sb_h, sb_v])
    smooth_bin_counts = np.bincount(smooth_bins_all, minlength=n_bins)
    smooth_occ = smooth_bin_counts >= max(3, int(0.004 * max(1, smooth_pairs)))
    smooth_bin_count = int(smooth_occ.sum())

    # Rainbow triad must be traversed by SMOOTH spectral gradients, not disconnected panels!
    has_red_orange = bool(np.any(smooth_occ[0:3]) or smooth_occ[17])
    has_yellow_green = bool(np.any(smooth_occ[4:8]))
    has_cyan_blue = bool(np.any(smooth_occ[9:14]))
    smooth_triad = has_red_orange and has_yellow_green and has_cyan_blue

    # Compute lightness reversal along occupied hue arc (blue -> cyan -> green -> yellow -> red).
    arc_order = [13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 17, 16, 15, 14]
    chrom_l = lab[:, :, 0][chrom_mask]
    arc_l = [float(np.mean(chrom_l[chrom_bins == b])) for b in arc_order if occupied[b]]
    if len(arc_l) >= 3:
        reversal = float(np.sum(np.abs(np.diff(arc_l))) - abs(arc_l[-1] - arc_l[0]))
    else:
        reversal = 0.0

    # Strict joint criteria for a true rainbow/jet spectrum:
    # - Smooth transitions across >= 8 hue sectors (>= 160 deg) spanning all 3 rainbow quadrants
    # - Smooth ratio >= 0.65 (rejects random RGB noise and sharp multi-panel edges)
    # - High chroma (>= 44) and strong non-monotonic lightness reversal (>= 32)
    detected = (
        smooth_pairs >= 40
        and smooth_bin_count >= 8
        and occupied_count >= 9
        and smooth_triad
        and smooth_ratio >= 0.65
        and median_chroma >= 44.0
        and reversal >= 32.0
    )
    return detected, hue_cov, median_chroma, reversal, chrom_frac


def detect_rainbow_colormap(rgb: NDArray[np.uint8]) -> RainbowAnalysis:
    """Detect rainbow / jet colormaps across both full image and localized panel/colorbar tiles."""
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return RainbowAnalysis(
            detected=False,
            hue_coverage_deg=0.0,
            median_chroma=0.0,
            lightness_reversal_score=0.0,
            chromatic_pixel_fraction=0.0,
            reason="Empty image.",
        )

    step = max(1, max(h, w) // 384)
    sampled = rgb[::step, ::step, :3]
    sh, sw = sampled.shape[:2]

    # 1. Whole-image check.
    det, hue_cov, med_c, rev, cfrac = _analyze_rainbow_region(sampled, min_chrom_fraction=0.04)
    best_stats = (det, hue_cov, med_c, rev, cfrac)

    if det:
        return RainbowAnalysis(
            detected=True,
            hue_coverage_deg=round(hue_cov, 1),
            median_chroma=round(med_c, 2),
            lightness_reversal_score=round(rev, 2),
            chromatic_pixel_fraction=round(cfrac, 4),
            reason=(
                f"Rainbow/jet-like spectrum detected: {hue_cov:.0f}° continuous hue sweep "
                f"(median C*={med_c:.1f}, lightness reversal={rev:.1f})."
            ),
        )

    # 2. Localized overlapping 3x3 panel scan + right/bottom colorbar strips (catches small
    # rainbow insets inside multi-panel biomedical figures and skewed-data colorbars!).
    regions: list[tuple[NDArray[np.uint8], float]] = []
    if sh >= 90 and sw >= 90:
        tile_h = max(48, int(sh * 0.42))
        tile_w = max(48, int(sw * 0.42))
        y_starts = [0, max(0, (sh - tile_h) // 2), max(0, sh - tile_h)]
        x_starts = [0, max(0, (sw - tile_w) // 2), max(0, sw - tile_w)]
        for y0 in y_starts:
            for x0 in x_starts:
                regions.append((sampled[y0 : y0 + tile_h, x0 : x0 + tile_w], 0.10))
        # Narrow edge strips specifically catch vertical/horizontal rainbow colorbars.
        strip_w = max(20, int(sw * 0.16))
        strip_h = max(20, int(sh * 0.16))
        regions.append((sampled[:, sw - strip_w :], 0.05))
        regions.append((sampled[sh - strip_h :, :], 0.05))

    for tile, min_frac in regions:
        t_det, t_hue, t_mc, t_rev, t_cf = _analyze_rainbow_region(tile, min_chrom_fraction=min_frac)
        if t_det:
            return RainbowAnalysis(
                detected=True,
                hue_coverage_deg=round(t_hue, 1),
                median_chroma=round(t_mc, 2),
                lightness_reversal_score=round(t_rev, 2),
                chromatic_pixel_fraction=round(cfrac, 4),
                reason=(
                    f"Localized rainbow/jet panel or colorbar detected: {t_hue:.0f}° continuous "
                    f"hue sweep (median C*={t_mc:.1f}, lightness reversal={t_rev:.1f})."
                ),
            )

    _, hue_cov, med_c, rev, cfrac = best_stats
    return RainbowAnalysis(
        detected=False,
        hue_coverage_deg=round(hue_cov, 1),
        median_chroma=round(med_c, 2),
        lightness_reversal_score=round(rev, 2),
        chromatic_pixel_fraction=round(cfrac, 4),
        reason="No perceptually distorting rainbow/jet colormap detected.",
    )


def analyze_perceptual(
    rgb: NDArray[np.uint8] | None,
    *,
    vector_colors_rgb: tuple[tuple[int, int, int], ...] = (),
    severity: float = 1.0,
) -> PerceptualSummary:
    """Run full perceptual accessibility analysis on a rendered RGB image or vector palette."""
    if rgb is not None and rgb.size > 0:
        sampled = _dense_sample(rgb)
        bg = estimate_background_rgb(sampled)
        is_cont = _detect_continuous_tone(sampled)
        palette = extract_dominant_palette(rgb, background_rgb=bg)
        rainbow = detect_rainbow_colormap(rgb)
    else:
        bg = (255, 255, 255)
        is_cont = False
        palette = palette_from_rgb_list(vector_colors_rgb, background_rgb=bg)
        rainbow = None

    bg_lum = float(relative_luminance(np.array(bg, dtype=np.float64) / 255.0))
    is_dark = bg_lum < 0.2

    collisions = detect_color_collisions(
        palette,
        severity=severity,
        is_continuous_tone=is_cont,
        rgb=rgb,
    )
    min_contrast = round(min(contrast_ratio(c.rgb, bg) for c in palette), 2) if palette else None

    return PerceptualSummary(
        palette=palette,
        collisions=collisions,
        rainbow=rainbow,
        background_rgb=bg,
        is_dark_background=is_dark,
        is_continuous_tone=is_cont,
        min_ink_contrast_ratio=min_contrast,
    )
