"""Mathematical ground-truth tests for color vision simulation and CIEDE2000."""

from __future__ import annotations

import numpy as np
import pytest

from figproof.color import (
    ciede2000,
    contrast_ratio,
    linear_to_srgb,
    machado_matrix,
    rgb_to_hex,
    rgb_uint8_to_lab,
    simulate_cvd_float,
    simulate_cvd_uint8,
    srgb_to_lab,
    srgb_to_linear,
)
from figproof.models import CVDType

# Canonical Sharma, Wu, & Dalal (2005) Table I test pairs: (Lab1, Lab2, expected ΔE00).
# Covers high chroma, hue wraparound near 0/360, near-neutral chroma G term,
# zero chroma (C1'*C2' == 0), and the blue rotation term R_T near 275°.
SHARMA_2005_PAIRS: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),  # Pair 1 (blue R_T)
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),  # Pair 2
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),  # Pair 3
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),  # Pair 4
    ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),  # Pair 5
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),  # Pair 7 (zero chroma)
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),  # Pair 10 (near-neutral)
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),  # Pair 17 (large ΔE)
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),  # Pair 18
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),  # Pair 23
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),  # Pair 24
]


@pytest.mark.parametrize(("lab1", "lab2", "expected"), SHARMA_2005_PAIRS)
def test_ciede2000_sharma_2005_reference(
    lab1: tuple[float, float, float],
    lab2: tuple[float, float, float],
    expected: float,
) -> None:
    actual = float(ciede2000(np.array(lab1), np.array(lab2)))
    assert actual == pytest.approx(expected, abs=1e-4)
    # Symmetry check: ΔE00(A, B) == ΔE00(B, A)
    reverse = float(ciede2000(np.array(lab2), np.array(lab1)))
    assert reverse == pytest.approx(actual, abs=1e-12)


def test_ciede2000_identical_and_hue_wraparound() -> None:
    lab = np.array([[50.0, 20.0, 1.0], [50.0, 20.0, -1.0]])
    assert float(ciede2000(lab[0], lab[0])) == 0.0
    # Angles just above 0° and just below 360° must have small ΔE00, not ~180° jump.
    d = float(ciede2000(lab[0], lab[1]))
    assert 0.5 < d < 3.0


def test_srgb_linear_roundtrip() -> None:
    values = np.linspace(0.0, 1.0, 256)
    recovered = linear_to_srgb(srgb_to_linear(values))
    np.testing.assert_allclose(recovered, values, atol=1e-12)


def test_machado_matrices_preserve_white_and_neutral_grays() -> None:
    grays = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])
    for cvd in CVDType:
        mat = machado_matrix(cvd, severity=1.0)
        # Every row of a physically valid dichromacy matrix sums to 1 (D65 white preserved).
        np.testing.assert_allclose(mat.sum(axis=1), np.ones(3), atol=1e-5)
        sim = simulate_cvd_float(grays, cvd)
        np.testing.assert_allclose(sim, grays, atol=1e-4)

    with pytest.raises(ValueError, match="Severity"):
        machado_matrix(CVDType.DEUTAN, severity=1.5)


def test_red_green_collapses_under_deuteranopia_but_okabe_ito_stays_distinct() -> None:
    # Classic bad pair: Matplotlib tab:red (#D62728) vs tab:green (#2CA02C)
    red = np.array([214, 39, 40], dtype=np.uint8)
    green = np.array([44, 160, 44], dtype=np.uint8)
    de_normal = float(ciede2000(rgb_uint8_to_lab(red), rgb_uint8_to_lab(green)))
    de_deutan = float(
        ciede2000(
            rgb_uint8_to_lab(simulate_cvd_uint8(red, CVDType.DEUTAN)),
            rgb_uint8_to_lab(simulate_cvd_uint8(green, CVDType.DEUTAN)),
        )
    )
    assert de_normal > 50.0
    assert de_deutan < 12.0  # Dramatic collapse!

    # Okabe-Ito colorblind-safe pair: orange (#E69F00) vs sky blue (#56B4E9)
    orange = np.array([230, 159, 0], dtype=np.uint8)
    sky = np.array([86, 180, 233], dtype=np.uint8)
    for cvd in (CVDType.PROTAN, CVDType.DEUTAN, CVDType.TRITAN):
        de_safe = float(
            ciede2000(
                rgb_uint8_to_lab(simulate_cvd_uint8(orange, cvd)),
                rgb_uint8_to_lab(simulate_cvd_uint8(sky, cvd)),
            )
        )
        assert de_safe > 25.0


def test_lab_white_black_and_contrast_ratio() -> None:
    white_lab = srgb_to_lab(np.array([1.0, 1.0, 1.0]))
    black_lab = srgb_to_lab(np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(white_lab, [100.0, 0.0, 0.0], atol=1e-2)
    np.testing.assert_allclose(black_lab, [0.0, 0.0, 0.0], atol=1e-2)

    assert contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0, rel=1e-4)
    assert contrast_ratio((128, 128, 128), (128, 128, 128)) == pytest.approx(1.0, rel=1e-6)
    assert rgb_to_hex((214, 39, 40)) == "#D62728"
