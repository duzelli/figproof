"""Physiologically based color vision deficiency simulation and CIE perceptual color math.

References
----------
- Machado, G. M., Oliveira, M. M., & Fernandes, L. A. F. (2009).
  A Physiologically-based Model for Simulation of Color Vision Deficiency.
  IEEE Transactions on Visualization and Computer Graphics, 15(6), 1291-1298.
- Sharma, G., Wu, W., & Dalal, E. N. (2005).
  The CIEDE2000 color-difference formula: Implementation notes, supplementary
  test data, and mathematical observations. Color Research & Application, 30(1), 21-30.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from figproof.models import CVDType

# Machado et al. (2009) full-severity (s = 1.0) dichromacy matrices in linear sRGB.
_MACHADO_FULL_MATRICES: dict[CVDType, NDArray[np.float64]] = {
    CVDType.PROTAN: np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=np.float64,
    ),
    CVDType.DEUTAN: np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=np.float64,
    ),
    CVDType.TRITAN: np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
        dtype=np.float64,
    ),
}

# IEC 61966-2-1 linear sRGB to CIE XYZ (D65 2-degree observer).
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)

# CIE D65 reference white point.
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# ITU-R BT.709 relative luminance weights for linear RGB.
_BT709_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def srgb_to_linear(rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert gamma-encoded sRGB values in [0, 1] to physically linear RGB."""
    clipped = np.clip(rgb, 0.0, 1.0)
    return np.where(clipped <= 0.04045, clipped / 12.92, ((clipped + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear_rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert physically linear RGB values in [0, 1] to gamma-encoded sRGB."""
    clipped = np.clip(linear_rgb, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        12.92 * clipped,
        1.055 * (clipped ** (1.0 / 2.4)) - 0.055,
    )


def machado_matrix(cvd_type: CVDType, severity: float = 1.0) -> NDArray[np.float64]:
    """Return the 3x3 linear-RGB Machado (2009) matrix for a given CVD type and severity."""
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f"Severity must be in [0.0, 1.0], got {severity}")
    if cvd_type == CVDType.GRAYSCALE:
        gray_mat = np.tile(_BT709_WEIGHTS, (3, 1))
        return (1.0 - severity) * np.eye(3, dtype=np.float64) + severity * gray_mat
    base = _MACHADO_FULL_MATRICES[cvd_type]
    return (1.0 - severity) * np.eye(3, dtype=np.float64) + severity * base


def simulate_cvd_float(
    rgb_float: NDArray[np.float64],
    cvd_type: CVDType,
    severity: float = 1.0,
) -> NDArray[np.float64]:
    """Simulate CVD or grayscale print appearance on sRGB float array (..., 3) in [0, 1]."""
    linear = srgb_to_linear(rgb_float)
    matrix = machado_matrix(cvd_type, severity=severity)
    transformed = np.einsum("...j,ij->...i", linear, matrix)
    return linear_to_srgb(np.clip(transformed, 0.0, 1.0))


def simulate_cvd_uint8(
    rgb_uint8: NDArray[np.uint8],
    cvd_type: CVDType,
    severity: float = 1.0,
) -> NDArray[np.uint8]:
    """Simulate CVD or grayscale print appearance on uint8 sRGB array (..., 3)."""
    rgb_float = rgb_uint8.astype(np.float64) / 255.0
    sim_float = simulate_cvd_float(rgb_float, cvd_type=cvd_type, severity=severity)
    return np.rint(np.clip(sim_float * 255.0, 0.0, 255.0)).astype(np.uint8)


def srgb_to_lab(rgb_float: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert sRGB float array (..., 3) in [0, 1] to CIE 1976 L*a*b* (D65)."""
    linear = srgb_to_linear(rgb_float)
    xyz = np.einsum("...j,ij->...i", linear, _SRGB_TO_XYZ)
    xyz_norm = xyz / _D65_WHITE

    epsilon = 216.0 / 24389.0  # (6/29)^3
    kappa = 24389.0 / 27.0

    f_xyz = np.where(xyz_norm > epsilon, np.cbrt(xyz_norm), (kappa * xyz_norm + 16.0) / 116.0)
    fx, fy, fz = f_xyz[..., 0], f_xyz[..., 1], f_xyz[..., 2]

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1)


def rgb_uint8_to_lab(rgb_uint8: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Convert uint8 sRGB array (..., 3) to CIE 1976 L*a*b*."""
    return srgb_to_lab(rgb_uint8.astype(np.float64) / 255.0)


def ciede2000(
    lab1: NDArray[np.float64],
    lab2: NDArray[np.float64],
    *,
    k_l: float = 1.0,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> NDArray[np.float64]:
    """Compute exact CIEDE2000 perceptual color difference ΔE00 (Sharma et al. 2005).

    Supports broadcasting over arbitrary leading dimensions with last axis = 3 (L*, a*, b*).
    """
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)

    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1_p = (1.0 + g) * a1
    a2_p = (1.0 + g) * a2

    c1_p = np.hypot(a1_p, b1)
    c2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0
    h1_p = np.where((a1_p == 0.0) & (b1 == 0.0), 0.0, h1_p)
    h2_p = np.where((a2_p == 0.0) & (b2 == 0.0), 0.0, h2_p)

    delta_l_p = l2 - l1
    delta_c_p = c2_p - c1_p

    c_prod = c1_p * c2_p
    h_diff = h2_p - h1_p
    delta_h_p = np.where(
        c_prod == 0.0,
        0.0,
        np.where(
            np.abs(h_diff) <= 180.0,
            h_diff,
            np.where(h_diff > 180.0, h_diff - 360.0, h_diff + 360.0),
        ),
    )
    delta_big_h_p = 2.0 * np.sqrt(c_prod) * np.sin(np.radians(0.5 * delta_h_p))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1_p + c2_p)

    h_sum = h1_p + h2_p
    h_abs_diff = np.abs(h1_p - h2_p)
    h_bar_p = np.where(
        c_prod == 0.0,
        h_sum,
        np.where(
            h_abs_diff <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    delta_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))

    l_minus_50_sq = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_minus_50_sq) / np.sqrt(20.0 + l_minus_50_sq)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -np.sin(np.radians(2.0 * delta_theta)) * r_c

    term_l = delta_l_p / (k_l * s_l)
    term_c = delta_c_p / (k_c * s_c)
    term_h = delta_big_h_p / (k_h * s_h)

    return np.asarray(
        np.sqrt(np.maximum(0.0, term_l**2 + term_c**2 + term_h**2 + r_t * term_c * term_h)),
        dtype=np.float64,
    )


def relative_luminance(rgb_float: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute WCAG 2.1 / ITU-R BT.709 relative luminance in [0, 1]."""
    linear = srgb_to_linear(rgb_float)
    return np.asarray(np.einsum("...j,j->...", linear, _BT709_WEIGHTS), dtype=np.float64)


def contrast_ratio(rgb_a: tuple[int, int, int], rgb_b: tuple[int, int, int]) -> float:
    """Compute WCAG 2.1 luminance contrast ratio between two sRGB colors (range [1, 21])."""
    la = float(relative_luminance(np.array(rgb_a, dtype=np.float64) / 255.0))
    lb = float(relative_luminance(np.array(rgb_b, dtype=np.float64) / 255.0))
    lighter, darker = max(la, lb), min(la, lb)
    return (lighter + 0.05) / (darker + 0.05)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """Format an integer (R, G, B) tuple as uppercase #RRGGBB."""
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
