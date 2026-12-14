"""Closed-form 1.5-bit correlation and its inversion.

The real-valued map is the bivariate normal expression

    g(rho, u) = 2 [Phi_2(-u, -u; rho) - Phi_2(-u, -u; -rho)],

where u = alpha / sigma is the threshold in units of the standard deviation
of the scalar Gaussian being quantized.  For a circular complex snapshot the
same g acts separately on the real and imaginary parts of the normalized
correlation.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

# Polynomial fitted in the paper, eq. (12), for unit-variance real Gaussians.
PAPER_F_COEFFS = (0.6341, -0.5959, 0.1980)

_STD_NORM = NormalDist()
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def norm_sf(x: float) -> float:
    """Standard normal survival function 1 - Phi(x)."""
    return 0.5 * math.erfc(float(x) / math.sqrt(2.0))


def norm_isf(p: float) -> float:
    """Inverse survival function Q^{-1}(p) for a standard normal."""
    p = float(p)
    if p <= 0.0:
        return math.inf
    if p >= 1.0:
        return -math.inf
    if p <= 0.5:
        return -_STD_NORM.inv_cdf(p)
    return _STD_NORM.inv_cdf(1.0 - p)


def paper_f(alpha: float) -> float:
    a0, a1, a2 = PAPER_F_COEFFS
    return a0 + a1 * alpha + a2 * alpha**2


def _bvn_lower_orthant(u: float, rho: float) -> float:
    """Phi_2(-u, -u; rho) = P(X <= -u, Y <= -u) for standard correlation rho."""
    u = float(u)
    if u < 0.0:
        raise ValueError("normalized threshold u must be non-negative")
    rho = float(np.clip(rho, -1.0, 1.0))
    if u == 0.0:
        return 0.25 + math.asin(rho) / (2.0 * math.pi)
    if rho >= 1.0 - 1e-12:
        return norm_cdf(-u)
    if rho <= -1.0 + 1e-12:
        # X = -Y, so {X <= -u} and {Y <= -u} are disjoint for u > 0.
        return 0.0
    if rho == 0.0:
        return norm_cdf(-u) ** 2
    half = 0.5 * math.asin(rho)
    thetas = half * (_GL_X + 1.0)
    denom = np.maximum(1.0 + np.sin(thetas), 1e-300)
    integral = half * float(np.dot(_GL_W, np.exp(-(u * u) / denom)))
    return norm_cdf(-u) ** 2 + integral / (2.0 * math.pi)


def _bvn_lower_orthant_grid(u_grid: np.ndarray, rho_grid: np.ndarray) -> np.ndarray:
    """Vectorized Phi_2(-u, -u; rho) over 1D grids u_grid >= 0 and rho_grid in [-1, 1]."""
    u_arr = np.asarray(u_grid, dtype=float)
    if np.any(u_arr < 0.0):
        raise ValueError("normalized threshold u must be non-negative")
    r_arr = np.clip(np.asarray(rho_grid, dtype=float), -1.0, 1.0)
    half = 0.5 * np.arcsin(r_arr)[:, None]
    thetas = half * (_GL_X[None, :] + 1.0)
    denom = np.maximum(1.0 + np.sin(thetas), 1e-300)[None, :, :]
    integrand = np.exp(-(u_arr[:, None, None] ** 2) / denom)
    integral = half[None, :, 0] * np.tensordot(integrand, _GL_W, axes=([2], [0]))
    cdf_neg_u = np.array([norm_cdf(-float(val)) for val in u_arr], dtype=float)
    phi = (cdf_neg_u[:, None] ** 2) + integral / (2.0 * math.pi)

    pos_mask = r_arr >= 1.0 - 1e-12
    neg_mask = r_arr <= -1.0 + 1e-12
    if np.any(pos_mask):
        phi[:, pos_mask] = cdf_neg_u[:, None]
    if np.any(neg_mask):
        phi[:, neg_mask] = 0.0
    zero_u = u_arr == 0.0
    if np.any(zero_u):
        phi[zero_u, :] = 0.25 + np.arcsin(r_arr)[None, :] / (2.0 * math.pi)
    return phi


def g_exact(rho: np.ndarray, u: float) -> np.ndarray:
    """Output correlation of a symmetric three-level quantizer."""
    rho_arr = np.asarray(rho, dtype=float)
    flat = rho_arr.ravel()
    out = np.empty(flat.shape, dtype=float)
    for i, r in enumerate(flat):
        plus = _bvn_lower_orthant(u, r)
        minus = _bvn_lower_orthant(u, -r)
        out[i] = 2.0 * (plus - minus)
    return out.reshape(rho_arr.shape)


def dg_drho(rho: np.ndarray, u: float) -> np.ndarray:
    """Price derivative dg/drho. Positive on (-1, 1)."""
    rho_arr = np.asarray(rho, dtype=float)
    r = np.clip(rho_arr, -0.999, 0.999)
    one_minus = 1.0 - r
    one_plus = 1.0 + r
    # Guard the endpoints already applied by the clip.
    scale = 1.0 / (np.pi * np.sqrt(1.0 - r**2))
    return scale * (
        np.exp(-(u**2) / one_plus) + np.exp(-(u**2) / one_minus)
    )


def second_moment(rho: np.ndarray, u: float) -> np.ndarray:
    """E[(Q(X) Q(Y))^2] = P(both samples fall outside the dead zone)."""
    rho_arr = np.asarray(rho, dtype=float)
    flat = rho_arr.ravel()
    out = np.empty(flat.shape, dtype=float)
    for i, r in enumerate(flat):
        plus = _bvn_lower_orthant(u, r)
        minus = _bvn_lower_orthant(u, -r)
        out[i] = 2.0 * (plus + minus)
    return out.reshape(rho_arr.shape)


def product_variance(rho: np.ndarray, u: float) -> np.ndarray:
    mean = g_exact(rho, u)
    return second_moment(rho, u) - mean**2


def output_entropy(u: float) -> float:
    """Shannon entropy in bits of one three-level output."""
    p_one = norm_sf(u)
    p_zero = 1.0 - 2.0 * p_one
    probs = np.array([p_one, p_zero, p_one])
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def normalized_u_from_zero_rate(p0: float) -> float:
    """Invert p0 = P(|X| <= alpha) = 1 - 2 Q(u) for a unit-variance Gaussian."""
    p0 = float(np.clip(p0, 0.0, 1.0 - 1e-12))
    tail = 0.5 * (1.0 - p0)
    if tail >= 0.5:
        return 0.0
    return norm_isf(tail)


class CorrelationTables:
    """Grid interpolant of Phi_2, g, and the product second moment.

    Building the grid evaluates the bivariate CDF via vectorized Gauss-Legendre
    quadrature.  Later inversion and Fisher scores only interpolate.
    """

    def __init__(
        self,
        u_max: float = 2.5,
        n_u: int = 101,
        n_rho: int = 801,
    ) -> None:
        self.u_grid = np.linspace(0.0, u_max, n_u)
        self.rho_grid = np.linspace(-0.9995, 0.9995, n_rho)
        phi = _bvn_lower_orthant_grid(self.u_grid, self.rho_grid)
        self.phi = phi
        self.g_table = 2.0 * (phi - phi[:, ::-1])
        self.second_table = 2.0 * (phi + phi[:, ::-1])
        # g must be strictly increasing in rho for inversion.
        self.g_table = np.maximum.accumulate(self.g_table, axis=1)

    def _at_u(self, table: np.ndarray, u: float) -> np.ndarray:
        u = float(np.clip(u, self.u_grid[0], self.u_grid[-1]))
        idx = int(np.searchsorted(self.u_grid, u))
        if idx <= 0:
            return table[0]
        if idx >= len(self.u_grid):
            return table[-1]
        u0 = self.u_grid[idx - 1]
        u1 = self.u_grid[idx]
        w = 0.0 if u1 == u0 else (u - u0) / (u1 - u0)
        return (1.0 - w) * table[idx - 1] + w * table[idx]

    def g(self, rho: np.ndarray, u: float) -> np.ndarray:
        line = self._at_u(self.g_table, u)
        return np.interp(np.asarray(rho, dtype=float), self.rho_grid, line)

    def second(self, rho: np.ndarray, u: float) -> np.ndarray:
        line = self._at_u(self.second_table, u)
        return np.interp(np.asarray(rho, dtype=float), self.rho_grid, line)

    def variance(self, rho: np.ndarray, u: float) -> np.ndarray:
        var = self.second(rho, u) - self.g(rho, u) ** 2
        return np.maximum(var, 1e-8)

    def invert(self, values: np.ndarray, u: float) -> np.ndarray:
        line = self._at_u(self.g_table, u)
        vals = np.clip(np.asarray(values, dtype=float), line[0], line[-1])
        return np.interp(vals, line, self.rho_grid)


_TABLES: CorrelationTables | None = None


def tables() -> CorrelationTables:
    global _TABLES
    if _TABLES is None:
        _TABLES = CorrelationTables()
    return _TABLES


def quantize_real(x: np.ndarray, alpha: float) -> np.ndarray:
    y = np.zeros(np.shape(x), dtype=float)
    y[np.asarray(x) > alpha] = 1.0
    y[np.asarray(x) < -alpha] = -1.0
    return y


def quantize_complex(x: np.ndarray, alpha: float) -> np.ndarray:
    """Quantize real and imaginary parts and normalize by 1/sqrt(2)."""
    real_q = quantize_real(np.real(x), alpha)
    imag_q = quantize_real(np.imag(x), alpha)
    return (real_q + 1j * imag_q) / np.sqrt(2.0)


def estimate_normalized_threshold(y: np.ndarray) -> float:
    """Read u = alpha / sigma from the fraction of exact zeros.

    Real and imaginary parts are pooled.  A component is zero only when the
    quantizer emitted the middle level.
    """
    real_zero = np.abs(np.real(y)) <= 1e-12
    imag_zero = np.abs(np.imag(y)) <= 1e-12
    p0 = (np.count_nonzero(real_zero) + np.count_nonzero(imag_zero)) / (
        2.0 * y.size
    )
    return normalized_u_from_zero_rate(p0)


def recover_closed_form(ry: np.ndarray, u: float) -> np.ndarray:
    """Invert Re Ry = g(rho_r, u) and Im Ry = g(rho_i, u).

    The result is the normalized spatial correlation (unit diagonal).
    At u <= 0 (1-bit limit), uses the exact analytical arcsine inverse.
    """
    if float(u) <= 0.0:
        rho_r = np.sin((np.pi / 2.0) * np.clip(np.real(ry), -1.0, 1.0))
        rho_i = np.sin((np.pi / 2.0) * np.clip(np.imag(ry), -1.0, 1.0))
    else:
        tab = tables()
        rho_r = tab.invert(np.real(ry), u)
        rho_i = tab.invert(np.imag(ry), u)
    recovered = rho_r + 1j * rho_i
    recovered = 0.5 * (recovered + recovered.conj().T)
    np.fill_diagonal(recovered, 1.0 + 0j)
    return recovered


def recover_paper(ry: np.ndarray, alpha: float) -> np.ndarray:
    """Elementwise arcsine inversion used as the paper's baseline.

    Equation (18) applies the real scalar model to each matrix entry.
    Real and imaginary parts are inverted separately, which is the usual
    reading of that formula for complex covariances.  The sign derived for
    the imaginary part is intentionally not inserted here.
    """
    scale = paper_f(alpha)
    if scale <= 1e-8:
        raise ValueError("polynomial scale f(alpha) is not positive")
    real = np.sin(np.clip(np.real(ry) / scale, -1.0, 1.0))
    imag = np.sin(np.clip(np.imag(ry) / scale, -1.0, 1.0))
    recovered = real + 1j * imag
    recovered = 0.5 * (recovered + recovered.conj().T)
    np.fill_diagonal(recovered, 1.0 + 0j)
    return recovered


def recover_one_bit(ry: np.ndarray) -> np.ndarray:
    """Arcsine law, the u -> 0 limit of the closed form."""
    return recover_closed_form(ry, 0.0)


def hermite_correlation(rho: np.ndarray, kappa: float, order: int = 10) -> np.ndarray:
    """Truncation of the TSP 2025 Hermite series (eq. 14), n = 0..order.

    Evaluates normalized Hermite functions h_m(x) = H_m(x) / sqrt(2^m m!)
    via the three-term recurrence to avoid factorial overflow at high order.
    """
    if order < 0:
        raise ValueError("order must be non-negative")
    rho_arr = np.asarray(rho, dtype=float)
    x = float(kappa) / math.sqrt(2.0)
    h_prev = 1.0  # h_0(x)
    total = np.array(rho_arr, dtype=float, copy=True)  # n = 0: h_0^2 / 1 * rho^1
    if order >= 1:
        h_curr = math.sqrt(2.0) * x  # h_1(x)
        rho_sq = rho_arr * rho_arr
        rho_pow = np.array(rho_arr, dtype=float, copy=True)
        for m in range(1, 2 * order):
            h_next = (
                math.sqrt(2.0 / (m + 1)) * x * h_curr
                - math.sqrt(m / (m + 1)) * h_prev
            )
            h_prev, h_curr = h_curr, h_next
            idx = m + 1
            if idx % 2 == 0:
                n = idx // 2
                rho_pow = rho_pow * rho_sq
                total = total + ((h_curr * h_curr) / (2 * n + 1)) * rho_pow
    return (2.0 / math.pi) * math.exp(-(float(kappa) ** 2)) * total


def pair_probabilities(u: float, rho: float) -> dict[tuple[int, int], float]:
    """Nine cell probabilities of the symmetric three-level quantizer."""
    u = float(u)
    if u < 0.0:
        raise ValueError("normalized threshold u must be non-negative")
    rho = float(np.clip(rho, -1.0, 1.0))
    if u == 0.0:
        same = 0.25 + math.asin(rho) / (2.0 * math.pi)
        opposite = 0.5 - same
        return {
            (1, 1): same,
            (-1, -1): same,
            (1, -1): opposite,
            (-1, 1): opposite,
            (1, 0): 0.0,
            (0, 1): 0.0,
            (-1, 0): 0.0,
            (0, -1): 0.0,
            (0, 0): 0.0,
        }
    lower = _bvn_lower_orthant(u, rho)
    cross = _bvn_lower_orthant(u, -rho)
    tail = norm_sf(u)
    one_high_other_dead = max(tail - lower - cross, 0.0)
    both_inside = max(1.0 - 4.0 * tail + 2.0 * lower + 2.0 * cross, 0.0)
    return {
        (1, 1): lower,
        (-1, -1): lower,
        (1, -1): cross,
        (-1, 1): cross,
        (1, 0): one_high_other_dead,
        (0, 1): one_high_other_dead,
        (-1, 0): one_high_other_dead,
        (0, -1): one_high_other_dead,
        (0, 0): both_inside,
    }


def multinomial_information(u: float, rho: float) -> float:
    """Exact Fisher information of one ternary pair for the correlation rho."""
    u = float(u)
    if u < 0.0:
        raise ValueError("normalized threshold u must be non-negative")
    r = float(np.clip(rho, -0.999, 0.999))
    if u == 0.0:
        same = 0.25 + math.asin(r) / (2.0 * math.pi)
        opposite = 0.5 - same
        dp = 1.0 / (2.0 * math.pi * math.sqrt(1.0 - r * r))
        info = 0.0
        if same > 1e-15:
            info += 2.0 * (dp * dp) / same
        if opposite > 1e-15:
            info += 2.0 * (dp * dp) / opposite
        return float(info)

    lower = _bvn_lower_orthant(u, r)
    cross = _bvn_lower_orthant(u, -r)
    tail = norm_sf(u)
    edge = max(tail - lower - cross, 0.0)
    zero = max(1.0 - 4.0 * tail + 2.0 * lower + 2.0 * cross, 0.0)

    scale = 1.0 / (2.0 * math.pi * math.sqrt(1.0 - r * r))
    d_lower = scale * math.exp(-(u * u) / (1.0 + r))
    d_cross = -scale * math.exp(-(u * u) / (1.0 - r))
    d_edge = -(d_lower + d_cross)
    d_zero = 2.0 * (d_lower + d_cross)

    info = 0.0
    if lower > 1e-15:
        info += 2.0 * (d_lower * d_lower) / lower
    if cross > 1e-15:
        info += 2.0 * (d_cross * d_cross) / cross
    if edge > 1e-15:
        info += 4.0 * (d_edge * d_edge) / edge
    if zero > 1e-15:
        info += (d_zero * d_zero) / zero
    return float(info)
