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


def norm_pdf(x: float) -> float:
    """Standard normal probability density function."""
    x = float(x)
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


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


# ---------------------------------------------------------------------------
# Upgrade 1: Asymmetric dual-threshold 1.5-bit map, blind calibration & CRB
# ---------------------------------------------------------------------------


def _bvn_lower_orthant_asym(u_j: float, u_k: float, rho: float) -> float:
    """Phi_2(-u_j, -u_k; rho) = P(X <= -u_j, Y <= -u_k) for u_j, u_k >= 0."""
    u_j = float(u_j)
    u_k = float(u_k)
    if u_j < 0.0 or u_k < 0.0:
        raise ValueError("normalized thresholds must be non-negative")
    r = float(np.clip(rho, -1.0, 1.0))
    if u_j == 0.0 and u_k == 0.0:
        return 0.25 + math.asin(r) / (2.0 * math.pi)
    if r >= 1.0 - 1e-12:
        return norm_cdf(-max(u_j, u_k))
    if r <= -1.0 + 1e-12:
        return 0.0
    if r == 0.0:
        return norm_cdf(-u_j) * norm_cdf(-u_k)
    half = 0.5 * math.asin(r)
    thetas = half * (_GL_X + 1.0)
    cos2 = np.maximum(np.cos(thetas) ** 2, 1e-300)
    one_plus = np.maximum(1.0 + np.sin(thetas), 1e-300)
    exponent = ((u_j - u_k) ** 2) / (2.0 * cos2) + (u_j * u_k) / one_plus
    integral = half * float(np.dot(_GL_W, np.exp(-np.minimum(exponent, 700.0))))
    return norm_cdf(-u_j) * norm_cdf(-u_k) + integral / (2.0 * math.pi)


def g_asymmetric(
    rho: np.ndarray | float,
    u_j: np.ndarray | float,
    u_k: np.ndarray | float,
) -> np.ndarray:
    """Output correlation E[Q(X, u_j) Q(Y, u_k)] for asymmetric thresholds."""
    r_arr, uj_arr, uk_arr = np.broadcast_arrays(
        np.asarray(rho, dtype=float),
        np.asarray(u_j, dtype=float),
        np.asarray(u_k, dtype=float),
    )
    if np.any(uj_arr < 0.0) or np.any(uk_arr < 0.0):
        raise ValueError("normalized thresholds must be non-negative")
    shape = r_arr.shape
    r = np.clip(r_arr.ravel(), -1.0, 1.0)
    uj = uj_arr.ravel()
    uk = uk_arr.ravel()

    half = 0.5 * np.arcsin(r)[:, None]
    thetas = half * (_GL_X[None, :] + 1.0)
    cos2 = np.maximum(np.cos(thetas) ** 2, 1e-300)
    sin_t = np.sin(thetas)
    one_plus = np.maximum(1.0 + sin_t, 1e-300)
    one_minus = np.maximum(1.0 - sin_t, 1e-300)

    diff_sq = ((uj - uk) ** 2)[:, None] / (2.0 * cos2)
    prod = (uj * uk)[:, None]
    e1 = np.minimum(diff_sq + prod / one_plus, 700.0)
    e2 = np.minimum(diff_sq + prod / one_minus, 700.0)
    integrand = np.exp(-e1) + np.exp(-e2)
    out = (half[:, 0] / math.pi) * (integrand @ _GL_W)

    pos_mask = r >= 1.0 - 1e-12
    neg_mask = r <= -1.0 + 1e-12
    if np.any(pos_mask):
        max_u = np.maximum(uj[pos_mask], uk[pos_mask])
        out[pos_mask] = np.array([2.0 * norm_sf(float(val)) for val in max_u])
    if np.any(neg_mask):
        max_u = np.maximum(uj[neg_mask], uk[neg_mask])
        out[neg_mask] = np.array([-2.0 * norm_sf(float(val)) for val in max_u])
    zero_mask = r == 0.0
    if np.any(zero_mask):
        out[zero_mask] = 0.0
    return out.reshape(shape)


def dg_drho_asymmetric(
    rho: np.ndarray | float,
    u_j: np.ndarray | float,
    u_k: np.ndarray | float,
) -> np.ndarray:
    """Exact Price derivative dg(rho, u_j, u_k)/drho."""
    r_arr, uj_arr, uk_arr = np.broadcast_arrays(
        np.asarray(rho, dtype=float),
        np.asarray(u_j, dtype=float),
        np.asarray(u_k, dtype=float),
    )
    r = np.clip(r_arr, -0.9999, 0.9999)
    one_minus_r2 = np.maximum(1.0 - r * r, 1e-12)
    diff_sq = ((uj_arr - uk_arr) ** 2) / (2.0 * one_minus_r2)
    prod = uj_arr * uk_arr
    e1 = np.minimum(diff_sq + prod / np.maximum(1.0 + r, 1e-12), 700.0)
    e2 = np.minimum(diff_sq + prod / np.maximum(1.0 - r, 1e-12), 700.0)
    return (np.exp(-e1) + np.exp(-e2)) / (math.pi * np.sqrt(one_minus_r2))


def invert_asymmetric(
    values: np.ndarray | float,
    u_j: np.ndarray | float,
    u_k: np.ndarray | float,
    tol: float = 1e-11,
    max_iter: int = 20,
) -> np.ndarray:
    """Vectorized safeguarded Newton-Bisection inversion of g(rho, u_j, u_k) = y."""
    y_arr, uj_arr, uk_arr = np.broadcast_arrays(
        np.asarray(values, dtype=float),
        np.asarray(u_j, dtype=float),
        np.asarray(u_k, dtype=float),
    )
    shape = y_arr.shape
    y = y_arr.ravel()
    uj = uj_arr.ravel()
    uk = uk_arr.ravel()

    max_u = np.maximum(uj, uk)
    g_max = np.array([2.0 * norm_sf(float(val)) for val in max_u], dtype=float)
    y_clipped = np.clip(y, -g_max, g_max)

    lo = -np.ones_like(y_clipped)
    hi = np.ones_like(y_clipped)
    slope0 = (2.0 / math.pi) * np.exp(-0.5 * (uj * uj + uk * uk))
    rho = np.clip(y_clipped / np.maximum(slope0, 1e-12), -0.95, 0.95)

    at_pos = y_clipped >= g_max - 1e-14
    at_neg = y_clipped <= -g_max + 1e-14
    at_zero = np.abs(y_clipped) <= 1e-15
    done = at_pos | at_neg | at_zero
    rho[at_pos] = 1.0
    rho[at_neg] = -1.0
    rho[at_zero] = 0.0

    for _ in range(max_iter):
        active = ~done
        if not np.any(active):
            break
        r_act = rho[active]
        uj_act = uj[active]
        uk_act = uk[active]
        f_val = g_asymmetric(r_act, uj_act, uk_act) - y_clipped[active]

        lo_act = lo[active]
        hi_act = hi[active]
        lo_act = np.where(f_val < 0.0, r_act, lo_act)
        hi_act = np.where(f_val > 0.0, r_act, hi_act)
        lo[active] = lo_act
        hi[active] = hi_act

        converged = (np.abs(f_val) < tol) | ((hi_act - lo_act) < tol)
        df = np.maximum(dg_drho_asymmetric(r_act, uj_act, uk_act), 1e-12)
        cand = r_act - f_val / df
        bad = (cand <= lo_act) | (cand >= hi_act) | ~np.isfinite(cand)
        cand = np.where(bad, 0.5 * (lo_act + hi_act), cand)
        rho[active] = np.where(converged, r_act, cand)
        done[active] = converged

    return np.clip(rho, -1.0, 1.0).reshape(shape)


def estimate_per_sensor_thresholds(
    y: np.ndarray,
    min_kappa: float = 1e-3,
) -> np.ndarray:
    """Estimate normalized threshold kappa_q = Lambda_q / sigma_q per sensor."""
    y_arr = np.asarray(y, dtype=complex)
    if y_arr.ndim != 2:
        raise ValueError("y must have shape (n_sensors, n_snapshots)")
    n_comp = 2.0 * y_arr.shape[1]
    real_zero = np.count_nonzero(np.abs(np.real(y_arr)) <= 1e-12, axis=1)
    imag_zero = np.count_nonzero(np.abs(np.imag(y_arr)) <= 1e-12, axis=1)
    p0 = (real_zero + imag_zero) / n_comp
    return np.array(
        [max(normalized_u_from_zero_rate(float(val)), min_kappa) for val in p0],
        dtype=float,
    )


def project_psd(mat: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    """Project a Hermitian matrix onto the PSD cone with eigenvalue floor."""
    herm = 0.5 * (mat + mat.conj().T)
    eigvals, eigvecs = np.linalg.eigh(herm)
    clipped = np.maximum(eigvals, min_eig)
    proj = (eigvecs * clipped[None, :]) @ eigvecs.conj().T
    return 0.5 * (proj + proj.conj().T)


def recover_blind_asymmetric(
    y: np.ndarray,
    lambdas: float | np.ndarray,
    psd: bool = False,
) -> dict[str, np.ndarray]:
    """Blind per-sensor threshold/power estimation + asymmetric covariance recovery."""
    y_arr = np.asarray(y, dtype=complex)
    m_sensors, n_snapshots = y_arr.shape
    lam_vec = np.broadcast_to(np.asarray(lambdas, dtype=float), (m_sensors,)).copy()
    kappas = estimate_per_sensor_thresholds(y_arr)
    sigmas = lam_vec / kappas

    ry = (y_arr @ y_arr.conj().T) / n_snapshots
    ry = 0.5 * (ry + ry.conj().T)

    corr = np.eye(m_sensors, dtype=complex)
    rows, cols = np.triu_indices(m_sensors, k=1)
    if rows.size > 0:
        rho_r = invert_asymmetric(np.real(ry[rows, cols]), kappas[rows], kappas[cols])
        rho_i = invert_asymmetric(np.imag(ry[rows, cols]), kappas[rows], kappas[cols])
        upper = rho_r + 1j * rho_i
        corr[rows, cols] = upper
        corr[cols, rows] = np.conj(upper)

    if psd:
        corr = project_psd(corr)
        d = np.sqrt(np.maximum(np.real(np.diag(corr)), 1e-12))
        corr = corr / np.outer(d, d)
        corr = 0.5 * (corr + corr.conj().T)
        np.fill_diagonal(corr, 1.0 + 0j)

    cov = (sigmas[:, None] * corr) * sigmas[None, :]
    cov = 0.5 * (cov + cov.conj().T)
    return {
        "kappas": kappas,
        "sigmas": sigmas,
        "corr_matrix": corr,
        "cov_matrix": cov,
    }


def crb_threshold_and_std(
    kappa: float,
    sigma: float,
    n_snapshots: int,
) -> dict[str, float]:
    """Closed-form CRB for zero-rate threshold kappa_hat and blind std sigma_hat."""
    kappa = float(kappa)
    sigma = float(sigma)
    if kappa <= 0.0:
        raise ValueError("kappa must be positive for blind power CRB")
    p0 = 1.0 - 2.0 * norm_sf(kappa)
    phi = norm_pdf(kappa)
    crb_kappa = (p0 * (1.0 - p0)) / (8.0 * n_snapshots * (phi * phi))
    crb_sigma = ((sigma / kappa) ** 2) * crb_kappa
    return {
        "p0": p0,
        "crb_kappa": crb_kappa,
        "std_kappa": math.sqrt(crb_kappa),
        "crb_sigma": crb_sigma,
        "std_sigma": math.sqrt(crb_sigma),
        "rel_std_sigma": math.sqrt(crb_sigma) / sigma,
    }


def asymptotic_var_asymmetric_rho(
    rho: float,
    u_j: float,
    u_k: float,
    n_snapshots: int,
) -> dict[str, float]:
    """Closed-form delta-method asymptotic variance for plug-in asymmetric rho_hat."""
    r = float(np.clip(rho, -0.999, 0.999))
    u_j = float(u_j)
    u_k = float(u_k)
    phi_pos = _bvn_lower_orthant_asym(u_j, u_k, r)
    phi_neg = _bvn_lower_orthant_asym(u_j, u_k, -r)
    g_val = 2.0 * (phi_pos - phi_neg)
    second = 2.0 * (phi_pos + phi_neg)
    var_s = max(second - g_val * g_val, 1e-15)

    p0_j = 1.0 - 2.0 * norm_sf(u_j)
    p0_k = 1.0 - 2.0 * norm_sf(u_k)
    p_both_zero = max(
        1.0 - 2.0 * norm_sf(u_j) - 2.0 * norm_sf(u_k) + 2.0 * phi_pos + 2.0 * phi_neg,
        0.0,
    )

    sigma_mat = np.array(
        [
            [var_s, -g_val * p0_j, -g_val * p0_k],
            [-g_val * p0_j, p0_j * (1.0 - p0_j), p_both_zero - p0_j * p0_k],
            [-g_val * p0_k, p_both_zero - p0_j * p0_k, p0_k * (1.0 - p0_k)],
        ],
        dtype=float,
    )

    g_rho = float(dg_drho_asymmetric(r, u_j, u_k))
    s_root = math.sqrt(1.0 - r * r)
    g_uj = -2.0 * norm_pdf(u_j) * (
        norm_cdf((r * u_j - u_k) / s_root) - norm_cdf((-r * u_j - u_k) / s_root)
    )
    g_uk = -2.0 * norm_pdf(u_k) * (
        norm_cdf((r * u_k - u_j) / s_root) - norm_cdf((-r * u_k - u_j) / s_root)
    )
    duj_dp0 = 1.0 / max(2.0 * norm_pdf(u_j), 1e-12)
    duk_dp0 = 1.0 / max(2.0 * norm_pdf(u_k), 1e-12)
    grad = np.array(
        [1.0 / g_rho, -(g_uj / g_rho) * duj_dp0, -(g_uk / g_rho) * duk_dp0],
        dtype=float,
    )

    var_known_u = var_s / (2.0 * n_snapshots * g_rho * g_rho)
    var_plug_in = float(grad @ sigma_mat @ grad) / (2.0 * n_snapshots)
    return {
        "var_known_u": var_known_u,
        "std_known_u": math.sqrt(max(var_known_u, 0.0)),
        "var_plug_in": var_plug_in,
        "std_plug_in": math.sqrt(max(var_plug_in, 0.0)),
        "g_rho": g_rho,
        "g_uj": g_uj,
        "g_uk": g_uk,
    }


# ---------------------------------------------------------------------------
# Upgrade 2: Zero-lag coarray bias & Ledoit-Wolf shrinkage + PSD projection
# ---------------------------------------------------------------------------


def coarray_zero_lag_bias(kappa: float) -> dict[str, float]:
    """Explicit zero-lag bias (1 - p0) - c in the 1.5-bit difference coarray."""
    kappa = float(kappa)
    c = (2.0 / math.pi) * math.exp(-(kappa * kappa))
    p0 = 1.0 - 2.0 * norm_sf(kappa)
    diag_var = 1.0 - p0
    excess = diag_var - c
    return {
        "kappa": kappa,
        "linear_slope_c": c,
        "p0": p0,
        "diag_var": diag_var,
        "zero_lag_excess": excess,
        "effective_noise_floor": excess / c,
    }


def ledoit_wolf_shrink_cov(y: np.ndarray) -> tuple[np.ndarray, float]:
    """Parameter-free Ledoit-Wolf shrinkage of quantized covariance toward mu * I."""
    y_arr = np.asarray(y, dtype=complex)
    m_sensors, n_snapshots = y_arr.shape
    s_mat = (y_arr @ y_arr.conj().T) / n_snapshots
    s_mat = 0.5 * (s_mat + s_mat.conj().T)
    mu = float(np.real(np.trace(s_mat))) / m_sensors
    target = mu * np.eye(m_sensors, dtype=complex)
    diff = s_mat - target
    denom = float(np.sum(np.abs(diff) ** 2))
    if denom <= 1e-15 or n_snapshots <= 1:
        return s_mat, 0.0
    norms2 = np.sum(np.abs(y_arr) ** 2, axis=0)
    num = (float(np.sum(norms2**2)) - n_snapshots * float(np.sum(np.abs(s_mat) ** 2))) / (
        n_snapshots * n_snapshots
    )
    lam = float(np.clip(num / denom, 0.0, 1.0))
    shrunk = (1.0 - lam) * s_mat + lam * target
    return 0.5 * (shrunk + shrunk.conj().T), lam


def recover_shrink_psd(
    y: np.ndarray,
    u: float,
    min_eig: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf pre-inversion shrinkage + exact map inversion + PSD projection."""
    ry_shrunk, lam = ledoit_wolf_shrink_cov(y)
    recovered = recover_closed_form(ry_shrunk, u)
    return project_psd(recovered, min_eig=min_eig), lam


# ---------------------------------------------------------------------------
# Upgrade 3: 2-bit quantizer, exact 2-bit map & TSP 2025 Algorithm 1
# ---------------------------------------------------------------------------


def quantize_real_2bit(x: np.ndarray, alpha: float) -> np.ndarray:
    """Symmetric 4-level 2-bit quantizer {-3, -1, +1, +3} (TSP 2025 eq. 4)."""
    x_arr = np.asarray(x, dtype=float)
    y = np.where(x_arr >= 0.0, 1.0, -1.0)
    y[x_arr >= alpha] = 3.0
    y[x_arr < -alpha] = -3.0
    return y


def quantize_complex_2bit(x: np.ndarray, alpha: float) -> np.ndarray:
    """Quantize real and imaginary parts with 2-bit rule and scale by 1/sqrt(2)."""
    real_q = quantize_real_2bit(np.real(x), alpha)
    imag_q = quantize_real_2bit(np.imag(x), alpha)
    return (real_q + 1j * imag_q) / math.sqrt(2.0)


def g_two_bit(rho: np.ndarray | float, u: float) -> np.ndarray:
    """Exact 2-bit correlation via Q_2(x, u) = Q_1.5(x, 0) + 2 Q_1.5(x, u)."""
    u = float(u)
    return (
        g_asymmetric(rho, 0.0, 0.0)
        + 4.0 * g_asymmetric(rho, 0.0, u)
        + 4.0 * g_asymmetric(rho, u, u)
    )


def dg_drho_two_bit(rho: np.ndarray | float, u: float) -> np.ndarray:
    """Exact Price derivative of the 2-bit correlation map."""
    u = float(u)
    return (
        dg_drho_asymmetric(rho, 0.0, 0.0)
        + 4.0 * dg_drho_asymmetric(rho, 0.0, u)
        + 4.0 * dg_drho_asymmetric(rho, u, u)
    )


class TwoBitCorrelationTable:
    """Vectorized grid interpolant for the exact 2-bit correlation map."""

    def __init__(
        self,
        u_max: float = 2.5,
        n_u: int = 101,
        n_rho: int = 801,
    ) -> None:
        self.u_grid = np.linspace(0.0, u_max, n_u)
        self.rho_grid = np.linspace(-0.9995, 0.9995, n_rho)
        phi_00 = _bvn_lower_orthant_grid(np.array([0.0]), self.rho_grid)[0]
        g_00 = 2.0 * (phi_00 - phi_00[::-1])[None, :]
        phi_uu = _bvn_lower_orthant_grid(self.u_grid, self.rho_grid)
        g_uu = 2.0 * (phi_uu - phi_uu[:, ::-1])

        r_arr = self.rho_grid
        half = 0.5 * np.arcsin(r_arr)[:, None]
        thetas = half * (_GL_X[None, :] + 1.0)
        cos2 = np.maximum(np.cos(thetas) ** 2, 1e-300)
        diff_sq = (self.u_grid[:, None, None] ** 2) / (2.0 * cos2)[None, :, :]
        integrand = 2.0 * np.exp(-np.minimum(diff_sq, 700.0))
        g_0u = (half[None, :, 0] / math.pi) * np.tensordot(integrand, _GL_W, axes=([2], [0]))

        self.g_table = np.maximum.accumulate(g_00 + 4.0 * g_0u + 4.0 * g_uu, axis=1)

    def _at_u(self, u: float) -> np.ndarray:
        u = float(np.clip(u, self.u_grid[0], self.u_grid[-1]))
        idx = int(np.searchsorted(self.u_grid, u))
        if idx <= 0:
            return self.g_table[0]
        if idx >= len(self.u_grid):
            return self.g_table[-1]
        u0 = self.u_grid[idx - 1]
        u1 = self.u_grid[idx]
        w = 0.0 if u1 == u0 else (u - u0) / (u1 - u0)
        return (1.0 - w) * self.g_table[idx - 1] + w * self.g_table[idx]

    def g(self, rho: np.ndarray, u: float) -> np.ndarray:
        return np.interp(np.asarray(rho, dtype=float), self.rho_grid, self._at_u(u))

    def invert(self, values: np.ndarray, u: float) -> np.ndarray:
        line = self._at_u(u)
        vals = np.clip(np.asarray(values, dtype=float), line[0], line[-1])
        return np.interp(vals, line, self.rho_grid)


_TWO_BIT_TABLE: TwoBitCorrelationTable | None = None


def two_bit_table() -> TwoBitCorrelationTable:
    global _TWO_BIT_TABLE
    if _TWO_BIT_TABLE is None:
        _TWO_BIT_TABLE = TwoBitCorrelationTable()
    return _TWO_BIT_TABLE


def recover_two_bit(ry: np.ndarray, u: float) -> np.ndarray:
    """Invert 2-bit sample covariance to normalized spatial correlation."""
    tab = two_bit_table()
    rho_r = tab.invert(np.real(ry), u)
    rho_i = tab.invert(np.imag(ry), u)
    recovered = rho_r + 1j * rho_i
    recovered = 0.5 * (recovered + recovered.conj().T)
    np.fill_diagonal(recovered, 1.0 + 0j)
    return recovered


def _hermite_even_on_the_fly(x: float, n: int) -> float:
    """Physicists' Hermite H_{2n}(x) computed from scratch via 3-term recurrence."""
    if n == 0:
        return 1.0
    h_prev = 1.0
    h_curr = 2.0 * x
    for m in range(1, 2 * n):
        h_next = 2.0 * x * h_curr - 2.0 * m * h_prev
        h_prev, h_curr = h_curr, h_next
    return h_curr


def recover_tsp_algorithm1(
    y: np.ndarray,
    kappa: float,
    order: int = 10,
    max_iter: int = 200,
    step_size: float = 0.1,
    tol: float = 1e-6,
    precompute_hermite: bool = False,
) -> np.ndarray:
    """Faithful implementation of TSP 2025 Algorithm 1 (real-augmented GD)."""
    y_arr = np.asarray(y, dtype=complex)
    m_sensors, n_snapshots = y_arr.shape
    v = math.sqrt(2.0) * np.real(y_arr)
    b = math.sqrt(2.0) * np.imag(y_arr)
    y_tilde = np.vstack([v, b])
    ry_tilde = (y_tilde @ y_tilde.T) / n_snapshots

    x = float(kappa) / math.sqrt(2.0)
    prefactor = (2.0 / math.pi) * math.exp(-(float(kappa) ** 2))

    if precompute_hermite:
        h_prev = 1.0
        h_even = [1.0]
        if order >= 1:
            h_curr = math.sqrt(2.0) * x
            for m in range(1, 2 * order):
                h_next = (
                    math.sqrt(2.0 / (m + 1)) * x * h_curr
                    - math.sqrt(m / (m + 1)) * h_prev
                )
                h_prev, h_curr = h_curr, h_next
                if (m + 1) % 2 == 0:
                    h_even.append(h_curr)
        coeffs = [prefactor * (h_even[n] ** 2) / (2 * n + 1) for n in range(order + 1)]
        d_coeffs = [prefactor * (h_even[n] ** 2) for n in range(order + 1)]

    rx_tilde = np.eye(2 * m_sensors, dtype=float)
    for j in range(2 * m_sensors):
        for k in range(j + 1, 2 * m_sensors):
            target = float(ry_tilde[j, k])
            rho = float(np.clip(target / prefactor, -0.95, 0.95))
            prev_loss = math.inf
            for _ in range(max_iter):
                if precompute_hermite:
                    f_val = 0.0
                    df_val = 0.0
                    r_pow = rho
                    r_sq = rho * rho
                    r_even = 1.0
                    for n in range(order + 1):
                        f_val += coeffs[n] * r_pow
                        df_val += d_coeffs[n] * r_even
                        r_pow *= r_sq
                        r_even *= r_sq
                else:
                    f_val = 0.0
                    df_val = 0.0
                    four_pow = 1.0
                    fact_2n = 1.0
                    r_pow = rho
                    r_sq = rho * rho
                    r_even = 1.0
                    for n in range(order + 1):
                        if n > 0:
                            four_pow *= 4.0
                            fact_2n *= (2 * n - 1) * (2 * n)
                        h2n = _hermite_even_on_the_fly(x, n)
                        base = prefactor * (h2n * h2n) / (four_pow * fact_2n)
                        f_val += (base / (2 * n + 1)) * r_pow
                        df_val += base * r_even
                        r_pow *= r_sq
                        r_even *= r_sq
                diff = f_val - target
                loss = diff * diff
                if abs(loss - prev_loss) < tol:
                    break
                prev_loss = loss
                rho = float(np.clip(rho - step_size * (2.0 * diff * df_val), -1.0, 1.0))
            rx_tilde[j, k] = rho
            rx_tilde[k, j] = rho

    r_uu = rx_tilde[:m_sensors, :m_sensors]
    r_ii = rx_tilde[m_sensors:, m_sensors:]
    r_ui = rx_tilde[:m_sensors, m_sensors:]
    rx_bar = 0.5 * (r_uu + r_ii - 1j * (r_ui - r_ui.T))
    rx_bar = 0.5 * (rx_bar + rx_bar.conj().T)
    np.fill_diagonal(rx_bar, 1.0 + 0j)
    return rx_bar


# ---------------------------------------------------------------------------
# Comparator DC-offset non-ideality helpers & first-order immunity analysis
# ---------------------------------------------------------------------------


def quantize_complex_with_offset(
    x: np.ndarray,
    alpha: float | np.ndarray,
    dc_offset_real: float | np.ndarray = 0.0,
    dc_offset_imag: float | np.ndarray = 0.0,
) -> np.ndarray:
    """1.5-bit quantization with per-rail comparator DC offset x_rail + delta."""
    x_arr = np.asarray(x, dtype=complex)
    off_r = np.asarray(dc_offset_real, dtype=float)
    off_i = np.asarray(dc_offset_imag, dtype=float)
    if off_r.ndim == 1 and x_arr.ndim == 2:
        off_r = off_r[:, None]
    if off_i.ndim == 1 and x_arr.ndim == 2:
        off_i = off_i[:, None]
    lvl = np.asarray(alpha, dtype=float)
    if lvl.ndim == 1 and x_arr.ndim == 2:
        lvl = lvl[:, None]
    real = quantize_real(np.real(x_arr) + off_r, lvl)
    imag = quantize_real(np.imag(x_arr) + off_i, lvl)
    return (real + 1j * imag) / math.sqrt(2.0)


def zero_rate_with_dc_offset(kappa: float, delta_norm: float) -> dict[str, float]:
    """Exact and 2nd-order Taylor zero-zone probability under normalized DC offset."""
    kappa = float(kappa)
    d = float(delta_norm)
    p0_exact = norm_cdf(kappa - d) - norm_cdf(-kappa - d)
    p0_zero = 1.0 - 2.0 * norm_sf(kappa)
    p0_taylor2 = p0_zero - kappa * norm_pdf(kappa) * (d * d)
    kappa_hat = normalized_u_from_zero_rate(p0_exact)
    return {
        "kappa": kappa,
        "delta_norm": d,
        "p0_zero_offset": p0_zero,
        "p0_exact": p0_exact,
        "p0_taylor2": p0_taylor2,
        "kappa_hat_asymptotic": kappa_hat,
        "kappa_bias": kappa_hat - kappa,
        "rel_sigma_bias": (kappa / max(kappa_hat, 1e-12)) - 1.0,
    }


def quantize_per_sensor(snapshots: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """1.5-bit quantization with a separate comparator voltage on each sensor."""
    level = np.asarray(alpha, dtype=float)[:, None]
    real = quantize_real(np.real(snapshots), level)
    imag = quantize_real(np.imag(snapshots), level)
    return (real + 1j * imag) / math.sqrt(2.0)
