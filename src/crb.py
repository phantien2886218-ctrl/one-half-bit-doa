"""Quantized and unquantized DOA Cramér-Rao Bounds (no scipy dependency).

Provides:
1. ``stochastic_doa_crb_unquantized``: Exact Slepian-Bangs FIM for circular
   complex Gaussian signals on arbitrary sensor arrays (both ULA K < M and
   underdetermined sparse coarrays K >= M).
2. ``stochastic_doa_crb_quantized`` (alias ``bussgang_stochastic_doa_crb_quantized``):
   Bussgang / Gaussian-surrogate Stochastic Q-CRB applying the Slepian-Bangs
   FIM to the exact second-order quantized covariance R_y(eta) (valid for both
   ULA and underdetermined sparse coarrays K >= M).
3. ``exact_conditional_doa_crb_quantized``: Exact multinomial log-likelihood
   conditional DOA-CRB given deterministic waveforms on ULA (M > K).
"""

from __future__ import annotations

import math

import numpy as np

from src.arrays import steering, ura_positions, ura_steering
from src.quantizer import (
    dg_drho,
    dg_drho_asymmetric,
    dg_drho_two_bit,
    g_asymmetric,
    g_two_bit,
    norm_cdf,
    norm_pdf,
    norm_sf,
)


def _slepian_bangs_fim(
    cov: np.ndarray,
    derivs: list[np.ndarray],
    n_snapshots: int,
) -> np.ndarray:
    """Exact Slepian-Bangs FIM J_ab = P * Re Tr(R^-1 dR_a R^-1 dR_b)."""
    cov_h = 0.5 * (cov + cov.conj().T)
    cov_inv = np.linalg.inv(cov_h)
    scaled = [cov_inv @ (0.5 * (d + d.conj().T)) for d in derivs]
    n_params = len(derivs)
    fim = np.zeros((n_params, n_params), dtype=float)
    for a in range(n_params):
        for b in range(a, n_params):
            val = float(n_snapshots) * float(np.real(np.sum(scaled[a] * scaled[b].T)))
            fim[a, b] = val
            fim[b, a] = val
    return fim


def _rx_and_derivatives(
    positions: np.ndarray,
    angles_deg: np.ndarray,
    source_powers: np.ndarray | float,
    noise_power: float,
    known_noise: bool = True,
) -> tuple[np.ndarray, list[np.ndarray]]:
    pos = np.asarray(positions, dtype=float)
    ang_deg = np.asarray(angles_deg, dtype=float)
    ang_rad = np.deg2rad(ang_deg)
    n_sources = ang_deg.size
    powers = np.broadcast_to(np.asarray(source_powers, dtype=float), (n_sources,)).astype(float)

    mat = steering(pos, ang_deg)
    d_mat = (-1j * math.pi * pos[:, None] * np.cos(ang_rad)[None, :]) * mat
    rx = (mat * powers[None, :]) @ mat.conj().T + float(noise_power) * np.eye(pos.size, dtype=complex)
    rx = 0.5 * (rx + rx.conj().T)

    derivs: list[np.ndarray] = []
    for k in range(n_sources):
        ak = mat[:, k : k + 1]
        dak = d_mat[:, k : k + 1]
        d_theta = powers[k] * (dak @ ak.conj().T + ak @ dak.conj().T)
        derivs.append(0.5 * (d_theta + d_theta.conj().T))
    for k in range(n_sources):
        ak = mat[:, k : k + 1]
        d_p = ak @ ak.conj().T
        derivs.append(0.5 * (d_p + d_p.conj().T))
    if not known_noise:
        derivs.append(np.eye(pos.size, dtype=complex))
    return rx, derivs


def stochastic_doa_crb_unquantized(
    positions: np.ndarray,
    angles_deg: np.ndarray,
    source_powers: np.ndarray | float,
    noise_power: float,
    n_snapshots: int,
    known_noise: bool = True,
) -> dict:
    """Stochastic Gaussian DOA-CRB (valid for ULA and K >= M sparse coarrays)."""
    n_sources = np.asarray(angles_deg, dtype=float).size
    rx, derivs = _rx_and_derivatives(
        positions, angles_deg, source_powers, noise_power, known_noise=known_noise
    )
    fim = _slepian_bangs_fim(rx, derivs, n_snapshots)
    cov_theta = np.linalg.inv(fim)[:n_sources, :n_sources]
    var_rad2 = np.maximum(np.real(np.diag(cov_theta)), 0.0)
    crb_deg = np.rad2deg(np.sqrt(var_rad2))
    return {
        "fim": fim,
        "crb_theta_rad2": var_rad2,
        "crb_theta_deg": crb_deg,
        "rmse_deg": float(np.sqrt(np.mean(crb_deg**2))),
    }


def _dg_duj_asym(rho: np.ndarray, u_j: np.ndarray, u_k: np.ndarray) -> np.ndarray:
    r = np.clip(rho, -0.9999, 0.9999)
    s_root = np.sqrt(np.maximum(1.0 - r * r, 1e-12))
    cdf_vec = np.vectorize(norm_cdf, otypes=[float])
    pdf_vec = np.vectorize(norm_pdf, otypes=[float])
    t1 = cdf_vec((r * u_j - u_k) / s_root)
    t2 = cdf_vec((-r * u_j - u_k) / s_root)
    return -2.0 * pdf_vec(u_j) * (t1 - t2)


def _dg_du_two_bit(rho: np.ndarray, u: float) -> np.ndarray:
    u_arr = np.full_like(np.asarray(rho, dtype=float), float(u))
    zero_arr = np.zeros_like(u_arr)
    # g2(rho, u) = g(rho,0,0) + 4 g(rho,0,u) + 4 g(rho,u,u)
    return 4.0 * _dg_duj_asym(rho, u_arr, zero_arr) + 4.0 * (
        _dg_duj_asym(rho, u_arr, u_arr) + _dg_duj_asym(rho, u_arr, u_arr)
    )


def stochastic_doa_crb_quantized(
    positions: np.ndarray,
    angles_deg: np.ndarray,
    source_powers: np.ndarray | float,
    noise_power: float,
    n_snapshots: int,
    mode: str = "1.5bit",
    kappa: float | np.ndarray = 0.4,
    known_noise: bool = True,
    fixed_voltage: bool = False,
) -> dict:
    """Bussgang / Gaussian-surrogate stochastic Q-CRB on R_y(eta) (1bit, 1.5bit, 2bit)."""
    mode_norm = mode.lower().replace("-", "").replace("_", "")
    if mode_norm not in ("1bit", "1.5bit", "2bit"):
        raise ValueError(f"Unsupported mode: {mode}")
    if mode_norm == "1bit" and not known_noise:
        raise ValueError("1-bit quantization is scale-invariant; known_noise must be True.")

    pos = np.asarray(positions, dtype=float)
    n_sensors = pos.size
    n_sources = np.asarray(angles_deg, dtype=float).size
    rx, rx_derivs = _rx_and_derivatives(
        pos, angles_deg, source_powers, noise_power, known_noise=known_noise
    )

    diag_rx = np.maximum(np.real(np.diag(rx)), 1e-15)
    sqrt_d = np.sqrt(diag_rx)
    norm_denom = np.outer(sqrt_d, sqrt_d)
    rho_c = rx / norm_denom
    rho_r = np.real(rho_c)
    rho_i = np.imag(rho_c)

    if mode_norm == "1bit":
        u_vec = np.zeros(n_sensors, dtype=float)
        ry = (2.0 / math.pi) * (
            np.arcsin(np.clip(rho_r, -0.999999, 0.999999))
            + 1j * np.arcsin(np.clip(rho_i, -0.999999, 0.999999))
        )
        np.fill_diagonal(ry, 1.0 + 0j)
        slope_r = (2.0 / math.pi) / np.sqrt(np.maximum(1.0 - rho_r**2, 1e-12))
        slope_i = (2.0 / math.pi) / np.sqrt(np.maximum(1.0 - rho_i**2, 1e-12))
        bussgang_eff = (2.0 / math.pi) ** 2
    elif mode_norm == "1.5bit":
        u_vec = np.broadcast_to(np.asarray(kappa, dtype=float), (n_sensors,)).astype(float)
        u_j = u_vec[:, None]
        u_k = u_vec[None, :]
        ry = g_asymmetric(rho_r, u_j, u_k) + 1j * g_asymmetric(rho_i, u_j, u_k)
        diag_ry = np.array([2.0 * norm_sf(float(u)) for u in u_vec], dtype=float)
        np.fill_diagonal(ry, diag_ry + 0j)
        slope_r = dg_drho_asymmetric(rho_r, u_j, u_k)
        slope_i = dg_drho_asymmetric(rho_i, u_j, u_k)
        if np.allclose(u_vec, u_vec[0]):
            u0 = float(u_vec[0])
            c0 = (2.0 / math.pi) * math.exp(-(u0 * u0))
            d0 = 2.0 * norm_sf(u0)
            bussgang_eff = (c0 / d0) ** 2
        else:
            bussgang_eff = float("nan")
    else:
        u0 = float(np.mean(kappa))
        u_vec = np.full(n_sensors, u0, dtype=float)
        ry = g_two_bit(rho_r, u0) + 1j * g_two_bit(rho_i, u0)
        diag_val = 1.0 + 16.0 * norm_sf(u0)
        np.fill_diagonal(ry, diag_val + 0j)
        slope_r = dg_drho_two_bit(rho_r, u0)
        slope_i = dg_drho_two_bit(rho_i, u0)
        c0 = (2.0 / math.pi) * (1.0 + 2.0 * math.exp(-0.5 * u0 * u0)) ** 2
        bussgang_eff = (c0 / diag_val) ** 2

    ry = 0.5 * (ry + ry.conj().T)
    np.fill_diagonal(slope_r, 0.0)
    np.fill_diagonal(slope_i, 0.0)

    if fixed_voltage and mode_norm != "1bit":
        if mode_norm == "1.5bit":
            duj_r = _dg_duj_asym(rho_r, u_vec[:, None], u_vec[None, :])
            duj_i = _dg_duj_asym(rho_i, u_vec[:, None], u_vec[None, :])
            duk_r = _dg_duj_asym(rho_r, u_vec[None, :], u_vec[:, None])
            duk_i = _dg_duj_asym(rho_i, u_vec[None, :], u_vec[:, None])
            diag_du = np.array([-2.0 * norm_pdf(float(u)) for u in u_vec], dtype=float)
        else:
            u0 = float(u_vec[0])
            du_r = _dg_du_two_bit(rho_r, u0)
            du_i = _dg_du_two_bit(rho_i, u0)
            duj_r = 0.5 * du_r
            duj_i = 0.5 * du_i
            duk_r = 0.5 * du_r
            duk_i = 0.5 * du_i
            diag_du = np.full(n_sensors, -16.0 * norm_pdf(u0), dtype=float)
        np.fill_diagonal(duj_r, 0.0)
        np.fill_diagonal(duj_i, 0.0)
        np.fill_diagonal(duk_r, 0.0)
        np.fill_diagonal(duk_i, 0.0)

    ry_derivs: list[np.ndarray] = []
    for d_rx in rx_derivs:
        d_diag = np.real(np.diag(d_rx))
        ratio = d_diag / diag_rx
        d_rho = d_rx / norm_denom - 0.5 * rho_c * (ratio[:, None] + ratio[None, :])
        d_ry = slope_r * np.real(d_rho) + 1j * (slope_i * np.imag(d_rho))
        if fixed_voltage and mode_norm != "1bit":
            du = -0.5 * u_vec * ratio
            d_ry += (duj_r * du[:, None] + duk_r * du[None, :]) + 1j * (
                duj_i * du[:, None] + duk_i * du[None, :]
            )
            np.fill_diagonal(d_ry, diag_du * du + 0j)
        else:
            np.fill_diagonal(d_ry, 0.0 + 0j)
        ry_derivs.append(0.5 * (d_ry + d_ry.conj().T))

    fim = _slepian_bangs_fim(ry, ry_derivs, n_snapshots)
    cov_theta = np.linalg.inv(fim)[:n_sources, :n_sources]
    var_rad2 = np.maximum(np.real(np.diag(cov_theta)), 0.0)
    crb_deg = np.rad2deg(np.sqrt(var_rad2))
    return {
        "crb_type": "bussgang_gaussian_surrogate_stochastic",
        "fim": fim,
        "crb_theta_rad2": var_rad2,
        "crb_theta_deg": crb_deg,
        "rmse_deg": float(np.sqrt(np.mean(crb_deg**2))),
        "bussgang_efficiency": float(bussgang_eff),
    }


bussgang_stochastic_doa_crb_quantized = stochastic_doa_crb_quantized


def _component_fisher_info(
    mu: np.ndarray,
    sigma0: float,
    threshold: float,
    mode: str,
) -> np.ndarray:
    """Exact per-real-component multinomial Fisher information d^2/dmu^2 [-log P]."""
    z = mu / sigma0
    u = threshold / sigma0
    sqrt2pi = math.sqrt(2.0 * math.pi)
    erfc_vec = np.frompyfunc(math.erfc, 1, 1)

    def _cdf(x: np.ndarray) -> np.ndarray:
        return (0.5 * erfc_vec(-x / math.sqrt(2.0))).astype(float)

    def _pdf(x: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * np.minimum(x * x, 700.0)) / sqrt2pi

    if mode == "1bit":
        p_pos = np.maximum(_cdf(z), 1e-30)
        p_neg = np.maximum(_cdf(-z), 1e-30)
        dp = _pdf(z) / sigma0
        return (dp * dp) * (1.0 / p_pos + 1.0 / p_neg)
    if mode == "1.5bit":
        p_pos = np.maximum(_cdf(z - u), 1e-30)
        p_neg = np.maximum(_cdf(-z - u), 1e-30)
        p_zero = np.maximum(_cdf(u - z) - _cdf(-u - z), 1e-30)
        dp_pos = _pdf(z - u) / sigma0
        dp_neg = -_pdf(-z - u) / sigma0
        dp_zero = -(_pdf(u - z) - _pdf(-u - z)) / sigma0
        return (dp_pos**2) / p_pos + (dp_neg**2) / p_neg + (dp_zero**2) / p_zero
    # 2-bit symmetric {-3, -1, +1, +3} with boundary 0 and +/-threshold
    p_m3 = np.maximum(_cdf(-u - z), 1e-30)
    p_m1 = np.maximum(_cdf(-z) - _cdf(-u - z), 1e-30)
    p_p1 = np.maximum(_cdf(u - z) - _cdf(-z), 1e-30)
    p_p3 = np.maximum(_cdf(z - u), 1e-30)
    dp_m3 = -_pdf(-u - z) / sigma0
    dp_m1 = (-_pdf(-z) + _pdf(-u - z)) / sigma0
    dp_p1 = (-_pdf(u - z) + _pdf(-z)) / sigma0
    dp_p3 = _pdf(z - u) / sigma0
    return (
        (dp_m3**2) / p_m3
        + (dp_m1**2) / p_m1
        + (dp_p1**2) / p_p1
        + (dp_p3**2) / p_p3
    )


def _quantized_ry_and_derivs(
    rx: np.ndarray,
    rx_derivs: list[np.ndarray],
    mode: str,
    kappa: float | np.ndarray,
    known_noise: bool,
    fixed_voltage: bool,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Compute exact quantized R_y, parameter derivatives, and Bussgang efficiency."""
    mode_norm = mode.lower().replace("-", "").replace("_", "")
    if mode_norm not in ("1bit", "1.5bit", "2bit"):
        raise ValueError(f"Unsupported mode: {mode}")
    if mode_norm == "1bit" and not known_noise:
        raise ValueError("1-bit quantization is scale-invariant; known_noise must be True.")

    n_sensors = rx.shape[0]
    diag_rx = np.maximum(np.real(np.diag(rx)), 1e-15)
    sqrt_d = np.sqrt(diag_rx)
    norm_denom = np.outer(sqrt_d, sqrt_d)
    rho_c = rx / norm_denom
    rho_r = np.real(rho_c)
    rho_i = np.imag(rho_c)

    if mode_norm == "1bit":
        u_vec = np.zeros(n_sensors, dtype=float)
        ry = (2.0 / math.pi) * (
            np.arcsin(np.clip(rho_r, -0.999999, 0.999999))
            + 1j * np.arcsin(np.clip(rho_i, -0.999999, 0.999999))
        )
        np.fill_diagonal(ry, 1.0 + 0j)
        slope_r = (2.0 / math.pi) / np.sqrt(np.maximum(1.0 - rho_r**2, 1e-12))
        slope_i = (2.0 / math.pi) / np.sqrt(np.maximum(1.0 - rho_i**2, 1e-12))
        bussgang_eff = (2.0 / math.pi) ** 2
    elif mode_norm == "1.5bit":
        u_vec = np.broadcast_to(np.asarray(kappa, dtype=float), (n_sensors,)).astype(float)
        u_j = u_vec[:, None]
        u_k = u_vec[None, :]
        ry = g_asymmetric(rho_r, u_j, u_k) + 1j * g_asymmetric(rho_i, u_j, u_k)
        diag_ry = np.array([2.0 * norm_sf(float(u)) for u in u_vec], dtype=float)
        np.fill_diagonal(ry, diag_ry + 0j)
        slope_r = dg_drho_asymmetric(rho_r, u_j, u_k)
        slope_i = dg_drho_asymmetric(rho_i, u_j, u_k)
        if np.allclose(u_vec, u_vec[0]):
            u0 = float(u_vec[0])
            c0 = (2.0 / math.pi) * math.exp(-(u0 * u0))
            d0 = 2.0 * norm_sf(u0)
            bussgang_eff = (c0 / d0) ** 2
        else:
            bussgang_eff = float("nan")
    else:
        u0 = float(np.mean(kappa))
        u_vec = np.full(n_sensors, u0, dtype=float)
        ry = g_two_bit(rho_r, u0) + 1j * g_two_bit(rho_i, u0)
        diag_val = 1.0 + 16.0 * norm_sf(u0)
        np.fill_diagonal(ry, diag_val + 0j)
        slope_r = dg_drho_two_bit(rho_r, u0)
        slope_i = dg_drho_two_bit(rho_i, u0)
        c0 = (2.0 / math.pi) * (1.0 + 2.0 * math.exp(-0.5 * u0 * u0)) ** 2
        bussgang_eff = (c0 / diag_val) ** 2

    ry = 0.5 * (ry + ry.conj().T)
    np.fill_diagonal(slope_r, 0.0)
    np.fill_diagonal(slope_i, 0.0)

    if fixed_voltage and mode_norm != "1bit":
        if mode_norm == "1.5bit":
            duj_r = _dg_duj_asym(rho_r, u_vec[:, None], u_vec[None, :])
            duj_i = _dg_duj_asym(rho_i, u_vec[:, None], u_vec[None, :])
            duk_r = _dg_duj_asym(rho_r, u_vec[None, :], u_vec[:, None])
            duk_i = _dg_duj_asym(rho_i, u_vec[None, :], u_vec[:, None])
            diag_du = np.array([-2.0 * norm_pdf(float(u)) for u in u_vec], dtype=float)
        else:
            u0 = float(u_vec[0])
            du_r = _dg_du_two_bit(rho_r, u0)
            du_i = _dg_du_two_bit(rho_i, u0)
            duj_r = 0.5 * du_r
            duj_i = 0.5 * du_i
            duk_r = 0.5 * du_r
            duk_i = 0.5 * du_i
            diag_du = np.full(n_sensors, -16.0 * norm_pdf(u0), dtype=float)
        np.fill_diagonal(duj_r, 0.0)
        np.fill_diagonal(duj_i, 0.0)
        np.fill_diagonal(duk_r, 0.0)
        np.fill_diagonal(duk_i, 0.0)

    ry_derivs: list[np.ndarray] = []
    for d_rx in rx_derivs:
        d_diag = np.real(np.diag(d_rx))
        ratio = d_diag / diag_rx
        d_rho = d_rx / norm_denom - 0.5 * rho_c * (ratio[:, None] + ratio[None, :])
        d_ry = slope_r * np.real(d_rho) + 1j * (slope_i * np.imag(d_rho))
        if fixed_voltage and mode_norm != "1bit":
            du = -0.5 * u_vec * ratio
            d_ry += (duj_r * du[:, None] + duk_r * du[None, :]) + 1j * (
                duj_i * du[:, None] + duk_i * du[None, :]
            )
            np.fill_diagonal(d_ry, diag_du * du + 0j)
        else:
            np.fill_diagonal(d_ry, 0.0 + 0j)
        ry_derivs.append(0.5 * (d_ry + d_ry.conj().T))
    return ry, ry_derivs, float(bussgang_eff)


def _rx_and_derivatives_2d(
    nx: int,
    ny: int,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
    source_powers: np.ndarray | float,
    noise_power: float,
    known_noise: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """2D URA covariance, derivatives wrt [u, v, p (, sigma_n^2)], and d(u,v)/d(az,el)."""
    x_pos, y_pos = ura_positions(nx, ny)
    az_arr = np.asarray(az_deg, dtype=float)
    el_arr = np.asarray(el_deg, dtype=float)
    az_rad = np.deg2rad(az_arr)
    el_rad = np.deg2rad(el_arr)
    n_sources = az_arr.size
    powers = np.broadcast_to(np.asarray(source_powers, dtype=float), (n_sources,)).astype(float)

    mat = ura_steering(nx, ny, az_arr, el_arr)
    d_mat_u = (-1j * math.pi * x_pos[:, None]) * mat
    d_mat_v = (-1j * math.pi * y_pos[:, None]) * mat
    rx = (mat * powers[None, :]) @ mat.conj().T + float(noise_power) * np.eye(x_pos.size, dtype=complex)
    rx = 0.5 * (rx + rx.conj().T)

    derivs: list[np.ndarray] = []
    for k in range(n_sources):
        ak = mat[:, k : k + 1]
        duk = d_mat_u[:, k : k + 1]
        d_u = powers[k] * (duk @ ak.conj().T + ak @ duk.conj().T)
        derivs.append(0.5 * (d_u + d_u.conj().T))
    for k in range(n_sources):
        ak = mat[:, k : k + 1]
        dvk = d_mat_v[:, k : k + 1]
        d_v = powers[k] * (dvk @ ak.conj().T + ak @ dvk.conj().T)
        derivs.append(0.5 * (d_v + d_v.conj().T))
    for k in range(n_sources):
        ak = mat[:, k : k + 1]
        d_p = ak @ ak.conj().T
        derivs.append(0.5 * (d_p + d_p.conj().T))
    if not known_noise:
        derivs.append(np.eye(x_pos.size, dtype=complex))

    # Jacobian T = d(u_1..u_K, v_1..v_K) / d(az_1..az_K, el_1..el_K)
    jac = np.zeros((2 * n_sources, 2 * n_sources), dtype=float)
    s_el, c_el = np.sin(el_rad), np.cos(el_rad)
    s_az, c_az = np.sin(az_rad), np.cos(az_rad)
    for k in range(n_sources):
        jac[k, k] = -s_el[k] * s_az[k]
        jac[k, n_sources + k] = c_el[k] * c_az[k]
        jac[n_sources + k, k] = s_el[k] * c_az[k]
        jac[n_sources + k, n_sources + k] = c_el[k] * s_az[k]
    return rx, derivs, jac


def _pack_2d_crb_result(
    fim_uv: np.ndarray,
    jac: np.ndarray,
    n_sources: int,
    crb_type: str,
    bussgang_eff: float | None = None,
) -> dict:
    cov_uv = np.linalg.inv(fim_uv)[: 2 * n_sources, : 2 * n_sources]
    cov_uv = 0.5 * (cov_uv + cov_uv.T)
    crb_u = np.maximum(np.real(np.diag(cov_uv[:n_sources, :n_sources])), 0.0)
    crb_v = np.maximum(np.real(np.diag(cov_uv[n_sources:, n_sources:])), 0.0)
    uv_rmse = float(np.sqrt(0.5 * np.mean(crb_u + crb_v)))

    tmp = np.linalg.solve(jac, cov_uv)
    cov_azel = np.linalg.solve(jac, tmp.T).T
    cov_azel = 0.5 * (cov_azel + cov_azel.T)
    crb_az_deg = np.rad2deg(np.sqrt(np.maximum(np.diag(cov_azel[:n_sources, :n_sources]), 0.0)))
    crb_el_deg = np.rad2deg(np.sqrt(np.maximum(np.diag(cov_azel[n_sources:, n_sources:]), 0.0)))
    az_rmse_deg = float(np.sqrt(np.mean(crb_az_deg**2)))
    el_rmse_deg = float(np.sqrt(np.mean(crb_el_deg**2)))
    joint_rmse_deg = float(math.sqrt(0.5 * (az_rmse_deg**2 + el_rmse_deg**2)))

    res = {
        "crb_type": crb_type,
        "fim_uv": fim_uv,
        "crb_u": crb_u,
        "crb_v": crb_v,
        "uv_rmse": uv_rmse,
        "crb_az_deg": crb_az_deg,
        "crb_el_deg": crb_el_deg,
        "az_rmse_deg": az_rmse_deg,
        "el_rmse_deg": el_rmse_deg,
        "joint_rmse_deg": joint_rmse_deg,
    }
    if bussgang_eff is not None:
        res["bussgang_efficiency"] = float(bussgang_eff)
    return res


def stochastic_2d_crb_unquantized(
    nx: int,
    ny: int,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
    source_powers: np.ndarray | float,
    noise_power: float,
    n_snapshots: int,
    known_noise: bool = True,
) -> dict:
    """Exact unquantized 2D URA stochastic Gaussian DOA-CRB in (u, v) and (az, el)."""
    n_sources = np.asarray(az_deg, dtype=float).size
    rx, derivs, jac = _rx_and_derivatives_2d(
        nx, ny, az_deg, el_deg, source_powers, noise_power, known_noise=known_noise
    )
    fim_uv = _slepian_bangs_fim(rx, derivs, n_snapshots)
    return _pack_2d_crb_result(fim_uv, jac, n_sources, "unquantized_stochastic_2d")


def stochastic_2d_crb_quantized(
    nx: int,
    ny: int,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
    source_powers: np.ndarray | float,
    noise_power: float,
    n_snapshots: int,
    mode: str = "1.5bit",
    kappa: float | np.ndarray = 0.4,
    known_noise: bool = True,
    fixed_voltage: bool = False,
) -> dict:
    """2D URA Bussgang / Gaussian-surrogate stochastic Q-CRB in (u, v) and (az, el)."""
    n_sources = np.asarray(az_deg, dtype=float).size
    rx, rx_derivs, jac = _rx_and_derivatives_2d(
        nx, ny, az_deg, el_deg, source_powers, noise_power, known_noise=known_noise
    )
    ry, ry_derivs, bussgang_eff = _quantized_ry_and_derivs(
        rx, rx_derivs, mode, kappa, known_noise=known_noise, fixed_voltage=fixed_voltage
    )
    fim_uv = _slepian_bangs_fim(ry, ry_derivs, n_snapshots)
    return _pack_2d_crb_result(
        fim_uv,
        jac,
        n_sources,
        "bussgang_gaussian_surrogate_stochastic_2d",
        bussgang_eff=bussgang_eff,
    )


def exact_conditional_doa_crb_quantized(
    positions: np.ndarray,
    angles_deg: np.ndarray,
    sources: np.ndarray,
    noise_power: float,
    threshold: float,
    mode: str = "1.5bit",
) -> dict:
    """Exact conditional multinomial DOA-CRB given deterministic waveforms (M > K)."""
    mode_norm = mode.lower().replace("-", "").replace("_", "")
    if mode_norm not in ("1bit", "1.5bit", "2bit"):
        raise ValueError(f"Unsupported mode: {mode}")

    pos = np.asarray(positions, dtype=float)
    ang_deg = np.asarray(angles_deg, dtype=float)
    ang_rad = np.deg2rad(ang_deg)
    s_mat = np.asarray(sources, dtype=complex)
    n_sources, n_snapshots = s_mat.shape
    if pos.size <= n_sources:
        raise ValueError("Conditional CRB requires n_sensors > n_sources")

    mat = steering(pos, ang_deg)
    d_mat = (-1j * math.pi * pos[:, None] * np.cos(ang_rad)[None, :]) * mat
    mu = mat @ s_mat
    sigma0 = math.sqrt(float(noise_power) / 2.0)

    info_r = _component_fisher_info(np.real(mu), sigma0, float(threshold), mode_norm)
    info_i = _component_fisher_info(np.imag(mu), sigma0, float(threshold), mode_norm)

    # Jacobians of mu(t) wrt [theta (K), s_R (K), s_I (K)]
    a_r, a_i = np.real(mat), np.imag(mat)
    # d mu_R / d theta_k = Re(d_mat[:, k] * s[k, t]) -> (M, K, P)
    dmu_r_dth = np.real(d_mat[:, :, None] * s_mat[None, :, :])
    dmu_i_dth = np.imag(d_mat[:, :, None] * s_mat[None, :, :])

    fim_theta = np.zeros((n_sources, n_sources), dtype=float)
    for t in range(n_snapshots):
        jr = dmu_r_dth[:, :, t]
        ji = dmu_i_dth[:, :, t]
        wr = info_r[:, t]
        wi = info_i[:, t]

        j_tt = (jr * wr[:, None]).T @ jr + (ji * wi[:, None]).T @ ji
        j_tsr = (jr * wr[:, None]).T @ a_r + (ji * wi[:, None]).T @ a_i
        j_tsi = (jr * wr[:, None]).T @ (-a_i) + (ji * wi[:, None]).T @ a_r
        j_ts = np.hstack([j_tsr, j_tsi])

        j_sr_sr = (a_r * wr[:, None]).T @ a_r + (a_i * wi[:, None]).T @ a_i
        j_si_si = (a_i * wr[:, None]).T @ a_i + (a_r * wi[:, None]).T @ a_r
        j_sr_si = (a_r * wr[:, None]).T @ (-a_i) + (a_i * wi[:, None]).T @ a_r
        j_ss = 0.5 * (
            np.block([[j_sr_sr, j_sr_si], [j_sr_si.T, j_si_si]])
            + np.block([[j_sr_sr, j_sr_si], [j_sr_si.T, j_si_si]]).T
        )
        # Skip snapshots where virtually all components lie >6 sigma from any threshold
        if float(np.trace(j_ss)) < 1e-12:
            continue
        eig_ss = np.linalg.eigvalsh(j_ss)
        if float(eig_ss[0]) > 1e-12 * max(float(eig_ss[-1]), 1.0):
            corr = np.linalg.solve(j_ss, j_ts.T)
        else:
            corr = np.linalg.pinv(j_ss, rcond=1e-10) @ j_ts.T
        fim_theta += j_tt - j_ts @ corr

    fim_theta = 0.5 * (fim_theta + fim_theta.T)
    eig_th = np.linalg.eigvalsh(fim_theta)
    if float(eig_th[0]) > 1e-12 * max(float(eig_th[-1]), 1.0):
        cov_theta = np.linalg.inv(fim_theta)
    else:
        cov_theta = np.linalg.pinv(fim_theta, rcond=1e-10)
    var_rad2 = np.maximum(np.diag(cov_theta), 0.0)
    crb_deg = np.rad2deg(np.sqrt(var_rad2))
    return {
        "crb_type": "exact_multinomial_conditional",
        "fim_theta": fim_theta,
        "crb_theta_rad2": var_rad2,
        "crb_theta_deg": crb_deg,
        "rmse_deg": float(np.sqrt(np.mean(crb_deg**2))),
    }
