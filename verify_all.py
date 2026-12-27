"""Self-contained verification suite for the 1.5-bit DOA project.

Checks:
1. Mathematical identities & numerical accuracy of ``src/quantizer.py`` against
   mpmath 40-digit quadrature, finite differences, CRB, and Monte Carlo draws.
2. Array geometry (1D & 2D URA), MUSIC / 2D Unitary ESPRIT recovery, and peak selection in ``src/arrays.py``.
3. Quantized DOA-CRB (1D & 2D ``src/crb.py``), non-Gaussian/heavy-tail CES & coherent snapshots,
   DC offset immunity, online adaptive threshold controllers, and Coarray IAA / SPICE / Toeplitz ADMM solvers (``src/solvers.py``).
4. Integrity of all 18 verified JSON files in ``results/``, all 16 IEEE vector figure
   sets (.pdf/.eps/.png) in ``figures/``, and preserved documentation in ``docs/``.

Usage:
    python verify_all.py --unit-only   # math, CRB & solver unit tests only
    python verify_all.py               # full unit + artifact verification
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.arrays import (
    CoarrayMUSIC,
    ULAMusic,
    URAMusic2D,
    URAUnitaryESPRIT,
    angles_to_uv,
    coprime_positions,
    fbss_covariance,
    matched_2d_doa_errors,
    matched_doa_metrics,
    nested_positions,
    rmse,
    select_music_peaks,
    simulate_ces_snapshots,
    simulate_snapshots,
    source_angles,
    steering,
    theoretical_correlation,
    theoretical_ura_covariance,
    uniform_angles,
    ura_steering,
    uv_to_angles,
)
from src.crb import (
    exact_conditional_doa_crb_quantized,
    stochastic_2d_crb_quantized,
    stochastic_2d_crb_unquantized,
    stochastic_doa_crb_quantized,
    stochastic_doa_crb_unquantized,
)
from src.quantizer import (
    _bvn_lower_orthant,
    asymptotic_var_asymmetric_rho,
    coarray_zero_lag_bias,
    crb_threshold_and_std,
    dg_drho,
    dg_drho_asymmetric,
    estimate_normalized_threshold,
    g_asymmetric,
    g_exact,
    g_two_bit,
    hermite_correlation,
    invert_asymmetric,
    multinomial_information,
    norm_cdf,
    normalized_u_from_zero_rate,
    pair_probabilities,
    quantize_complex,
    quantize_complex_2bit,
    quantize_real,
    recover_blind_asymmetric,
    recover_closed_form,
    recover_one_bit,
    recover_shrink_psd,
    recover_tsp_algorithm1,
    second_moment,
    tables,
    two_bit_table,
    zero_rate_with_dc_offset,
)
from src.solvers import (
    CoarraySparseSolvers,
    CoarrayToeplitzSolvers,
    OnlineRobbinsMonroController,
    PerSensorAdaptiveController,
    target_dead_zone_prob,
)


def _mp_bvn_lower(u: float, rho: float) -> float:
    mp.mp.dps = 40
    u_mp = mp.mpf(u)
    r_mp = mp.mpf(rho)
    base = (mp.mpf("0.5") * mp.erfc(u_mp / mp.sqrt(2))) ** 2
    if u == 0.0:
        return float(mp.mpf("0.25") + mp.asin(r_mp) / (2 * mp.pi))
    integral = mp.quad(lambda t: mp.exp(-(u_mp * u_mp) / (1 + mp.sin(t))), [0, mp.asin(r_mp)])
    return float(base + integral / (2 * mp.pi))


def check_quantizer_math() -> None:
    rho_grid = np.linspace(-0.99, 0.99, 199)
    arcsine = (2.0 / math.pi) * np.arcsin(rho_grid)
    assert float(np.max(np.abs(g_exact(rho_grid, 0.0) - arcsine))) < 1e-15

    max_bvn_err = 0.0
    for u in (0.0, 0.02, 0.4, 0.8, 1.5):
        for rho in (-0.999, -0.5, 0.0, 0.5, 0.999):
            max_bvn_err = max(max_bvn_err, abs(_bvn_lower_orthant(u, rho) - _mp_bvn_lower(u, rho)))
    assert max_bvn_err < 1e-14

    rho_h = np.linspace(-0.9, 0.9, 91)
    assert float(np.max(np.abs(hermite_correlation(rho_h, 0.4, order=10) - g_exact(rho_h, 0.4)))) < 5e-4
    assert float(np.max(np.abs(hermite_correlation(rho_h, 0.4, order=30) - g_exact(rho_h, 0.4)))) < 1e-5
    assert float(np.max(np.abs(hermite_correlation(rho_h, 0.4, order=70) - g_exact(rho_h, 0.4)))) < 1e-10

    eps = 1e-6
    for u in (0.0, 0.3, 0.8):
        r_test = np.linspace(-0.9, 0.9, 37)
        analytic = dg_drho(r_test, u)
        fd = (g_exact(r_test + eps, u) - g_exact(r_test - eps, u)) / (2.0 * eps)
        assert float(np.max(np.abs(analytic - fd) / np.maximum(np.abs(analytic), 1e-12))) < 1e-8

    tab = tables()
    assert np.all(np.diff(tab.g_table, axis=1) >= 0.0)
    for u in (0.0, 0.25, 0.4, 0.95):
        r_test = np.linspace(-0.95, 0.95, 95)
        g_ex = g_exact(r_test, u)
        assert float(np.max(np.abs(tab.g(r_test, u) - g_ex))) < 2e-5
        assert float(np.max(np.abs(tab.invert(g_ex, u) - r_test))) < 1e-4

    test_mat = np.array([[1.0, 0.3 - 0.2j], [0.3 + 0.2j, 1.0]])
    ry_1bit = (2.0 / math.pi) * (np.arcsin(np.real(test_mat)) + 1j * np.arcsin(np.imag(test_mat)))
    np.fill_diagonal(ry_1bit, 1.0 + 0j)
    assert float(np.max(np.abs(recover_one_bit(ry_1bit) - test_mat))) < 1e-14

    for u in (0.0, 0.4, 1.0):
        for rho in (-0.8, 0.0, 0.6):
            cells = pair_probabilities(u, rho)
            probs = np.array(list(cells.values()), dtype=float)
            assert np.all(probs >= 0.0) and abs(float(np.sum(probs)) - 1.0) < 1e-15
            mean_val = sum((a * b) * p for (a, b), p in cells.items())
            sec_val = sum((a * b) ** 2 * p for (a, b), p in cells.items())
            assert abs(mean_val - float(g_exact(rho, u))) < 1e-14
            assert abs(sec_val - float(second_moment(rho, u))) < 1e-14

    h = 1e-5
    for u in (0.2, 0.4, 0.8):
        for rho in (-0.6, 0.0, 0.5, 0.8):
            info_an = multinomial_information(u, rho)
            p_hi = pair_probabilities(u, rho + h)
            p_lo = pair_probabilities(u, rho - h)
            p_mid = pair_probabilities(u, rho)
            info_fd = sum(((p_hi[k] - p_lo[k]) / (2.0 * h)) ** 2 / p_mid[k] for k in p_mid if p_mid[k] > 1e-12)
            assert abs(info_an - info_fd) / max(info_an, 1e-12) < 1e-5

    for u in (0.05, 0.2, 0.4, 0.8, 1.5):
        p0 = 1.0 - 2.0 * (1.0 - norm_cdf(u))
        assert abs(normalized_u_from_zero_rate(p0) - u) < 1e-14

    rng = np.random.default_rng(12345)
    positions = np.array([0, 1, 2])
    angles = np.array([-20.0, 15.0])
    snapshots = simulate_snapshots(positions, angles, 3.0, 40000, rng)
    r_theory = theoretical_correlation(positions, angles, 3.0)
    sigma_comp = math.sqrt((2 * (10.0**0.3) + 1.0) / 2.0)
    q = quantize_complex(snapshots, 0.4 * sigma_comp)
    ry_mc = (q @ q.conj().T) / q.shape[1]
    ry_th = g_exact(np.real(r_theory), 0.4) + 1j * g_exact(np.imag(r_theory), 0.4)
    off_mask = ~np.eye(3, dtype=bool)
    assert float(np.max(np.abs(ry_mc[off_mask] - ry_th[off_mask]))) < 0.015
    assert abs(estimate_normalized_threshold(q) - 0.4) < 0.015

    assert float(np.max(np.abs(g_asymmetric(rho_grid, 0.4, 0.4) - g_exact(rho_grid, 0.4)))) < 1e-14
    mp.mp.dps = 40
    for uj, uk, r_val in ((0.2, 0.7, 0.5), (0.3, 0.9, -0.6), (0.0, 0.7, 0.8)):
        uj_m, uk_m, r_m = mp.mpf(uj), mp.mpf(uk), mp.mpf(r_val)
        mp_g = float(
            (1 / mp.pi)
            * mp.quad(
                lambda t: mp.exp(-((uj_m - uk_m) ** 2) / (2 * mp.cos(t) ** 2) - (uj_m * uk_m) / (1 + mp.sin(t)))
                + mp.exp(-((uj_m - uk_m) ** 2) / (2 * mp.cos(t) ** 2) - (uj_m * uk_m) / (1 - mp.sin(t))),
                [0, mp.asin(r_m)],
            )
        )
        assert abs(float(g_asymmetric(r_val, uj, uk)) - mp_g) < 1e-13

    for uj, uk in ((0.2, 0.7), (0.4, 1.1)):
        r_t = np.linspace(-0.85, 0.85, 19)
        fd_a = (g_asymmetric(r_t + 1e-6, uj, uk) - g_asymmetric(r_t - 1e-6, uj, uk)) / 2e-6
        an_a = dg_drho_asymmetric(r_t, uj, uk)
        assert float(np.max(np.abs(fd_a - an_a) / np.maximum(np.abs(an_a), 1e-12))) < 1e-8
        assert float(np.max(np.abs(invert_asymmetric(g_asymmetric(r_t, uj, uk), uj, uk) - r_t))) < 1e-10

    rng_crb = np.random.default_rng(777)
    sig_hats = []
    for _ in range(1000):
        xc = 1.5 * (rng_crb.standard_normal(400) + 1j * rng_crb.standard_normal(400))
        yc = quantize_complex(xc, 0.4 * 1.5)
        sig_hats.append((0.4 * 1.5) / max(estimate_normalized_threshold(yc), 1e-3))
    th_std_sig = crb_threshold_and_std(0.4, 1.5, 400)["std_sigma"]
    assert abs(float(np.std(sig_hats)) - th_std_sig) / th_std_sig < 0.10

    rho_plug = []
    for _ in range(1000):
        z1 = rng_crb.standard_normal(800)
        z2 = rng_crb.standard_normal(800)
        y1 = quantize_real(z1, 0.3)
        y2 = quantize_real(0.5 * z1 + math.sqrt(0.75) * z2, 0.7)
        u1h = max(normalized_u_from_zero_rate(float(np.mean(np.abs(y1) <= 1e-12))), 1e-3)
        u2h = max(normalized_u_from_zero_rate(float(np.mean(np.abs(y2) <= 1e-12))), 1e-3)
        rho_plug.append(float(invert_asymmetric(float(np.mean(y1 * y2)), u1h, u2h)))
    th_std_rho = asymptotic_var_asymmetric_rho(0.5, 0.3, 0.7, 400)["std_plug_in"]
    assert abs(float(np.std(rho_plug)) - th_std_rho) / th_std_rho < 0.10

    q_short = quantize_complex(simulate_snapshots(positions, angles, 0.0, 25, rng), 0.4)
    sh_cov, lam = recover_shrink_psd(q_short, 0.4)
    assert 0.0 <= lam <= 1.0 and float(np.min(np.linalg.eigvalsh(0.5 * (sh_cov + sh_cov.conj().T)))) >= 1e-6 - 1e-12
    assert coarray_zero_lag_bias(0.4)["zero_lag_excess"] > 0.0

    t2 = two_bit_table()
    r2_test = np.linspace(-0.95, 0.95, 41)
    assert float(np.max(np.abs(t2.g(r2_test, 0.7) - g_two_bit(r2_test, 0.7)))) < 5e-4
    assert float(np.max(np.abs(t2.invert(g_two_bit(r2_test, 0.7), 0.7) - r2_test))) < 1e-4

    q2_mc = quantize_complex_2bit(snapshots, 0.7 * sigma_comp)
    ry2_mc = (q2_mc @ q2_mc.conj().T) / q2_mc.shape[1]
    ry2_th = g_two_bit(np.real(r_theory), 0.7) + 1j * g_two_bit(np.imag(r_theory), 0.7)
    assert float(np.max(np.abs(ry2_mc[off_mask] - ry2_th[off_mask]))) < 0.05

    tsp_fly = recover_tsp_algorithm1(q, 0.4, order=10, max_iter=200, precompute_hermite=False)
    tsp_pre = recover_tsp_algorithm1(q, 0.4, order=10, max_iter=200, precompute_hermite=True)
    assert float(np.max(np.abs(tsp_fly - tsp_pre))) < 1e-10
    assert float(np.max(np.abs(tsp_pre - recover_closed_form(ry_mc, 0.4)))) < 5e-3

    # Verify complex power scaling 2 * sigma_comp^2 in recover_blind_asymmetric
    blind_chk = recover_blind_asymmetric(q, 0.4 * sigma_comp)
    assert np.allclose(np.real(np.diag(blind_chk["cov_matrix"])), 2.0 * (blind_chk["sigmas"] ** 2))
    true_complex_pow = 2.0 * (10.0**0.3) + 1.0
    est_complex_pow = float(np.mean(np.real(np.diag(blind_chk["cov_matrix"]))))
    assert abs(est_complex_pow - true_complex_pow) / true_complex_pow < 0.05
    print("[PASS] quantizer math checks")


def check_arrays_and_music() -> None:
    nested = nested_positions(5, 5)
    coprime = coprime_positions(3, 5)
    assert nested.size == 10 and coprime.size == 10

    angles_12 = source_angles(12)
    music_nested = CoarrayMUSIC(nested, 12)
    music_coprime = CoarrayMUSIC(coprime, 12)
    assert music_nested.half_length == 29 and music_coprime.half_length == 17

    ula_angles = uniform_angles(6)
    assert rmse(ULAMusic(10, 6).estimate(theoretical_correlation(np.arange(10), ula_angles, 0.0)), ula_angles) < 0.015
    cov_n0 = theoretical_correlation(nested, angles_12, 0.0)
    cov_c0 = theoretical_correlation(coprime, angles_12, 0.0)
    assert rmse(music_nested.estimate(cov_n0), angles_12) < rmse(music_nested.estimate(cov_n0, parabolic=False), angles_12)
    assert rmse(music_coprime.estimate(cov_c0), angles_12) < rmse(music_coprime.estimate(cov_c0, parabolic=False), angles_12)
    assert rmse(music_nested.estimate(cov_n0), angles_12) < 0.025
    assert rmse(music_coprime.estimate(cov_c0), angles_12) < 0.025

    grid = np.linspace(-90.0, 90.0, 1801)
    spec = np.zeros_like(grid)
    spec[398:403] = [5.0, 9.0, 10.0, 9.0, 5.0]
    spec[1199:1202] = [1.0, 2.0, 1.0]
    est = select_music_peaks(spec, grid, n_sources=3, parabolic=False)
    assert np.isclose(grid[1200], est[-1], atol=1e-9)

    cov_nested = theoretical_correlation(nested, angles_12, 0.0)
    ry_n = g_exact(np.real(cov_nested), 0.4) + 1j * g_exact(np.imag(cov_nested), 0.4)
    np.fill_diagonal(ry_n, 1.0 + 0j)
    assert rmse(music_nested.estimate(recover_closed_form(ry_n, 0.4)), angles_12) < 0.05

    cov_coprime = theoretical_correlation(coprime, angles_12, 0.0)
    test_cov = cov_coprime + 0.01 * np.eye(len(coprime))
    sub_len = music_coprime.half_length + 1
    co_ref = np.array([np.mean([test_cov[i, j] for i, j in pairs]) for pairs in music_coprime.lag_pairs])
    sm_ref = np.zeros((sub_len, sub_len), dtype=complex)
    for s in range(sub_len):
        blk = co_ref[s : s + sub_len]
        sm_ref += np.outer(blk, blk.conj())
    sm_ref = 0.5 * (sm_ref / sub_len + (sm_ref / sub_len).conj().T)
    assert float(np.max(np.abs(music_coprime.smoothed_covariance(test_cov) - sm_ref))) < 1e-14

    # 2D URA coordinate roundtrip, Kronecker steering, Unitary ESPRIT & Coarse-to-Fine MUSIC
    az_2d = np.array([-65.0, -15.0, 40.0, 130.0])
    el_2d = np.array([30.0, 45.0, 35.0, 50.0])
    u_2d, v_2d = angles_to_uv(az_2d, el_2d)
    az_rt, el_rt = uv_to_angles(u_2d, v_2d)
    assert float(np.max(np.abs(az_rt - az_2d))) < 1e-12
    assert float(np.max(np.abs(el_rt - el_2d))) < 1e-12

    a_ura = ura_steering(4, 4, az_2d, el_2d)
    a_kron = np.column_stack([
        np.kron(
            np.exp(-1j * math.pi * np.arange(4) * u_2d[k]),
            np.exp(-1j * math.pi * np.arange(4) * v_2d[k]),
        )
        for k in range(4)
    ])
    assert float(np.max(np.abs(a_ura - a_kron))) < 1e-14

    cov_ura = theoretical_ura_covariance(4, 4, az_2d, el_2d, np.ones(4), noise_power=1.0)
    az_es, el_es = URAUnitaryESPRIT(4, 4, 4).estimate(cov_ura)
    assert matched_2d_doa_errors(az_es, el_es, az_2d, el_2d)["joint_rmse_deg"] < 1e-9
    az_m2, el_m2 = URAMusic2D(4, 4, 4).estimate(cov_ura)
    assert matched_2d_doa_errors(az_m2, el_m2, az_2d, el_2d)["joint_rmse_deg"] < 0.05
    print("[PASS] arrays and MUSIC checks")


def check_crb_and_extensions() -> None:
    pos_ula = np.arange(12)
    ang_6 = uniform_angles(6)
    p_low = np.full(6, 10.0 ** (-20.0 / 10.0))
    crb_u = stochastic_doa_crb_unquantized(pos_ula, ang_6, p_low, 1.0, 200)["rmse_deg"]
    for mode, kv, target_ratio in (("1bit", 0.0, math.pi / 2.0), ("1.5bit", 0.4, 1.270354), ("2bit", 0.7, 1.162685)):
        crb_q = stochastic_doa_crb_quantized(pos_ula, ang_6, p_low, 1.0, 200, mode=mode, kappa=kv)["rmse_deg"]
        assert abs(crb_q / crb_u - target_ratio) < 0.02

    nested = nested_positions()
    ang_12 = source_angles(12)
    p_0 = np.ones(12)
    cu = stochastic_doa_crb_unquantized(nested, ang_12, p_0, 1.0, 200)["rmse_deg"]
    c2 = stochastic_doa_crb_quantized(nested, ang_12, p_0, 1.0, 200, mode="2bit", kappa=0.7)["rmse_deg"]
    c15 = stochastic_doa_crb_quantized(nested, ang_12, p_0, 1.0, 200, mode="1.5bit", kappa=0.4)["rmse_deg"]
    c1_res = stochastic_doa_crb_quantized(nested, ang_12, p_0, 1.0, 200, mode="1bit")
    c1 = c1_res["rmse_deg"]
    assert c1_res["crb_type"] == "bussgang_gaussian_surrogate_stochastic"
    assert cu < c2 < c15 < c1

    rng = np.random.default_rng(999)
    srcs = math.sqrt(0.5) * (rng.standard_normal((4, 60)) + 1j * rng.standard_normal((4, 60)))
    cond_res = exact_conditional_doa_crb_quantized(np.arange(10), uniform_angles(4), srcs, 1.0, 0.4 * math.sqrt(2.5), mode="1.5bit")
    assert cond_res["crb_type"] == "exact_multinomial_conditional"
    assert math.isfinite(cond_res["rmse_deg"]) and cond_res["rmse_deg"] > 0.0

    for mod in ("qpsk", "16qam"):
        snap_m = simulate_snapshots(np.arange(4), np.array([-10.0, 15.0]), 0.0, 20000, rng, modulation=mod)
        assert abs(float(np.mean(np.abs(snap_m) ** 2)) - 3.0) < 0.08

    dc_chk = zero_rate_with_dc_offset(0.4, 0.05)
    assert abs(dc_chk["p0_exact"] - dc_chk["p0_taylor2"]) < 1e-4

    for pos in (nested, coprime_positions()):
        s = CoarraySparseSolvers(CoarrayMUSIC(pos, 12), grid_step_deg=0.5)
        cov_t = theoretical_correlation(pos, ang_12, 10.0)
        assert rmse(s.estimate_iaa(cov_t), ang_12) < 0.5
        assert rmse(s.estimate_spice(cov_t), ang_12) < 0.5

        t_solver = CoarrayToeplitzSolvers(pos, 12)
        assert rmse(t_solver.estimate_music(t_solver.dykstra_toeplitz_psd(cov_t)), ang_12) < 0.05
        assert rmse(t_solver.estimate_music(t_solver.admm_toeplitz_psd(cov_t)), ang_12) < 0.05
        assert rmse(t_solver.estimate_music(t_solver.admm_spa(cov_t)), ang_12) < 0.05

    c_coh = np.eye(4, dtype=complex)
    c_coh[0, 1] = 1.0
    c_coh[1, 0] = 1.0
    ang_4 = np.array([-35.0, -10.0, 15.0, 42.0])
    snap_coh = simulate_snapshots(np.arange(10), ang_4, 15.0, 600, rng, source_corr=c_coh)
    cov_coh = (snap_coh @ snap_coh.conj().T) / 600.0
    assert rmse(ULAMusic(10, 4).estimate_fbss(cov_coh, 7), ang_4) < 0.25

    snap_ces = simulate_ces_snapshots(np.arange(6), np.array([-20.0, 20.0]), 10.0, 500, rng, nu=3.0)
    assert snap_ces.shape == (6, 500) and np.all(np.isfinite(snap_ces))

    mm_over = matched_doa_metrics(np.array([-50.0, -30.0, -10.0, 10.0, 30.0, 50.0, 75.0]), np.array([-50.0, -30.0, -10.0, 10.0, 30.0, 50.0]), 20.0)
    assert mm_over["matched_rmse_deg"] < 1e-12 and mm_over["spurious_far"] == 1.0
    mm_under = matched_doa_metrics(np.array([-50.0, -10.0, 10.0, 30.0, 50.0]), np.array([-50.0, -30.0, -10.0, 10.0, 30.0, 50.0]), 20.0)
    assert mm_under["matched_rmse_deg"] < 1e-12 and mm_under["n_missed"] == 1.0

    # Online adaptive comparator threshold controllers (strict causality & convergence)
    assert abs(target_dead_zone_prob(0.4) - (1.0 - 2.0 * (1.0 - norm_cdf(0.4)))) < 1e-15
    x_a = simulate_snapshots(np.arange(6), np.array([-20.0, 20.0]), 0.0, 100, rng)
    x_b = x_a.copy()
    x_b[:, 50:] = 100.0 * rng.standard_normal((6, 50))
    ya_rm, va_rm = OnlineRobbinsMonroController(0.8, target_kappa=0.4, step_size=0.25).quantize_stream(x_a)
    yb_rm, vb_rm = OnlineRobbinsMonroController(0.8, target_kappa=0.4, step_size=0.25).quantize_stream(x_b)
    assert np.array_equal(ya_rm[:, :50], yb_rm[:, :50]) and np.array_equal(va_rm[:50], vb_rm[:50])
    ya_ps, va_ps = PerSensorAdaptiveController(0.8, n_sensors=6, target_kappa=0.4, step_size=0.12).quantize_stream(x_a)
    yb_ps, vb_ps = PerSensorAdaptiveController(0.8, n_sensors=6, target_kappa=0.4, step_size=0.12).quantize_stream(x_b)
    assert np.array_equal(ya_ps[:, :50], yb_ps[:, :50]) and np.array_equal(va_ps[:, :50], vb_ps[:, :50])

    # Stationary convergence from 3x initial threshold error
    sig_stat = 1.5
    x_stat = sig_stat * (rng.standard_normal((10, 600)) + 1j * rng.standard_normal((10, 600)))
    _, v_stat = OnlineRobbinsMonroController(3.0 * 0.4 * sig_stat, target_kappa=0.4, step_size=0.25).quantize_stream(x_stat)
    assert abs(float(np.mean(v_stat[300:])) / sig_stat - 0.4) < 0.08

    # Per-sensor heterogeneous gain equalization
    gains = np.array([0.35, 0.6, 1.0, 1.4, 2.0, 2.8], dtype=float)
    x_het = (gains[:, None] * sig_stat) * (rng.standard_normal((6, 1000)) + 1j * rng.standard_normal((6, 1000)))
    _, v_het = PerSensorAdaptiveController(0.4 * sig_stat, n_sensors=6, target_kappa=0.4, step_size=0.12).quantize_stream(x_het)
    kappa_tail = np.mean(v_het[:, 600:], axis=1) / (gains * sig_stat)
    assert float(np.max(np.abs(kappa_tail - 0.4))) < 0.08

    # 2D URA Bussgang Stochastic Q-CRB checks
    az_2d = np.array([-65.0, -15.0, 40.0, 130.0])
    el_2d = np.array([30.0, 45.0, 35.0, 50.0])
    p_low_2d = np.full(4, 10.0 ** (-30.0 / 10.0))
    c2d_u_low = stochastic_2d_crb_unquantized(4, 4, az_2d, el_2d, p_low_2d, 1.0, 200)["joint_rmse_deg"]
    for mode, kv, target_ratio in (("1bit", 0.0, math.pi / 2.0), ("1.5bit", 0.4, 1.270354), ("2bit", 0.7, 1.162685)):
        c2d_q = stochastic_2d_crb_quantized(4, 4, az_2d, el_2d, p_low_2d, 1.0, 200, mode=mode, kappa=kv)["joint_rmse_deg"]
        assert abs(c2d_q / c2d_u_low - target_ratio) < 0.01

    p0_2d = np.ones(4)
    c2d_u = stochastic_2d_crb_unquantized(4, 4, az_2d, el_2d, p0_2d, 1.0, 200)
    c2d_2 = stochastic_2d_crb_quantized(4, 4, az_2d, el_2d, p0_2d, 1.0, 200, mode="2bit", kappa=0.7)
    c2d_15 = stochastic_2d_crb_quantized(4, 4, az_2d, el_2d, p0_2d, 1.0, 200, mode="1.5bit", kappa=0.4)
    c2d_1 = stochastic_2d_crb_quantized(4, 4, az_2d, el_2d, p0_2d, 1.0, 200, mode="1bit")
    assert c2d_1["crb_type"] == "bussgang_gaussian_surrogate_stochastic_2d"
    assert c2d_u["joint_rmse_deg"] < c2d_2["joint_rmse_deg"] < c2d_15["joint_rmse_deg"] < c2d_1["joint_rmse_deg"]

    # Cross-check Jacobian transform against direct finite-difference (az, el) FIM
    from src.crb import _slepian_bangs_fim

    eps_r = 1e-6
    eps_d = math.degrees(eps_r)
    rx0 = theoretical_ura_covariance(4, 4, az_2d, el_2d, p0_2d, 1.0)
    derivs_direct = []
    for k in range(4):
        az_p, az_m = az_2d.copy(), az_2d.copy()
        az_p[k] += eps_d
        az_m[k] -= eps_d
        derivs_direct.append((theoretical_ura_covariance(4, 4, az_p, el_2d, p0_2d, 1.0) - theoretical_ura_covariance(4, 4, az_m, el_2d, p0_2d, 1.0)) / (2.0 * eps_r))
    for k in range(4):
        el_p, el_m = el_2d.copy(), el_2d.copy()
        el_p[k] += eps_d
        el_m[k] -= eps_d
        derivs_direct.append((theoretical_ura_covariance(4, 4, az_2d, el_p, p0_2d, 1.0) - theoretical_ura_covariance(4, 4, az_2d, el_m, p0_2d, 1.0)) / (2.0 * eps_r))
    a_ura = ura_steering(4, 4, az_2d, el_2d)
    for k in range(4):
        ak = a_ura[:, k : k + 1]
        derivs_direct.append(ak @ ak.conj().T)
    cov_direct = np.linalg.inv(_slepian_bangs_fim(rx0, derivs_direct, 200))[:8, :8]
    az_d = np.rad2deg(np.sqrt(np.diag(cov_direct[:4, :4])))
    el_d = np.rad2deg(np.sqrt(np.diag(cov_direct[4:, 4:])))
    joint_d = math.sqrt(0.5 * (float(np.mean(az_d**2)) + float(np.mean(el_d**2))))
    assert abs(c2d_u["joint_rmse_deg"] - joint_d) < 1e-8
    print("[PASS] CRB and IEEE extension checks")


def _assert_all_finite(node, path: str = "") -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            _assert_all_finite(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(node, float):
        assert math.isfinite(node), f"Non-finite float at {path}: {node}"


def check_outputs() -> None:
    results_dir = ROOT / "results"
    expected_jsons = (
        "ula_baseline_kappa04.json",
        "fisher_kappa.json",
        "february_threshold.json",
        "sparse_extensions.json",
        "upgrade1_blind_calibration.json",
        "upgrade2_shrink_psd_coarray.json",
        "upgrade3_ieee_benchmark.json",
        "exp1_doa_crb.json",
        "exp2_robustness_suite.json",
        "exp3_nonmusic_baseline.json",
        "exp4_shrink_ablation.json",
        "exp09_pareto_toeplitz.json",
        "exp10_coherent_and_mismatch.json",
        "exp11_heavy_tail_ces.json",
        "exp12_bit_budget_and_ci.json",
        "exp13_kappa_optimality.json",
        "exp14_adaptive_threshold.json",
        "exp15_2d_ura.json",
    )
    loaded = {}
    for jname in expected_jsons:
        jp = results_dir / jname
        assert jp.exists(), f"Missing JSON: {jp}"
        data = json.loads(jp.read_text(encoding="utf-8"))
        _assert_all_finite(data, jname)
        loaded[jname] = data

    assert loaded["ula_baseline_kappa04.json"]["section_v_e_snr"]["n_trials"] == 500
    assert loaded["february_threshold.json"]["n_trials"] == 500
    assert loaded["sparse_extensions.json"]["sparse_tracking"]["n_trials"] == 500
    assert loaded["upgrade1_blind_calibration.json"]["n_trials"] == 500
    assert loaded["upgrade3_ieee_benchmark.json"]["n_trials_sparse"] == 500
    assert loaded["exp09_pareto_toeplitz.json"]["n_trials"] == 500
    assert loaded["exp10_coherent_and_mismatch.json"]["n_trials"] == 500
    assert loaded["exp11_heavy_tail_ces.json"]["n_trials"] == 500
    assert loaded["exp12_bit_budget_and_ci.json"]["n_trials"] == 500
    assert loaded["exp12_bit_budget_and_ci.json"]["n_boot"] == 20000
    assert all(r["rmse_diff_a_minus_b"]["significant_95"] or r["median_diff_a_minus_b"]["significant_95"] for r in loaded["exp12_bit_budget_and_ci.json"]["paired_bootstrap_cis"])
    assert loaded["exp13_kappa_optimality.json"]["n_trials"] == 500
    assert all(r["crb_at_0p4_deg"] < r["crb_at_1bit_deg"] for r in loaded["exp13_kappa_optimality.json"]["optimality_summary"])

    e14 = loaded["exp14_adaptive_threshold.json"]
    assert e14["n_trials"] == 500
    s1_tm = e14["step_snr"]["tracking_metrics"]
    assert s1_tm["online_rm"]["mae_kappa"] < s1_tm["per_sensor"]["mae_kappa"] < s1_tm["frozen"]["mae_kappa"] < s1_tm["blockwise"]["mae_kappa"]
    assert e14["step_snr"]["doa_segments"]["online_rm"][3]["rmse_deg"] < e14["step_snr"]["doa_segments"]["blockwise"][3]["rmse_deg"]
    assert e14["step_snr_nested"]["doa_overall"]["online_rm"]["rmse_deg"] < e14["step_snr_nested"]["doa_overall"]["one_bit"]["rmse_deg"]
    s2_tm = e14["continuous_fading"]["tracking_metrics"]
    assert s2_tm["online_rm"]["mae_kappa"] < s2_tm["per_sensor"]["mae_kappa"] < s2_tm["frozen"]["mae_kappa"] < s2_tm["blockwise"]["mae_kappa"]
    s3_tm = e14["per_sensor_drift"]["tracking_metrics"]
    s3_doa = e14["per_sensor_drift"]["doa_steady_w2_w4"]
    assert s3_tm["per_sensor"]["sensor_std_steady"] < s3_tm["online_rm"]["sensor_std_steady"]
    assert s3_doa["per_sensor"]["rmse_deg"] < s3_doa["online_rm"]["rmse_deg"]
    assert s3_doa["per_sensor"]["rmse_deg"] < s3_doa["frozen"]["rmse_deg"]

    e15 = loaded["exp15_2d_ura.json"]
    assert e15["n_trials"] == 500
    r0_2d = next(r for r in e15["snr_sweep"] if r["snr_db"] == 0.0)["methods"]
    assert r0_2d["shrink_psd_1p5"]["joint_rmse_deg"] < r0_2d["one_bit"]["joint_rmse_deg"]
    rp25 = next(r for r in e15["short_snapshots"] if r["n_snapshots"] == 25)["methods"]
    assert rp25["shrink_psd_1p5"]["joint_rmse_deg"] <= rp25["recon_1p5"]["joint_rmse_deg"]
    rm30 = next(r for r in e15["gain_mismatch"] if abs(r["sigma_g"] - 0.30) < 1e-9)["methods"]
    assert rm30["blind_asym_1p5"]["joint_rmse_deg"] < rm30["recon_1p5"]["joint_rmse_deg"]
    assert rm30["blind_asym_1p5"]["joint_rmse_deg"] < rm30["one_bit"]["joint_rmse_deg"]

    for row in loaded["exp1_doa_crb.json"]["ula_12x6"]:
        for m_emp, m_crb in (
            ("unquantized", "unquantized"),
            ("recon_1bit", "1bit"),
            ("recon_1p5", "1.5bit"),
            ("recon_2bit", "2bit"),
        ):
            assert row["methods"][m_emp]["rmse_deg"] >= 0.95 * row["stochastic_crb_deg"][m_crb]

    fig_dir = ROOT / "figures"
    stems = (
        "fig1_ula_coarray_crb",
        "fig2_blind_crb_and_fig9",
        "fig3_shrink_pre_vs_post_ablation",
        "fig4_asymptotic_zero_bias",
        "fig5_1_1p5_2bit_sparse",
        "fig6_nonmusic_spice_iaa",
        "fig7_robustness_unequal_mod",
        "fig8_robustness_dc_offset",
        "fig9_tracking_and_runtime",
        "fig10_pareto_toeplitz",
        "fig11_coherent_and_mismatch",
        "fig12_heavy_tail_ces",
        "fig13_bit_budget_and_ci",
        "fig14_kappa_optimality",
        "fig15_adaptive_threshold",
        "fig16_2d_ura",
    )
    for stem in stems:
        for ext_fmt in ("pdf", "eps", "png"):
            fp = fig_dir / f"{stem}.{ext_fmt}"
            assert fp.exists() and fp.stat().st_size > 1000, f"Invalid figure: {fp}"

    docs_dir = ROOT / "docs"
    assert (docs_dir / "manuscript_draft.md").exists()
    assert (docs_dir / "experiments_summary.md").exists()
    for log_name in (
        "2026-11_ula_baseline.md",
        "2026-12_2027-01_fisher_kappa.md",
        "2027-02_february_threshold.md",
        "2027-03_march_sparse.md",
        "2027-04_april_dissertation.md",
        "2027-04_sparse_extensions.md",
        "2027-05_upgrades_summary.md",
        "2027-06_ieee_experiments_summary.md",
    ):
        assert (docs_dir / "monthly_logs" / log_name).exists(), f"Missing monthly log: {log_name}"

    for md_path in ROOT.rglob("*.md"):
        content = md_path.read_text(encoding="utf-8")
        assert "file:///" not in content, f"Local absolute file:/// link found in {md_path}"

    print("[PASS] output JSON, figures, and docs checks")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true", help="Skip output JSON/figure/docs checks.")
    args = parser.parse_args()

    check_quantizer_math()
    check_arrays_and_music()
    check_crb_and_extensions()
    if not args.unit_only:
        check_outputs()
    print("ALL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
