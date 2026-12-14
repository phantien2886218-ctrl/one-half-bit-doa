"""Self-contained verification suite for the 1.5-bit DOA dissertation project.

Checks:
1. Mathematical identities and numerical accuracy of ``quantizer.py`` against
   mpmath high-precision quadrature, finite differences, and Monte Carlo draws.
2. Array geometry, MUSIC covariance recovery, and peak selection in ``arrays.py``.
3. Output JSON integrity (finite numbers, schema consistency) and PNG artifacts
   across all five monthly experiment directories.

Usage:
    python verify_all.py --unit-only   # before re-running monthly scripts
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

import bootstrap  # noqa: F401
from arrays import (
    CoarrayMUSIC,
    coprime_positions,
    nested_positions,
    rmse,
    select_music_peaks,
    simulate_snapshots,
    source_angles,
    theoretical_correlation,
)
from crb import (
    exact_conditional_doa_crb_quantized,
    stochastic_doa_crb_quantized,
    stochastic_doa_crb_unquantized,
)
from exp3_nonmusic_baseline import CoarraySparseSolvers
from quantizer import (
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
    ledoit_wolf_shrink_cov,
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
    recover_two_bit,
    second_moment,
    tables,
    two_bit_table,
    zero_rate_with_dc_offset,
)
from ula_baseline import ULAMusic, sample_covariance, uniform_angles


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
    # 1. 1-bit arcsine limit at u = 0
    rho_grid = np.linspace(-0.99, 0.99, 199)
    arcsine = (2.0 / math.pi) * np.arcsin(rho_grid)
    err_zero = float(np.max(np.abs(g_exact(rho_grid, 0.0) - arcsine)))
    assert err_zero < 1e-15, f"u=0 arcsine mismatch: {err_zero}"

    # 2. _bvn_lower_orthant vs mpmath high-precision quadrature
    max_bvn_err = 0.0
    for u in (0.0, 0.02, 0.4, 0.8, 1.5):
        for rho in (-0.999, -0.5, 0.0, 0.5, 0.999):
            err = abs(_bvn_lower_orthant(u, rho) - _mp_bvn_lower(u, rho))
            max_bvn_err = max(max_bvn_err, err)
    assert max_bvn_err < 1e-14, f"_bvn_lower_orthant vs mpmath error: {max_bvn_err}"

    # 3. Hermite series (TSP 2025 eq. 14) vs g_exact
    rho_h = np.linspace(-0.9, 0.9, 91)
    err_h10 = float(np.max(np.abs(hermite_correlation(rho_h, 0.4, order=10) - g_exact(rho_h, 0.4))))
    err_h30 = float(np.max(np.abs(hermite_correlation(rho_h, 0.4, order=30) - g_exact(rho_h, 0.4))))
    err_h70 = float(np.max(np.abs(hermite_correlation(rho_h, 0.4, order=70) - g_exact(rho_h, 0.4))))
    assert err_h10 < 5e-4, f"Hermite order-10 error too large: {err_h10}"
    assert err_h30 < 1e-5, f"Hermite order-30 error too large: {err_h30}"
    assert err_h70 < 1e-10, f"Hermite order-70 error too large: {err_h70}"

    # 4. Price derivative dg_drho vs central finite difference
    eps = 1e-6
    for u in (0.0, 0.3, 0.8):
        r_test = np.linspace(-0.9, 0.9, 37)
        analytic = dg_drho(r_test, u)
        fd = (g_exact(r_test + eps, u) - g_exact(r_test - eps, u)) / (2.0 * eps)
        rel = float(np.max(np.abs(analytic - fd) / np.maximum(np.abs(analytic), 1e-12)))
        assert rel < 1e-8, f"dg_drho mismatch at u={u}: {rel}"

    # 5. CorrelationTables accuracy, strict monotonicity, round-trip, and 1-bit exactness
    tab = tables()
    assert np.all(np.diff(tab.g_table, axis=1) >= 0.0), "g_table is not monotone"
    max_tab_err = 0.0
    max_inv_err = 0.0
    for u in (0.0, 0.25, 0.4, 0.95):
        r_test = np.linspace(-0.95, 0.95, 95)
        g_tab = tab.g(r_test, u)
        g_ex = g_exact(r_test, u)
        max_tab_err = max(max_tab_err, float(np.max(np.abs(g_tab - g_ex))))
        r_rec = tab.invert(g_ex, u)
        max_inv_err = max(max_inv_err, float(np.max(np.abs(r_rec - r_test))))
    assert max_tab_err < 2e-5, f"CorrelationTables g error: {max_tab_err}"
    assert max_inv_err < 1e-4, f"CorrelationTables invert error: {max_inv_err}"

    test_mat = np.array([[1.0, 0.3 - 0.2j], [0.3 + 0.2j, 1.0]])
    ry_1bit = (2.0 / math.pi) * (np.arcsin(np.real(test_mat)) + 1j * np.arcsin(np.imag(test_mat)))
    np.fill_diagonal(ry_1bit, 1.0 + 0j)
    rec_1bit = recover_one_bit(ry_1bit)
    err_1bit = float(np.max(np.abs(rec_1bit - test_mat)))
    assert err_1bit < 1e-14, f"recover_one_bit exactness error: {err_1bit}"

    # 6. pair_probabilities: non-negative, sums to 1, matches g_exact and second_moment
    for u in (0.0, 0.4, 1.0):
        for rho in (-0.8, 0.0, 0.6):
            cells = pair_probabilities(u, rho)
            probs = np.array(list(cells.values()), dtype=float)
            assert np.all(probs >= 0.0), f"Negative probability at u={u}, rho={rho}"
            assert abs(float(np.sum(probs)) - 1.0) < 1e-15, "Probabilities do not sum to 1"
            mean_val = sum((a * b) * p for (a, b), p in cells.items())
            sec_val = sum((a * b) ** 2 * p for (a, b), p in cells.items())
            assert abs(mean_val - float(g_exact(rho, u))) < 1e-14
            assert abs(sec_val - float(second_moment(rho, u))) < 1e-14

    # 7. multinomial_information vs finite-difference and 1-bit closed form
    h = 1e-5
    for u in (0.2, 0.4, 0.8):
        for rho in (-0.6, 0.0, 0.5, 0.8):
            info_an = multinomial_information(u, rho)
            p_hi = pair_probabilities(u, rho + h)
            p_lo = pair_probabilities(u, rho - h)
            p_mid = pair_probabilities(u, rho)
            info_fd = sum(
                ((p_hi[k] - p_lo[k]) / (2.0 * h)) ** 2 / p_mid[k]
                for k in p_mid
                if p_mid[k] > 1e-12
            )
            rel_info = abs(info_an - info_fd) / max(info_an, 1e-12)
            assert rel_info < 1e-5, f"multinomial_information mismatch at u={u}, rho={rho}: {rel_info}"
    for rho in (-0.7, 0.0, 0.5):
        expected_1bit = 4.0 / (
            math.pi**2 * (1.0 - rho**2) * (1.0 - ((2.0 / math.pi) * math.asin(rho)) ** 2)
        )
        got_1bit = multinomial_information(0.0, rho)
        assert abs(got_1bit - expected_1bit) / expected_1bit < 1e-12

    # 8. Zero-rate threshold inversion round-trip
    for u in (0.05, 0.2, 0.4, 0.8, 1.5):
        p0 = 1.0 - 2.0 * (1.0 - norm_cdf(u))
        assert abs(normalized_u_from_zero_rate(p0) - u) < 1e-14

    # 9. Complex Gaussian Monte Carlo check (P = 40000)
    rng = np.random.default_rng(12345)
    positions = np.array([0, 1, 2])
    angles = np.array([-20.0, 15.0])
    snr_db = 3.0
    snapshots = simulate_snapshots(positions, angles, snr_db, 40000, rng)
    r_theory = theoretical_correlation(positions, angles, snr_db)
    sigma_comp = math.sqrt((len(angles) * (10.0 ** (snr_db / 10.0)) + 1.0) / 2.0)
    u = 0.4
    q = quantize_complex(snapshots, u * sigma_comp)
    ry_mc = (q @ q.conj().T) / q.shape[1]
    ry_theory = g_exact(np.real(r_theory), u) + 1j * g_exact(np.imag(r_theory), u)
    np.fill_diagonal(ry_theory, 1.0 - (1.0 - 2.0 * (1.0 - norm_cdf(u))))
    off_mask = ~np.eye(3, dtype=bool)
    mc_err = float(np.max(np.abs(ry_mc[off_mask] - ry_theory[off_mask])))
    assert mc_err < 0.015, f"Complex MC correlation mismatch: {mc_err}"
    u_hat = estimate_normalized_threshold(q)
    assert abs(u_hat - u) < 0.015, f"Complex MC zero-rate u mismatch: {u_hat}"

    # 10. Upgrade 1: Asymmetric map, derivative, inversion & CRB / asymptotic variance
    sym_diff = float(np.max(np.abs(g_asymmetric(rho_grid, 0.4, 0.4) - g_exact(rho_grid, 0.4))))
    assert sym_diff < 1e-14, f"g_asymmetric(u,u) != g_exact: {sym_diff}"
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
        rec_a = invert_asymmetric(g_asymmetric(r_t, uj, uk), uj, uk)
        assert float(np.max(np.abs(rec_a - r_t))) < 1e-10

    # CRB & plug-in variance check via 40000-sample batched MC (400 trials x 100? -> 1000 trials x 400)
    rng_crb = np.random.default_rng(777)
    sig_hats = []
    for _ in range(1000):
        xc = 1.5 * (rng_crb.standard_normal(400) + 1j * rng_crb.standard_normal(400))
        yc = quantize_complex(xc, 0.4 * 1.5)
        sig_hats.append((0.4 * 1.5) / max(estimate_normalized_threshold(yc), 1e-3))
    emp_std_sig = float(np.std(sig_hats))
    th_std_sig = crb_threshold_and_std(0.4, 1.5, 400)["std_sigma"]
    assert abs(emp_std_sig - th_std_sig) / th_std_sig < 0.10

    rho_plug = []
    for _ in range(1000):
        z1 = rng_crb.standard_normal(800)
        z2 = rng_crb.standard_normal(800)
        x1 = z1
        x2 = 0.5 * z1 + math.sqrt(0.75) * z2
        y1 = quantize_real(x1, 0.3)
        y2 = quantize_real(x2, 0.7)
        u1h = max(normalized_u_from_zero_rate(float(np.mean(np.abs(y1) <= 1e-12))), 1e-3)
        u2h = max(normalized_u_from_zero_rate(float(np.mean(np.abs(y2) <= 1e-12))), 1e-3)
        rho_plug.append(float(invert_asymmetric(float(np.mean(y1 * y2)), u1h, u2h)))
    emp_std_rho = float(np.std(rho_plug))
    # Real-only factor: 800 real samples == 400 complex snapshots (2*400)
    th_std_rho = asymptotic_var_asymmetric_rho(0.5, 0.3, 0.7, 400)["std_plug_in"]
    assert abs(emp_std_rho - th_std_rho) / th_std_rho < 0.10

    # 11. Upgrade 2 & 3: Shrink-PSD, 2-bit table & TSP Algorithm 1
    q_short = quantize_complex(simulate_snapshots(positions, angles, 0.0, 25, rng), 0.4)
    sh_cov, lam = recover_shrink_psd(q_short, 0.4)
    assert 0.0 <= lam <= 1.0
    eigs_sh = np.linalg.eigvalsh(0.5 * (sh_cov + sh_cov.conj().T))
    assert float(np.min(eigs_sh)) >= 1e-6 - 1e-12

    zl = coarray_zero_lag_bias(0.4)
    assert zl["zero_lag_excess"] > 0.0

    t2 = two_bit_table()
    r2_test = np.linspace(-0.95, 0.95, 41)
    assert float(np.max(np.abs(t2.g(r2_test, 0.7) - g_two_bit(r2_test, 0.7)))) < 5e-4
    assert float(np.max(np.abs(t2.invert(g_two_bit(r2_test, 0.7), 0.7) - r2_test))) < 1e-4

    q2_mc = quantize_complex_2bit(snapshots, 0.7 * sigma_comp)
    ry2_mc = (q2_mc @ q2_mc.conj().T) / q2_mc.shape[1]
    ry2_th = g_two_bit(np.real(r_theory), 0.7) + 1j * g_two_bit(np.imag(r_theory), 0.7)
    assert float(np.max(np.abs(ry2_mc[off_mask] - ry2_th[off_mask]))) < 0.05

    tsp_cov = recover_tsp_algorithm1(q, 0.4, order=10, max_iter=200, precompute_hermite=True)
    tbl_cov = recover_closed_form(ry_mc, 0.4)
    assert float(np.max(np.abs(tsp_cov - tbl_cov))) < 5e-3

    print("[PASS] quantizer math checks")


def check_arrays_and_music() -> None:
    nested = nested_positions(5, 5)
    coprime = coprime_positions(3, 5)
    assert nested.size == 10, f"Expected 10 nested sensors, got {nested.size}"
    assert coprime.size == 10, f"Expected 10 coprime sensors, got {coprime.size}"

    angles_12 = source_angles(12)
    music_nested = CoarrayMUSIC(nested, 12)
    music_coprime = CoarrayMUSIC(coprime, 12)
    assert music_nested.half_length == 29, f"Expected nested half_length 29, got {music_nested.half_length}"
    assert music_coprime.half_length == 17, f"Expected coprime half_length 17, got {music_coprime.half_length}"

    # Theoretical covariance recovery on ULA and sparse coarrays
    ula_angles = uniform_angles(6)
    ula_cov = theoretical_correlation(np.arange(10), ula_angles, 0.0)
    ula_est = ULAMusic(10, 6).estimate(ula_cov)
    assert rmse(ula_est, ula_angles) < 0.05

    cov_nested = theoretical_correlation(nested, angles_12, 0.0)
    cov_coprime = theoretical_correlation(coprime, angles_12, 0.0)
    assert rmse(music_nested.estimate(cov_nested), angles_12) < 0.05
    assert rmse(music_coprime.estimate(cov_coprime), angles_12) < 0.05

    # select_music_peaks: preserve all local peaks even when fewer than n_sources exist
    grid = np.linspace(-90.0, 90.0, 1801)
    # Tall peak at index 400 (10.0) with high shoulders (9.0), smaller peak at index 1200 (2.0)
    spec = np.zeros_like(grid)
    spec[398:403] = [5.0, 9.0, 10.0, 9.0, 5.0]
    spec[1199:1202] = [1.0, 2.0, 1.0]
    est = select_music_peaks(spec, grid, n_sources=3, parabolic=False)
    assert np.isclose(grid[1200], est[-1], atol=1e-9), (
        f"select_music_peaks dropped smaller local peak: got {est}"
    )
    assert np.isclose(grid[400], est[1], atol=1e-9) or np.isclose(grid[400], est[0], atol=1e-9)

    # Also test recover_closed_form inverse + CoarrayMUSIC on noiseless quantized expectation
    ry_n = g_exact(np.real(cov_nested), 0.4) + 1j * g_exact(np.imag(cov_nested), 0.4)
    np.fill_diagonal(ry_n, 1.0 + 0j)
    rec_n = recover_closed_form(ry_n, 0.4)
    assert rmse(music_nested.estimate(rec_n), angles_12) < 0.05

    # Verify vectorized CoarrayMUSIC.smoothed_covariance matches explicit loop
    test_cov = cov_coprime + 0.01 * np.eye(len(coprime))
    half = music_coprime.half_length
    sub_len = half + 1
    co_ref = np.array([np.mean([test_cov[i, j] for i, j in pairs]) for pairs in music_coprime.lag_pairs])
    sm_ref = np.zeros((sub_len, sub_len), dtype=complex)
    for s in range(sub_len):
        blk = co_ref[s : s + sub_len]
        sm_ref += np.outer(blk, blk.conj())
    sm_ref = 0.5 * (sm_ref / sub_len + (sm_ref / sub_len).conj().T)
    assert float(np.max(np.abs(music_coprime.smoothed_covariance(test_cov) - sm_ref))) < 1e-14

    print("[PASS] arrays and MUSIC checks")


def check_crb_and_extensions() -> None:
    # 1. Low-SNR (-20 dB) Bussgang CRB efficiency ratios (1.571 / 1.270 / 1.163)
    pos_ula = np.arange(12)
    ang_6 = uniform_angles(6)
    p_low = np.full(6, 10.0 ** (-20.0 / 10.0))
    crb_u = stochastic_doa_crb_unquantized(pos_ula, ang_6, p_low, 1.0, 200)["rmse_deg"]
    for mode, kv, target_ratio in (("1bit", 0.0, math.pi / 2.0), ("1.5bit", 0.4, 1.270354), ("2bit", 0.7, 1.162685)):
        crb_q = stochastic_doa_crb_quantized(pos_ula, ang_6, p_low, 1.0, 200, mode=mode, kappa=kv)["rmse_deg"]
        assert abs(crb_q / crb_u - target_ratio) < 0.02, f"Low-SNR CRB ratio mismatch for {mode}: {crb_q/crb_u}"

    # 2. Underdetermined sparse coarray CRB (K=12 > M=10): PD FIM and bit ordering
    nested = nested_positions()
    ang_12 = source_angles(12)
    p_0 = np.ones(12)
    cu = stochastic_doa_crb_unquantized(nested, ang_12, p_0, 1.0, 200)["rmse_deg"]
    c2 = stochastic_doa_crb_quantized(nested, ang_12, p_0, 1.0, 200, mode="2bit", kappa=0.7)["rmse_deg"]
    c15 = stochastic_doa_crb_quantized(nested, ang_12, p_0, 1.0, 200, mode="1.5bit", kappa=0.4)["rmse_deg"]
    c1 = stochastic_doa_crb_quantized(nested, ang_12, p_0, 1.0, 200, mode="1bit")["rmse_deg"]
    assert cu < c2 < c15 < c1, f"Sparse CRB bit ordering violated: {(cu, c2, c15, c1)}"

    # 3. Exact conditional ULA Q-CRB finite & positive
    rng = np.random.default_rng(999)
    srcs = math.sqrt(0.5) * (rng.standard_normal((4, 60)) + 1j * rng.standard_normal((4, 60)))
    cond_res = exact_conditional_doa_crb_quantized(np.arange(10), uniform_angles(4), srcs, 1.0, 0.4 * math.sqrt(2.5), mode="1.5bit")
    assert math.isfinite(cond_res["rmse_deg"]) and cond_res["rmse_deg"] > 0.0

    # 4. Unequal powers & QPSK/16-QAM unit-power normalization
    for mod in ("qpsk", "16qam"):
        snap_m = simulate_snapshots(np.arange(4), np.array([-10.0, 15.0]), 0.0, 20000, rng, modulation=mod)
        emp_var = float(np.mean(np.abs(snap_m) ** 2))
        assert abs(emp_var - 3.0) < 0.08, f"{mod} power mismatch: {emp_var}"

    # 5. Comparator DC offset second-order Taylor accuracy
    dc_chk = zero_rate_with_dc_offset(0.4, 0.05)
    assert abs(dc_chk["p0_exact"] - dc_chk["p0_taylor2"]) < 1e-4

    # 6. Coarray IAA and SPICE noiseless recovery on nested & coprime
    for pos in (nested, coprime_positions()):
        m = CoarrayMUSIC(pos, 12)
        s = CoarraySparseSolvers(m, grid_step_deg=0.5)
        cov_t = theoretical_correlation(pos, ang_12, 10.0)
        assert rmse(s.estimate_iaa(cov_t), ang_12) < 0.5
        assert rmse(s.estimate_spice(cov_t), ang_12) < 0.5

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
    expected = {
        "2026-11": {
            "json": "results/ula_baseline_kappa04.json",
            "figs": ["figures/ula_baseline_rmse_snr.png"],
        },
        "2026-12_2027-01": {
            "json": "results/fisher_kappa.json",
            "figs": [
                "figures/correlation_fisher.png",
                "figures/kappa_star.png",
                "figures/doa_compare.png",
            ],
        },
        "2027-02": {
            "json": "results/february_threshold.json",
            "figs": [
                "figures/zero_rate.png",
                "figures/tracking.png",
                "figures/journal_reference.png",
            ],
        },
        "2027-03": {
            "json": "results/march_sparse.json",
            "figs": [
                "figures/doa_vs_snr.png",
                "figures/doa_vs_snapshots.png",
            ],
        },
        "2027-04": {
            "json": "results/april_monte_carlo.json",
            "figs": [
                "figures/doa_vs_snr.png",
                "figures/doa_vs_snapshots.png",
                "figures/failure_vs_snr.png",
                "figures/failure_vs_snapshots.png",
            ],
        },
    }

    loaded = {}
    for month, spec in expected.items():
        folder = bootstrap.MONTHS[month]
        jpath = folder / spec["json"]
        assert jpath.exists(), f"Missing JSON: {jpath}"
        data = json.loads(jpath.read_text(encoding="utf-8"))
        _assert_all_finite(data, month)
        loaded[month] = data
        for fig_rel in spec["figs"]:
            fpath = folder / fig_rel
            assert fpath.exists() and fpath.stat().st_size > 1000, f"Invalid figure: {fpath}"

    # Cross-check April's 300-trial 1-bit + 1.5-bit structure and earlier_months_failure_rates
    april = loaded["2027-04"]
    assert april["n_trials"] == 300, f"Expected 300 trials in April, got {april['n_trials']}"
    for sweep_key in ("snr_sweep_200_snapshots", "snapshot_sweep"):
        for row in april[sweep_key]:
            assert "direct_1bit" in row and "recon_1bit" in row, (
                f"Missing 1-bit baselines in April {sweep_key}"
            )
    for sweep_key in ("snr_sweep_200_snapshots", "snapshot_sweep"):
        for row in loaded["2027-03"][sweep_key]:
            assert "direct_1bit" in row and "recon_1bit" in row, (
                f"Missing 1-bit baselines in March {sweep_key}"
            )

    ext_path = bootstrap.MONTHS["2027-04"] / "results" / "sparse_extensions.json"
    assert ext_path.exists(), f"Missing JSON: {ext_path}"
    ext = json.loads(ext_path.read_text(encoding="utf-8"))
    _assert_all_finite(ext, "sparse_extensions")
    assert "sparse_tracking" in ext and "high_corr_stress" in ext
    for fig_name in ("sparse_tracking.png", "high_corr_k6_asym.png", "high_corr_k12_asym.png"):
        fpath = bootstrap.MONTHS["2027-04"] / "figures" / fig_name
        assert fpath.exists() and fpath.stat().st_size > 1000, f"Invalid figure: {fpath}"

    earlier = april["earlier_months_failure_rates"]
    ula_snrs = [row["snr_db"] for row in loaded["2026-11"]["section_v_e_snr"]["curve"]]
    assert ula_snrs == [-10, -5, 0, 5, 10, 15, 20], f"Unexpected ULA SNR grid: {ula_snrs}"
    assert any(
        entry["path"] == "section_v_e_snr/curve[0]/methods/direct_1bit"
        for entry in earlier["ula_baseline"]
    )
    feb_ref_paths = [entry["path"] for entry in earlier["february_threshold"]]
    assert any("recon_scaled" in p for p in feb_ref_paths), "Missing recon_scaled in April summary"

    # Cross-check failure rates between April and Nov-Feb match values
    nov_val = loaded["2026-11"]["section_v_e_snr"]["curve"][0]["methods"]["direct_1bit"]["failure_rate_gt5"]
    april_nov = next(
        e for e in earlier["ula_baseline"] if e["path"] == "section_v_e_snr/curve[0]/methods/direct_1bit"
    )
    assert abs(april_nov["failure_rate_gt5"] - nov_val) < 1e-12

    # Cross-check Upgrade 1-3 outputs in 2027-05_upgrades
    up_dir = bootstrap.MONTHS["2027-05_upgrades"]
    up_specs = {
        "results/upgrade1_blind_calibration.json": [
            "figures/fig_blind_power_crb.png",
            "figures/fig_tsp_fig9_fixed.png",
            "figures/fig_heterogeneous_gains.png",
        ],
        "results/upgrade2_shrink_psd_coarray.json": [
            "figures/fig_shrink_psd_snapshots.png",
            "figures/fig_shrink_psd_asymptotic.png",
        ],
        "results/upgrade3_ieee_benchmark.json": [
            "figures/fig_1_1p5_2bit_snr.png",
            "figures/fig_1_1p5_2bit_snapshots.png",
            "figures/fig_cpu_runtime.png",
        ],
    }
    for j_rel, figs in up_specs.items():
        jp = up_dir / j_rel
        assert jp.exists(), f"Missing JSON: {jp}"
        jdata = json.loads(jp.read_text(encoding="utf-8"))
        _assert_all_finite(jdata, j_rel)
        for f_rel in figs:
            fp = up_dir / f_rel
            assert fp.exists() and fp.stat().st_size > 1000, f"Invalid figure: {fp}"

    # Cross-check 500-trial unification on earlier modules
    assert loaded["2026-11"]["section_v_e_snr"]["n_trials"] == 500
    assert loaded["2027-02"]["n_trials"] == 500
    assert ext["sparse_tracking"]["n_trials"] == 500

    # Cross-check 2027-06_ieee_submission results & IEEE vector figures
    ieee_dir = bootstrap.MONTHS["2027-06_ieee_submission"]
    for j_name in (
        "exp1_doa_crb.json",
        "exp2_robustness_suite.json",
        "exp3_nonmusic_baseline.json",
        "exp4_shrink_ablation.json",
    ):
        jp = ieee_dir / "results" / j_name
        assert jp.exists(), f"Missing IEEE JSON: {jp}"
        jdata = json.loads(jp.read_text(encoding="utf-8"))
        _assert_all_finite(jdata, j_name)
        if j_name == "exp1_doa_crb.json":
            for row in jdata["ula_12x6"]:
                for m_emp, m_crb in (
                    ("unquantized", "unquantized"),
                    ("recon_1bit", "1bit"),
                    ("recon_1p5", "1.5bit"),
                    ("recon_2bit", "2bit"),
                ):
                    assert row["methods"][m_emp]["rmse_deg"] >= 0.95 * row["stochastic_crb_deg"][m_crb], (
                        f"ULA SNR={row['snr_db']} {m_emp} RMSE below CRB"
                    )

    fig_dir = ROOT / "paper" / "figures"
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
    )
    for stem in stems:
        for ext_fmt in ("pdf", "eps", "png"):
            fp = fig_dir / f"{stem}.{ext_fmt}"
            assert fp.exists() and fp.stat().st_size > 1000, f"Invalid IEEE figure: {fp}"

    print("[PASS] output JSON and figure checks")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true", help="Skip output JSON/PNG artifact checks.")
    args = parser.parse_args()

    check_quantizer_math()
    check_arrays_and_music()
    check_crb_and_extensions()
    if not args.unit_only:
        check_outputs()
    print("ALL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
