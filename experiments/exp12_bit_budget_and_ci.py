"""Experiment 12: 500-trial Equal Total Bit Budget (Sed21) and 20k Paired Bootstrap 95% CIs (Liu26b)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.arrays import (
    CoarrayMUSIC,
    ULAMusic,
    component_std,
    coprime_positions,
    nested_positions,
    rmse,
    sample_covariance,
    simulate_snapshots,
    source_angles,
    steering,
    summarize,
    uniform_angles,
)
from src.quantizer import (
    normalized_u_from_zero_rate,
    quantize_complex,
    quantize_complex_2bit,
    quantize_per_sensor,
    recover_blind_asymmetric,
    recover_closed_form,
    recover_one_bit,
    recover_shrink_psd,
    recover_two_bit,
)

OUT = ROOT / "results" / "exp12_bit_budget_and_ci.json"
N_TRIALS = 500
N_BOOT = 20000
KAPPA_1P5 = 0.4
KAPPA_2BIT = 0.7


def paired_bootstrap_ci(
    err_a: np.ndarray,
    err_b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
    batch_size: int = 2000,
) -> dict:
    """Paired 20k bootstrap 95% CIs for RMSE, MSE, and median differences (A - B < 0 => A better)."""
    a = np.asarray(err_a, dtype=float)
    b = np.asarray(err_b, dtype=float)
    n = len(a)
    if len(b) != n:
        raise ValueError("err_a and err_b must have equal length")

    a2 = a * a
    b2 = b * b
    rmse_diffs = np.empty(n_boot, dtype=float)
    mse_diffs = np.empty(n_boot, dtype=float)
    med_diffs = np.empty(n_boot, dtype=float)

    offset = 0
    while offset < n_boot:
        bs = min(batch_size, n_boot - offset)
        idx = rng.integers(0, n, size=(bs, n))
        sa = a[idx]
        sb = b[idx]
        sa2 = a2[idx]
        sb2 = b2[idx]

        ma2 = np.mean(sa2, axis=1)
        mb2 = np.mean(sb2, axis=1)
        rmse_diffs[offset : offset + bs] = np.sqrt(ma2) - np.sqrt(mb2)
        mse_diffs[offset : offset + bs] = ma2 - mb2
        med_diffs[offset : offset + bs] = np.median(sa, axis=1) - np.median(sb, axis=1)
        offset += bs

    def _pack(point: float, diffs: np.ndarray) -> dict[str, float | bool]:
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return {
            "point_diff": float(point),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "prob_a_better": float(np.mean(diffs < 0.0)),
            "significant_95": bool(hi < 0.0 or lo > 0.0),
        }

    pt_rmse = float(np.sqrt(np.mean(a2)) - np.sqrt(np.mean(b2)))
    pt_mse = float(np.mean(a2) - np.mean(b2))
    pt_med = float(np.median(a) - np.median(b))
    return {
        "n_trials": int(n),
        "n_boot": int(n_boot),
        "mean_summary_a": summarize(a.tolist()),
        "mean_summary_b": summarize(b.tolist()),
        "rmse_diff_a_minus_b": _pack(pt_rmse, rmse_diffs),
        "mse_diff_a_minus_b": _pack(pt_mse, mse_diffs),
        "median_diff_a_minus_b": _pack(pt_med, med_diffs),
    }


def run_bit_budget_sparse(rng: np.random.Generator) -> list[dict]:
    """Part A1: Equal total bit budget B = 2*M*P*b sweep on sparse arrays (Sed21 Fig. 3)."""
    angles = source_angles(12)
    arrays = {"nested": nested_positions(), "coprime": coprime_positions()}
    rail_budgets = (80, 120, 200, 320, 480, 800)
    b_ent = math.log2(3.0)

    rows = []
    for arr_name, pos in arrays.items():
        m_sensors = len(pos)
        music = CoarrayMUSIC(pos, len(angles))
        for snr_db in (0.0, 10.0):
            sig = component_std(len(angles), snr_db)
            lam15 = KAPPA_1P5 * sig
            lam2 = KAPPA_2BIT * sig
            for pb in rail_budgets:
                p_1b = int(pb)
                p_15_ent = int(round(pb / b_ent))
                p_15_bus = int(round(pb / 2.0))
                p_2b = int(round(pb / 2.0))

                e_1b_dir, e_1b_rec = [], []
                e_15_ent_sh, e_15_ent_dir = [], []
                e_15_bus_sh = []
                e_2b_rec, e_2b_dir = [], []

                for _ in range(N_TRIALS):
                    # Draw one snapshot block of max length and prefix-slice for lower P
                    max_p = p_1b
                    snap = simulate_snapshots(pos, angles, snr_db, max_p, rng)

                    q1 = quantize_complex(snap[:, :p_1b], 0.0)
                    ry1 = sample_covariance(q1)
                    e_1b_dir.append(rmse(music.estimate(ry1), angles))
                    e_1b_rec.append(rmse(music.estimate(recover_one_bit(ry1)), angles))

                    q15_e = quantize_complex(snap[:, :p_15_ent], lam15)
                    cov_sh_e, _ = recover_shrink_psd(q15_e, KAPPA_1P5)
                    e_15_ent_sh.append(rmse(music.estimate(cov_sh_e), angles))
                    e_15_ent_dir.append(rmse(music.estimate(sample_covariance(q15_e)), angles))

                    q15_b = q15_e[:, :p_15_bus]
                    cov_sh_b, _ = recover_shrink_psd(q15_b, KAPPA_1P5)
                    e_15_bus_sh.append(rmse(music.estimate(cov_sh_b), angles))

                    q2 = quantize_complex_2bit(snap[:, :p_2b], lam2)
                    ry2 = sample_covariance(q2)
                    e_2b_dir.append(rmse(music.estimate(ry2), angles))
                    e_2b_rec.append(rmse(music.estimate(recover_two_bit(ry2, KAPPA_2BIT)), angles))

                row = {
                    "array": arr_name,
                    "snr_db": snr_db,
                    "bits_per_rail": pb,
                    "total_bits_B": int(2 * m_sensors * pb),
                    "snapshots": {
                        "1bit": p_1b,
                        "1.5bit_entropy": p_15_ent,
                        "1.5bit_bus2": p_15_bus,
                        "2bit": p_2b,
                    },
                    "methods": {
                        "direct_1bit": summarize(e_1b_dir),
                        "recon_1bit": summarize(e_1b_rec),
                        "shrink_psd_1p5_entropy": summarize(e_15_ent_sh),
                        "direct_1p5_entropy": summarize(e_15_ent_dir),
                        "shrink_psd_1p5_bus2": summarize(e_15_bus_sh),
                        "recon_2bit": summarize(e_2b_rec),
                        "direct_2bit": summarize(e_2b_dir),
                    },
                }
                rows.append(row)
                print(
                    f"[exp12-A1] {arr_name:7s} snr={snr_db:2.0f} B={row['total_bits_B']:5d} | "
                    f"1b(P={p_1b})={row['methods']['recon_1bit']['median_deg']:.3f} "
                    f"1.5ent(P={p_15_ent})={row['methods']['shrink_psd_1p5_entropy']['median_deg']:.3f} "
                    f"1.5bus(P={p_15_bus})={row['methods']['shrink_psd_1p5_bus2']['median_deg']:.3f} "
                    f"2b(P={p_2b})={row['methods']['recon_2bit']['median_deg']:.3f}",
                    flush=True,
                )
    return rows


def run_bit_budget_ula_tradeoff(rng: np.random.Generator) -> list[dict]:
    """Part A2: Fixed total budget B_rail = M*P*b ~= 1200 trading aperture M vs bit depth b on ULA."""
    angles = np.array([-45.0, -15.0, 15.0, 45.0])
    snr_db = 0.0
    sig = component_std(len(angles), snr_db)
    configs = [
        ("1bit_M12_P100", 12, 100, 1.0, "1bit"),
        ("1.5bit_ent_M10_P76", 10, 76, math.log2(3.0), "1.5bit"),
        ("1.5bit_bus2_M10_P60", 10, 60, 2.0, "1.5bit"),
        ("2bit_M10_P60", 10, 60, 2.0, "2bit"),
    ]
    rows = []
    for label, m_s, p_snap, b_eff, mode in configs:
        pos = np.arange(m_s)
        ula = ULAMusic(m_s, len(angles))
        errs = []
        for _ in range(N_TRIALS):
            snap = simulate_snapshots(pos, angles, snr_db, p_snap, rng)
            if mode == "1bit":
                cov = recover_one_bit(sample_covariance(quantize_complex(snap, 0.0)))
            elif mode == "1.5bit":
                q = quantize_complex(snap, KAPPA_1P5 * sig)
                cov, _ = recover_shrink_psd(q, KAPPA_1P5)
            else:
                ry2 = sample_covariance(quantize_complex_2bit(snap, KAPPA_2BIT * sig))
                cov = recover_two_bit(ry2, KAPPA_2BIT)
            errs.append(rmse(ula.estimate(cov), angles))
        rows.append(
            {
                "config": label,
                "n_sensors": m_s,
                "n_snapshots": p_snap,
                "bits_per_rail_eff": b_eff,
                "total_bits_B": int(round(2 * m_s * p_snap * b_eff)),
                "summary": summarize(errs),
            }
        )
        print(
            f"[exp12-A2] {label:20s} B={rows[-1]['total_bits_B']} | "
            f"rmse={rows[-1]['summary']['rmse_deg']:.3f} med={rows[-1]['summary']['median_deg']:.3f}",
            flush=True,
        )
    return rows


def run_paired_bootstrap_suite(rng: np.random.Generator) -> list[dict]:
    """Part B: 9 headline paired 500-trial comparisons with 20k bootstrap 95% CIs."""
    results = []
    boot_rng = np.random.default_rng(20271299)

    # 1. TSP Fig. 9 Mismatch (sigma_eps = 0.30, ULA M=10, K=5, P=200, 0 dB)
    ang5 = uniform_angles(5)
    ula5 = ULAMusic(10, 5)
    sig5 = component_std(5, 0.0)
    a_err, b_err = [], []
    for _ in range(N_TRIALS):
        snap = simulate_snapshots(np.arange(10), ang5, 0.0, 200, rng)
        eps = np.clip(rng.normal(0.0, 0.30, size=10), -0.75, None)
        alpha = KAPPA_1P5 * sig5 * (1.0 + eps)
        q = quantize_per_sensor(snap, alpha)
        ry = sample_covariance(q)
        blind = recover_blind_asymmetric(q, alpha, psd=False)
        d_noisy = np.diag(1.0 + eps)
        tsp_cov = d_noisy @ recover_closed_form(ry, KAPPA_1P5) @ d_noisy
        a_err.append(rmse(ula5.estimate(blind["corr_matrix"]), ang5))
        b_err.append(rmse(ula5.estimate(tsp_cov), ang5))
    results.append(
        {
            "comparison": "TSP Fig.9 Mismatch (sigma_eps=0.30, ULA, 0 dB, P=200)",
            "method_a": "Blind Asym. Corr 1.5-bit",
            "method_b": "TSP Recon Scaled 1.5-bit",
            **paired_bootstrap_ci(np.array(a_err), np.array(b_err), boot_rng),
        }
    )

    # 2–7. Sparse short-snapshot & steady-state comparisons (K=12)
    ang12 = source_angles(12)
    sparse_configs = [
        ("Nested Short-Snap (0 dB, P=25): Shrink-PSD vs Raw Recon", "nested", nested_positions(), 0.0, 25, "sh_vs_raw"),
        ("Nested Short-Snap (0 dB, P=25): Shrink-PSD vs Direct 1.5b", "nested", nested_positions(), 0.0, 25, "sh_vs_dir"),
        ("Nested Short-Snap (0 dB, P=40): Shrink-PSD vs Raw Recon", "nested", nested_positions(), 0.0, 40, "sh_vs_raw"),
        ("Coprime Short-Snap (10 dB, P=25): Shrink-PSD vs Raw Recon", "coprime", coprime_positions(), 10.0, 25, "sh_vs_raw"),
        ("Nested Steady (10 dB, P=200): Shrink-PSD 1.5b vs Recon 1-bit", "nested", nested_positions(), 10.0, 200, "sh_vs_1b"),
        ("Coprime Steady (10 dB, P=200): Shrink-PSD 1.5b vs Recon 1-bit", "coprime", coprime_positions(), 10.0, 200, "sh_vs_1b"),
    ]
    for label, _, pos, snr_db, n_snap, mode in sparse_configs:
        music = CoarrayMUSIC(pos, 12)
        lam = KAPPA_1P5 * component_std(12, snr_db)
        ea, eb = [], []
        for _ in range(N_TRIALS):
            snap = simulate_snapshots(pos, ang12, snr_db, n_snap, rng)
            q15 = quantize_complex(snap, lam)
            ry15 = sample_covariance(q15)
            cov_sh, _ = recover_shrink_psd(q15, KAPPA_1P5)
            ea.append(rmse(music.estimate(cov_sh), ang12))
            if mode == "sh_vs_raw":
                eb.append(rmse(music.estimate(recover_closed_form(ry15, KAPPA_1P5)), ang12))
            elif mode == "sh_vs_dir":
                eb.append(rmse(music.estimate(ry15), ang12))
            else:
                q1 = quantize_complex(snap, 0.0)
                eb.append(rmse(music.estimate(recover_one_bit(sample_covariance(q1))), ang12))
        b_name = {"sh_vs_raw": "Raw Recon 1.5-bit", "sh_vs_dir": "Direct 1.5-bit", "sh_vs_1b": "Recon 1-bit"}[mode]
        results.append(
            {
                "comparison": label,
                "method_a": "Pre-Shrink+PSD 1.5-bit",
                "method_b": b_name,
                **paired_bootstrap_ci(np.array(ea), np.array(eb), boot_rng),
            }
        )

    # 8–9. Coherent ULA+FBSS (rho=1.0, K=3, 10 dB, P=1000) & 10. Correlated Nested (rho=0.99, K=5, P=200)
    pos_u = np.arange(10)
    ang3 = np.array([-20.0, 12.0, 45.0])
    ula3 = ULAMusic(10, 3)
    c_src = np.eye(3, dtype=complex)
    c_src[0, 1] = 1.0
    c_src[1, 0] = 1.0
    p_s = 10.0
    cov_true = steering(pos_u, ang3) @ (p_s * c_src) @ steering(pos_u, ang3).conj().T + np.eye(10)
    lam_c = KAPPA_1P5 * math.sqrt(float(np.real(np.trace(cov_true))) / 20.0)
    e_per, e_glob, e_1b = [], [], []
    for _ in range(N_TRIALS):
        snap = simulate_snapshots(pos_u, ang3, 10.0, 1000, rng, source_corr=c_src)
        q15 = quantize_complex(snap, lam_c)
        ry15 = sample_covariance(q15)
        blind = recover_blind_asymmetric(q15, lam_c)
        p0_g = float(0.5 * (np.mean(np.abs(np.real(q15)) <= 1e-12) + np.mean(np.abs(np.imag(q15)) <= 1e-12)))
        k_g = max(normalized_u_from_zero_rate(p0_g), 1e-3)
        cov_g = recover_closed_form(ry15, k_g)
        cov_1b = recover_one_bit(sample_covariance(quantize_complex(snap, 0.0)))

        e_per.append(rmse(ula3.estimate_fbss(blind["cov_matrix"], 7), ang3))
        e_glob.append(rmse(ula3.estimate_fbss(cov_g, 7), ang3))
        e_1b.append(rmse(ula3.estimate_fbss(cov_1b, 7), ang3))

    results.append(
        {
            "comparison": "Coherent ULA+FBSS (rho=1.0, K=3, 10 dB, P=1000): Per-Sensor Blind vs Global Blind",
            "method_a": "Per-Sensor Blind Scaled 1.5-bit",
            "method_b": "Global Blind (Che26 Eq.15) 1.5-bit",
            **paired_bootstrap_ci(np.array(e_per), np.array(e_glob), boot_rng),
        }
    )
    results.append(
        {
            "comparison": "Coherent ULA+FBSS (rho=1.0, K=3, 10 dB, P=1000): Per-Sensor Blind vs 1-bit FBSS",
            "method_a": "Per-Sensor Blind Scaled 1.5-bit",
            "method_b": "1-bit Arcsine FBSS",
            **paired_bootstrap_ci(np.array(e_per), np.array(e_1b), boot_rng),
        }
    )

    pos_n = nested_positions()
    ang5c = np.array([-48.0, -24.0, 0.0, 24.0, 48.0])
    music_n5 = CoarrayMUSIC(pos_n, 5)
    c_n5 = np.full((5, 5), 0.99, dtype=complex)
    np.fill_diagonal(c_n5, 1.0)
    cov_n5 = steering(pos_n, ang5c) @ (p_s * c_n5) @ steering(pos_n, ang5c).conj().T + np.eye(10)
    lam_n5 = KAPPA_1P5 * math.sqrt(float(np.real(np.trace(cov_n5))) / 20.0)
    e_n_per, e_n_glob = [], []
    for _ in range(N_TRIALS):
        snap = simulate_snapshots(pos_n, ang5c, 10.0, 200, rng, source_corr=c_n5)
        q15 = quantize_complex(snap, lam_n5)
        ry15 = sample_covariance(q15)
        blind = recover_blind_asymmetric(q15, lam_n5)
        p0_g = float(0.5 * (np.mean(np.abs(np.real(q15)) <= 1e-12) + np.mean(np.abs(np.imag(q15)) <= 1e-12)))
        k_g = max(normalized_u_from_zero_rate(p0_g), 1e-3)
        cov_g = recover_closed_form(ry15, k_g)
        e_n_per.append(rmse(music_n5.estimate(blind["cov_matrix"]), ang5c))
        e_n_glob.append(rmse(music_n5.estimate(cov_g), ang5c))

    results.append(
        {
            "comparison": "Nested Correlated (rho=0.99, K=5, 10 dB, P=200): Per-Sensor Blind vs Global Blind",
            "method_a": "Per-Sensor Blind Scaled 1.5-bit",
            "method_b": "Global Blind (Che26 Eq.15) 1.5-bit",
            **paired_bootstrap_ci(np.array(e_n_per), np.array(e_n_glob), boot_rng),
        }
    )

    for r in results:
        rd = r["rmse_diff_a_minus_b"]
        md = r["median_diff_a_minus_b"]
        print(
            f"[exp12-B] {r['comparison']} | "
            f"dRMSE={rd['point_diff']:+.4f} [{rd['ci95_low']:+.4f}, {rd['ci95_high']:+.4f}] "
            f"dMed={md['point_diff']:+.4f} [{md['ci95_low']:+.4f}, {md['ci95_high']:+.4f}] "
            f"sig={rd['significant_95'] or md['significant_95']}",
            flush=True,
        )
    return results


def main() -> None:
    rng = np.random.default_rng(20271201)
    payload = {
        "n_trials": N_TRIALS,
        "n_boot": N_BOOT,
        "kappa_1p5": KAPPA_1P5,
        "kappa_2bit": KAPPA_2BIT,
        "bit_budget_sparse": run_bit_budget_sparse(rng),
        "bit_budget_ula_tradeoff": run_bit_budget_ula_tradeoff(rng),
        "paired_bootstrap_cis": run_paired_bootstrap_suite(rng),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
