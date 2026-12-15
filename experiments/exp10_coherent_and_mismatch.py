"""Experiment 10: 500-trial Correlated/Coherent Sources (FBSS & Nested) and Source-Count Mismatch (K_hat = K +/- 1)."""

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
    ULAMusic,
    CoarrayMUSIC,
    coprime_positions,
    matched_doa_metrics,
    nested_positions,
    rmse,
    sample_covariance,
    simulate_snapshots,
    steering,
    summarize,
)
from src.quantizer import (
    normalized_u_from_zero_rate,
    quantize_complex,
    recover_blind_asymmetric,
    recover_closed_form,
    recover_one_bit,
    recover_shrink_psd,
)
from src.solvers import CoarrayToeplitzSolvers

OUT = ROOT / "results" / "exp10_coherent_and_mismatch.json"
N_TRIALS = 500
KAPPA = 0.4


def _global_zero_kappa(q: np.ndarray) -> float:
    zero_r = np.abs(np.real(q)) <= 1e-12
    zero_i = np.abs(np.imag(q)) <= 1e-12
    p0_glob = float(0.5 * (np.mean(zero_r) + np.mean(zero_i)))
    return float(max(normalized_u_from_zero_rate(p0_glob), 1e-3))


def run_coherent_ula_fbss(rng: np.random.Generator) -> list[dict]:
    """Part A1: Coherent pair on M=10 ULA + FBSS (Xia23 non-uniform sensor power vs per-sensor blind calibration)."""
    m_sensors = 10
    pos = np.arange(m_sensors)
    angles = np.array([-35.0, -10.0, 15.0, 42.0])
    k_sources = len(angles)
    sub_len = 7
    snr_db = 10.0
    n_snap = 200
    p_s = 10.0 ** (snr_db / 10.0)
    a_mat = steering(pos, angles)
    ula = ULAMusic(m_sensors, k_sources)
    rhos = (0.0, 0.3, 0.6, 0.85, 0.95, 0.99, 1.0)

    methods = (
        "unquantized_fbss",
        "one_bit_fbss",
        "direct_1p5_fbss",
        "global_blind_1p5_fbss",
        "per_sensor_blind_corr_fbss",
        "per_sensor_blind_scaled_fbss",
    )

    rows = []
    for rho in rhos:
        c_src = np.eye(k_sources, dtype=complex)
        c_src[0, 1] = rho
        c_src[1, 0] = rho
        cov_true = a_mat @ (p_s * c_src) @ a_mat.conj().T + np.eye(m_sensors)
        sig_true = np.sqrt(np.real(np.diag(cov_true)) / 2.0)
        sig_nom = math.sqrt(float(np.real(np.trace(cov_true))) / (2.0 * m_sensors))
        lam = KAPPA * sig_nom

        errs: dict[str, list[float]] = {m: [] for m in methods}
        rel_err_global_sq = []
        rel_err_sensor_sq = []

        for _ in range(N_TRIALS):
            snap = simulate_snapshots(pos, angles, snr_db, n_snap, rng, source_corr=c_src)
            cov_u = sample_covariance(snap)

            q1 = quantize_complex(snap, 0.0)
            ry1 = sample_covariance(q1)
            cov_1b = recover_one_bit(ry1)

            q15 = quantize_complex(snap, lam)
            ry15 = sample_covariance(q15)

            k_glob = _global_zero_kappa(q15)
            sig_glob = lam / k_glob
            rel_err_global_sq.append(float(np.mean(((sig_glob - sig_true) / sig_true) ** 2)))
            cov_glob = recover_closed_form(ry15, k_glob)

            blind = recover_blind_asymmetric(q15, lam)
            rel_err_sensor_sq.append(float(np.mean(((blind["sigmas"] - sig_true) / sig_true) ** 2)))

            errs["unquantized_fbss"].append(rmse(ula.estimate_fbss(cov_u, sub_len), angles))
            errs["one_bit_fbss"].append(rmse(ula.estimate_fbss(cov_1b, sub_len), angles))
            errs["direct_1p5_fbss"].append(rmse(ula.estimate_fbss(ry15, sub_len), angles))
            errs["global_blind_1p5_fbss"].append(rmse(ula.estimate_fbss(cov_glob, sub_len), angles))
            errs["per_sensor_blind_corr_fbss"].append(
                rmse(ula.estimate_fbss(blind["corr_matrix"], sub_len), angles)
            )
            errs["per_sensor_blind_scaled_fbss"].append(
                rmse(ula.estimate_fbss(blind["cov_matrix"], sub_len), angles)
            )

        row = {
            "rho": float(rho),
            "true_sigma_max_min_ratio": float(np.max(sig_true) / np.min(sig_true)),
            "global_sigma_rel_rmse": float(math.sqrt(np.mean(rel_err_global_sq))),
            "per_sensor_sigma_rel_rmse": float(math.sqrt(np.mean(rel_err_sensor_sq))),
            "methods": {m: summarize(errs[m]) for m in methods},
        }
        rows.append(row)
        print(
            f"[exp10-A1] rho={rho:.2f} ratio={row['true_sigma_max_min_ratio']:.2f} | "
            f"1b={row['methods']['one_bit_fbss']['median_deg']:.3f} "
            f"glob={row['methods']['global_blind_1p5_fbss']['median_deg']:.3f} "
            f"blind_c={row['methods']['per_sensor_blind_corr_fbss']['median_deg']:.3f} "
            f"blind_s={row['methods']['per_sensor_blind_scaled_fbss']['median_deg']:.3f}",
            flush=True,
        )
    return rows


def run_correlated_nested(rng: np.random.Generator) -> list[dict]:
    """Part A2: Correlated sources on M=10 Nested array (Che26 Fig. 14 setup)."""
    pos = nested_positions()
    angles = np.array([-48.0, -24.0, 0.0, 24.0, 48.0])
    k_sources = len(angles)
    snr_db = 10.0
    n_snap = 200
    p_s = 10.0 ** (snr_db / 10.0)
    a_mat = steering(pos, angles)
    music = CoarrayMUSIC(pos, k_sources)
    toep = CoarrayToeplitzSolvers(pos, k_sources)
    rhos = (0.0, 0.3, 0.6, 0.9, 0.99)

    methods = (
        "unquantized_coarray",
        "direct_1p5_coarray",
        "shrink_psd_1p5_coarray",
        "global_blind_1p5_coarray",
        "per_sensor_blind_scaled_coarray",
        "shrink_admm_toep_music",
    )

    rows = []
    for rho in rhos:
        c_src = np.full((k_sources, k_sources), rho, dtype=complex)
        np.fill_diagonal(c_src, 1.0)
        cov_true = a_mat @ (p_s * c_src) @ a_mat.conj().T + np.eye(len(pos))
        sig_true = np.sqrt(np.real(np.diag(cov_true)) / 2.0)
        sig_nom = math.sqrt(float(np.real(np.trace(cov_true))) / (2.0 * len(pos)))
        lam = KAPPA * sig_nom

        errs: dict[str, list[float]] = {m: [] for m in methods}
        for _ in range(N_TRIALS):
            snap = simulate_snapshots(pos, angles, snr_db, n_snap, rng, source_corr=c_src)
            cov_u = sample_covariance(snap)
            q = quantize_complex(snap, lam)
            ry = sample_covariance(q)
            cov_sh, _ = recover_shrink_psd(q, KAPPA)
            cov_glob = recover_closed_form(ry, _global_zero_kappa(q))
            blind = recover_blind_asymmetric(q, lam)

            errs["unquantized_coarray"].append(rmse(music.estimate(cov_u), angles))
            errs["direct_1p5_coarray"].append(rmse(music.estimate(ry), angles))
            errs["shrink_psd_1p5_coarray"].append(rmse(music.estimate(cov_sh), angles))
            errs["global_blind_1p5_coarray"].append(rmse(music.estimate(cov_glob), angles))
            errs["per_sensor_blind_scaled_coarray"].append(rmse(music.estimate(blind["cov_matrix"]), angles))
            errs["shrink_admm_toep_music"].append(
                rmse(toep.estimate_music(toep.admm_toeplitz_psd(cov_sh)), angles)
            )

        row = {
            "rho": float(rho),
            "true_sigma_max_min_ratio": float(np.max(sig_true) / np.min(sig_true)),
            "methods": {m: summarize(errs[m]) for m in methods},
        }
        rows.append(row)
        print(
            f"[exp10-A2] nested rho={rho:.2f} | "
            f"unq={row['methods']['unquantized_coarray']['median_deg']:.3f} "
            f"sh={row['methods']['shrink_psd_1p5_coarray']['median_deg']:.3f} "
            f"glob={row['methods']['global_blind_1p5_coarray']['median_deg']:.3f} "
            f"blind_s={row['methods']['per_sensor_blind_scaled_coarray']['median_deg']:.3f} "
            f"admmT={row['methods']['shrink_admm_toep_music']['median_deg']:.3f}",
            flush=True,
        )
    return rows


def run_source_count_mismatch(rng: np.random.Generator) -> list[dict]:
    """Part B: Source-count estimation mismatch K_hat in {K-1, K, K+1} on sparse arrays (Liu26b Table 1)."""
    angles = np.array([-50.0, -30.0, -10.0, 10.0, 30.0, 50.0])
    k_true = len(angles)
    min_sep = 20.0
    n_snap = 200
    k_hats = (k_true - 1, k_true, k_true + 1)
    arrays = {"nested": nested_positions(), "coprime": coprime_positions()}
    methods = ("direct_1bit", "direct_1p5", "raw_recon_1p5", "shrink_psd_1p5", "shrink_admm_toep")

    rows = []
    for arr_name, pos in arrays.items():
        music = CoarrayMUSIC(pos, k_true)
        toep = CoarrayToeplitzSolvers(pos, k_true)
        for snr_db in (0.0, 10.0):
            p_s = 10.0 ** (snr_db / 10.0)
            lam = KAPPA * math.sqrt((k_true * p_s + 1.0) / 2.0)

            stats = {
                kh: {m: {"matched_err": [], "spurious_far": [], "extra_dist": []} for m in methods}
                for kh in k_hats
            }

            for _ in range(N_TRIALS):
                snap = simulate_snapshots(pos, angles, snr_db, n_snap, rng)
                q1 = quantize_complex(snap, 0.0)
                ry1 = sample_covariance(q1)

                q15 = quantize_complex(snap, lam)
                ry15 = sample_covariance(q15)
                cov_raw = recover_closed_form(ry15, KAPPA)
                cov_sh, _ = recover_shrink_psd(q15, KAPPA)
                cov_toep = toep.admm_toeplitz_psd(cov_sh)

                for kh in k_hats:
                    ests = {
                        "direct_1bit": music.estimate(ry1, n_sources=kh),
                        "direct_1p5": music.estimate(ry15, n_sources=kh),
                        "raw_recon_1p5": music.estimate(cov_raw, n_sources=kh),
                        "shrink_psd_1p5": music.estimate(cov_sh, n_sources=kh),
                        "shrink_admm_toep": toep.estimate_music(cov_toep, n_sources=kh),
                    }
                    for m in methods:
                        met = matched_doa_metrics(ests[m], angles, min_sep)
                        stats[kh][m]["matched_err"].append(met["matched_rmse_deg"])
                        stats[kh][m]["spurious_far"].append(met["spurious_far"])
                        stats[kh][m]["extra_dist"].append(met["extra_min_dist_deg"])

            for kh in k_hats:
                m_out = {}
                for m in methods:
                    me = np.asarray(stats[kh][m]["matched_err"], dtype=float)
                    sf = np.asarray(stats[kh][m]["spurious_far"], dtype=float)
                    ed = np.asarray(stats[kh][m]["extra_dist"], dtype=float)
                    m_out[m] = {
                        "matched_rmse_deg": float(np.sqrt(np.mean(me**2))),
                        "matched_median_deg": float(np.median(me)),
                        "failure_rate_gt5": float(np.mean(me > 5.0)),
                        "spurious_far_rate": float(np.mean(sf)),
                        "extra_median_dist_deg": float(np.median(ed)),
                        "n_trials": N_TRIALS,
                    }
                rows.append(
                    {
                        "array": arr_name,
                        "snr_db": snr_db,
                        "n_snapshots": n_snap,
                        "k_true": k_true,
                        "k_hat": kh,
                        "methods": m_out,
                    }
                )
                print(
                    f"[exp10-B] {arr_name:7s} snr={snr_db:2.0f} K_hat={kh} | "
                    f"1b={m_out['direct_1bit']['matched_median_deg']:.3f} "
                    f"sh={m_out['shrink_psd_1p5']['matched_median_deg']:.3f} "
                    f"toep={m_out['shrink_admm_toep']['matched_median_deg']:.3f} "
                    f"spur={m_out['shrink_psd_1p5']['spurious_far_rate']:.3f}",
                    flush=True,
                )
    return rows


def run_coherent_ula_p_sweep(rng: np.random.Generator) -> list[dict]:
    """Snapshot sweep P in (200, 1000, 2000) for coherent pair (rho=1.0, K=3, ratio=2.13) on ULA+FBSS."""
    m_sensors = 10
    pos = np.arange(m_sensors)
    angles = np.array([-20.0, 12.0, 45.0])
    k_sources = len(angles)
    sub_len = 7
    snr_db = 10.0
    p_s = 10.0 ** (snr_db / 10.0)
    a_mat = steering(pos, angles)
    ula = ULAMusic(m_sensors, k_sources)
    c_src = np.eye(k_sources, dtype=complex)
    c_src[0, 1] = 1.0
    c_src[1, 0] = 1.0
    cov_true = a_mat @ (p_s * c_src) @ a_mat.conj().T + np.eye(m_sensors)
    sig_true = np.sqrt(np.real(np.diag(cov_true)) / 2.0)
    lam = KAPPA * math.sqrt(float(np.real(np.trace(cov_true))) / (2.0 * m_sensors))
    methods = (
        "unquantized_fbss",
        "one_bit_fbss",
        "global_blind_1p5_fbss",
        "per_sensor_blind_corr_fbss",
        "per_sensor_blind_scaled_fbss",
    )
    rows = []
    for n_snap in (200, 1000, 2000):
        errs: dict[str, list[float]] = {m: [] for m in methods}
        for _ in range(N_TRIALS):
            snap = simulate_snapshots(pos, angles, snr_db, n_snap, rng, source_corr=c_src)
            cov_u = sample_covariance(snap)
            cov_1b = recover_one_bit(sample_covariance(quantize_complex(snap, 0.0)))
            q15 = quantize_complex(snap, lam)
            ry15 = sample_covariance(q15)
            cov_glob = recover_closed_form(ry15, _global_zero_kappa(q15))
            blind = recover_blind_asymmetric(q15, lam)
            errs["unquantized_fbss"].append(rmse(ula.estimate_fbss(cov_u, sub_len), angles))
            errs["one_bit_fbss"].append(rmse(ula.estimate_fbss(cov_1b, sub_len), angles))
            errs["global_blind_1p5_fbss"].append(rmse(ula.estimate_fbss(cov_glob, sub_len), angles))
            errs["per_sensor_blind_corr_fbss"].append(rmse(ula.estimate_fbss(blind["corr_matrix"], sub_len), angles))
            errs["per_sensor_blind_scaled_fbss"].append(rmse(ula.estimate_fbss(blind["cov_matrix"], sub_len), angles))
        row = {
            "n_snapshots": n_snap,
            "rho": 1.0,
            "true_sigma_max_min_ratio": float(np.max(sig_true) / np.min(sig_true)),
            "methods": {m: summarize(errs[m]) for m in methods},
        }
        rows.append(row)
        print(
            f"[exp10-A1p] P={n_snap:4d} ratio={row['true_sigma_max_min_ratio']:.2f} | "
            f"1b={row['methods']['one_bit_fbss']['median_deg']:.4f} "
            f"glob={row['methods']['global_blind_1p5_fbss']['median_deg']:.4f} "
            f"bl_c={row['methods']['per_sensor_blind_corr_fbss']['median_deg']:.4f} "
            f"bl_s={row['methods']['per_sensor_blind_scaled_fbss']['median_deg']:.4f}",
            flush=True,
        )
    return rows


def main() -> None:
    if "--append-p-sweep" in sys.argv and OUT.exists():
        payload = json.loads(OUT.read_text(encoding="utf-8"))
        payload["coherent_ula_p_sweep"] = run_coherent_ula_p_sweep(np.random.default_rng(20271099))
        OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Updated {OUT} with coherent_ula_p_sweep")
        return

    rng = np.random.default_rng(20271001)
    payload = {
        "n_trials": N_TRIALS,
        "kappa": KAPPA,
        "coherent_ula_fbss": run_coherent_ula_fbss(rng),
        "coherent_ula_p_sweep": run_coherent_ula_p_sweep(np.random.default_rng(20271099)),
        "correlated_nested": run_correlated_nested(rng),
        "source_count_mismatch": run_source_count_mismatch(rng),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
