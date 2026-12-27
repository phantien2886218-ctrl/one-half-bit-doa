"""Experiment 13: Systematic Optimality Analysis of kappa = 0.4 (500 trials).

Sweeps normalized threshold kappa in [0.0, 1.2] across ULA (M=10, K=5), Nested
(M=10, K=12), and Extended Coprime (M=10, K=12) at SNR in {-10, 0, 10} dB (P=200):
- Dense theoretical Bussgang / Gaussian-surrogate Stochastic Q-CRB curves
- ULA Exact Multinomial Conditional Q-CRB (averaged over 20 waveform draws)
- Theorem 1 blind power relative CRB, dead-zone occupancy p0(kappa), and entropy
- Paired 500-trial empirical DOA RMSE / median / >5 deg failure rates for
  Direct 1.5-bit, Table Recon 1.5-bit, and Pre-Shrink+PSD 1.5-bit
"""

from __future__ import annotations

import json
import math
import sys
import warnings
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
    summarize,
    uniform_angles,
)
from src.crb import (
    exact_conditional_doa_crb_quantized,
    stochastic_doa_crb_quantized,
)
from src.quantizer import (
    crb_threshold_and_std,
    norm_sf,
    output_entropy,
    quantize_complex,
    recover_closed_form,
    recover_one_bit,
    recover_shrink_psd,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = ROOT / "results" / "exp13_kappa_optimality.json"
N_TRIALS = 500
N_COND_DRAWS = 20
N_SNAPSHOTS = 200
SNRS_DB = (-10.0, 0.0, 10.0)
KAPPA_MC = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2)
KAPPA_DENSE = [round(0.05 * i, 2) for i in range(25)]


def _avg_ula_conditional_crb(
    pos: np.ndarray,
    angles: np.ndarray,
    snr_db: float,
    kappas: tuple[float, ...],
    rng: np.random.Generator,
) -> dict[float, float]:
    p_src = 10.0 ** (snr_db / 10.0)
    sig = component_std(angles.size, snr_db)
    source_draws = [
        math.sqrt(p_src / 2.0)
        * (
            rng.standard_normal((angles.size, N_SNAPSHOTS))
            + 1j * rng.standard_normal((angles.size, N_SNAPSHOTS))
        )
        for _ in range(N_COND_DRAWS)
    ]
    out: dict[float, float] = {}
    for k in kappas:
        mode = "1bit" if k == 0.0 else "1.5bit"
        thr = 0.0 if k == 0.0 else float(k) * sig
        vals = [
            exact_conditional_doa_crb_quantized(pos, angles, src, 1.0, thr, mode=mode)["rmse_deg"]
            for src in source_draws
        ]
        out[k] = float(np.mean(vals))
    return out


def _blind_power_curve() -> list[dict]:
    rows = []
    for k in KAPPA_DENSE:
        p0 = float(1.0 - 2.0 * norm_sf(k))
        ent = output_entropy(k)
        rel_std = None if k == 0.0 else crb_threshold_and_std(k, 1.0, N_SNAPSHOTS)["rel_std_sigma"]
        rows.append(
            {
                "kappa": float(k),
                "p0_dead_zone": p0,
                "entropy_bits": float(ent),
                "blind_sigma_rel_crb": rel_std,
            }
        )
    return rows


def main() -> None:
    rng = np.random.default_rng(20271301)
    geometries = [
        ("ula", np.arange(10), uniform_angles(5), True),
        ("nested", nested_positions(), source_angles(12), False),
        ("coprime", coprime_positions(), source_angles(12), False),
    ]

    theory_dense: list[dict] = []
    empirical_mc: list[dict] = []
    optimality_summary: list[dict] = []

    for geom_name, pos, angles, is_ula in geometries:
        estimator = ULAMusic(len(pos), len(angles)) if is_ula else CoarrayMUSIC(pos, len(angles))
        for snr_db in SNRS_DB:
            p_vec = np.full(len(angles), 10.0 ** (snr_db / 10.0), dtype=float)
            sig = component_std(len(angles), snr_db)

            # 1) Dense theoretical Bussgang Q-CRB curve
            dense_pts = []
            for k in KAPPA_DENSE:
                mode = "1bit" if k == 0.0 else "1.5bit"
                crb_b = stochastic_doa_crb_quantized(
                    pos, angles, p_vec, 1.0, N_SNAPSHOTS, mode=mode, kappa=k
                )["rmse_deg"]
                dense_pts.append({"kappa": float(k), "bussgang_qcrb_deg": float(crb_b)})

            # Conditional multinomial Q-CRB on ULA
            cond_map = (
                _avg_ula_conditional_crb(pos, angles, snr_db, KAPPA_MC, rng)
                if is_ula
                else {}
            )

            theory_dense.append(
                {
                    "geometry": geom_name,
                    "n_sensors": int(len(pos)),
                    "n_sources": int(len(angles)),
                    "snr_db": float(snr_db),
                    "n_snapshots": N_SNAPSHOTS,
                    "curve": dense_pts,
                    "ula_conditional_qcrb": (
                        [{"kappa": float(k), "cond_qcrb_deg": cond_map[k]} for k in KAPPA_MC]
                        if is_ula
                        else None
                    ),
                }
            )

            # 2) Paired 500-trial Monte Carlo sweep across KAPPA_MC
            errs = {
                k: {"direct": [], "recon": [], "shrink_psd": []}
                for k in KAPPA_MC
            }
            for _ in range(N_TRIALS):
                snap = simulate_snapshots(pos, angles, snr_db, N_SNAPSHOTS, rng)
                for k in KAPPA_MC:
                    q = quantize_complex(snap, float(k) * sig)
                    ry = sample_covariance(q)
                    if k == 0.0:
                        cov_rec = recover_one_bit(ry)
                    else:
                        cov_rec = recover_closed_form(ry, k)
                    cov_sh, _ = recover_shrink_psd(q, k)

                    errs[k]["direct"].append(rmse(estimator.estimate(ry), angles))
                    errs[k]["recon"].append(rmse(estimator.estimate(cov_rec), angles))
                    errs[k]["shrink_psd"].append(rmse(estimator.estimate(cov_sh), angles))

            mc_pts = []
            for k in KAPPA_MC:
                entry = {
                    "kappa": float(k),
                    "bussgang_qcrb_deg": next(
                        pt["bussgang_qcrb_deg"] for pt in dense_pts if math.isclose(pt["kappa"], k, abs_tol=1e-9)
                    ),
                    "direct": summarize(errs[k]["direct"]),
                    "recon": summarize(errs[k]["recon"]),
                    "shrink_psd": summarize(errs[k]["shrink_psd"]),
                }
                if is_ula:
                    entry["conditional_qcrb_deg"] = cond_map[k]
                mc_pts.append(entry)

            empirical_mc.append(
                {
                    "geometry": geom_name,
                    "snr_db": float(snr_db),
                    "n_snapshots": N_SNAPSHOTS,
                    "n_trials": N_TRIALS,
                    "points": mc_pts,
                }
            )

            # 3) Quantitative optimality summary
            crb_vals = np.array([pt["bussgang_qcrb_deg"] for pt in dense_pts], dtype=float)
            k_arr = np.array([pt["kappa"] for pt in dense_pts], dtype=float)
            idx_min = int(np.argmin(crb_vals))
            k_star_crb = float(k_arr[idx_min])
            min_crb = float(crb_vals[idx_min])
            crb_0 = float(crb_vals[0])
            crb_04 = float(crb_vals[int(np.argmin(np.abs(k_arr - 0.4)))])
            valley = k_arr[crb_vals <= 1.02 * min_crb]

            sh_meds = np.array([pt["shrink_psd"]["median_deg"] for pt in mc_pts], dtype=float)
            sh_rmses = np.array([pt["shrink_psd"]["rmse_deg"] for pt in mc_pts], dtype=float)
            kmc = np.array([pt["kappa"] for pt in mc_pts], dtype=float)
            idx_04_mc = int(np.argmin(np.abs(kmc - 0.4)))
            idx_min_med = int(np.argmin(sh_meds))
            idx_min_rmse = int(np.argmin(sh_rmses))

            summary_row = {
                "geometry": geom_name,
                "snr_db": float(snr_db),
                "kappa_star_crb": k_star_crb,
                "min_crb_deg": min_crb,
                "crb_at_1bit_deg": crb_0,
                "crb_at_0p4_deg": crb_04,
                "crb_rel_loss_pct_at_0p4": float(100.0 * (crb_04 - min_crb) / min_crb),
                "crb_gain_vs_1bit_pct": float(100.0 * (crb_0 - crb_04) / crb_0),
                "flat_valley_2pct_interval": [float(valley[0]), float(valley[-1])],
                "kappa_star_emp_shrink_med": float(kmc[idx_min_med]),
                "emp_shrink_med_rel_loss_pct_at_0p4": float(
                    100.0 * (sh_meds[idx_04_mc] - sh_meds[idx_min_med]) / sh_meds[idx_min_med]
                ),
                "kappa_star_emp_shrink_rmse": float(kmc[idx_min_rmse]),
                "emp_shrink_rmse_rel_loss_pct_at_0p4": float(
                    100.0 * (sh_rmses[idx_04_mc] - sh_rmses[idx_min_rmse]) / sh_rmses[idx_min_rmse]
                ),
            }
            optimality_summary.append(summary_row)
            print(
                f"[exp13] {geom_name:7s} snr={snr_db:4.0f} dB | "
                f"k*_CRB={k_star_crb:.2f} loss@0.4={summary_row['crb_rel_loss_pct_at_0p4']:.2f}% "
                f"gain_vs_1b={summary_row['crb_gain_vs_1bit_pct']:.1f}% "
                f"valley2%=[{valley[0]:.2f},{valley[-1]:.2f}] | "
                f"k*_emp_med={summary_row['kappa_star_emp_shrink_med']:.1f} "
                f"emp_loss@0.4={summary_row['emp_shrink_med_rel_loss_pct_at_0p4']:.2f}%",
                flush=True,
            )

    payload = {
        "n_trials": N_TRIALS,
        "n_snapshots": N_SNAPSHOTS,
        "n_cond_draws": N_COND_DRAWS,
        "snrs_db": list(SNRS_DB),
        "kappa_mc": list(KAPPA_MC),
        "kappa_dense": KAPPA_DENSE,
        "blind_power_tradeoff": _blind_power_curve(),
        "theory_dense": theory_dense,
        "empirical_mc": empirical_mc,
        "optimality_summary": optimality_summary,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
