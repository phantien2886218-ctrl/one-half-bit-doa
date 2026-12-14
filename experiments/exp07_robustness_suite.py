"""Experiment 07: Robustness suite (unequal power, QPSK/16-QAM, comparator DC offset).

Generates:
  - results/exp2_robustness_suite.json
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.arrays import (
    CoarrayMUSIC,
    ULAMusic,
    component_threshold,
    coprime_positions,
    nested_positions,
    rmse,
    sample_covariance,
    simulate_snapshots,
    source_angles,
    summarize,
    uniform_angles,
)
from src.quantizer import (
    estimate_per_sensor_thresholds,
    quantize_complex,
    quantize_complex_2bit,
    quantize_complex_with_offset,
    recover_blind_asymmetric,
    recover_closed_form,
    recover_shrink_psd,
    recover_two_bit,
    zero_rate_with_dc_offset,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = ROOT / "results"
N_TRIALS = 500
N_SNAPSHOTS = 200
KAPPA_1P5 = 0.4
KAPPA_2BIT = 0.7


def _eval_unequal_power(rng: np.random.Generator) -> list[dict]:
    configs = [
        ("ula", np.arange(10), uniform_angles(6), ULAMusic(10, 6)),
        ("nested", nested_positions(), source_angles(12), CoarrayMUSIC(nested_positions(), 12)),
        ("coprime", coprime_positions(), source_angles(12), CoarrayMUSIC(coprime_positions(), 12)),
    ]
    base_snr_db = 5.0
    methods = (
        "unquantized",
        "direct_1bit",
        "direct_1p5",
        "recon_1p5",
        "shrink_psd_1p5",
        "blind_asym_1p5",
        "recon_2bit",
    )
    rows = []

    for arr_name, pos, angles, music in configs:
        weak_idx = np.arange(1, angles.size, 2)
        for delta_db in (0.0, 3.0, 6.0, 9.0):
            snrs = np.array(
                [base_snr_db if i % 2 == 0 else base_snr_db - delta_db for i in range(angles.size)],
                dtype=float,
            )
            p_vec = 10.0 ** (snrs / 10.0)
            sigma0 = math.sqrt((float(np.sum(p_vec)) + 1.0) / 2.0)
            alpha_15 = KAPPA_1P5 * sigma0
            alpha_2 = KAPPA_2BIT * sigma0

            all_err = {m: [] for m in methods}
            weak_err = {m: [] for m in methods}
            for _ in range(N_TRIALS):
                snap = simulate_snapshots(pos, angles, base_snr_db, N_SNAPSHOTS, rng, source_powers=p_vec)
                c_unq = sample_covariance(snap)
                c1 = sample_covariance(quantize_complex(snap, 0.0))
                q15 = quantize_complex(snap, alpha_15)
                c15 = sample_covariance(q15)
                c2 = sample_covariance(quantize_complex_2bit(snap, alpha_2))
                sh15, _ = recover_shrink_psd(q15, KAPPA_1P5)
                bl15 = recover_blind_asymmetric(q15, alpha_15)["corr_matrix"]

                covs = {
                    "unquantized": c_unq,
                    "direct_1bit": c1,
                    "direct_1p5": c15,
                    "recon_1p5": recover_closed_form(c15, KAPPA_1P5),
                    "shrink_psd_1p5": sh15,
                    "blind_asym_1p5": bl15,
                    "recon_2bit": recover_two_bit(c2, KAPPA_2BIT),
                }
                for m, cov in covs.items():
                    est = music.estimate(cov)
                    all_err[m].append(rmse(est, angles))
                    weak_err[m].append(rmse(est[weak_idx], angles[weak_idx]))

            rows.append(
                {
                    "array": arr_name,
                    "n_sensors": int(pos.size),
                    "n_sources": int(angles.size),
                    "base_snr_db": base_snr_db,
                    "dynamic_range_db": delta_db,
                    "all_sources": {m: summarize(all_err[m]) for m in methods},
                    "weak_sources": {m: summarize(weak_err[m]) for m in methods},
                }
            )
    return rows


def _eval_modulations(rng: np.random.Generator) -> list[dict]:
    configs = [
        ("ula_k2", np.arange(10), np.array([-10.0, 3.5]), ULAMusic(10, 2)),
        ("ula_k6", np.arange(10), uniform_angles(6), ULAMusic(10, 6)),
        ("nested_k12", nested_positions(), source_angles(12), CoarrayMUSIC(nested_positions(), 12)),
        ("coprime_k12", coprime_positions(), source_angles(12), CoarrayMUSIC(coprime_positions(), 12)),
    ]
    methods = ("unquantized", "direct_1p5", "recon_1p5", "shrink_psd_1p5", "blind_asym_1p5")
    rows = []

    for name, pos, angles, music in configs:
        for snr_db in (0.0, 10.0):
            sigma0 = component_threshold(angles.size, snr_db, 1.0)
            alpha = KAPPA_1P5 * sigma0
            for mod in ("gaussian", "qpsk", "16qam"):
                err_buckets = {m: [] for m in methods}
                kappa_means, sigma_rel_errs = [], []
                for _ in range(N_TRIALS):
                    snap = simulate_snapshots(pos, angles, snr_db, N_SNAPSHOTS, rng, modulation=mod)
                    q = quantize_complex(snap, alpha)
                    ry = sample_covariance(q)
                    sh, _ = recover_shrink_psd(q, KAPPA_1P5)
                    bl = recover_blind_asymmetric(q, alpha)

                    kappa_means.append(float(np.mean(bl["kappas"])))
                    sigma_rel_errs.append(float(np.mean(((bl["sigmas"] - sigma0) / sigma0) ** 2)))
                    covs = {
                        "unquantized": sample_covariance(snap),
                        "direct_1p5": ry,
                        "recon_1p5": recover_closed_form(ry, KAPPA_1P5),
                        "shrink_psd_1p5": sh,
                        "blind_asym_1p5": bl["corr_matrix"],
                    }
                    for m, cov in covs.items():
                        err_buckets[m].append(rmse(music.estimate(cov), angles))

                rows.append(
                    {
                        "geometry": name,
                        "n_sources": int(angles.size),
                        "snr_db": snr_db,
                        "modulation": mod,
                        "kappa_hat_mean": float(np.mean(kappa_means)),
                        "sigma_rel_rmse": float(np.sqrt(np.mean(sigma_rel_errs))),
                        "methods": {m: summarize(err_buckets[m]) for m in methods},
                    }
                )
    return rows


def _eval_dc_offset(rng: np.random.Generator) -> dict:
    analytical = [zero_rate_with_dc_offset(KAPPA_1P5, float(d)) for d in np.linspace(0.0, 0.25, 26)]
    configs = [
        ("ula_k5", np.arange(10), uniform_angles(5), ULAMusic(10, 5)),
        ("nested_k12", nested_positions(), source_angles(12), CoarrayMUSIC(nested_positions(), 12)),
    ]
    snr_db = 0.0
    methods = ("direct_1p5", "recon_1p5", "shrink_psd_1p5", "blind_asym_1p5")
    mc_rows = []

    for name, pos, angles, music in configs:
        sigma0 = component_threshold(angles.size, snr_db, 1.0)
        alpha = KAPPA_1P5 * sigma0
        for dc_norm in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20):
            err_buckets = {m: [] for m in methods}
            kappa_means, sigma_rel_errs = [], []
            for _ in range(N_TRIALS):
                snap = simulate_snapshots(pos, angles, snr_db, N_SNAPSHOTS, rng)
                if dc_norm > 0.0:
                    off_r = rng.normal(0.0, dc_norm * sigma0, size=pos.size)
                    off_i = rng.normal(0.0, dc_norm * sigma0, size=pos.size)
                else:
                    off_r = np.zeros(pos.size)
                    off_i = np.zeros(pos.size)
                q = quantize_complex_with_offset(snap, alpha, off_r, off_i)
                ry = sample_covariance(q)
                sh, _ = recover_shrink_psd(q, KAPPA_1P5)
                bl = recover_blind_asymmetric(q, alpha)

                kappa_means.append(float(np.mean(estimate_per_sensor_thresholds(q))))
                sigma_rel_errs.append(float(np.mean(((bl["sigmas"] - sigma0) / sigma0) ** 2)))
                covs = {
                    "direct_1p5": ry,
                    "recon_1p5": recover_closed_form(ry, KAPPA_1P5),
                    "shrink_psd_1p5": sh,
                    "blind_asym_1p5": bl["corr_matrix"],
                }
                for m, cov in covs.items():
                    err_buckets[m].append(rmse(music.estimate(cov), angles))

            mc_rows.append(
                {
                    "geometry": name,
                    "snr_db": snr_db,
                    "dc_std_norm": dc_norm,
                    "kappa_hat_mean": float(np.mean(kappa_means)),
                    "sigma_rel_rmse": float(np.sqrt(np.mean(sigma_rel_errs))),
                    "methods": {m: summarize(err_buckets[m]) for m in methods},
                }
            )
    return {"analytical_curve": analytical, "monte_carlo": mc_rows}


def main() -> None:
    rng = np.random.default_rng(20270602)
    payload = {
        "n_trials": N_TRIALS,
        "n_snapshots": N_SNAPSHOTS,
        "kappa_1p5": KAPPA_1P5,
        "unequal_power": _eval_unequal_power(rng),
        "modulations": _eval_modulations(rng),
        "dc_offset": _eval_dc_offset(rng),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "exp2_robustness_suite.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
