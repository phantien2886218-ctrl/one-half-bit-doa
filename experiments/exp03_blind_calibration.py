"""Experiment 03: Blind per-sensor calibration, asymmetric CRB & TSP Fig. 9 fix.

Generates:
  - results/upgrade1_blind_calibration.json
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
    ULAMusic,
    component_std,
    rmse,
    sample_covariance,
    simulate_snapshots,
    summarize,
    uniform_angles,
)
from src.quantizer import (
    asymptotic_var_asymmetric_rho,
    crb_threshold_and_std,
    estimate_normalized_threshold,
    invert_asymmetric,
    normalized_u_from_zero_rate,
    quantize_complex,
    quantize_per_sensor,
    quantize_real,
    recover_blind_asymmetric,
    recover_closed_form,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = ROOT / "results"
TARGET = 0.4
N_TRIALS = 500


def run_crb_verification(rng: np.random.Generator) -> dict:
    sigma_true = 1.8
    kappa_grid = (0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.2)
    sigma_rows = []
    for n_snap in (200, 1000):
        for kappa in kappa_grid:
            lam = kappa * sigma_true
            sigma_hats = []
            for _ in range(N_TRIALS):
                x = sigma_true * (rng.standard_normal(n_snap) + 1j * rng.standard_normal(n_snap))
                y = quantize_complex(x, lam)
                k_hat = max(estimate_normalized_threshold(y), 1e-3)
                sigma_hats.append(lam / k_hat)
            arr = np.asarray(sigma_hats, dtype=float)
            crb = crb_threshold_and_std(kappa, sigma_true, n_snap)
            sigma_rows.append(
                {
                    "n_snapshots": n_snap,
                    "kappa": kappa,
                    "sigma_true": sigma_true,
                    "mean_sigma_hat": float(np.mean(arr)),
                    "emp_std_sigma": float(np.std(arr)),
                    "crb_std_sigma": crb["std_sigma"],
                    "emp_rel_std": float(np.std(arr) / sigma_true),
                    "crb_rel_std": crb["rel_std_sigma"],
                }
            )

    u_j, u_k = 0.3, 0.7
    n_snap_corr = 1000
    corr_rows = []
    for rho_true in (0.2, 0.5, 0.8):
        rho_known, rho_plugin = [], []
        for _ in range(N_TRIALS):
            z1 = rng.standard_normal((2, n_snap_corr))
            z2 = rng.standard_normal((2, n_snap_corr))
            x_j = z1
            x_k = rho_true * z1 + math.sqrt(1.0 - rho_true * rho_true) * z2
            y_j = quantize_real(x_j, u_j)
            y_k = quantize_real(x_k, u_k)
            s_hat = float(np.mean(y_j * y_k))
            p0_j = float(np.mean(np.abs(y_j) <= 1e-12))
            p0_k = float(np.mean(np.abs(y_k) <= 1e-12))
            uj_hat = max(normalized_u_from_zero_rate(p0_j), 1e-3)
            uk_hat = max(normalized_u_from_zero_rate(p0_k), 1e-3)
            rho_known.append(float(invert_asymmetric(s_hat, u_j, u_k)))
            rho_plugin.append(float(invert_asymmetric(s_hat, uj_hat, uk_hat)))
        asym = asymptotic_var_asymmetric_rho(rho_true, u_j, u_k, n_snap_corr)
        corr_rows.append(
            {
                "rho_true": rho_true,
                "u_j": u_j,
                "u_k": u_k,
                "n_snapshots": n_snap_corr,
                "emp_std_known_u": float(np.std(rho_known)),
                "theory_std_known_u": asym["std_known_u"],
                "emp_std_plugin": float(np.std(rho_plugin)),
                "theory_std_plugin": asym["std_plug_in"],
            }
        )
    return {"sigma_crb": sigma_rows, "asymmetric_rho_var": corr_rows}


def run_tsp_fig9_fixed(rng: np.random.Generator) -> list[dict]:
    n_sensors, n_sources, n_snapshots, snr_db = 10, 5, 200, 0.0
    angles = uniform_angles(n_sources)
    music = ULAMusic(n_sensors, n_sources)
    sigma_true = component_std(n_sources, snr_db)
    rows = []

    for se in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
        buckets = {
            k: []
            for k in (
                "unquantized",
                "direct_1bit",
                "direct_1p5",
                "tsp_recon_scaled",
                "blind_asym_corr",
                "blind_asym_scaled",
            )
        }
        power_rel_rmse = []
        for _ in range(N_TRIALS):
            snapshots = simulate_snapshots(np.arange(n_sensors), angles, snr_db, n_snapshots, rng)
            eps = np.clip(rng.normal(0.0, se, size=n_sensors), -0.75, None)
            alpha = TARGET * sigma_true * (1.0 + eps)
            quantized_1p5 = quantize_per_sensor(snapshots, alpha)
            cov_1p5 = sample_covariance(quantized_1p5)
            cov_1bit = sample_covariance(quantize_complex(snapshots, 0.0))

            buckets["unquantized"].append(rmse(music.estimate(sample_covariance(snapshots)), angles))
            buckets["direct_1bit"].append(rmse(music.estimate(cov_1bit), angles))
            buckets["direct_1p5"].append(rmse(music.estimate(cov_1p5), angles))

            nom_corr = recover_closed_form(cov_1p5, TARGET)
            d_noisy = np.diag(1.0 + eps)
            buckets["tsp_recon_scaled"].append(rmse(music.estimate(d_noisy @ nom_corr @ d_noisy), angles))

            blind = recover_blind_asymmetric(quantized_1p5, alpha, psd=False)
            buckets["blind_asym_corr"].append(rmse(music.estimate(blind["corr_matrix"]), angles))
            buckets["blind_asym_scaled"].append(rmse(music.estimate(blind["cov_matrix"]), angles))
            power_rel_rmse.append(float(np.sqrt(np.mean(((blind["sigmas"] - sigma_true) / sigma_true) ** 2))))

        row = {"sigma_epsilon": se, "blind_std_rel_rmse": float(np.mean(power_rel_rmse))}
        for key, vals in buckets.items():
            row[key] = summarize(vals)
        rows.append(row)
    return rows


def run_heterogeneous_gains(rng: np.random.Generator) -> list[dict]:
    n_sensors, n_sources, n_snapshots, snr_db = 10, 5, 200, 5.0
    angles = uniform_angles(n_sources)
    music = ULAMusic(n_sensors, n_sources)
    sigma0 = component_std(n_sources, snr_db)
    lam_fixed = TARGET * sigma0
    rows = []

    for se in (0.0, 0.10, 0.20, 0.30, 0.40):
        buckets = {
            k: []
            for k in (
                "unquantized_raw",
                "unquantized_norm",
                "direct_1bit",
                "direct_1p5",
                "nominal_recon_1p5",
                "blind_asym_corr",
            )
        }
        gain_rel_rmse = []
        for _ in range(N_TRIALS):
            snapshots = simulate_snapshots(np.arange(n_sensors), angles, snr_db, n_snapshots, rng)
            gains = np.exp(rng.normal(0.0, se, size=n_sensors))
            x_gained = gains[:, None] * snapshots
            true_sigmas = gains * sigma0

            cov_unq = sample_covariance(x_gained)
            d_inv = np.diag(1.0 / np.sqrt(np.maximum(np.real(np.diag(cov_unq)), 1e-12)))
            cov_unq_norm = d_inv @ cov_unq @ d_inv

            q_1bit = quantize_complex(x_gained, 0.0)
            q_1p5 = quantize_complex(x_gained, lam_fixed)
            cov_1bit = sample_covariance(q_1bit)
            cov_1p5 = sample_covariance(q_1p5)

            buckets["unquantized_raw"].append(rmse(music.estimate(cov_unq), angles))
            buckets["unquantized_norm"].append(rmse(music.estimate(cov_unq_norm), angles))
            buckets["direct_1bit"].append(rmse(music.estimate(cov_1bit), angles))
            buckets["direct_1p5"].append(rmse(music.estimate(cov_1p5), angles))
            buckets["nominal_recon_1p5"].append(
                rmse(music.estimate(recover_closed_form(cov_1p5, TARGET)), angles)
            )
            blind = recover_blind_asymmetric(q_1p5, lam_fixed, psd=False)
            buckets["blind_asym_corr"].append(rmse(music.estimate(blind["corr_matrix"]), angles))
            gain_rel_rmse.append(float(np.sqrt(np.mean(((blind["sigmas"] - true_sigmas) / true_sigmas) ** 2))))

        row = {"sigma_gain": se, "blind_gain_rel_rmse": float(np.mean(gain_rel_rmse))}
        for key, vals in buckets.items():
            row[key] = summarize(vals)
        rows.append(row)
    return rows


def main() -> None:
    rng = np.random.default_rng(20270501)
    payload = {
        "n_trials": N_TRIALS,
        "seed": 20270501,
        "crb_verification": run_crb_verification(rng),
        "tsp_fig9_fixed": run_tsp_fig9_fixed(rng),
        "heterogeneous_gains": run_heterogeneous_gains(rng),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "upgrade1_blind_calibration.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
