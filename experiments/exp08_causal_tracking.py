"""Experiment 08: 500-trial causal zero-rate tracking (ULA & Sparse) + stress tests.

Generates:
  - results/february_threshold.json
  - results/sparse_extensions.json
"""

from __future__ import annotations

import json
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
    component_std,
    component_threshold,
    coprime_positions,
    nested_positions,
    rmse,
    sample_covariance,
    simulate_snapshots,
    source_angles,
    summarize,
    theoretical_correlation,
    uniform_angles,
)
from src.quantizer import (
    estimate_normalized_threshold,
    g_exact,
    norm_sf,
    quantize_complex,
    quantize_per_sensor,
    recover_closed_form,
    recover_one_bit,
)
from src.solvers import SNR_SCHEDULE, TARGET_KAPPA, next_voltage

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = ROOT / "results"
BLOCK = 200
N_TRIALS = 500
SNR_GRID = (-10, -5, 0, 5, 10, 15, 20)
ARRAYS = {"nested": nested_positions(), "coprime": coprime_positions()}


def run_ula_tracking() -> dict:
    rng = np.random.default_rng(2027)
    n_sensors, n_sources = 10, 6
    angles = uniform_angles(n_sources)

    zero_rate = []
    for kappa in (0.2, 0.4, 0.6, 0.8):
        alpha = component_threshold(n_sources, 0.0, kappa)
        ests = []
        for _ in range(N_TRIALS):
            snap = simulate_snapshots(np.arange(n_sensors), angles, 0.0, BLOCK, rng)
            ests.append(estimate_normalized_threshold(quantize_complex(snap, alpha)))
        vals = np.asarray(ests)
        zero_rate.append({"kappa": kappa, "mean": float(np.mean(vals)), "std": float(np.std(vals))})

    music = ULAMusic(n_sensors, n_sources)
    n_blocks = len(SNR_SCHEDULE)
    true_k = np.zeros((N_TRIALS, n_blocks))
    hat_k = np.zeros((N_TRIALS, n_blocks))
    volt = np.zeros((N_TRIALS, n_blocks))
    froz_k = np.zeros((N_TRIALS, n_blocks))
    err_tr = np.zeros((N_TRIALS, n_blocks))
    err_fr = np.zeros((N_TRIALS, n_blocks))
    err_kn = np.zeros((N_TRIALS, n_blocks))
    alpha0 = component_threshold(n_sources, 0.0, TARGET_KAPPA)
    for t in range(N_TRIALS):
        alpha = alpha0
        for i, snr in enumerate(SNR_SCHEDULE):
            snap = simulate_snapshots(np.arange(n_sensors), angles, snr, BLOCK, rng)
            sig = component_std(n_sources, snr)
            q = quantize_complex(snap, alpha)
            hat = estimate_normalized_threshold(q)
            true_k[t, i] = alpha / sig
            hat_k[t, i] = hat
            volt[t, i] = alpha
            err_tr[t, i] = rmse(music.estimate(sample_covariance(q)), angles)
            froz_k[t, i] = alpha0 / sig
            err_fr[t, i] = rmse(music.estimate(sample_covariance(quantize_complex(snap, alpha0))), angles)
            err_kn[t, i] = rmse(music.estimate(sample_covariance(quantize_complex(snap, TARGET_KAPPA * sig))), angles)
            alpha = next_voltage(alpha, hat, TARGET_KAPPA)

    blocks = []
    for i, snr in enumerate(SNR_SCHEDULE):
        blocks.append(
            {
                "block": i + 1,
                "snr_db": snr,
                "true_kappa_mean": float(np.mean(true_k[:, i])),
                "true_kappa_std": float(np.std(true_k[:, i])),
                "hat_kappa_mean": float(np.mean(hat_k[:, i])),
                "hat_kappa_std": float(np.std(hat_k[:, i])),
                "voltage_mean": float(np.mean(volt[:, i])),
                "frozen_kappa": float(np.mean(froz_k[:, i])),
                "tracking": summarize(err_tr[:, i].tolist()),
                "frozen": summarize(err_fr[:, i].tolist()),
                "known_variance": summarize(err_kn[:, i].tolist()),
            }
        )

    angles5 = uniform_angles(5)
    music5 = ULAMusic(n_sensors, 5)
    sigma5 = component_std(5, 0.0)
    ref_rows = []
    for se in (0.0, 0.05, 0.10, 0.15, 0.20):
        de, re, rse = [], [], []
        for _ in range(N_TRIALS):
            snap = simulate_snapshots(np.arange(n_sensors), angles5, 0.0, BLOCK, rng)
            eps = np.clip(rng.normal(0.0, se, size=n_sensors), -0.8, None)
            q = quantize_per_sensor(snap, TARGET_KAPPA * sigma5 * (1.0 + eps))
            cov = sample_covariance(q)
            de.append(rmse(music5.estimate(cov), angles5))
            rec = recover_closed_form(cov, TARGET_KAPPA)
            re.append(rmse(music5.estimate(rec), angles5))
            d_hat = np.diag(1.0 + eps)
            rse.append(rmse(music5.estimate(d_hat @ rec @ d_hat), angles5))
        ref_rows.append({"sigma_epsilon": se, "direct": summarize(de), "recon": summarize(re), "recon_scaled": summarize(rse)})

    return {
        "target_kappa": TARGET_KAPPA,
        "first_voltage": "Lambda for kappa=0.4 at 0 dB, not the true power",
        "snr_schedule_db": list(SNR_SCHEDULE),
        "block_snapshots": BLOCK,
        "n_trials": N_TRIALS,
        "zero_rate": zero_rate,
        "tracking": {"alpha0": alpha0, "blocks": blocks},
        "journal_reference": ref_rows,
    }


def run_sparse_tracking_and_stress() -> dict:
    rng = np.random.default_rng(20270415)
    n_sources = 12
    angles = source_angles(n_sources)
    alpha0 = component_threshold(n_sources, 0.0, TARGET_KAPPA)
    n_blocks = len(SNR_SCHEDULE)
    arrays_out = {}

    for arr_name, pos in ARRAYS.items():
        music = CoarrayMUSIC(pos, n_sources)
        true_k = np.zeros((N_TRIALS, n_blocks))
        hat_k = np.zeros((N_TRIALS, n_blocks))
        volt = np.zeros((N_TRIALS, n_blocks))
        froz_k = np.zeros((N_TRIALS, n_blocks))
        err_tr, err_fr, err_kn, err_1b = (
            np.zeros((N_TRIALS, n_blocks)),
            np.zeros((N_TRIALS, n_blocks)),
            np.zeros((N_TRIALS, n_blocks)),
            np.zeros((N_TRIALS, n_blocks)),
        )
        for t in range(N_TRIALS):
            alpha = alpha0
            for i, snr in enumerate(SNR_SCHEDULE):
                snap = simulate_snapshots(pos, angles, snr, BLOCK, rng)
                sig = component_std(n_sources, snr)
                q = quantize_complex(snap, alpha)
                hat = estimate_normalized_threshold(q)
                true_k[t, i] = alpha / sig
                hat_k[t, i] = hat
                volt[t, i] = alpha
                err_tr[t, i] = rmse(music.estimate(sample_covariance(q)), angles)
                froz_k[t, i] = alpha0 / sig
                err_fr[t, i] = rmse(music.estimate(sample_covariance(quantize_complex(snap, alpha0))), angles)
                err_kn[t, i] = rmse(music.estimate(sample_covariance(quantize_complex(snap, TARGET_KAPPA * sig))), angles)
                err_1b[t, i] = rmse(music.estimate(sample_covariance(quantize_complex(snap, 0.0))), angles)
                alpha = next_voltage(alpha, hat, TARGET_KAPPA)

        blocks = []
        for i, snr in enumerate(SNR_SCHEDULE):
            blocks.append(
                {
                    "block": i + 1,
                    "snr_db": snr,
                    "true_kappa_mean": float(np.mean(true_k[:, i])),
                    "true_kappa_std": float(np.std(true_k[:, i])),
                    "hat_kappa_mean": float(np.mean(hat_k[:, i])),
                    "hat_kappa_std": float(np.std(hat_k[:, i])),
                    "voltage_mean": float(np.mean(volt[:, i])),
                    "frozen_kappa": float(np.mean(froz_k[:, i])),
                    "tracking": summarize(err_tr[:, i].tolist()),
                    "frozen": summarize(err_fr[:, i].tolist()),
                    "known_variance": summarize(err_kn[:, i].tolist()),
                    "one_bit": summarize(err_1b[:, i].tolist()),
                }
            )
        arrays_out[arr_name] = {"blocks": blocks}

    p0 = 1.0 - 2.0 * norm_sf(TARGET_KAPPA)
    asym = []
    for geom_name, ang_g in {
        "k6_asym": np.linspace(5.0, 30.0, 6),
        "k12_asym": np.linspace(-10.0, 45.0, 12),
        "k12_tight_asym": np.linspace(0.0, 44.0, 12),
    }.items():
        for arr_name, pos in ARRAYS.items():
            music = CoarrayMUSIC(pos, len(ang_g))
            r = theoretical_correlation(pos, ang_g, 20.0)
            off = r.copy()
            np.fill_diagonal(off, 0.0)
            ry15 = g_exact(np.real(r), TARGET_KAPPA) + 1j * g_exact(np.imag(r), TARGET_KAPPA)
            np.fill_diagonal(ry15, 1.0 - p0)
            ry1 = g_exact(np.real(r), 0.0) + 1j * g_exact(np.imag(r), 0.0)
            np.fill_diagonal(ry1, 1.0 + 0j)
            asym.append(
                {
                    "geometry": geom_name,
                    "array": arr_name,
                    "n_sources": int(ang_g.size),
                    "angles_deg": ang_g.tolist(),
                    "snr_db": 20.0,
                    "max_abs_rho": float(np.max(np.abs(off))),
                    "direct_1bit_deg": rmse(music.estimate(ry1), ang_g),
                    "recon_1bit_deg": rmse(music.estimate(recover_one_bit(ry1)), ang_g),
                    "direct_1p5_deg": rmse(music.estimate(ry15), ang_g),
                    "recon_1p5_deg": rmse(music.estimate(recover_closed_form(ry15, TARGET_KAPPA)), ang_g),
                }
            )

    cases = {}
    for geom_name, ang_g in {"k6_asym": np.linspace(5.0, 30.0, 6), "k12_asym": np.linspace(-10.0, 45.0, 12)}.items():
        p200_rows, p1000_rows = [], []
        for arr_name, pos in ARRAYS.items():
            music = CoarrayMUSIC(pos, len(ang_g))
            for n_snap, snrs, dst in ((200, SNR_GRID, p200_rows), (1000, (0, 10, 20), p1000_rows)):
                for snr in snrs:
                    alpha = component_threshold(len(ang_g), float(snr), TARGET_KAPPA)
                    r = theoretical_correlation(pos, ang_g, float(snr))
                    off = r.copy()
                    np.fill_diagonal(off, 0.0)
                    b = {k: [] for k in ("unquantized", "direct_1bit", "recon_1bit", "direct_1p5", "recon_1p5")}
                    for _ in range(N_TRIALS):
                        snap = simulate_snapshots(pos, ang_g, float(snr), n_snap, rng)
                        c1 = sample_covariance(quantize_complex(snap, 0.0))
                        c15 = sample_covariance(quantize_complex(snap, alpha))
                        b["unquantized"].append(rmse(music.estimate(sample_covariance(snap)), ang_g))
                        b["direct_1bit"].append(rmse(music.estimate(c1), ang_g))
                        b["recon_1bit"].append(rmse(music.estimate(recover_one_bit(c1)), ang_g))
                        b["direct_1p5"].append(rmse(music.estimate(c15), ang_g))
                        b["recon_1p5"].append(rmse(music.estimate(recover_closed_form(c15, TARGET_KAPPA)), ang_g))
                    row = {k: summarize(v) for k, v in b.items()}
                    row.update({"max_abs_rho": float(np.max(np.abs(off))), "array": arr_name, "snr_db": snr, "n_snapshots": n_snap})
                    dst.append(row)
        cases[geom_name] = {"angles_deg": ang_g.tolist(), "p200": p200_rows, "p1000": p1000_rows}

    return {
        "seed": 20270415,
        "sparse_tracking": {
            "n_sources": n_sources,
            "angles_deg": angles.tolist(),
            "target_kappa": TARGET_KAPPA,
            "alpha0": alpha0,
            "block_snapshots": BLOCK,
            "n_trials": N_TRIALS,
            "snr_schedule_db": list(SNR_SCHEDULE),
            "arrays": arrays_out,
        },
        "high_corr_stress": {"n_trials": N_TRIALS, "kappa": TARGET_KAPPA, "asymptotic_bias_20db": asym, "geometries": cases},
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p1 = RESULTS / "february_threshold.json"
    p1.write_text(json.dumps(run_ula_tracking(), indent=2), encoding="utf-8")
    print(f"Saved {p1}")
    p2 = RESULTS / "sparse_extensions.json"
    p2.write_text(json.dumps(run_sparse_tracking_and_stress(), indent=2), encoding="utf-8")
    print(f"Saved {p2}")


if __name__ == "__main__":
    main()
