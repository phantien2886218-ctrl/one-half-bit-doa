"""Experiment 04: Coarray zero-lag bias, Shrink-PSD & Pre- vs. Post-inversion ablation.

Generates:
  - results/upgrade2_shrink_psd_coarray.json
  - results/exp4_shrink_ablation.json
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
    component_threshold,
    coprime_positions,
    nested_positions,
    rmse,
    sample_covariance,
    simulate_snapshots,
    source_angles,
    summarize,
    theoretical_correlation,
)
from src.quantizer import (
    coarray_zero_lag_bias,
    g_exact,
    ledoit_wolf_shrink_cov,
    norm_sf,
    project_psd,
    quantize_complex,
    recover_closed_form,
    recover_shrink_psd,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = ROOT / "results"
KAPPA = 0.4
N_SOURCES = 12
N_TRIALS_SNAP = 500
N_TRIALS_ASYM = 200
SNAPSHOT_GRID = (25, 40, 60, 100, 200, 400)
ARRAYS = {"nested": nested_positions(), "coprime": coprime_positions()}


def _off_diagonal_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    err = estimate - truth
    np.fill_diagonal(err, 0.0)
    ref = truth.copy()
    np.fill_diagonal(ref, 0.0)
    denom = float(np.linalg.norm(ref))
    return 0.0 if denom == 0.0 else float(np.linalg.norm(err) / denom)


def _neg_eig_ratio(mat: np.ndarray) -> float:
    herm = 0.5 * (mat + mat.conj().T)
    eigs = np.linalg.eigvalsh(herm)
    neg = float(np.sum(np.maximum(-eigs, 0.0)))
    tot = float(np.sum(np.abs(eigs)))
    return 0.0 if tot <= 1e-15 else neg / tot


def _clip_rate(cov: np.ndarray, g_max: float) -> float:
    m = cov.shape[0]
    rows, cols = np.triu_indices(m, k=1)
    vals = np.concatenate([np.real(cov[rows, cols]), np.imag(cov[rows, cols])])
    return float(np.mean(np.abs(vals) >= g_max - 1e-9))


def run_shrink_coarray() -> dict:
    rng = np.random.default_rng(20270502)
    zero_lag = [coarray_zero_lag_bias(k) for k in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]

    angles = source_angles(N_SOURCES)
    methods = ("unquantized", "direct_1p5", "recon_1p5", "psd_recon_1p5", "shrink_psd_1p5")
    snaps = []
    for arr_name, positions in ARRAYS.items():
        music = CoarrayMUSIC(positions, N_SOURCES)
        for snr_db in (0.0, 10.0):
            alpha = component_threshold(N_SOURCES, snr_db, KAPPA)
            truth = theoretical_correlation(positions, angles, snr_db)
            for n_snap in SNAPSHOT_GRID:
                buckets = {m: [] for m in methods}
                corr_err = {m: [] for m in ("direct_1p5", "recon_1p5", "shrink_psd_1p5")}
                lambdas = []
                for _ in range(N_TRIALS_SNAP):
                    snapshots = simulate_snapshots(positions, angles, snr_db, n_snap, rng)
                    unq = sample_covariance(snapshots)
                    q = quantize_complex(snapshots, alpha)
                    ry = sample_covariance(q)
                    rec = recover_closed_form(ry, KAPPA)
                    rec_psd = project_psd(rec)
                    sh_psd, lam = recover_shrink_psd(q, KAPPA)
                    lambdas.append(lam)

                    buckets["unquantized"].append(rmse(music.estimate(unq), angles))
                    buckets["direct_1p5"].append(rmse(music.estimate(ry), angles))
                    buckets["recon_1p5"].append(rmse(music.estimate(rec), angles))
                    buckets["psd_recon_1p5"].append(rmse(music.estimate(rec_psd), angles))
                    buckets["shrink_psd_1p5"].append(rmse(music.estimate(sh_psd), angles))

                    corr_err["direct_1p5"].append(_off_diagonal_error(ry, truth))
                    corr_err["recon_1p5"].append(_off_diagonal_error(rec, truth))
                    corr_err["shrink_psd_1p5"].append(_off_diagonal_error(sh_psd, truth))

                row = {
                    "array": arr_name,
                    "snr_db": snr_db,
                    "n_snapshots": n_snap,
                    "mean_lw_lambda": float(np.mean(lambdas)),
                    "correlation_error": {k: float(np.mean(v)) for k, v in corr_err.items()},
                }
                for m in methods:
                    row[m] = summarize(buckets[m])
                snaps.append(row)

    geometries = {"k6_asym": np.linspace(5.0, 30.0, 6), "k12_asym": np.linspace(-10.0, 45.0, 12)}
    p0 = 1.0 - 2.0 * norm_sf(KAPPA)
    asym_rows, mc_rows = [], []
    for geom_name, ang_g in geometries.items():
        for arr_name, positions in ARRAYS.items():
            music = CoarrayMUSIC(positions, len(ang_g))
            r = theoretical_correlation(positions, ang_g, 20.0)
            ry = g_exact(np.real(r), KAPPA) + 1j * g_exact(np.imag(r), KAPPA)
            np.fill_diagonal(ry, 1.0 - p0)
            rec = recover_closed_form(ry, KAPPA)
            sh_asym = project_psd(rec)
            asym_rows.append(
                {
                    "geometry": geom_name,
                    "array": arr_name,
                    "snr_db": 20.0,
                    "direct_1p5_deg": rmse(music.estimate(ry), ang_g),
                    "recon_1p5_deg": rmse(music.estimate(rec), ang_g),
                    "shrink_psd_asym_deg": rmse(music.estimate(sh_asym), ang_g),
                }
            )
            for n_snap in (200, 1000):
                alpha = component_threshold(len(ang_g), 20.0, KAPPA)
                buckets = {m: [] for m in ("unquantized", "direct_1p5", "recon_1p5", "shrink_psd_1p5")}
                lams = []
                for _ in range(N_TRIALS_ASYM):
                    snap = simulate_snapshots(positions, ang_g, 20.0, n_snap, rng)
                    q = quantize_complex(snap, alpha)
                    ry_s = sample_covariance(q)
                    rec_s = recover_closed_form(ry_s, KAPPA)
                    sh_s, lam = recover_shrink_psd(q, KAPPA)
                    lams.append(lam)
                    buckets["unquantized"].append(rmse(music.estimate(sample_covariance(snap)), ang_g))
                    buckets["direct_1p5"].append(rmse(music.estimate(ry_s), ang_g))
                    buckets["recon_1p5"].append(rmse(music.estimate(rec_s), ang_g))
                    buckets["shrink_psd_1p5"].append(rmse(music.estimate(sh_s), ang_g))
                row = {
                    "geometry": geom_name,
                    "array": arr_name,
                    "snr_db": 20.0,
                    "n_snapshots": n_snap,
                    "mean_lw_lambda": float(np.mean(lams)),
                }
                for m, vals in buckets.items():
                    row[m] = summarize(vals)
                mc_rows.append(row)

    return {
        "kappa": KAPPA,
        "n_sources": N_SOURCES,
        "n_trials_snapshot": N_TRIALS_SNAP,
        "n_trials_asymptotic": N_TRIALS_ASYM,
        "seed": 20270502,
        "zero_lag_bias_table": zero_lag,
        "snapshot_sweep_500": snaps,
        "asymptotic_and_high_corr": {"asymptotic_20db": asym_rows, "finite_20db": mc_rows},
    }


def run_pre_vs_post_ablation() -> dict:
    rng = np.random.default_rng(20270604)
    angles = source_angles(N_SOURCES)
    g_max = 2.0 * norm_sf(KAPPA)
    ab_methods = ("direct_1p5", "raw_recon", "recon_psd", "post_shrink_psd", "pre_shrink_psd")
    rows = []

    for arr_name, positions in ARRAYS.items():
        music = CoarrayMUSIC(positions, N_SOURCES)
        for snr_db in (0.0, 10.0):
            alpha = component_threshold(N_SOURCES, snr_db, KAPPA)
            for n_snap in SNAPSHOT_GRID:
                buckets = {m: [] for m in ab_methods}
                clip_raw, clip_pre, neg_raw, neg_pre, lam_vals = [], [], [], [], []
                for _ in range(N_TRIALS_SNAP):
                    snap = simulate_snapshots(positions, angles, snr_db, n_snap, rng)
                    q = quantize_complex(snap, alpha)
                    ry = sample_covariance(q)
                    ry_pre, lam = ledoit_wolf_shrink_cov(q)

                    rec_raw = recover_closed_form(ry, KAPPA)
                    rec_psd = project_psd(rec_raw)
                    post_shrink = project_psd(
                        (1.0 - lam) * rec_raw + lam * np.eye(positions.size, dtype=complex)
                    )
                    rec_pre_raw = recover_closed_form(ry_pre, KAPPA)
                    rec_pre_psd = project_psd(rec_pre_raw)

                    buckets["direct_1p5"].append(rmse(music.estimate(ry), angles))
                    buckets["raw_recon"].append(rmse(music.estimate(rec_raw), angles))
                    buckets["recon_psd"].append(rmse(music.estimate(rec_psd), angles))
                    buckets["post_shrink_psd"].append(rmse(music.estimate(post_shrink), angles))
                    buckets["pre_shrink_psd"].append(rmse(music.estimate(rec_pre_psd), angles))

                    clip_raw.append(_clip_rate(ry, g_max))
                    clip_pre.append(_clip_rate(ry_pre, g_max))
                    neg_raw.append(_neg_eig_ratio(rec_raw))
                    neg_pre.append(_neg_eig_ratio(rec_pre_raw))
                    lam_vals.append(lam)

                rows.append(
                    {
                        "array": arr_name,
                        "snr_db": snr_db,
                        "n_snapshots": n_snap,
                        "methods": {m: summarize(buckets[m]) for m in ab_methods},
                        "diagnostics": {
                            "mean_lw_lambda": float(np.mean(lam_vals)),
                            "clip_rate_raw": float(np.mean(clip_raw)),
                            "clip_rate_pre_shrunk": float(np.mean(clip_pre)),
                            "neg_eig_ratio_raw": float(np.mean(neg_raw)),
                            "neg_eig_ratio_pre_shrunk": float(np.mean(neg_pre)),
                        },
                    }
                )
    return {"n_trials": N_TRIALS_SNAP, "kappa": KAPPA, "n_sources": N_SOURCES, "ablation": rows}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p1 = RESULTS / "upgrade2_shrink_psd_coarray.json"
    p1.write_text(json.dumps(run_shrink_coarray(), indent=2), encoding="utf-8")
    print(f"Saved {p1}")
    p2 = RESULTS / "exp4_shrink_ablation.json"
    p2.write_text(json.dumps(run_pre_vs_post_ablation(), indent=2), encoding="utf-8")
    print(f"Saved {p2}")


if __name__ == "__main__":
    main()
