"""Experiment 02: Single-correlation Fisher information vs. kappa=0.4 on ULA.

Generates:
  - results/fisher_kappa.json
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
    ULAMusic,
    component_threshold,
    rmse,
    sample_covariance,
    simulate_snapshots,
    summarize,
    theoretical_correlation,
    uniform_angles,
)
from src.quantizer import dg_drho, multinomial_information, quantize_complex, tables

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = ROOT / "results"
JOURNAL_KAPPA = 0.4
CONFERENCE_ALPHA = (0.15, 0.3)
KAPPA_GRID = np.linspace(0.0, 1.4, 71)
RHOS = (0.2, 0.5, 0.8)
N_SENSORS = 10
N_SNAPSHOTS = 200
N_TRIALS = 120
SNR_DB = (-10, -5, 0, 5, 10)
SOURCE_COUNTS = (2, 4, 6)


def moment_information(rho: np.ndarray | float, kappa: float) -> np.ndarray:
    """Per-snapshot information of the product-moment estimator of rho."""
    rho_arr = np.asarray(rho, dtype=float)
    slope = dg_drho(rho_arr, kappa)
    var = tables().variance(np.clip(rho_arr, -0.999, 0.999), kappa)
    return slope**2 / var


def array_correlations(n_sources: int, snr_db: float) -> np.ndarray:
    angles = np.array([-10.0, 3.5]) if n_sources == 2 else uniform_angles(n_sources)
    cov = theoretical_correlation(np.arange(N_SENSORS), angles, snr_db)
    rows, cols = np.triu_indices(N_SENSORS, k=1)
    block = cov[rows, cols]
    return np.concatenate([np.real(block), np.imag(block)])


def fisher_maximizer(rhos: np.ndarray, grid: np.ndarray = KAPPA_GRID) -> tuple[float, np.ndarray]:
    scores = np.array([float(np.sum(moment_information(rhos, float(k)))) for k in grid])
    return float(grid[int(np.argmax(scores))]), scores


def direct_rmse(
    angles: np.ndarray,
    snr_db: float,
    kappa: float,
    n_trials: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    music = ULAMusic(N_SENSORS, len(angles))
    alpha = component_threshold(len(angles), snr_db, kappa)
    errors = []
    for _ in range(n_trials):
        snapshots = simulate_snapshots(np.arange(N_SENSORS), angles, snr_db, N_SNAPSHOTS, rng)
        quantized = quantize_complex(snapshots, alpha)
        errors.append(rmse(music.estimate(sample_covariance(quantized)), angles))
    return summarize(errors)


def single_correlation_curves() -> dict:
    found = {}
    for rho in RHOS:
        multi = np.array([multinomial_information(float(k), rho) for k in KAPPA_GRID])
        moment = np.array([float(moment_information(rho, float(k))) for k in KAPPA_GRID])
        found[str(rho)] = {
            "multinomial": multi.tolist(),
            "moment": moment.tolist(),
            "kappa_multinomial": float(KAPPA_GRID[int(np.argmax(multi))]),
            "kappa_moment": float(KAPPA_GRID[int(np.argmax(moment))]),
        }
    return found


def main() -> None:
    tables()
    single = single_correlation_curves()
    rng = np.random.default_rng(2026)
    rows = []
    for n_sources in SOURCE_COUNTS:
        angles = np.array([-10.0, 3.5]) if n_sources == 2 else uniform_angles(n_sources)
        for snr in SNR_DB:
            rhos = array_correlations(n_sources, float(snr))
            kappa_f, _ = fisher_maximizer(rhos)
            journal = direct_rmse(angles, float(snr), JOURNAL_KAPPA, N_TRIALS, rng)
            fisher = direct_rmse(angles, float(snr), kappa_f, N_TRIALS, rng)
            rows.append(
                {
                    "n_sensors": N_SENSORS,
                    "n_sources": n_sources,
                    "angles_deg": angles.tolist(),
                    "snr_db": snr,
                    "n_snapshots": N_SNAPSHOTS,
                    "median_abs_rho": float(np.median(np.abs(rhos))),
                    "kappa_fisher": kappa_f,
                    "kappa_journal": JOURNAL_KAPPA,
                    "journal": journal,
                    "fisher": fisher,
                }
            )
    payload = {
        "criterion": "(dg/drho)^2 / Var(Q_i Q_j), summed over off-diagonal real and imaginary parts",
        "conference_alpha_on_kappa_axis_only_if_sigma_is_one": list(CONFERENCE_ALPHA),
        "kappa_grid": KAPPA_GRID.tolist(),
        "single_correlation": single,
        "uniform_array": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "fisher_kappa.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
