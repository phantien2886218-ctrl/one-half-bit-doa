"""Experiment 05: 500-trial 1 / 1.5 / 2-bit sparse benchmark & TSP Table I CPU runtime.

Generates:
  - results/upgrade3_ieee_benchmark.json
"""

from __future__ import annotations

import json
import sys
import time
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
    quantize_complex,
    quantize_complex_2bit,
    recover_blind_asymmetric,
    recover_closed_form,
    recover_one_bit,
    recover_shrink_psd,
    recover_tsp_algorithm1,
    recover_two_bit,
    tables,
    two_bit_table,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = ROOT / "results"
KAPPA_1P5 = 0.4
KAPPA_2BIT = 0.7
N_SOURCES = 12
N_TRIALS = 500
SNR_GRID = (-10, -5, 0, 5, 10, 15, 20)
SNAPSHOT_GRID = (25, 40, 60, 100, 200, 400)
ARRAYS = {"nested": nested_positions(), "coprime": coprime_positions()}
METHODS = (
    "unquantized",
    "direct_1bit",
    "recon_1bit",
    "direct_1p5",
    "recon_1p5",
    "shrink_psd_1p5",
    "direct_2bit",
    "recon_2bit",
)


def _eval_sparse_setting(
    positions: np.ndarray,
    angles: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    rng: np.random.Generator,
) -> dict:
    music = CoarrayMUSIC(positions, len(angles))
    alpha_15 = component_threshold(len(angles), snr_db, KAPPA_1P5)
    alpha_2 = component_threshold(len(angles), snr_db, KAPPA_2BIT)
    buckets = {m: [] for m in METHODS}

    for _ in range(N_TRIALS):
        snapshots = simulate_snapshots(positions, angles, snr_db, n_snapshots, rng)
        unq = sample_covariance(snapshots)
        c1 = sample_covariance(quantize_complex(snapshots, 0.0))
        q15 = quantize_complex(snapshots, alpha_15)
        c15 = sample_covariance(q15)
        q2 = quantize_complex_2bit(snapshots, alpha_2)
        c2 = sample_covariance(q2)
        sh15, _ = recover_shrink_psd(q15, KAPPA_1P5)

        buckets["unquantized"].append(rmse(music.estimate(unq), angles))
        buckets["direct_1bit"].append(rmse(music.estimate(c1), angles))
        buckets["recon_1bit"].append(rmse(music.estimate(recover_one_bit(c1)), angles))
        buckets["direct_1p5"].append(rmse(music.estimate(c15), angles))
        buckets["recon_1p5"].append(rmse(music.estimate(recover_closed_form(c15, KAPPA_1P5)), angles))
        buckets["shrink_psd_1p5"].append(rmse(music.estimate(sh15), angles))
        buckets["direct_2bit"].append(rmse(music.estimate(c2), angles))
        buckets["recon_2bit"].append(rmse(music.estimate(recover_two_bit(c2, KAPPA_2BIT)), angles))

    return {m: summarize(buckets[m]) for m in METHODS}


def run_sparse_500_snr(rng: np.random.Generator) -> list[dict]:
    angles = source_angles(N_SOURCES)
    rows = []
    for arr_name, positions in ARRAYS.items():
        for snr_db in SNR_GRID:
            res = _eval_sparse_setting(positions, angles, float(snr_db), 200, rng)
            res.update({"array": arr_name, "snr_db": snr_db, "n_snapshots": 200})
            rows.append(res)
    return rows


def run_sparse_500_snapshots(rng: np.random.Generator) -> list[dict]:
    angles = source_angles(N_SOURCES)
    rows = []
    for arr_name, positions in ARRAYS.items():
        for n_snap in SNAPSHOT_GRID:
            res = _eval_sparse_setting(positions, angles, 0.0, n_snap, rng)
            res.update({"array": arr_name, "snr_db": 0.0, "n_snapshots": n_snap})
            rows.append(res)
    return rows


def run_cpu_benchmark(rng: np.random.Generator) -> dict:
    n_sensors, n_sources, n_snapshots, snr_db = 10, 6, 200, -10.0
    angles = uniform_angles(n_sources)
    music = ULAMusic(n_sensors, n_sources)
    alpha_15 = component_threshold(n_sources, snr_db, KAPPA_1P5)
    alpha_2 = component_threshold(n_sources, snr_db, KAPPA_2BIT)

    tables()
    two_bit_table()

    n_fast = 200
    fast_samples = [simulate_snapshots(np.arange(n_sensors), angles, snr_db, n_snapshots, rng) for _ in range(n_fast)]
    q15_list = [quantize_complex(x, alpha_15) for x in fast_samples]
    q2_list = [quantize_complex_2bit(x, alpha_2) for x in fast_samples]

    def _bench(fn, items) -> float:
        t0 = time.perf_counter()
        for item in items:
            music.estimate(fn(item))
        return (time.perf_counter() - t0) / len(items)

    fast_rows = [
        {"algorithm": "Direct 1.5-bit MUSIC", "n_trials": n_fast, "avg_time_s": _bench(sample_covariance, q15_list)},
        {"algorithm": "Table Recon 1.5-bit MUSIC (Ours)", "n_trials": n_fast, "avg_time_s": _bench(lambda q: recover_closed_form(sample_covariance(q), KAPPA_1P5), q15_list)},
        {"algorithm": "Shrink-PSD 1.5-bit MUSIC (Ours)", "n_trials": n_fast, "avg_time_s": _bench(lambda q: recover_shrink_psd(q, KAPPA_1P5)[0], q15_list)},
        {"algorithm": "Blind Asym. Recon 1.5-bit MUSIC (Ours)", "n_trials": n_fast, "avg_time_s": _bench(lambda q: recover_blind_asymmetric(q, alpha_15)["cov_matrix"], q15_list)},
        {"algorithm": "Table Recon 2-bit MUSIC (Ours)", "n_trials": n_fast, "avg_time_s": _bench(lambda q: recover_two_bit(sample_covariance(q), KAPPA_2BIT), q2_list)},
    ]

    n_tsp = 10
    tsp_rows = []
    for order in (2, 5, 10):
        for m_max in (50, 100, 200):
            t_fly = _bench(lambda q: recover_tsp_algorithm1(q, KAPPA_1P5, order=order, max_iter=m_max, precompute_hermite=False), q15_list[:n_tsp])
            t_pre = _bench(lambda q: recover_tsp_algorithm1(q, KAPPA_1P5, order=order, max_iter=m_max, precompute_hermite=True), q15_list[:n_tsp])
            tsp_rows.append({"order": order, "max_iter": m_max, "n_trials": n_tsp, "avg_time_on_the_fly_s": t_fly, "avg_time_precomputed_s": t_pre})

    tsp_slowest = tsp_rows[-1]["avg_time_on_the_fly_s"]
    return {
        "setup": "M=10 ULA, K=6 in [-60, 60], P=200, SNR=-10 dB, kappa=0.4",
        "fast_methods": fast_rows,
        "tsp_algorithm1": tsp_rows,
        "speedup_table_vs_tsp_n10_m200": float(tsp_slowest / fast_rows[1]["avg_time_s"]),
        "speedup_direct_vs_tsp_n10_m200": float(tsp_slowest / fast_rows[0]["avg_time_s"]),
    }


def main() -> None:
    rng = np.random.default_rng(20270503)
    payload = {
        "n_trials_sparse": N_TRIALS,
        "kappa_1p5": KAPPA_1P5,
        "kappa_2bit": KAPPA_2BIT,
        "n_sources": N_SOURCES,
        "seed": 20270503,
        "sparse_500_snr": run_sparse_500_snr(rng),
        "sparse_500_snapshots": run_sparse_500_snapshots(rng),
        "cpu_complexity_benchmark": run_cpu_benchmark(rng),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "upgrade3_ieee_benchmark.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
