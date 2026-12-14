"""Experiment 06: Non-MUSIC sparse baselines (Coarray IAA & SPICE) + bit-rate fairness.

Generates:
  - results/exp3_nonmusic_baseline.json
"""

from __future__ import annotations

import json
import math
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
    component_threshold,
    coprime_positions,
    nested_positions,
    rmse,
    sample_covariance,
    simulate_snapshots,
    source_angles,
    summarize,
)
from src.quantizer import (
    norm_sf,
    output_entropy,
    quantize_complex,
    recover_closed_form,
    recover_shrink_psd,
)
from src.solvers import CoarraySparseSolvers

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = ROOT / "results"
KAPPA = 0.4
N_SOURCES = 12
N_TRIALS = 500
SNR_SET = (0.0, 10.0)
SNAPSHOT_GRID = (25, 40, 60, 200)
ARRAYS = {"nested": nested_positions(), "coprime": coprime_positions()}


def run_benchmark(rng: np.random.Generator) -> list[dict]:
    angles = source_angles(N_SOURCES)
    methods = (
        "direct_1p5_music",
        "raw_recon_1p5_music",
        "shrink_psd_1p5_music",
        "coarray_iaa_direct_1p5",
        "coarray_iaa_shrink_1p5",
        "coarray_spice_direct_1p5",
        "coarray_spice_shrink_1p5",
    )
    rows = []

    for arr_name, positions in ARRAYS.items():
        music = CoarrayMUSIC(positions, N_SOURCES)
        sparse_solver = CoarraySparseSolvers(music, grid_step_deg=0.5)
        for snr_db in SNR_SET:
            alpha = component_threshold(N_SOURCES, snr_db, KAPPA)
            for n_snap in SNAPSHOT_GRID:
                buckets = {m: [] for m in methods}
                for _ in range(N_TRIALS):
                    snap = simulate_snapshots(positions, angles, snr_db, n_snap, rng)
                    q = quantize_complex(snap, alpha)
                    ry = sample_covariance(q)
                    rec_raw = recover_closed_form(ry, KAPPA)
                    rec_sh, _ = recover_shrink_psd(q, KAPPA)

                    buckets["direct_1p5_music"].append(rmse(music.estimate(ry), angles))
                    buckets["raw_recon_1p5_music"].append(rmse(music.estimate(rec_raw), angles))
                    buckets["shrink_psd_1p5_music"].append(rmse(music.estimate(rec_sh), angles))
                    buckets["coarray_iaa_direct_1p5"].append(rmse(sparse_solver.estimate_iaa(ry), angles))
                    buckets["coarray_iaa_shrink_1p5"].append(rmse(sparse_solver.estimate_iaa(rec_sh), angles))
                    buckets["coarray_spice_direct_1p5"].append(rmse(sparse_solver.estimate_spice(ry), angles))
                    buckets["coarray_spice_shrink_1p5"].append(rmse(sparse_solver.estimate_spice(rec_sh), angles))

                rows.append(
                    {
                        "array": arr_name,
                        "snr_db": snr_db,
                        "n_snapshots": n_snap,
                        "methods": {m: summarize(buckets[m]) for m in methods},
                    }
                )
    return rows


def run_runtime_comparison(rng: np.random.Generator) -> list[dict]:
    angles = source_angles(N_SOURCES)
    n_timing, snr_db, n_snap = 100, 0.0, 40
    alpha = component_threshold(N_SOURCES, snr_db, KAPPA)
    out = []

    for arr_name, positions in ARRAYS.items():
        music = CoarrayMUSIC(positions, N_SOURCES)
        solver = CoarraySparseSolvers(music, grid_step_deg=0.5)
        q_list = [quantize_complex(simulate_snapshots(positions, angles, snr_db, n_snap, rng), alpha) for _ in range(n_timing)]

        t0 = time.perf_counter()
        for q in q_list:
            sh, _ = recover_shrink_psd(q, KAPPA)
            music.estimate(sh)
        t_music = (time.perf_counter() - t0) / n_timing

        t0 = time.perf_counter()
        for q in q_list:
            sh, _ = recover_shrink_psd(q, KAPPA)
            solver.estimate_iaa(sh)
        t_iaa = (time.perf_counter() - t0) / n_timing

        t0 = time.perf_counter()
        for q in q_list:
            sh, _ = recover_shrink_psd(q, KAPPA)
            solver.estimate_spice(sh)
        t_spice = (time.perf_counter() - t0) / n_timing

        out.append(
            {
                "array": arr_name,
                "coarray_half_length": int(music.half_length),
                "n_trials": n_timing,
                "shrink_psd_music_ms": t_music * 1000.0,
                "coarray_iaa_shrink_ms": t_iaa * 1000.0,
                "coarray_spice_shrink_ms": t_spice * 1000.0,
                "iaa_over_music_ratio": t_iaa / t_music,
                "spice_over_music_ratio": t_spice / t_music,
            }
        )
    return out


def hardware_fairness_table() -> dict:
    p0_15 = 1.0 - 2.0 * norm_sf(KAPPA)
    q2 = norm_sf(0.7)
    p_in2 = 0.5 - q2
    h_2bit = float(-2.0 * (q2 * math.log2(q2) + p_in2 * math.log2(p_in2)))
    return {
        "notes": (
            f"Each real/imag branch outputs discrete symbols. Raw fixed-width binary bus "
            f"requires ceil(log2(L)) bits per sample (1 bit for 1-bit, 2 bits for 3-level or "
            f"4-level), while block/entropy coding reduces 1.5-bit rate to log2(3)=1.585 or "
            f"H(0.4)={output_entropy(KAPPA):.3f} bits/component. Comparator hardware count drops 33% "
            f"(2 vs 3 per rail) relative to 2-bit flash ADC, and {100.0 * p0_15:.1f}% zero-state "
            f"occupancy eliminates comparator/line switching power."
        ),
        "quantizers": [
            {
                "scheme": "1-bit",
                "levels_per_rail": 2,
                "comparators_per_iq_rail": 1,
                "comparators_per_complex_sensor": 2,
                "raw_bus_bits_per_rail": 1,
                "log2_levels_bits": 1.0,
                "source_entropy_bits_at_op": 1.0,
                "zero_state_prob": 0.0,
                "blind_power_recovery": False,
            },
            {
                "scheme": "1.5-bit (kappa=0.4)",
                "levels_per_rail": 3,
                "comparators_per_iq_rail": 2,
                "comparators_per_complex_sensor": 4,
                "raw_bus_bits_per_rail": 2,
                "log2_levels_bits": math.log2(3.0),
                "source_entropy_bits_at_op": output_entropy(KAPPA),
                "zero_state_prob": p0_15,
                "blind_power_recovery": True,
            },
            {
                "scheme": "2-bit (kappa=0.7)",
                "levels_per_rail": 4,
                "comparators_per_iq_rail": 3,
                "comparators_per_complex_sensor": 6,
                "raw_bus_bits_per_rail": 2,
                "log2_levels_bits": 2.0,
                "source_entropy_bits_at_op": h_2bit,
                "zero_state_prob": 0.0,
                "blind_power_recovery": True,
            },
        ],
    }


def main() -> None:
    rng = np.random.default_rng(20270603)
    payload = {
        "n_trials": N_TRIALS,
        "kappa": KAPPA,
        "n_sources": N_SOURCES,
        "nonmusic_benchmark": run_benchmark(rng),
        "runtime_comparison": run_runtime_comparison(rng),
        "hardware_fairness": hardware_fairness_table(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "exp3_nonmusic_baseline.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
