"""Experiment 9: 500-trial Accuracy-Runtime Pareto & Toeplitz / ADMM-SPA Benchmarks."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from src.quantizer import quantize_complex, recover_closed_form, recover_shrink_psd
from src.solvers import CoarrayToeplitzSolvers

OUT = ROOT / "results" / "exp09_pareto_toeplitz.json"
N_TRIALS = 500
N_TIMING = 100
KAPPA = 0.4


def _run_cell(
    arr_name: str,
    pos: np.ndarray,
    angles: np.ndarray,
    snr_db: float,
    n_snap: int,
    rng: np.random.Generator,
) -> dict:
    music = CoarrayMUSIC(pos, len(angles))
    toep = CoarrayToeplitzSolvers(pos, len(angles))
    lam = component_threshold(len(angles), snr_db, KAPPA)

    methods = (
        "direct_1p5_music",
        "raw_recon_1p5_music",
        "shrink_psd_1p5_music",
        "shrink_dykstra_toep_music",
        "direct_admm_toep_music",
        "shrink_admm_toep_music",
        "shrink_admm_spa_music",
    )
    errs: dict[str, list[float]] = {m: [] for m in methods}

    for _ in range(N_TRIALS):
        snap = simulate_snapshots(pos, angles, snr_db, n_snap, rng)
        q = quantize_complex(snap, lam)
        ry = sample_covariance(q)
        cov_raw = recover_closed_form(ry, KAPPA)
        cov_sh, _ = recover_shrink_psd(q, KAPPA)

        errs["direct_1p5_music"].append(rmse(music.estimate(ry), angles))
        errs["raw_recon_1p5_music"].append(rmse(music.estimate(cov_raw), angles))
        errs["shrink_psd_1p5_music"].append(rmse(music.estimate(cov_sh), angles))
        errs["shrink_dykstra_toep_music"].append(
            rmse(toep.estimate_music(toep.dykstra_toeplitz_psd(cov_sh)), angles)
        )
        errs["direct_admm_toep_music"].append(
            rmse(toep.estimate_music(toep.admm_toeplitz_psd(ry)), angles)
        )
        errs["shrink_admm_toep_music"].append(
            rmse(toep.estimate_music(toep.admm_toeplitz_psd(cov_sh)), angles)
        )
        errs["shrink_admm_spa_music"].append(
            rmse(toep.estimate_music(toep.admm_spa(cov_sh)), angles)
        )

    return {
        "array": arr_name,
        "snr_db": snr_db,
        "n_snapshots": n_snap,
        "virtual_aperture_md": int(toep.m_d),
        "coarray_sub_len": int(toep.sub_len),
        "methods": {m: summarize(errs[m]) for m in methods},
    }


def _benchmark_runtime(
    arr_name: str,
    pos: np.ndarray,
    angles: np.ndarray,
    n_snap: int,
    rng: np.random.Generator,
) -> dict:
    music = CoarrayMUSIC(pos, len(angles))
    toep = CoarrayToeplitzSolvers(pos, len(angles))
    lam = component_threshold(len(angles), 0.0, KAPPA)

    q_list = [
        quantize_complex(simulate_snapshots(pos, angles, 0.0, n_snap, rng), lam)
        for _ in range(N_TIMING)
    ]

    # Warmup JIT/BLAS paths
    _ = music.estimate(recover_shrink_psd(q_list[0], KAPPA)[0])
    _ = toep.estimate_music(toep.admm_spa(recover_shrink_psd(q_list[0], KAPPA)[0]))

    def _time_fn(fn) -> float:
        t0 = time.perf_counter()
        for q in q_list:
            _ = fn(q)
        return (time.perf_counter() - t0) * 1000.0 / N_TIMING

    timings_ms = {
        "direct_1p5_music": _time_fn(lambda q: music.estimate(sample_covariance(q))),
        "raw_recon_1p5_music": _time_fn(
            lambda q: music.estimate(recover_closed_form(sample_covariance(q), KAPPA))
        ),
        "shrink_psd_1p5_music": _time_fn(
            lambda q: music.estimate(recover_shrink_psd(q, KAPPA)[0])
        ),
        "shrink_dykstra_toep_music": _time_fn(
            lambda q: toep.estimate_music(toep.dykstra_toeplitz_psd(recover_shrink_psd(q, KAPPA)[0]))
        ),
        "direct_admm_toep_music": _time_fn(
            lambda q: toep.estimate_music(toep.admm_toeplitz_psd(sample_covariance(q)))
        ),
        "shrink_admm_toep_music": _time_fn(
            lambda q: toep.estimate_music(toep.admm_toeplitz_psd(recover_shrink_psd(q, KAPPA)[0]))
        ),
        "shrink_admm_spa_music": _time_fn(
            lambda q: toep.estimate_music(toep.admm_spa(recover_shrink_psd(q, KAPPA)[0]))
        ),
    }
    return {
        "array": arr_name,
        "n_snapshots": n_snap,
        "n_trials": N_TIMING,
        "avg_time_ms": timings_ms,
    }


def main() -> None:
    rng = np.random.default_rng(20270901)
    angles = source_angles(12)
    arrays = {"nested": nested_positions(), "coprime": coprime_positions()}
    cells = [
        (0.0, 25),
        (0.0, 40),
        (0.0, 60),
        (0.0, 200),
        (10.0, 25),
        (10.0, 40),
        (10.0, 200),
    ]

    accuracy_rows = []
    for arr_name, pos in arrays.items():
        for snr_db, n_snap in cells:
            row = _run_cell(arr_name, pos, angles, snr_db, n_snap, rng)
            accuracy_rows.append(row)
            m = row["methods"]
            print(
                f"[exp09] {arr_name:7s} snr={snr_db:4.0f} P={n_snap:3d} | "
                f"dir={m['direct_1p5_music']['median_deg']:.3f} "
                f"raw={m['raw_recon_1p5_music']['median_deg']:.3f} "
                f"sh={m['shrink_psd_1p5_music']['median_deg']:.3f} "
                f"dyk={m['shrink_dykstra_toep_music']['median_deg']:.3f} "
                f"admmT={m['shrink_admm_toep_music']['median_deg']:.3f} "
                f"admmSPA={m['shrink_admm_spa_music']['median_deg']:.3f}",
                flush=True,
            )

    runtime_rows = []
    for arr_name, pos in arrays.items():
        for n_snap in (40, 200):
            rt = _benchmark_runtime(arr_name, pos, angles, n_snap, rng)
            runtime_rows.append(rt)
            print(f"[exp09] runtime {arr_name} P={n_snap}: {rt['avg_time_ms']}", flush=True)

    payload = {
        "n_trials": N_TRIALS,
        "n_timing": N_TIMING,
        "kappa": KAPPA,
        "n_sources": 12,
        "accuracy_rows": accuracy_rows,
        "runtime_rows": runtime_rows,
        "literature_sdp_reference_s": {
            "notes": "Reported wall-clock times (seconds) for CVX/SDPT3 & pseudo-likelihood EM solvers in cited literature.",
            "Pen26_1p5B_SCE": {"range_s": [4.0, 18.0], "setup": "M=6..12 SLA, M_D<=42, P=100, MATLAB CVX/SDPT3"},
            "Che26_1p5B_SCE": {"range_s": [0.60, 0.80], "setup": "M_D=12, MATLAB CVX/SDPT3 (equivalent to SPA on R_y)"},
            "Che26_1p5B_ANM": {"range_s": [1.04, 4.66], "setup": "M_D=12..30, P=24..96, MATLAB CVX/SDPT3"},
            "Che26_1p5B_ANM_D": {"range_s": [1.50, 10.71], "setup": "M_D=12..30, P=24..96, MATLAB CVX/SDPT3"},
            "Liu26b_SPA": {"range_s": [0.77, 1.25], "setup": "Cross-dipole L=6..12, P=100, MATLAB CVX/SeDuMi"},
            "Liu26b_PC_SBI_500": {"range_s": [0.76, 13.9], "setup": "Cross-dipole L=6..12, I_max=500, MATLAB"},
            "Liu26b_PC_SBI_5000": {"range_s": [2.82, 28.9], "setup": "Cross-dipole L=6..12, I_max=5000, MATLAB"},
        },
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
