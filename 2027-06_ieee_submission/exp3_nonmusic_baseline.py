"""Experiment 3: Non-MUSIC sparse baselines (Coarray IAA & SPICE) + bit-rate fairness.

1. Pure-NumPy parameter-free Coarray IAA and Coarray SPICE on the PSD-projected
   virtual Toeplitz covariance T_v (10-sensor Nested & Coprime, K=12 sources,
   SNR in {0, 10} dB, P in {25, 40, 60, 200}, 500 Monte Carlo trials).
2. Measured per-trial CPU runtime comparison (Shrink-PSD MUSIC vs Coarray IAA
   vs Coarray SPICE).
3. Hardware/bit-rate fairness comparison (1-bit vs 1.5-bit vs 2-bit).

Run from repository root:
    python 2027-06_ieee_submission/exp3_nonmusic_baseline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401

import json
import math
import time
import warnings

import numpy as np

from arrays import (
    CoarrayMUSIC,
    coprime_positions,
    nested_positions,
    rmse,
    select_music_peaks,
    simulate_snapshots,
    source_angles,
)
from quantizer import (
    norm_sf,
    output_entropy,
    project_psd,
    quantize_complex,
    recover_closed_form,
    recover_shrink_psd,
)
from ula_baseline import component_threshold, sample_covariance, summarize

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "exp3_nonmusic_baseline.json"

KAPPA = 0.4
N_SOURCES = 12
N_TRIALS = 500
SNR_SET = (0.0, 10.0)
SNAPSHOT_GRID = (25, 40, 60, 200)
ARRAYS = {
    "nested": nested_positions(),
    "coprime": coprime_positions(),
}


class CoarraySparseSolvers:
    """Pure-NumPy Covariance-domain Coarray IAA and SPICE on virtual ULA."""

    def __init__(
        self,
        music: CoarrayMUSIC,
        grid_step_deg: float = 0.5,
    ) -> None:
        self.music = music
        self.half = music.half_length
        self.sub_len = self.half + 1
        self.grid = np.linspace(-90.0, 90.0, int(round(180.0 / grid_step_deg)) + 1)
        idx = np.arange(self.sub_len, dtype=float)[:, None]
        ang = np.deg2rad(self.grid)[None, :]
        self.manifold = np.exp(-1j * math.pi * idx * np.sin(ang))
        pos_u = np.arange(self.sub_len)[:, None]
        pos_v = np.arange(self.sub_len)[None, :]
        self.toeplitz_idx = self.half + (pos_u - pos_v)
        self.eye = np.eye(self.sub_len, dtype=complex)

    def virtual_toeplitz(self, cov: np.ndarray, min_eig: float = 1e-4) -> np.ndarray:
        coarray = self.music._lag_matrix @ np.asarray(cov, dtype=complex).reshape(-1)
        toep = coarray[self.toeplitz_idx]
        return project_psd(toep, min_eig=min_eig)

    def iaa_spectrum(self, cov: np.ndarray, n_iter: int = 10) -> np.ndarray:
        r_v = self.virtual_toeplitz(cov, min_eig=1e-4)
        a_mat = self.manifold
        # Initialize via Capon / Bartlett spectrum
        proj_r = r_v @ a_mat
        p_vec = np.maximum(np.real(np.sum(np.conj(a_mat) * proj_r, axis=0)) / (self.sub_len**2), 1e-8)

        for _ in range(n_iter):
            r_mod = (a_mat * p_vec[None, :]) @ a_mat.conj().T + 1e-5 * self.eye
            r_mod = 0.5 * (r_mod + r_mod.conj().T)
            z_mat = np.linalg.inv(r_mod) @ a_mat
            denom = np.maximum(np.real(np.sum(np.conj(a_mat) * z_mat, axis=0)), 1e-12)
            num = np.maximum(np.real(np.sum(np.conj(z_mat) * (r_v @ z_mat), axis=0)), 0.0)
            p_vec = np.maximum(num / (denom * denom), 1e-12)
        return p_vec

    def spice_spectrum(self, cov: np.ndarray, n_iter: int = 20) -> np.ndarray:
        coarray = self.music._lag_matrix @ np.asarray(cov, dtype=complex).reshape(-1)
        toep = coarray[self.toeplitz_idx]
        diag_mean = max(float(np.real(np.trace(toep))) / self.sub_len, 1e-12)
        r_v = project_psd(toep, min_eig=max(1e-4, 0.05 * diag_mean))
        r_v_inv = np.linalg.inv(r_v)
        a_mat = self.manifold
        # Exact SPICE objective weights Tr(R_v^-1 A p A^H) = sum_g w_g p_g
        w_grid = np.maximum(np.real(np.sum(np.conj(a_mat) * (r_v_inv @ a_mat), axis=0)), 1e-12)
        w_noise = max(float(np.real(np.trace(r_v_inv))), 1e-12)

        proj_r = r_v @ a_mat
        p_vec = np.maximum(np.real(np.sum(np.conj(a_mat) * proj_r, axis=0)) / (self.sub_len**2), 1e-6)
        sigma_n = max(diag_mean / 10.0, 1e-6)

        for _ in range(n_iter):
            r_mod = (a_mat * p_vec[None, :]) @ a_mat.conj().T + sigma_n * self.eye
            r_mod = 0.5 * (r_mod + r_mod.conj().T)
            r_inv = np.linalg.inv(r_mod)
            z_mat = r_inv @ a_mat
            num_grid = np.maximum(np.real(np.sum(np.conj(z_mat) * (r_v @ z_mat), axis=0)), 0.0)
            num_noise = max(float(np.real(np.trace(r_inv @ r_v @ r_inv))), 0.0)
            p_vec = np.maximum(p_vec * np.sqrt(num_grid / w_grid), 1e-12)
            sigma_n = max(sigma_n * math.sqrt(num_noise / w_noise), 1e-12)
        return p_vec

    def estimate_iaa(self, cov: np.ndarray) -> np.ndarray:
        spec = self.iaa_spectrum(cov)
        return select_music_peaks(spec, self.grid, self.music.n_sources, parabolic=True)

    def estimate_spice(self, cov: np.ndarray) -> np.ndarray:
        spec = self.spice_spectrum(cov)
        return select_music_peaks(spec, self.grid, self.music.n_sources, parabolic=True)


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
                    buckets["coarray_iaa_direct_1p5"].append(
                        rmse(sparse_solver.estimate_iaa(ry), angles)
                    )
                    buckets["coarray_iaa_shrink_1p5"].append(
                        rmse(sparse_solver.estimate_iaa(rec_sh), angles)
                    )
                    buckets["coarray_spice_direct_1p5"].append(
                        rmse(sparse_solver.estimate_spice(ry), angles)
                    )
                    buckets["coarray_spice_shrink_1p5"].append(
                        rmse(sparse_solver.estimate_spice(rec_sh), angles)
                    )

                row = {
                    "array": arr_name,
                    "snr_db": snr_db,
                    "n_snapshots": n_snap,
                    "methods": {m: summarize(buckets[m]) for m in methods},
                }
                rows.append(row)
                print(
                    f"NonMUSIC {arr_name:7s} {int(snr_db):2d}dB P={n_snap:3d}  "
                    f"Sh-MUSIC={row['methods']['shrink_psd_1p5_music']['median_deg']:.2f}"
                    f"({row['methods']['shrink_psd_1p5_music']['failure_rate_gt5']:.2f})  "
                    f"IAA-Sh={row['methods']['coarray_iaa_shrink_1p5']['median_deg']:.2f}"
                    f"({row['methods']['coarray_iaa_shrink_1p5']['failure_rate_gt5']:.2f})  "
                    f"SPICE-Sh={row['methods']['coarray_spice_shrink_1p5']['median_deg']:.2f}"
                    f"({row['methods']['coarray_spice_shrink_1p5']['failure_rate_gt5']:.2f})",
                    flush=True,
                )
    return rows


def run_runtime_comparison(rng: np.random.Generator) -> list[dict]:
    angles = source_angles(N_SOURCES)
    n_timing = 100
    snr_db = 0.0
    n_snap = 40
    alpha = component_threshold(N_SOURCES, snr_db, KAPPA)
    out = []

    for arr_name, positions in ARRAYS.items():
        music = CoarrayMUSIC(positions, N_SOURCES)
        solver = CoarraySparseSolvers(music, grid_step_deg=0.5)
        q_list = [
            quantize_complex(simulate_snapshots(positions, angles, snr_db, n_snap, rng), alpha)
            for _ in range(n_timing)
        ]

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

        row = {
            "array": arr_name,
            "coarray_half_length": int(music.half_length),
            "n_trials": n_timing,
            "shrink_psd_music_ms": t_music * 1000.0,
            "coarray_iaa_shrink_ms": t_iaa * 1000.0,
            "coarray_spice_shrink_ms": t_spice * 1000.0,
            "iaa_over_music_ratio": t_iaa / t_music,
            "spice_over_music_ratio": t_spice / t_music,
        }
        out.append(row)
        print(
            f"Runtime {arr_name:7s}: Shrink-MUSIC={row['shrink_psd_music_ms']:.2f}ms  "
            f"IAA={row['coarray_iaa_shrink_ms']:.2f}ms ({row['iaa_over_music_ratio']:.1f}x)  "
            f"SPICE={row['coarray_spice_shrink_ms']:.2f}ms ({row['spice_over_music_ratio']:.1f}x)",
            flush=True,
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
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
