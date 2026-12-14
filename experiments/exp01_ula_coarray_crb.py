"""Experiment 01: Quantized DOA-CRB vs 500-trial ULA & Coarray MUSIC benchmarks.

Generates:
  - results/exp1_doa_crb.json
  - (optional --with-anchors) results/ula_baseline_kappa04.json
"""

from __future__ import annotations

import argparse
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
from src.crb import (
    exact_conditional_doa_crb_quantized,
    stochastic_doa_crb_quantized,
    stochastic_doa_crb_unquantized,
)
from src.quantizer import (
    g_exact,
    hermite_correlation,
    norm_cdf,
    norm_sf,
    quantize_complex,
    quantize_complex_2bit,
    recover_closed_form,
    recover_one_bit,
    recover_two_bit,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

RESULTS = ROOT / "results"
N_TRIALS_ULA = 500
N_COND_DRAWS = 20
N_SNAPSHOTS = 200
KAPPA_1P5 = 0.4
KAPPA_2BIT = 0.7
SNR_GRID = (-10, -5, 0, 5, 10, 15, 20)
PAPER_DIRECT_RMSE = {
    "k2_snr10": {"one_bit": 0.1512, "one_half": 0.0642},
    "k6_snr10": {"one_bit": 0.2696, "one_half": 0.1709},
}


def _avg_conditional_crb(
    positions: np.ndarray,
    angles: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    n_draws: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    p_src = 10.0 ** (snr_db / 10.0)
    alpha_15 = component_threshold(angles.size, snr_db, KAPPA_1P5)
    alpha_2 = component_threshold(angles.size, snr_db, KAPPA_2BIT)
    buckets = {"1bit": [], "1.5bit": [], "2bit": []}
    for _ in range(n_draws):
        sources = math.sqrt(p_src / 2.0) * (
            rng.standard_normal((angles.size, n_snapshots))
            + 1j * rng.standard_normal((angles.size, n_snapshots))
        )
        for mode, thr in (("1bit", 0.0), ("1.5bit", alpha_15), ("2bit", alpha_2)):
            res = exact_conditional_doa_crb_quantized(
                positions, angles, sources, 1.0, thr, mode=mode
            )
            buckets[mode].append(res["rmse_deg"])
    return {k: float(np.mean(v)) for k, v in buckets.items()}


def run_ula_crb(rng: np.random.Generator) -> list[dict]:
    n_sensors = 12
    n_sources = 6
    positions = np.arange(n_sensors)
    angles = uniform_angles(n_sources)
    music = ULAMusic(n_sensors, n_sources, step_deg=0.01)
    methods = (
        "unquantized",
        "direct_1bit",
        "recon_1bit",
        "direct_1p5",
        "recon_1p5",
        "direct_2bit",
        "recon_2bit",
    )

    rows = []
    for snr_db in SNR_GRID:
        p_vec = np.full(n_sources, 10.0 ** (snr_db / 10.0))
        alpha_15 = component_threshold(n_sources, float(snr_db), KAPPA_1P5)
        alpha_2 = component_threshold(n_sources, float(snr_db), KAPPA_2BIT)
        buckets = {m: [] for m in methods}

        for _ in range(N_TRIALS_ULA):
            snap = simulate_snapshots(positions, angles, float(snr_db), N_SNAPSHOTS, rng)
            c_unq = sample_covariance(snap)
            c1 = sample_covariance(quantize_complex(snap, 0.0))
            c15 = sample_covariance(quantize_complex(snap, alpha_15))
            c2 = sample_covariance(quantize_complex_2bit(snap, alpha_2))

            buckets["unquantized"].append(rmse(music.estimate(c_unq), angles))
            buckets["direct_1bit"].append(rmse(music.estimate(c1), angles))
            buckets["recon_1bit"].append(rmse(music.estimate(recover_one_bit(c1)), angles))
            buckets["direct_1p5"].append(rmse(music.estimate(c15), angles))
            buckets["recon_1p5"].append(
                rmse(music.estimate(recover_closed_form(c15, KAPPA_1P5)), angles)
            )
            buckets["direct_2bit"].append(rmse(music.estimate(c2), angles))
            buckets["recon_2bit"].append(
                rmse(music.estimate(recover_two_bit(c2, KAPPA_2BIT)), angles)
            )

        crb_unq = stochastic_doa_crb_unquantized(positions, angles, p_vec, 1.0, N_SNAPSHOTS)
        crb_1 = stochastic_doa_crb_quantized(
            positions, angles, p_vec, 1.0, N_SNAPSHOTS, mode="1bit"
        )
        crb_15 = stochastic_doa_crb_quantized(
            positions, angles, p_vec, 1.0, N_SNAPSHOTS, mode="1.5bit", kappa=KAPPA_1P5
        )
        crb_15_fix = stochastic_doa_crb_quantized(
            positions,
            angles,
            p_vec,
            1.0,
            N_SNAPSHOTS,
            mode="1.5bit",
            kappa=KAPPA_1P5,
            fixed_voltage=True,
        )
        crb_2 = stochastic_doa_crb_quantized(
            positions, angles, p_vec, 1.0, N_SNAPSHOTS, mode="2bit", kappa=KAPPA_2BIT
        )
        cond_crb = _avg_conditional_crb(
            positions, angles, float(snr_db), N_SNAPSHOTS, N_COND_DRAWS, rng
        )
        row = {
            "snr_db": snr_db,
            "methods": {m: summarize(buckets[m]) for m in methods},
            "stochastic_crb_deg": {
                "unquantized": crb_unq["rmse_deg"],
                "1bit": crb_1["rmse_deg"],
                "1.5bit": crb_15["rmse_deg"],
                "1.5bit_fixed_voltage": crb_15_fix["rmse_deg"],
                "2bit": crb_2["rmse_deg"],
            },
            "conditional_crb_deg": cond_crb,
        }
        rows.append(row)
        print(
            f"ULA {snr_db:3d}dB  1b={row['methods']['recon_1bit']['rmse_deg']:.4f}"
            f"(CRB {crb_1['rmse_deg']:.4f})  "
            f"1.5b={row['methods']['recon_1p5']['rmse_deg']:.4f}(CRB {crb_15['rmse_deg']:.4f})  "
            f"2b={row['methods']['recon_2bit']['rmse_deg']:.4f}(CRB {crb_2['rmse_deg']:.4f})",
            flush=True,
        )
    return rows


def run_coarray_crb() -> dict[str, list[dict]]:
    arrays = {"nested": nested_positions(), "coprime": coprime_positions()}
    angles = source_angles(12)
    emp_lookup: dict[tuple[str, int], dict] = {}
    u3_path = RESULTS / "upgrade3_ieee_benchmark.json"
    if u3_path.exists():
        u3 = json.loads(u3_path.read_text(encoding="utf-8"))
        for row in u3["sparse_500_snr"]:
            emp_lookup[(row["array"], int(row["snr_db"]))] = row

    out: dict[str, list[dict]] = {}
    for name, pos in arrays.items():
        rows = []
        for snr_db in SNR_GRID:
            p_vec = np.full(angles.size, 10.0 ** (snr_db / 10.0))
            crb_unq = stochastic_doa_crb_unquantized(pos, angles, p_vec, 1.0, N_SNAPSHOTS)
            crb_1 = stochastic_doa_crb_quantized(
                pos, angles, p_vec, 1.0, N_SNAPSHOTS, mode="1bit"
            )
            crb_15 = stochastic_doa_crb_quantized(
                pos, angles, p_vec, 1.0, N_SNAPSHOTS, mode="1.5bit", kappa=KAPPA_1P5
            )
            crb_2 = stochastic_doa_crb_quantized(
                pos, angles, p_vec, 1.0, N_SNAPSHOTS, mode="2bit", kappa=KAPPA_2BIT
            )
            row = {
                "snr_db": snr_db,
                "stochastic_crb_deg": {
                    "unquantized": crb_unq["rmse_deg"],
                    "1bit": crb_1["rmse_deg"],
                    "1.5bit": crb_15["rmse_deg"],
                    "2bit": crb_2["rmse_deg"],
                },
            }
            if (name, snr_db) in emp_lookup:
                emp = emp_lookup[(name, snr_db)]
                row["empirical_500_trials"] = {
                    k: emp[k]
                    for k in (
                        "unquantized",
                        "direct_1bit",
                        "recon_1bit",
                        "direct_1p5",
                        "recon_1p5",
                        "shrink_psd_1p5",
                        "direct_2bit",
                        "recon_2bit",
                    )
                }
            rows.append(row)
        out[name] = rows
    return out


def low_snr_efficiency_summary() -> list[dict]:
    c_1, d_1 = 2.0 / math.pi, 1.0
    c_15 = (2.0 / math.pi) * math.exp(-(KAPPA_1P5**2))
    d_15 = 2.0 * norm_sf(KAPPA_1P5)
    c_2 = (2.0 / math.pi) * (1.0 + 2.0 * math.exp(-0.5 * KAPPA_2BIT**2)) ** 2
    d_2 = 1.0 + 16.0 * norm_sf(KAPPA_2BIT)

    specs = (
        ("1bit", 0.0, d_1 / c_1),
        ("1.5bit", KAPPA_1P5, d_15 / c_15),
        ("2bit", KAPPA_2BIT, d_2 / c_2),
    )
    configs = (
        ("ULA_12x6", np.arange(12), uniform_angles(6)),
        ("Nested_10x12", nested_positions(), source_angles(12)),
        ("Coprime_10x12", coprime_positions(), source_angles(12)),
    )
    summary = []
    for arr_name, pos, ang in configs:
        p_vec = np.full(ang.size, 10.0 ** (-20.0 / 10.0))
        crb_u = stochastic_doa_crb_unquantized(pos, ang, p_vec, 1.0, N_SNAPSHOTS)["rmse_deg"]
        for mode, k_val, theory_ratio in specs:
            crb_q = stochastic_doa_crb_quantized(
                pos, ang, p_vec, 1.0, N_SNAPSHOTS, mode=mode, kappa=k_val
            )["rmse_deg"]
            summary.append(
                {
                    "geometry": arr_name,
                    "mode": mode,
                    "kappa": k_val,
                    "theoretical_low_snr_ratio": theory_ratio,
                    "theoretical_snr_loss_db": 10.0 * math.log10(theory_ratio),
                    "numerical_crb_ratio_at_m20db": crb_q / crb_u,
                }
            )
    return summary


def run_ula_baseline_anchors() -> dict:
    """Reproduce TSP 2025 Section V-D/V-E ULA anchors at 500 trials."""
    rng = np.random.default_rng(2025)
    rho = np.linspace(-0.9, 0.9, 19)
    check = {
        "kappa": KAPPA_1P5,
        "hermite_order": 10,
        "max_abs_error_abs_rho_le_0.9": float(
            np.max(np.abs(hermite_correlation(rho, KAPPA_1P5, order=10) - g_exact(rho, KAPPA_1P5)))
        ),
        "arcsine_max_abs_error": float(np.max(np.abs((2.0 / np.pi) * np.arcsin(rho) - g_exact(rho, 0.0)))),
        "dead_zone_probability": float(norm_cdf(KAPPA_1P5) - norm_cdf(-KAPPA_1P5)),
    }

    def _run_cfg(n_sensors: int, angles: np.ndarray, snr_db: float) -> dict[str, dict[str, float]]:
        music = ULAMusic(n_sensors, len(angles))
        pos = np.arange(n_sensors)
        alpha = component_threshold(len(angles), snr_db, KAPPA_1P5)
        buckets = {n: [] for n in ("unquantized", "direct_1bit", "recon_1bit", "direct_1p5", "recon_1p5")}
        for _ in range(N_TRIALS_ULA):
            snap = simulate_snapshots(pos, angles, snr_db, N_SNAPSHOTS, rng)
            c_unq = sample_covariance(snap)
            c1 = sample_covariance(quantize_complex(snap, 0.0))
            c15 = sample_covariance(quantize_complex(snap, alpha))
            buckets["unquantized"].append(rmse(music.estimate(c_unq), angles))
            buckets["direct_1bit"].append(rmse(music.estimate(c1), angles))
            buckets["recon_1bit"].append(rmse(music.estimate(recover_one_bit(c1)), angles))
            buckets["direct_1p5"].append(rmse(music.estimate(c15), angles))
            buckets["recon_1p5"].append(rmse(music.estimate(recover_closed_form(c15, KAPPA_1P5)), angles))
        return {k: summarize(v) for k, v in buckets.items()}

    anchors = []
    for name, n_sensors, angles, snr in (
        ("k2_snr-10", 10, np.array([-10.0, 3.5]), -10.0),
        ("k2_snr10", 10, np.array([-10.0, 3.5]), 10.0),
        ("k6_snr-10", 10, uniform_angles(6), -10.0),
        ("k6_snr10", 10, uniform_angles(6), 10.0),
    ):
        row = {
            "name": name,
            "n_sensors": n_sensors,
            "n_sources": int(angles.size),
            "angles_deg": angles.tolist(),
            "snr_db": snr,
            "n_snapshots": N_SNAPSHOTS,
            "kappa": KAPPA_1P5,
            "methods": _run_cfg(n_sensors, angles, snr),
        }
        if name in PAPER_DIRECT_RMSE:
            row["paper_direct_rmse_deg"] = PAPER_DIRECT_RMSE[name]
        anchors.append(row)

    angles6 = uniform_angles(6)
    curve = [{"snr_db": snr, "methods": _run_cfg(12, angles6, float(snr))} for snr in SNR_GRID]
    return {
        "kappa": KAPPA_1P5,
        "threshold": "Lambda = kappa * std(real or imaginary part), variance known",
        "map_check": check,
        "section_v_d_anchors": anchors,
        "section_v_e_snr": {
            "n_sensors": 12,
            "n_sources": 6,
            "n_snapshots": N_SNAPSHOTS,
            "n_trials": N_TRIALS_ULA,
            "angles_deg": angles6.tolist(),
            "curve": curve,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-anchors", action="store_true", help="Also regenerate ula_baseline_kappa04.json.")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20270601)
    payload = {
        "n_trials_ula": N_TRIALS_ULA,
        "n_snapshots": N_SNAPSHOTS,
        "kappa_1p5": KAPPA_1P5,
        "kappa_2bit": KAPPA_2BIT,
        "ula_12x6": run_ula_crb(rng),
        "coarray_10x12": run_coarray_crb(),
        "low_snr_efficiency_m20db": low_snr_efficiency_summary(),
    }
    out = RESULTS / "exp1_doa_crb.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")

    if args.with_anchors:
        anchor_out = RESULTS / "ula_baseline_kappa04.json"
        anchor_out.write_text(json.dumps(run_ula_baseline_anchors(), indent=2), encoding="utf-8")
        print(f"Saved {anchor_out}")


if __name__ == "__main__":
    main()
