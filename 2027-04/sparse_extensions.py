"""Sparse-array extensions: causal zero-rate tracking and high-correlation stress tests.

Supplementary April 2027 experiments completing two open boundary questions:
1. Causal zero-rate threshold tracking (unknown & stepping sensor power) on
   10-element nested and coprime arrays with 12 underdetermined sources.
2. High-correlation asymmetric source geometries (k6_asym and k12_asym) showing
   where 2025-map reconstruction beats direct coarray MUSIC under spatial smoothing.

Run from this directory or repository root:

    python 2027-04/sparse_extensions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arrays import (
    CoarrayMUSIC,
    coprime_positions,
    nested_positions,
    rmse,
    simulate_snapshots,
    source_angles,
    theoretical_correlation,
)
from february_threshold import SNR_SCHEDULE, component_std, next_voltage
from quantizer import (
    estimate_normalized_threshold,
    g_exact,
    norm_sf,
    quantize_complex,
    recover_closed_form,
    recover_one_bit,
)
from ula_baseline import component_threshold, sample_covariance, summarize

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "sparse_extensions.json"

TARGET_KAPPA = 0.4
BLOCK_SNAPSHOTS = 200
N_TRACK_TRIALS = 500
N_STRESS_TRIALS = 500
SNR_GRID = (-10, -5, 0, 5, 10, 15, 20)
ARRAYS = {
    "nested": nested_positions(),
    "coprime": coprime_positions(),
}


def run_sparse_tracking(rng: np.random.Generator) -> dict:
    """Causal zero-rate threshold tracking on 10-element nested/coprime arrays (K=12)."""
    n_sources = 12
    angles = source_angles(n_sources)
    alpha0 = component_threshold(n_sources, 0.0, TARGET_KAPPA)
    n_blocks = len(SNR_SCHEDULE)
    arrays_out = {}

    for arr_name, positions in ARRAYS.items():
        music = CoarrayMUSIC(positions, n_sources)
        true_kappa = np.zeros((N_TRACK_TRIALS, n_blocks))
        hat_kappa = np.zeros((N_TRACK_TRIALS, n_blocks))
        voltage = np.zeros((N_TRACK_TRIALS, n_blocks))
        frozen_kappa = np.zeros((N_TRACK_TRIALS, n_blocks))
        err_track = np.zeros((N_TRACK_TRIALS, n_blocks))
        err_frozen = np.zeros((N_TRACK_TRIALS, n_blocks))
        err_known = np.zeros((N_TRACK_TRIALS, n_blocks))
        err_one_bit = np.zeros((N_TRACK_TRIALS, n_blocks))

        for trial in range(N_TRACK_TRIALS):
            alpha = alpha0
            for idx, snr in enumerate(SNR_SCHEDULE):
                snapshots = simulate_snapshots(
                    positions, angles, snr, BLOCK_SNAPSHOTS, rng
                )
                sigma = component_std(n_sources, snr)

                quantized = quantize_complex(snapshots, alpha)
                hat = estimate_normalized_threshold(quantized)
                true_kappa[trial, idx] = alpha / sigma
                hat_kappa[trial, idx] = hat
                voltage[trial, idx] = alpha
                err_track[trial, idx] = rmse(
                    music.estimate(sample_covariance(quantized)), angles
                )

                frozen = quantize_complex(snapshots, alpha0)
                frozen_kappa[trial, idx] = alpha0 / sigma
                err_frozen[trial, idx] = rmse(
                    music.estimate(sample_covariance(frozen)), angles
                )

                known = quantize_complex(snapshots, TARGET_KAPPA * sigma)
                err_known[trial, idx] = rmse(
                    music.estimate(sample_covariance(known)), angles
                )

                one_bit = quantize_complex(snapshots, 0.0)
                err_one_bit[trial, idx] = rmse(
                    music.estimate(sample_covariance(one_bit)), angles
                )

                alpha = next_voltage(alpha, hat, TARGET_KAPPA)

        blocks = []
        for idx, snr in enumerate(SNR_SCHEDULE):
            row = {
                "block": idx + 1,
                "snr_db": snr,
                "true_kappa_mean": float(np.mean(true_kappa[:, idx])),
                "true_kappa_std": float(np.std(true_kappa[:, idx])),
                "hat_kappa_mean": float(np.mean(hat_kappa[:, idx])),
                "hat_kappa_std": float(np.std(hat_kappa[:, idx])),
                "voltage_mean": float(np.mean(voltage[:, idx])),
                "frozen_kappa": float(np.mean(frozen_kappa[:, idx])),
                "tracking": summarize(err_track[:, idx].tolist()),
                "frozen": summarize(err_frozen[:, idx].tolist()),
                "known_variance": summarize(err_known[:, idx].tolist()),
                "one_bit": summarize(err_one_bit[:, idx].tolist()),
            }
            blocks.append(row)
            print(
                f"track {arr_name} block {idx + 1} SNR={snr:g}  "
                f"kappa {row['true_kappa_mean']:.3f}  hat {row['hat_kappa_mean']:.3f}  "
                f"med track={row['tracking']['median_deg']:.3f}  "
                f"frozen={row['frozen']['median_deg']:.3f}  "
                f"known={row['known_variance']['median_deg']:.3f}  "
                f"1bit={row['one_bit']['median_deg']:.3f}",
                flush=True,
            )
        arrays_out[arr_name] = {"blocks": blocks}

    return {
        "n_sources": n_sources,
        "angles_deg": angles.tolist(),
        "target_kappa": TARGET_KAPPA,
        "alpha0": alpha0,
        "block_snapshots": BLOCK_SNAPSHOTS,
        "n_trials": N_TRACK_TRIALS,
        "snr_schedule_db": list(SNR_SCHEDULE),
        "arrays": arrays_out,
    }


def _asymptotic_bias_20db() -> list[dict]:
    geometries = {
        "k6_asym": np.linspace(5.0, 30.0, 6),
        "k12_asym": np.linspace(-10.0, 45.0, 12),
        "k12_tight_asym": np.linspace(0.0, 44.0, 12),
    }
    p0 = 1.0 - 2.0 * norm_sf(TARGET_KAPPA)
    rows = []
    for geom_name, angles in geometries.items():
        for arr_name, positions in ARRAYS.items():
            music = CoarrayMUSIC(positions, len(angles))
            r = theoretical_correlation(positions, angles, 20.0)
            off = r.copy()
            np.fill_diagonal(off, 0.0)
            ry_1p5 = g_exact(np.real(r), TARGET_KAPPA) + 1j * g_exact(
                np.imag(r), TARGET_KAPPA
            )
            np.fill_diagonal(ry_1p5, 1.0 - p0)
            ry_1bit = g_exact(np.real(r), 0.0) + 1j * g_exact(np.imag(r), 0.0)
            np.fill_diagonal(ry_1bit, 1.0 + 0j)

            row = {
                "geometry": geom_name,
                "array": arr_name,
                "n_sources": int(angles.size),
                "angles_deg": angles.tolist(),
                "snr_db": 20.0,
                "max_abs_rho": float(np.max(np.abs(off))),
                "direct_1bit_deg": rmse(music.estimate(ry_1bit), angles),
                "recon_1bit_deg": rmse(
                    music.estimate(recover_one_bit(ry_1bit)), angles
                ),
                "direct_1p5_deg": rmse(music.estimate(ry_1p5), angles),
                "recon_1p5_deg": rmse(
                    music.estimate(recover_closed_form(ry_1p5, TARGET_KAPPA)), angles
                ),
            }
            rows.append(row)
            print(
                f"asym {geom_name} {arr_name} max|rho|={row['max_abs_rho']:.3f}  "
                f"d15={row['direct_1p5_deg']:.3f} r15={row['recon_1p5_deg']:.3f}  "
                f"d1={row['direct_1bit_deg']:.3f} r1={row['recon_1bit_deg']:.3f}",
                flush=True,
            )
    return rows


def _stress_one_setting(
    positions: np.ndarray,
    angles: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    rng: np.random.Generator,
) -> dict:
    n_sources = len(angles)
    music = CoarrayMUSIC(positions, n_sources)
    alpha = component_threshold(n_sources, snr_db, TARGET_KAPPA)
    r = theoretical_correlation(positions, angles, snr_db)
    off = r.copy()
    np.fill_diagonal(off, 0.0)
    buckets = {
        key: []
        for key in ("unquantized", "direct_1bit", "recon_1bit", "direct_1p5", "recon_1p5")
    }
    for _ in range(N_STRESS_TRIALS):
        snapshots = simulate_snapshots(positions, angles, snr_db, n_snapshots, rng)
        unq = sample_covariance(snapshots)
        one_bit = sample_covariance(quantize_complex(snapshots, 0.0))
        one_half = sample_covariance(quantize_complex(snapshots, alpha))
        buckets["unquantized"].append(rmse(music.estimate(unq), angles))
        buckets["direct_1bit"].append(rmse(music.estimate(one_bit), angles))
        buckets["recon_1bit"].append(rmse(music.estimate(recover_one_bit(one_bit)), angles))
        buckets["direct_1p5"].append(rmse(music.estimate(one_half), angles))
        buckets["recon_1p5"].append(
            rmse(music.estimate(recover_closed_form(one_half, TARGET_KAPPA)), angles)
        )
    out = {key: summarize(vals) for key, vals in buckets.items()}
    out["max_abs_rho"] = float(np.max(np.abs(off)))
    return out


def run_high_corr_stress(rng: np.random.Generator) -> dict:
    asym = _asymptotic_bias_20db()
    geometries = {
        "k6_asym": np.linspace(5.0, 30.0, 6),
        "k12_asym": np.linspace(-10.0, 45.0, 12),
    }
    cases = {}
    for geom_name, angles in geometries.items():
        p200_rows = []
        p1000_rows = []
        for arr_name, positions in ARRAYS.items():
            for snr in SNR_GRID:
                res = _stress_one_setting(positions, angles, float(snr), 200, rng)
                res.update({"array": arr_name, "snr_db": snr, "n_snapshots": 200})
                p200_rows.append(res)
                print(
                    f"stress {geom_name} {arr_name} P=200 SNR={snr}  "
                    f"d15={res['direct_1p5']['median_deg']:.3f}(f={res['direct_1p5']['failure_rate_gt5']:.2f})  "
                    f"r15={res['recon_1p5']['median_deg']:.3f}(f={res['recon_1p5']['failure_rate_gt5']:.2f})",
                    flush=True,
                )
            for snr in (0, 10, 20):
                res = _stress_one_setting(positions, angles, float(snr), 1000, rng)
                res.update({"array": arr_name, "snr_db": snr, "n_snapshots": 1000})
                p1000_rows.append(res)
                print(
                    f"stress {geom_name} {arr_name} P=1000 SNR={snr}  "
                    f"d15={res['direct_1p5']['median_deg']:.3f}(f={res['direct_1p5']['failure_rate_gt5']:.2f})  "
                    f"r15={res['recon_1p5']['median_deg']:.3f}(f={res['recon_1p5']['failure_rate_gt5']:.2f})",
                    flush=True,
                )
        cases[geom_name] = {
            "angles_deg": angles.tolist(),
            "p200": p200_rows,
            "p1000": p1000_rows,
        }
    return {
        "n_trials": N_STRESS_TRIALS,
        "kappa": TARGET_KAPPA,
        "asymptotic_bias_20db": asym,
        "geometries": cases,
    }


def plot_sparse_tracking(tracking: dict) -> None:
    blocks_nested = tracking["arrays"]["nested"]["blocks"]
    x = np.arange(1, len(blocks_nested) + 1)
    labels = [f"{int(row['snr_db'])}" for row in blocks_nested]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4), sharex=True)

    for col, arr_name in enumerate(("nested", "coprime")):
        blocks = tracking["arrays"][arr_name]["blocks"]
        ax_top = axes[0, col]
        ax_top.axhline(
            TARGET_KAPPA, color="0.4", linestyle=":", linewidth=1.1, label=r"target $\kappa=0.4$"
        )
        ax_top.plot(
            x,
            [row["frozen_kappa"] for row in blocks],
            color="#7570b3",
            linestyle="--",
            marker="^",
            linewidth=1.4,
            label=r"frozen voltage, true $\kappa$",
        )
        ax_top.plot(
            x,
            [row["true_kappa_mean"] for row in blocks],
            color="#222222",
            linestyle="-",
            marker="o",
            linewidth=1.4,
            label=r"updated voltage, true $\kappa$",
        )
        ax_top.errorbar(
            x,
            [row["hat_kappa_mean"] for row in blocks],
            yerr=[row["hat_kappa_std"] for row in blocks],
            fmt="s",
            color="#d95f02",
            markerfacecolor="white",
            markeredgecolor="#d95f02",
            linestyle="none",
            capsize=3,
            label=r"zero-rate $\hat\kappa$",
        )
        ax_top.set_title(f"{arr_name} array (10 sensors, 12 sources)")
        ax_top.set_ylim(0.0, 1.05)
        ax_top.grid(True, alpha=0.3)

        ax_bot = axes[1, col]
        ax_bot.plot(
            x,
            [row["known_variance"]["median_deg"] for row in blocks],
            color="#222222",
            marker="o",
            linestyle="-",
            linewidth=1.4,
            label="known variance (1.5-bit)",
        )
        ax_bot.plot(
            x,
            [row["tracking"]["median_deg"] for row in blocks],
            color="#d95f02",
            marker="s",
            markerfacecolor="white",
            markeredgecolor="#d95f02",
            linestyle="--",
            linewidth=1.4,
            label="zero-rate update (1.5-bit)",
        )
        ax_bot.plot(
            x,
            [row["frozen"]["median_deg"] for row in blocks],
            color="#7570b3",
            marker="^",
            linestyle=":",
            linewidth=1.4,
            label="frozen voltage (1.5-bit)",
        )
        ax_bot.plot(
            x,
            [row["one_bit"]["median_deg"] for row in blocks],
            color="#1b9e77",
            marker="v",
            linestyle="-.",
            linewidth=1.3,
            label="direct 1-bit",
        )
        ax_bot.set_xlabel("Block (label is block SNR in dB)")
        ax_bot.set_xticks(x, labels)
        ax_bot.set_yscale("log")
        ax_bot.grid(True, which="both", alpha=0.3)

    axes[0, 0].set_ylabel("Normalized threshold")
    axes[1, 0].set_ylabel("Median DOA error (degrees)")
    axes[0, 1].legend(fontsize=7.5, loc="upper right", handlelength=2.8)
    axes[1, 1].legend(fontsize=7.5, loc="upper right", handlelength=2.8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "sparse_tracking.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _stress_styles():
    return (
        ("unquantized", "Unquantized", "#222222", "-", "o", "#222222"),
        ("direct_1bit", "Direct 1-bit", "#7570b3", ":", "v", "white"),
        ("recon_1bit", "Recon 1-bit", "#7570b3", "-", "^", "#7570b3"),
        ("direct_1p5", "Direct 1.5-bit", "#d95f02", "--", "s", "white"),
        ("recon_1p5", "Recon 1.5-bit (2025)", "#1b9e77", "-", "D", "#1b9e77"),
    )


def plot_k6_asym(case: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), sharex="row", sharey=True)
    for row_idx, (snap_key, snap_label) in enumerate(
        (("p200", "200 snapshots"), ("p1000", "1000 snapshots"))
    ):
        rows = case[snap_key]
        for col_idx, arr_name in enumerate(("nested", "coprime")):
            ax = axes[row_idx, col_idx]
            chosen = sorted(
                [r for r in rows if r["array"] == arr_name],
                key=lambda r: r["snr_db"],
            )
            snr = [r["snr_db"] for r in chosen]
            for key, label, color, ls, marker, face in _stress_styles():
                ax.plot(
                    snr,
                    [r[key]["median_deg"] for r in chosen],
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markerfacecolor=face,
                    markeredgecolor=color,
                    markersize=5.2,
                    linewidth=1.4,
                    label=label,
                )
            ax.set_title(f"k6_asym, {arr_name}, {snap_label}")
            ax.set_yscale("log")
            ax.grid(True, which="both", alpha=0.3)
            if row_idx == 1:
                ax.set_xlabel("SNR (dB)")
    axes[0, 0].set_ylabel("Median DOA error (degrees)")
    axes[1, 0].set_ylabel("Median DOA error (degrees)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False, handlelength=3.0
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(FIG / "high_corr_k6_asym.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_k12_asym(case: dict) -> None:
    rows = case["p200"]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), sharex=True)
    for col_idx, arr_name in enumerate(("nested", "coprime")):
        chosen = sorted(
            [r for r in rows if r["array"] == arr_name],
            key=lambda r: r["snr_db"],
        )
        snr = [r["snr_db"] for r in chosen]
        ax_err = axes[0, col_idx]
        ax_fail = axes[1, col_idx]
        for key, label, color, ls, marker, face in _stress_styles():
            ax_err.plot(
                snr,
                [r[key]["median_deg"] for r in chosen],
                color=color,
                linestyle=ls,
                marker=marker,
                markerfacecolor=face,
                markeredgecolor=color,
                markersize=5.2,
                linewidth=1.4,
                label=label,
            )
            ax_fail.plot(
                snr,
                [r[key]["failure_rate_gt5"] for r in chosen],
                color=color,
                linestyle=ls,
                marker=marker,
                markerfacecolor=face,
                markeredgecolor=color,
                markersize=5.2,
                linewidth=1.4,
                label=label,
            )
        ax_err.set_title(f"k12_asym, {arr_name}, 200 snapshots")
        ax_err.set_yscale("log")
        ax_err.grid(True, which="both", alpha=0.3)
        ax_fail.set_xlabel("SNR (dB)")
        ax_fail.set_ylim(-0.03, 1.03)
        ax_fail.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Median DOA error (degrees)")
    axes[1, 0].set_ylabel("Failure rate (error > 5°)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False, handlelength=3.0
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(FIG / "high_corr_k12_asym.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(20270415)
    tracking = run_sparse_tracking(rng)
    stress = run_high_corr_stress(rng)
    plot_sparse_tracking(tracking)
    plot_k6_asym(stress["geometries"]["k6_asym"])
    plot_k12_asym(stress["geometries"]["k12_asym"])
    payload = {
        "seed": 20270415,
        "sparse_tracking": tracking,
        "high_corr_stress": stress,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
