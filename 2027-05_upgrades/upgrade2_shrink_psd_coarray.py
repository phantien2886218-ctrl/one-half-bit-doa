"""Upgrade 2: Coarray zero-lag bias and Shrink-PSD 1.5-bit covariance estimator.

1. Evaluates the explicit difference-coarray zero-lag bias (1 - p0) - c and
   effective noise floor across kappa.
2. Compares unquantized, direct 1.5-bit, raw 1.5-bit inversion, PSD-projected
   inversion, and the parameter-free Ledoit-Wolf Pre-Inversion Shrinkage + PSD
   estimator (recover_shrink_psd) across short/long snapshots at 500 trials.
3. Verifies asymptotic bias elimination on high-correlation asymmetric arrays
   (k6_asym and k12_asym).

Run from repository root:
    python 2027-05_upgrades/upgrade2_shrink_psd_coarray.py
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
from quantizer import (
    coarray_zero_lag_bias,
    g_exact,
    norm_sf,
    project_psd,
    quantize_complex,
    recover_closed_form,
    recover_shrink_psd,
)
from ula_baseline import component_threshold, sample_covariance, summarize

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "upgrade2_shrink_psd_coarray.json"

KAPPA = 0.4
N_SOURCES = 12
N_TRIALS_SNAP = 500
N_TRIALS_ASYM = 200
SNAPSHOT_GRID = (25, 40, 60, 100, 200, 400)
ARRAYS = {
    "nested": nested_positions(),
    "coprime": coprime_positions(),
}


def off_diagonal_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    err = estimate - truth
    np.fill_diagonal(err, 0.0)
    ref = truth.copy()
    np.fill_diagonal(ref, 0.0)
    denom = float(np.linalg.norm(ref))
    return 0.0 if denom == 0.0 else float(np.linalg.norm(err) / denom)


def run_zero_lag_table() -> list[dict]:
    rows = []
    for k in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        row = coarray_zero_lag_bias(k)
        rows.append(row)
        print(
            f"zero-lag kappa={k:.1f}  c={row['linear_slope_c']:.4f}  "
            f"diag={row['diag_var']:.4f}  excess={row['zero_lag_excess']:.4f}",
            flush=True,
        )
    return rows


def run_snapshot_sweep(rng: np.random.Generator) -> list[dict]:
    angles = source_angles(N_SOURCES)
    methods = ("unquantized", "direct_1p5", "recon_1p5", "psd_recon_1p5", "shrink_psd_1p5")
    rows = []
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

                    corr_err["direct_1p5"].append(off_diagonal_error(ry, truth))
                    corr_err["recon_1p5"].append(off_diagonal_error(rec, truth))
                    corr_err["shrink_psd_1p5"].append(off_diagonal_error(sh_psd, truth))

                row = {
                    "array": arr_name,
                    "snr_db": snr_db,
                    "n_snapshots": n_snap,
                    "mean_lw_lambda": float(np.mean(lambdas)),
                    "correlation_error": {k: float(np.mean(v)) for k, v in corr_err.items()},
                }
                for m in methods:
                    row[m] = summarize(buckets[m])
                rows.append(row)
                print(
                    f"snap {arr_name:7s} {snr_db:4.0f}dB P={n_snap:3d} lam={row['mean_lw_lambda']:.2f}  "
                    f"med d={row['direct_1p5']['median_deg']:.2f} "
                    f"r={row['recon_1p5']['median_deg']:.2f} "
                    f"psd={row['psd_recon_1p5']['median_deg']:.2f} "
                    f"shPSD={row['shrink_psd_1p5']['median_deg']:.2f}  "
                    f"fail d/r/sh={row['direct_1p5']['failure_rate_gt5']:.2f}/"
                    f"{row['recon_1p5']['failure_rate_gt5']:.2f}/"
                    f"{row['shrink_psd_1p5']['failure_rate_gt5']:.2f}",
                    flush=True,
                )
    return rows


def run_asymptotic_and_high_corr(rng: np.random.Generator) -> dict:
    geometries = {
        "k6_asym": np.linspace(5.0, 30.0, 6),
        "k12_asym": np.linspace(-10.0, 45.0, 12),
    }
    p0 = 1.0 - 2.0 * norm_sf(KAPPA)
    asym_rows = []
    mc_rows = []
    for geom_name, angles in geometries.items():
        for arr_name, positions in ARRAYS.items():
            music = CoarrayMUSIC(positions, len(angles))
            r = theoretical_correlation(positions, angles, 20.0)
            ry = g_exact(np.real(r), KAPPA) + 1j * g_exact(np.imag(r), KAPPA)
            np.fill_diagonal(ry, 1.0 - p0)
            # In the P -> inf limit, Ledoit-Wolf shrinkage lambda -> 0, so Shrink-PSD reduces to PSD(recover(ry))
            rec = recover_closed_form(ry, KAPPA)
            sh_asym = project_psd(rec)
            asym_rows.append(
                {
                    "geometry": geom_name,
                    "array": arr_name,
                    "snr_db": 20.0,
                    "direct_1p5_deg": rmse(music.estimate(ry), angles),
                    "recon_1p5_deg": rmse(music.estimate(rec), angles),
                    "shrink_psd_asym_deg": rmse(music.estimate(sh_asym), angles),
                }
            )
            print(
                f"asym20 {geom_name:8s} {arr_name:7s}  "
                f"direct={asym_rows[-1]['direct_1p5_deg']:.3f}  "
                f"recon={asym_rows[-1]['recon_1p5_deg']:.3f}  "
                f"shPSD={asym_rows[-1]['shrink_psd_asym_deg']:.3f}",
                flush=True,
            )

            for n_snap in (200, 1000):
                snr_db = 20.0
                alpha = component_threshold(len(angles), snr_db, KAPPA)
                buckets = {m: [] for m in ("unquantized", "direct_1p5", "recon_1p5", "shrink_psd_1p5")}
                lams = []
                for _ in range(N_TRIALS_ASYM):
                    snapshots = simulate_snapshots(positions, angles, snr_db, n_snap, rng)
                    q = quantize_complex(snapshots, alpha)
                    ry_s = sample_covariance(q)
                    rec_s = recover_closed_form(ry_s, KAPPA)
                    sh_s, lam = recover_shrink_psd(q, KAPPA)
                    lams.append(lam)
                    buckets["unquantized"].append(rmse(music.estimate(sample_covariance(snapshots)), angles))
                    buckets["direct_1p5"].append(rmse(music.estimate(ry_s), angles))
                    buckets["recon_1p5"].append(rmse(music.estimate(rec_s), angles))
                    buckets["shrink_psd_1p5"].append(rmse(music.estimate(sh_s), angles))
                row = {
                    "geometry": geom_name,
                    "array": arr_name,
                    "snr_db": snr_db,
                    "n_snapshots": n_snap,
                    "mean_lw_lambda": float(np.mean(lams)),
                }
                for m, vals in buckets.items():
                    row[m] = summarize(vals)
                mc_rows.append(row)
    return {"asymptotic_20db": asym_rows, "finite_20db": mc_rows}


def plot_snapshot_sweep(rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), sharex=True)
    styles = (
        ("unquantized", "Unquantized", "#222222", "-", "o", "#222222"),
        ("direct_1p5", "Direct 1.5-bit", "#d95f02", "--", "s", "white"),
        ("recon_1p5", "Raw Recon 1.5-bit", "#7570b3", ":", "^", "white"),
        ("psd_recon_1p5", "PSD Recon 1.5-bit", "#e7298a", "-.", "v", "white"),
        ("shrink_psd_1p5", "Proposed Shrink-PSD 1.5-bit", "#1b9e77", "-", "D", "#1b9e77"),
    )
    for col, arr_name in enumerate(("nested", "coprime")):
        chosen = sorted(
            [r for r in rows if r["array"] == arr_name and r["snr_db"] == 0.0],
            key=lambda r: r["n_snapshots"],
        )
        snaps = [r["n_snapshots"] for r in chosen]
        for key, label, color, ls, marker, face in styles:
            axes[0, col].plot(
                snaps,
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
            axes[1, col].plot(
                snaps,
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
        axes[0, col].set_title(f"{arr_name} array (12 sources, 0 dB, 500 trials)")
        axes[0, col].set_yscale("log")
        axes[0, col].grid(True, which="both", alpha=0.3)
        axes[1, col].set_xlabel("Snapshots")
        axes[1, col].set_ylim(-0.02, 0.85)
        axes[1, col].grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Median DOA error (degrees)")
    axes[1, 0].set_ylabel("Failure rate (error > 5°)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False, handlelength=3.0
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_shrink_psd_snapshots.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_asymptotic_and_high_corr(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
    asym = data["asymptotic_20db"]
    labels_x = ["k6_asym\nnested", "k6_asym\ncoprime", "k12_asym\nnested", "k12_asym\ncoprime"]
    x = np.arange(len(labels_x))
    width = 0.25
    d_vals = [r["direct_1p5_deg"] for r in asym]
    r_vals = [r["recon_1p5_deg"] for r in asym]
    s_vals = [r["shrink_psd_asym_deg"] for r in asym]
    axes[0].bar(x - width, d_vals, width, color="#d95f02", label="Direct 1.5-bit")
    axes[0].bar(x, r_vals, width, color="#7570b3", label="Raw Recon 1.5-bit")
    axes[0].bar(x + width, s_vals, width, color="#1b9e77", label=r"Shrink-PSD ($\lambda\to 0$)")
    axes[0].set_xticks(x, labels_x, fontsize=8.5)
    axes[0].set_ylabel("Asymptotic DOA RMSE (degrees)")
    axes[0].set_title(r"Asymptotic bias ($P\to\infty$, SNR = 20 dB)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.8)

    mc = [r for r in data["finite_20db"] if r["geometry"] == "k6_asym"]
    snaps = [200, 1000]
    for arr_name, color in (("nested", "#1b9e77"), ("coprime", "#d95f02")):
        sub = [r for r in mc if r["array"] == arr_name]
        axes[1].plot(
            snaps,
            [r["direct_1p5"]["median_deg"] for r in sub],
            color=color,
            linestyle="--",
            marker="s",
            markerfacecolor="white",
            linewidth=1.4,
            label=f"{arr_name} Direct",
        )
        axes[1].plot(
            snaps,
            [r["recon_1p5"]["median_deg"] for r in sub],
            color=color,
            linestyle=":",
            marker="^",
            markerfacecolor="white",
            linewidth=1.4,
            label=f"{arr_name} Raw Recon",
        )
        axes[1].plot(
            snaps,
            [r["shrink_psd_1p5"]["median_deg"] for r in sub],
            color=color,
            linestyle="-",
            marker="D",
            linewidth=1.5,
            label=f"{arr_name} Shrink-PSD",
        )
    axes[1].set_xlabel("Snapshots (SNR = 20 dB)")
    axes[1].set_ylabel("Median DOA error (degrees)")
    axes[1].set_title(r"`k6_asym` finite-snapshot performance")
    axes[1].set_xticks(snaps)
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7.3, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG / "fig_shrink_psd_asymptotic.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(20270502)
    zero_lag = run_zero_lag_table()
    snaps = run_snapshot_sweep(rng)
    asym = run_asymptotic_and_high_corr(rng)
    plot_snapshot_sweep(snaps)
    plot_asymptotic_and_high_corr(asym)
    payload = {
        "kappa": KAPPA,
        "n_sources": N_SOURCES,
        "n_trials_snapshot": N_TRIALS_SNAP,
        "n_trials_asymptotic": N_TRIALS_ASYM,
        "seed": 20270502,
        "zero_lag_bias_table": zero_lag,
        "snapshot_sweep_500": snaps,
        "asymptotic_and_high_corr": asym,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
