"""Complete the sparse-array Monte Carlo and collect failure rates.

April 2027 step.  The March comparison used 40 trials.  The proposal asks
for on the order of 100 trials and for the fraction of trials whose
direction error exceeds 5 degrees.  This script repeats the nested and
coprime comparison at 100 trials and writes the failure rates beside the
median errors.  Earlier months already meet the trial count; their failure
rates are copied into the same file so the dissertation cites one table.

Run from this directory:

    python april_monte_carlo.py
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

import march_sparse
from arrays import theoretical_correlation
from march_sparse import (
    ARRAYS,
    KAPPA,
    N_SOURCES,
    SEPARATION_DEG,
    SNAPSHOT_GRID,
    SNAPSHOT_SNRS,
    SNR_GRID,
    one_setting,
)
from ula_baseline import uniform_angles

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "april_monte_carlo.json"
N_TRIALS = 300


def max_correlation() -> list[dict]:
    angles = march_sparse.source_angles(N_SOURCES)
    rows = []
    for name, positions in ARRAYS.items():
        for snr in (-10.0, 0.0, 10.0, 20.0):
            rho = theoretical_correlation(positions, angles, snr)
            off = rho.copy()
            np.fill_diagonal(off, 0.0)
            rows.append(
                {
                    "array": name,
                    "snr_db": snr,
                    "max_abs_rho": float(np.max(np.abs(off))),
                }
            )
    return rows


def collect(rng: np.random.Generator) -> dict:
    snr_rows = []
    for name, positions in ARRAYS.items():
        for snr in SNR_GRID:
            print(f"snr {name} {snr}", flush=True)
            row = one_setting(name, positions, float(snr), 200, rng, n_trials=N_TRIALS)
            row.update({"array": name, "snr_db": snr, "n_snapshots": 200})
            snr_rows.append(row)
            print(
                f"  med d {row['direct']['median_deg']:.3f} r {row['recon']['median_deg']:.3f}  "
                f"fail d {row['direct']['failure_rate_gt5']:.2f} "
                f"r {row['recon']['failure_rate_gt5']:.2f}  "
                f"sep {row['separated']}",
                flush=True,
            )
    snap_rows = []
    for name, positions in ARRAYS.items():
        for snr in SNAPSHOT_SNRS:
            for snapshots in SNAPSHOT_GRID:
                print(f"snapshots {name} SNR={snr:g} P={snapshots}", flush=True)
                row = one_setting(name, positions, float(snr), snapshots, rng, n_trials=N_TRIALS)
                row.update({"array": name, "snr_db": snr, "n_snapshots": snapshots})
                snap_rows.append(row)
                print(
                    f"  med d {row['direct']['median_deg']:.3f} r {row['recon']['median_deg']:.3f}  "
                    f"fail d {row['direct']['failure_rate_gt5']:.2f} "
                    f"r {row['recon']['failure_rate_gt5']:.2f}  "
                    f"sep {row['separated']}",
                    flush=True,
                )
    return {"snr": snr_rows, "snapshots": snap_rows}


def _styles():
    return {
        "direct_1bit": ("Direct 1-bit", "#7570b3", ":", "v", "white"),
        "recon_1bit": ("Recon 1-bit", "#7570b3", "-", "^", "#7570b3"),
        "direct": ("Direct 1.5-bit", "#d95f02", "--", "o", "white"),
        "recon": ("Recon 1.5-bit (2025)", "#1b9e77", "-", "s", "#1b9e77"),
    }


def plot_failure(rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharex=True, sharey=True)
    panels = (
        (0, 0, "nested", 0.0),
        (0, 1, "coprime", 0.0),
        (1, 0, "nested", 10.0),
        (1, 1, "coprime", 10.0),
    )
    for i, j, name, snr in panels:
        ax = axes[i, j]
        chosen = sorted(
            [row for row in rows if row["array"] == name and row["snr_db"] == snr],
            key=lambda row: row["n_snapshots"],
        )
        for key, (label, color, linestyle, marker, face) in _styles().items():
            ax.plot(
                [row["n_snapshots"] for row in chosen],
                [row[key]["failure_rate_gt5"] for row in chosen],
                color=color,
                linestyle=linestyle,
                marker=marker,
                markerfacecolor=face,
                markeredgecolor=color,
                markersize=5.5,
                linewidth=1.4,
                label=label,
            )
        separated = [row["n_snapshots"] for row in chosen if row["separated"]]
        if separated:
            boundary = max(separated)
            ax.axvline(boundary, color="0.35", linestyle=":", linewidth=1.1)
            ax.text(
                boundary,
                0.97,
                f"  angles separate for P≤{boundary}",
                fontsize=7.5,
                color="0.2",
                va="top",
            )
        ax.set_title(f"{name}, {snr:g} dB")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("Snapshots")
    axes[1, 1].set_xlabel("Snapshots")
    axes[0, 0].set_ylabel("Failure rate (error > 5°)")
    axes[1, 0].set_ylabel("Failure rate (error > 5°)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, fontsize=8, frameon=False, handlelength=2.8
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "failure_vs_snapshots.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_snr_failure(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, name in zip(axes, ("nested", "coprime")):
        chosen = [row for row in rows if row["array"] == name]
        for key, (label, color, linestyle, marker, face) in _styles().items():
            ax.plot(
                [row["snr_db"] for row in chosen],
                [row[key]["failure_rate_gt5"] for row in chosen],
                color=color,
                linestyle=linestyle,
                marker=marker,
                markerfacecolor=face,
                markeredgecolor=color,
                markersize=5.5,
                linewidth=1.4,
                label=label,
            )
        ax.set_title(f"{name}, 200 snapshots")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        low = chosen[0]
        r_15 = low["direct"]["failure_rate_gt5"]
        r_1b = low["direct_1bit"]["failure_rate_gt5"]
        ax.text(
            0.97,
            0.95,
            f"−10 dB: 1.5-bit {r_15:.2f}, 1-bit {r_1b:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="0.25",
        )
    axes[0].set_ylabel("Failure rate (error > 5°)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, fontsize=8, frameon=False, handlelength=2.8
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    fig.savefig(FIG / "failure_vs_snr.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def earlier_failure_rates() -> dict:
    """Copy failure rates already stored by November–February.  No new trials."""
    ula = json.loads((bootstrap.MONTHS["2026-11"] / "results" / "ula_baseline_kappa04.json").read_text())
    fisher = json.loads((bootstrap.MONTHS["2026-12_2027-01"] / "results" / "fisher_kappa.json").read_text())
    february = json.loads((bootstrap.MONTHS["2027-02"] / "results" / "february_threshold.json").read_text())
    return {
        "ula_baseline": _walk_failures(ula),
        "fisher_kappa": _walk_failures(fisher),
        "february_threshold": _walk_failures(february),
    }


def _walk_failures(node, path=""):
    found = []
    if isinstance(node, dict):
        if "failure_rate_gt5" in node and "rmse_deg" in node:
            found.append(
                {
                    "path": path,
                    "rmse_deg": node["rmse_deg"],
                    "median_deg": node.get("median_deg"),
                    "failure_rate_gt5": node["failure_rate_gt5"],
                    "n_trials": node.get("n_trials"),
                }
            )
        for key, value in node.items():
            found.extend(_walk_failures(value, f"{path}/{key}" if path else str(key)))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            found.extend(_walk_failures(value, f"{path}[{i}]"))
    return found


def main() -> None:
    rng = np.random.default_rng(202704)
    collected = collect(rng)
    plot_failure(collected["snapshots"])
    plot_snr_failure(collected["snr"])
    # Reuse the March median figures, saved under the April folder.
    march_sparse.plot_snr(collected["snr"], fig_dir=FIG)
    march_sparse.plot_snapshots(collected["snapshots"], fig_dir=FIG)
    payload = {
        "kappa": KAPPA,
        "n_sources": N_SOURCES,
        "angles_deg": march_sparse.source_angles(N_SOURCES).tolist(),
        "ula_angles_note": "uniform_angles matches source_angles",
        "ula_check_deg": uniform_angles(N_SOURCES).tolist(),
        "n_trials": N_TRIALS,
        "seed": 202704,
        "separation_median_gap_deg": SEPARATION_DEG,
        "failure_definition": "one trial fails when the sorted-angle RMSE exceeds 5 degrees",
        "reconstruction": "2025 bivariate map g(rho, kappa), not the 2024 polynomial",
        "max_abs_correlation": max_correlation(),
        "snr_sweep_200_snapshots": collected["snr"],
        "snapshot_sweep": collected["snapshots"],
        "earlier_months_failure_rates": earlier_failure_rates(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
