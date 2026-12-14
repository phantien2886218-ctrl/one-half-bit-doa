"""Direct versus reconstructed coarray MUSIC on nested and coprime arrays.

March 2027 step.  Twelve sources use the 2024 geometry.  Reconstruction is
the 2025 bivariate map at kappa = 0.4, not the conference polynomial fit.
The two MUSIC methods are marked as separated when their median direction
errors differ by at least 0.15 degrees.

Run from this directory:

    python march_sparse.py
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
from quantizer import quantize_complex, recover_closed_form, recover_one_bit
from ula_baseline import component_threshold, sample_covariance

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "march_sparse.json"
KAPPA = 0.4
N_SOURCES = 12
N_TRIALS = 40
SEPARATION_DEG = 0.15
SNR_GRID = (-10, -5, 0, 5, 10, 15, 20)
SNAPSHOT_GRID = (25, 40, 60, 100, 200, 400)
SNAPSHOT_SNRS = (0.0, 10.0)
ARRAYS = {
    "nested": nested_positions(),
    "coprime": coprime_positions(),
}


def off_diagonal_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    err = estimate - truth
    np.fill_diagonal(err, 0.0)
    ref = truth.copy()
    np.fill_diagonal(ref, 0.0)
    denom = np.linalg.norm(ref)
    if denom == 0:
        return 0.0
    return float(np.linalg.norm(err) / denom)


def one_setting(
    name: str,
    positions: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    rng: np.random.Generator,
    n_trials: int = N_TRIALS,
) -> dict:
    angles = source_angles(N_SOURCES)
    music = CoarrayMUSIC(positions, N_SOURCES)
    alpha = component_threshold(N_SOURCES, snr_db, KAPPA)
    truth = theoretical_correlation(positions, angles, snr_db)
    buckets = {key: [] for key in ("unquantized", "direct_1bit", "recon_1bit", "direct", "recon")}
    corr = {key: [] for key in ("direct_1bit", "recon_1bit", "direct", "recon")}
    for _ in range(n_trials):
        snapshots = simulate_snapshots(positions, angles, snr_db, n_snapshots, rng)
        unquantized = sample_covariance(snapshots)
        one_bit = sample_covariance(quantize_complex(snapshots, 0.0))
        one_bit_rec = recover_one_bit(one_bit)
        quantized = sample_covariance(quantize_complex(snapshots, alpha))
        recovered = recover_closed_form(quantized, KAPPA)
        buckets["unquantized"].append(rmse(music.estimate(unquantized), angles))
        buckets["direct_1bit"].append(rmse(music.estimate(one_bit), angles))
        buckets["recon_1bit"].append(rmse(music.estimate(one_bit_rec), angles))
        buckets["direct"].append(rmse(music.estimate(quantized), angles))
        buckets["recon"].append(rmse(music.estimate(recovered), angles))
        corr["direct_1bit"].append(off_diagonal_error(one_bit, truth))
        corr["recon_1bit"].append(off_diagonal_error(one_bit_rec, truth))
        corr["direct"].append(off_diagonal_error(quantized, truth))
        corr["recon"].append(off_diagonal_error(recovered, truth))
    summary = {}
    for key, values in buckets.items():
        arr = np.asarray(values, dtype=float)
        summary[key] = {
            "rmse_deg": float(np.sqrt(np.mean(arr**2))),
            "median_deg": float(np.median(arr)),
            "failure_rate_gt5": float(np.mean(arr > 5.0)),
        }
    gap = abs(summary["direct"]["median_deg"] - summary["recon"]["median_deg"])
    summary["median_gap_deg"] = float(gap)
    summary["separated"] = bool(gap >= SEPARATION_DEG)
    summary["correlation_error"] = {
        key: float(np.mean(values)) for key, values in corr.items()
    }
    return summary


def collect(rng: np.random.Generator, n_trials: int = N_TRIALS) -> dict:
    snr_rows = []
    for name, positions in ARRAYS.items():
        for snr in SNR_GRID:
            print(f"snr {name} {snr}", flush=True)
            row = one_setting(name, positions, float(snr), 200, rng, n_trials=n_trials)
            row.update({"array": name, "snr_db": snr, "n_snapshots": 200})
            snr_rows.append(row)
            print(
                f"  med direct {row['direct']['median_deg']:.3f}  "
                f"recon {row['recon']['median_deg']:.3f}  "
                f"gap {row['median_gap_deg']:.3f}  separated {row['separated']}",
                flush=True,
            )
    snap_rows = []
    for name, positions in ARRAYS.items():
        for snr in SNAPSHOT_SNRS:
            for snapshots in SNAPSHOT_GRID:
                print(f"snapshots {name} SNR={snr:g} P={snapshots}", flush=True)
                row = one_setting(name, positions, float(snr), snapshots, rng, n_trials=n_trials)
                row.update({"array": name, "snr_db": snr, "n_snapshots": snapshots})
                snap_rows.append(row)
                print(
                    f"  med direct {row['direct']['median_deg']:.3f}  "
                    f"recon {row['recon']['median_deg']:.3f}  "
                    f"gap {row['median_gap_deg']:.3f}  separated {row['separated']}",
                    flush=True,
                )
    return {"snr": snr_rows, "snapshots": snap_rows}


def _styles():
    return {
        "unquantized": ("Unquantized", "#222222", "-", "o", "#222222"),
        "direct_1bit": ("Direct 1-bit", "#7570b3", ":", "v", "white"),
        "recon_1bit": ("Recon 1-bit", "#7570b3", "-", "^", "#7570b3"),
        "direct": ("Direct 1.5-bit", "#d95f02", "--", "s", "white"),
        "recon": ("Recon 1.5-bit (2025)", "#1b9e77", "-", "D", "#1b9e77"),
    }


def _draw(ax, x, rows, key_x: str) -> None:
    for key, (label, color, linestyle, marker, face) in _styles().items():
        ax.plot(
            [row[key_x] for row in rows],
            [row[key]["median_deg"] for row in rows],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markerfacecolor=face,
            markeredgecolor=color,
            markersize=5.5,
            linewidth=1.4,
            label=label,
        )


def plot_snr(rows: list[dict], fig_dir: Path = FIG) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    for ax, name in zip(axes, ("nested", "coprime")):
        chosen = [row for row in rows if row["array"] == name]
        _draw(ax, None, chosen, "snr_db")
        ax.set_title(f"{name}, 200 snapshots")
        ax.set_xlabel("SNR (dB)")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        if not any(row["separated"] for row in chosen):
            ax.text(
                0.03,
                0.05,
                "no separation",
                transform=ax.transAxes,
                fontsize=8,
                color="0.25",
            )
    axes[0].set_ylabel("Median direction error (degrees)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False, handlelength=3.2)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "doa_vs_snr.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_snapshots(rows: list[dict], fig_dir: Path = FIG) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), sharex=True)
    panels = (
        (0, 0, "nested", 0.0),
        (0, 1, "coprime", 0.0),
        (1, 0, "nested", 10.0),
        (1, 1, "coprime", 10.0),
    )
    for i, j, name, snr in panels:
        ax = axes[i, j]
        chosen = [row for row in rows if row["array"] == name and row["snr_db"] == snr]
        chosen = sorted(chosen, key=lambda row: row["n_snapshots"])
        _draw(ax, None, chosen, "n_snapshots")
        separated = [row["n_snapshots"] for row in chosen if row["separated"]]
        if separated:
            boundary = max(separated)
            ax.axvline(boundary, color="0.35", linestyle=":", linewidth=1.1)
            ax.text(
                boundary,
                ax.get_ylim()[1],
                f"  separate for P≤{boundary}",
                fontsize=7.5,
                color="0.2",
                va="top",
            )
        ax.set_title(f"{name}, {snr:g} dB")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
    axes[1, 0].set_xlabel("Snapshots")
    axes[1, 1].set_xlabel("Snapshots")
    axes[0, 0].set_ylabel("Median direction error (degrees)")
    axes[1, 0].set_ylabel("Median direction error (degrees)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False, handlelength=3.2)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "doa_vs_snapshots.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(2027)
    collected = collect(rng)
    plot_snr(collected["snr"])
    plot_snapshots(collected["snapshots"])
    payload = {
        "kappa": KAPPA,
        "n_sources": N_SOURCES,
        "angles_deg": source_angles(N_SOURCES).tolist(),
        "n_trials": N_TRIALS,
        "separation_median_gap_deg": SEPARATION_DEG,
        "reconstruction": "2025 bivariate map g(rho, kappa), not the 2024 polynomial",
        "snr_sweep_200_snapshots": collected["snr"],
        "snapshot_sweep": collected["snapshots"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
