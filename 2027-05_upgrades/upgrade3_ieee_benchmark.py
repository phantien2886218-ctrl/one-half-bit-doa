"""Upgrade 3: IEEE TSP-grade 500-trial 1/1.5/2-bit sparse benchmark & CPU runtime.

1. 500-trial SNR sweep (-10 to 20 dB, P=200) on 10-element nested & coprime
   arrays (12 sources) across 1-bit, 1.5-bit (kappa=0.4, Direct/Recon/Shrink-PSD),
   and 2-bit (kappa=0.7, Direct/Recon).
2. 500-trial snapshot sweep (P=25..400, SNR=0 dB) across all 8 methods.
3. Measured CPU runtime per trial (TSP 2025 Section V-G Table I setup: M=10 ULA,
   K=6, P=200, SNR=-10 dB) comparing TSP Algorithm 1 (on-the-fly and precomputed)
   against fast lookup-table, Shrink-PSD, and blind asymmetric estimators.

Run from repository root:
    python 2027-05_upgrades/upgrade3_ieee_benchmark.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401

import json
import time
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
)
from quantizer import (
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
from ula_baseline import ULAMusic, component_threshold, sample_covariance, summarize, uniform_angles

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "upgrade3_ieee_benchmark.json"

KAPPA_1P5 = 0.4
KAPPA_2BIT = 0.7
N_SOURCES = 12
N_TRIALS = 500
SNR_GRID = (-10, -5, 0, 5, 10, 15, 20)
SNAPSHOT_GRID = (25, 40, 60, 100, 200, 400)
ARRAYS = {
    "nested": nested_positions(),
    "coprime": coprime_positions(),
}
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
            print(
                f"500-SNR {arr_name:7s} {snr_db:3d}dB  "
                f"1b={res['direct_1bit']['median_deg']:.3f}  "
                f"1.5d={res['direct_1p5']['median_deg']:.3f}  "
                f"1.5r={res['recon_1p5']['median_deg']:.3f}  "
                f"2d={res['direct_2bit']['median_deg']:.3f}  "
                f"2r={res['recon_2bit']['median_deg']:.3f}",
                flush=True,
            )
    return rows


def run_sparse_500_snapshots(rng: np.random.Generator) -> list[dict]:
    angles = source_angles(N_SOURCES)
    rows = []
    for arr_name, positions in ARRAYS.items():
        for n_snap in SNAPSHOT_GRID:
            res = _eval_sparse_setting(positions, angles, 0.0, n_snap, rng)
            res.update({"array": arr_name, "snr_db": 0.0, "n_snapshots": n_snap})
            rows.append(res)
            print(
                f"500-Snap {arr_name:7s} P={n_snap:3d}  "
                f"1b={res['direct_1bit']['median_deg']:.2f}  "
                f"1.5d={res['direct_1p5']['median_deg']:.2f}  "
                f"1.5r={res['recon_1p5']['median_deg']:.2f}  "
                f"1.5sh={res['shrink_psd_1p5']['median_deg']:.2f}  "
                f"2d={res['direct_2bit']['median_deg']:.2f}",
                flush=True,
            )
    return rows


def run_cpu_benchmark(rng: np.random.Generator) -> dict:
    """TSP 2025 Section V-G Table I setup: M=10 ULA, K=6, P=200, SNR=-10 dB."""
    n_sensors = 10
    n_sources = 6
    n_snapshots = 200
    snr_db = -10.0
    angles = uniform_angles(n_sources)
    music = ULAMusic(n_sensors, n_sources)
    alpha_15 = component_threshold(n_sources, snr_db, KAPPA_1P5)
    alpha_2 = component_threshold(n_sources, snr_db, KAPPA_2BIT)

    # Warm up lookup tables outside timing
    tables()
    two_bit_table()

    n_fast = 200
    fast_samples = [
        simulate_snapshots(np.arange(n_sensors), angles, snr_db, n_snapshots, rng)
        for _ in range(n_fast)
    ]
    q15_list = [quantize_complex(x, alpha_15) for x in fast_samples]
    q2_list = [quantize_complex_2bit(x, alpha_2) for x in fast_samples]

    def _bench(fn, items) -> float:
        t0 = time.perf_counter()
        for item in items:
            cov = fn(item)
            music.estimate(cov)
        return (time.perf_counter() - t0) / len(items)

    fast_rows = [
        {
            "algorithm": "Direct 1.5-bit MUSIC",
            "n_trials": n_fast,
            "avg_time_s": _bench(sample_covariance, q15_list),
        },
        {
            "algorithm": "Table Recon 1.5-bit MUSIC (Ours)",
            "n_trials": n_fast,
            "avg_time_s": _bench(lambda q: recover_closed_form(sample_covariance(q), KAPPA_1P5), q15_list),
        },
        {
            "algorithm": "Shrink-PSD 1.5-bit MUSIC (Ours)",
            "n_trials": n_fast,
            "avg_time_s": _bench(lambda q: recover_shrink_psd(q, KAPPA_1P5)[0], q15_list),
        },
        {
            "algorithm": "Blind Asym. Recon 1.5-bit MUSIC (Ours)",
            "n_trials": n_fast,
            "avg_time_s": _bench(lambda q: recover_blind_asymmetric(q, alpha_15)["cov_matrix"], q15_list),
        },
        {
            "algorithm": "Table Recon 2-bit MUSIC (Ours)",
            "n_trials": n_fast,
            "avg_time_s": _bench(lambda q: recover_two_bit(sample_covariance(q), KAPPA_2BIT), q2_list),
        },
    ]
    for r in fast_rows:
        print(f"CPU {r['algorithm']:42s}: {r['avg_time_s']*1000:.3f} ms/trial", flush=True)

    # TSP 2025 Algorithm 1 configurations: N in {2, 5, 10}, M_max in {50, 100, 200}
    n_tsp = 10
    tsp_rows = []
    for order in (2, 5, 10):
        for m_max in (50, 100, 200):
            t_fly = _bench(
                lambda q: recover_tsp_algorithm1(
                    q, KAPPA_1P5, order=order, max_iter=m_max, precompute_hermite=False
                ),
                q15_list[:n_tsp],
            )
            t_pre = _bench(
                lambda q: recover_tsp_algorithm1(
                    q, KAPPA_1P5, order=order, max_iter=m_max, precompute_hermite=True
                ),
                q15_list[:n_tsp],
            )
            tsp_rows.append(
                {
                    "order": order,
                    "max_iter": m_max,
                    "n_trials": n_tsp,
                    "avg_time_on_the_fly_s": t_fly,
                    "avg_time_precomputed_s": t_pre,
                }
            )
            print(
                f"CPU TSP Alg1 (N={order:2d}, M_max={m_max:3d}): "
                f"on-the-fly={t_fly*1000:.2f} ms, precomp={t_pre*1000:.2f} ms",
                flush=True,
            )

    tsp_slowest = tsp_rows[-1]["avg_time_on_the_fly_s"]
    table_15 = fast_rows[1]["avg_time_s"]
    direct_15 = fast_rows[0]["avg_time_s"]
    return {
        "setup": "M=10 ULA, K=6 in [-60, 60], P=200, SNR=-10 dB, kappa=0.4",
        "fast_methods": fast_rows,
        "tsp_algorithm1": tsp_rows,
        "speedup_table_vs_tsp_n10_m200": float(tsp_slowest / table_15),
        "speedup_direct_vs_tsp_n10_m200": float(tsp_slowest / direct_15),
    }


def _plot_styles():
    return (
        ("unquantized", "Unquantized", "#222222", "-", "o", "#222222"),
        ("direct_1bit", "Direct 1-bit", "#7570b3", ":", "v", "white"),
        ("recon_1bit", "Recon 1-bit", "#7570b3", "-", "^", "#7570b3"),
        ("direct_1p5", r"Direct 1.5-bit ($\kappa=0.4$)", "#d95f02", "--", "s", "white"),
        ("recon_1p5", r"Recon 1.5-bit ($\kappa=0.4$)", "#d95f02", "-", "s", "#d95f02"),
        ("shrink_psd_1p5", r"Shrink-PSD 1.5-bit", "#e7298a", "-", "D", "#e7298a"),
        ("direct_2bit", r"Direct 2-bit ($\kappa=0.7$)", "#1b9e77", "--", "P", "white"),
        ("recon_2bit", r"Recon 2-bit ($\kappa=0.7$)", "#1b9e77", "-", "P", "#1b9e77"),
    )


def plot_snr_benchmark(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True)
    for ax, arr_name in zip(axes, ("nested", "coprime")):
        chosen = sorted(
            [r for r in rows if r["array"] == arr_name],
            key=lambda r: r["snr_db"],
        )
        snr = [r["snr_db"] for r in chosen]
        for key, label, color, ls, marker, face in _plot_styles():
            ax.plot(
                snr,
                [r[key]["median_deg"] for r in chosen],
                color=color,
                linestyle=ls,
                marker=marker,
                markerfacecolor=face,
                markeredgecolor=color,
                markersize=4.8,
                linewidth=1.35,
                label=label,
            )
        ax.set_title(f"{arr_name} array (12 sources, P=200, 500 trials)")
        ax.set_xlabel("SNR (dB)")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("Median DOA error (degrees)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, fontsize=7.6, frameon=False, handlelength=2.8
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_1_1p5_2bit_snr.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_snapshot_benchmark(rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6), sharex=True)
    for col, arr_name in enumerate(("nested", "coprime")):
        chosen = sorted(
            [r for r in rows if r["array"] == arr_name],
            key=lambda r: r["n_snapshots"],
        )
        snaps = [r["n_snapshots"] for r in chosen]
        for key, label, color, ls, marker, face in _plot_styles():
            axes[0, col].plot(
                snaps,
                [r[key]["median_deg"] for r in chosen],
                color=color,
                linestyle=ls,
                marker=marker,
                markerfacecolor=face,
                markeredgecolor=color,
                markersize=4.8,
                linewidth=1.35,
                label=label,
            )
            if key != "unquantized":
                axes[1, col].plot(
                    snaps,
                    [r[key]["failure_rate_gt5"] for r in chosen],
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markerfacecolor=face,
                    markeredgecolor=color,
                    markersize=4.8,
                    linewidth=1.35,
                    label=label,
                )
        axes[0, col].set_title(f"{arr_name} array (12 sources, 0 dB, 500 trials)")
        axes[0, col].set_yscale("log")
        axes[0, col].grid(True, which="both", alpha=0.3)
        axes[1, col].set_xlabel("Snapshots")
        axes[1, col].set_ylim(-0.02, 0.90)
        axes[1, col].grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Median DOA error (degrees)")
    axes[1, 0].set_ylabel("Failure rate (error > 5°)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, fontsize=7.6, frameon=False, handlelength=2.8
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    fig.savefig(FIG / "fig_1_1p5_2bit_snapshots.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_cpu_runtime(cpu_data: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    labels = [
        "Direct\n1.5-bit",
        "Table Recon\n1.5-bit",
        "Shrink-PSD\n1.5-bit",
        "Blind Asym.\n1.5-bit",
        "Table Recon\n2-bit",
        "TSP Alg. 1\n(N=2, M=200)",
        "TSP Alg. 1\n(N=5, M=200)",
        "TSP Alg. 1\n(N=10, M=200)",
    ]
    tsp_m200 = [r for r in cpu_data["tsp_algorithm1"] if r["max_iter"] == 200]
    times_ms = [r["avg_time_s"] * 1000.0 for r in cpu_data["fast_methods"]] + [
        r["avg_time_on_the_fly_s"] * 1000.0 for r in tsp_m200
    ]
    colors = ["#222222", "#1b9e77", "#1b9e77", "#1b9e77", "#1b9e77", "#d95f02", "#d95f02", "#d95f02"]
    x = np.arange(len(labels))
    bars = ax.bar(x, times_ms, color=colors, width=0.62)
    ax.set_yscale("log")
    ax.set_xticks(x, labels, fontsize=8.2)
    ax.set_ylabel("Average CPU time per trial (ms, log scale)")
    ax.set_title(r"CPU runtime comparison ($M=10$, $K=6$, $P=200$, $\mathrm{SNR}=-10\,$dB)")
    ax.grid(True, which="both", axis="y", alpha=0.3)
    for bar, val in zip(bars, times_ms):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.15,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax.set_ylim(min(times_ms) * 0.5, max(times_ms) * 2.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_cpu_runtime.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(20270503)
    snr_rows = run_sparse_500_snr(rng)
    snap_rows = run_sparse_500_snapshots(rng)
    cpu_data = run_cpu_benchmark(rng)
    plot_snr_benchmark(snr_rows)
    plot_snapshot_benchmark(snap_rows)
    plot_cpu_runtime(cpu_data)
    payload = {
        "n_trials_sparse": N_TRIALS,
        "kappa_1p5": KAPPA_1P5,
        "kappa_2bit": KAPPA_2BIT,
        "n_sources": N_SOURCES,
        "seed": 20270503,
        "sparse_500_snr": snr_rows,
        "sparse_500_snapshots": snap_rows,
        "cpu_complexity_benchmark": cpu_data,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
