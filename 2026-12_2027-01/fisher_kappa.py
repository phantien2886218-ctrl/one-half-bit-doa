"""Correlation Fisher information against kappa, then DOA on a uniform array.

December 2026 – January 2027 step.  The moment information of one correlation
coefficient is (dg/d rho)^2 / Var(Q_i Q_j).  Its maximizer is compared with
the journal value kappa = 0.4 on a uniform linear array, across SNR and the
number of sources.  The 2024 conference voltages 0.15 and 0.3 are drawn on
the kappa axis only as the case sigma = 1.

Run from this directory:

    python fisher_kappa.py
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

from arrays import rmse, simulate_snapshots, theoretical_correlation
from quantizer import dg_drho, multinomial_information, quantize_complex, tables
from ula_baseline import ULAMusic, component_threshold, sample_covariance, uniform_angles

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "fisher_kappa.json"
JOURNAL_KAPPA = 0.4
# Absolute comparator voltages from the 2024 conference paper.
# They equal kappa only when the quantized component has standard deviation 1.
CONFERENCE_ALPHA = (0.15, 0.3)
KAPPA_GRID = np.linspace(0.0, 1.4, 71)
RHOS = (0.2, 0.5, 0.8)
N_SENSORS = 10
N_SNAPSHOTS = 200
N_TRIALS = 120
SNR_DB = (-10, -5, 0, 5, 10)
SOURCE_COUNTS = (2, 4, 6)


def moment_information(rho: np.ndarray, kappa: float) -> np.ndarray:
    """Per-snapshot information of the product-moment estimator of rho."""
    rho = np.asarray(rho, dtype=float)
    slope = dg_drho(rho, kappa)
    var = tables().variance(np.clip(rho, -0.999, 0.999), kappa)
    return slope**2 / var


def array_correlations(n_sources: int, snr_db: float) -> np.ndarray:
    """Real and imaginary parts of the off-diagonal normalized correlations."""
    if n_sources == 2:
        angles = np.array([-10.0, 3.5])
    else:
        angles = uniform_angles(n_sources)
    cov = theoretical_correlation(np.arange(N_SENSORS), angles, snr_db)
    rows, cols = np.triu_indices(N_SENSORS, k=1)
    block = cov[rows, cols]
    return np.concatenate([np.real(block), np.imag(block)])


def fisher_maximizer(rhos: np.ndarray, grid: np.ndarray = KAPPA_GRID) -> tuple[float, np.ndarray]:
    scores = np.array([float(np.sum(moment_information(rhos, float(k)))) for k in grid])
    return float(grid[int(np.argmax(scores))]), scores


def angles_for(n_sources: int) -> np.ndarray:
    if n_sources == 2:
        return np.array([-10.0, 3.5])
    return uniform_angles(n_sources)


def summarize(errors: list[float]) -> dict[str, float]:
    values = np.asarray(errors, dtype=float)
    return {
        "rmse_deg": float(np.sqrt(np.mean(values**2))),
        "median_deg": float(np.median(values)),
        "failure_rate_gt5": float(np.mean(values > 5.0)),
        "n_trials": int(values.size),
    }


def direct_rmse(
    angles: np.ndarray,
    snr_db: float,
    kappa: float,
    n_trials: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    music = ULAMusic(N_SENSORS, len(angles))
    alpha = component_threshold(len(angles), snr_db, kappa)
    errors = []
    for _ in range(n_trials):
        snapshots = simulate_snapshots(
            np.arange(N_SENSORS), angles, snr_db, N_SNAPSHOTS, rng
        )
        quantized = quantize_complex(snapshots, alpha)
        errors.append(rmse(music.estimate(sample_covariance(quantized)), angles))
    return summarize(errors)


def plot_correlation_fisher(single: dict) -> None:
    """Two panels: full ternary Fisher information, and the moment information."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharex=True)
    colors = {0.2: "#1b9e77", 0.5: "#d95f02", 0.8: "#7570b3"}
    markers = {0.2: "o", 0.5: "s", 0.8: "^"}
    for ax, key, title in (
        (axes[0], "multinomial", "Full ternary Fisher information"),
        (axes[1], "moment", r"Moment information $(\partial g/\partial\rho)^2/\mathrm{Var}(Q_i Q_j)$"),
    ):
        for rho in RHOS:
            curve = np.asarray(single[str(rho)][key], dtype=float)
            ax.plot(
                KAPPA_GRID,
                curve / curve.max(),
                color=colors[rho],
                marker=markers[rho],
                markevery=8,
                markersize=5,
                linewidth=1.4,
                label=fr"$\rho={rho}$",
            )
        ax.axvline(JOURNAL_KAPPA, color="black", linestyle="--", linewidth=1.1, label=r"journal $\kappa=0.4$")
        ax.axvline(
            CONFERENCE_ALPHA[0],
            color="0.35",
            linestyle=":",
            linewidth=1.2,
            label=r"conference $\alpha=0.15$ ($\sigma=1$)",
        )
        ax.axvline(
            CONFERENCE_ALPHA[1],
            color="0.35",
            linestyle="-.",
            linewidth=1.2,
            label=r"conference $\alpha=0.3$ ($\sigma=1$)",
        )
        ax.set_xlabel(r"Normalized threshold $\kappa$")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.0, 1.4)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Information divided by its maximum")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        fontsize=8,
        frameon=True,
        bbox_to_anchor=(0.5, 1.02),
        handlelength=3.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "correlation_fisher.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_kappa_star(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    markers = {2: "o", 4: "s", 6: "^"}
    for n_sources in SOURCE_COUNTS:
        chosen = [row for row in rows if row["n_sources"] == n_sources]
        ax.plot(
            [row["snr_db"] for row in chosen],
            [row["kappa_fisher"] for row in chosen],
            marker=markers[n_sources],
            linewidth=1.4,
            label=f"{n_sources} sources",
        )
    ax.axhline(JOURNAL_KAPPA, color="black", linestyle="--", linewidth=1.1, label=r"journal $\kappa=0.4$")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(r"Moment-information maximizer $\kappa_F$")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, handlelength=3.0)
    fig.tight_layout()
    fig.savefig(FIG / "kappa_star.png", dpi=140)
    plt.close(fig)


def plot_doa(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), sharey=True)
    for ax, n_sources in zip(axes, SOURCE_COUNTS):
        chosen = [row for row in rows if row["n_sources"] == n_sources]
        snr = [row["snr_db"] for row in chosen]
        ax.plot(
            snr,
            [row["journal"]["rmse_deg"] for row in chosen],
            color="#222222",
            marker="o",
            linestyle="-",
            linewidth=1.4,
            label=r"$\kappa=0.4$",
        )
        ax.plot(
            snr,
            [row["fisher"]["rmse_deg"] for row in chosen],
            color="#d95f02",
            marker="s",
            markerfacecolor="white",
            markeredgecolor="#d95f02",
            linestyle="--",
            linewidth=1.4,
            label=r"Fisher $\kappa_F$",
        )
        ax.set_title(f"{n_sources} sources")
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")
    axes[0].set_ylabel("Direct 1.5-bit RMSE (degrees)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False, handlelength=3.2)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(FIG / "doa_compare.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def single_correlation_curves() -> dict:
    found = {}
    # Full ternary information uses exact Price derivatives of the nine cell probabilities.
    # The moment curve uses the closed Price derivative and the product variance.
    for rho in RHOS:
        multi = np.array([multinomial_information(float(k), rho) for k in KAPPA_GRID])
        moment = np.array([float(moment_information(rho, float(k))) for k in KAPPA_GRID])
        found[str(rho)] = {
            "multinomial": multi.tolist(),
            "moment": moment.tolist(),
            "kappa_multinomial": float(KAPPA_GRID[int(np.argmax(multi))]),
            "kappa_moment": float(KAPPA_GRID[int(np.argmax(moment))]),
        }
        print(
            f"rho={rho}  full {found[str(rho)]['kappa_multinomial']:.2f}  "
            f"moment {found[str(rho)]['kappa_moment']:.2f}",
            flush=True,
        )
    return found


def main() -> None:
    print("building correlation table", flush=True)
    tables()
    single = single_correlation_curves()
    plot_correlation_fisher(single)

    rng = np.random.default_rng(2026)
    rows = []
    for n_sources in SOURCE_COUNTS:
        angles = angles_for(n_sources)
        for snr in SNR_DB:
            rhos = array_correlations(n_sources, float(snr))
            kappa_f, _ = fisher_maximizer(rhos)
            print(f"K={n_sources} SNR={snr} kappa_F={kappa_f:.2f}", flush=True)
            journal = direct_rmse(angles, float(snr), JOURNAL_KAPPA, N_TRIALS, rng)
            fisher = direct_rmse(angles, float(snr), kappa_f, N_TRIALS, rng)
            rows.append(
                {
                    "n_sensors": N_SENSORS,
                    "n_sources": n_sources,
                    "angles_deg": angles.tolist(),
                    "snr_db": snr,
                    "n_snapshots": N_SNAPSHOTS,
                    "median_abs_rho": float(np.median(np.abs(rhos))),
                    "kappa_fisher": kappa_f,
                    "kappa_journal": JOURNAL_KAPPA,
                    "journal": journal,
                    "fisher": fisher,
                }
            )
            print(
                f"  rmse 0.4={journal['rmse_deg']:.3f}  "
                f"fisher={fisher['rmse_deg']:.3f}",
                flush=True,
            )
    plot_kappa_star(rows)
    plot_doa(rows)
    payload = {
        "criterion": "(dg/drho)^2 / Var(Q_i Q_j), summed over off-diagonal real and imaginary parts",
        "conference_alpha_on_kappa_axis_only_if_sigma_is_one": list(CONFERENCE_ALPHA),
        "kappa_grid": KAPPA_GRID.tolist(),
        "single_correlation": single,
        "uniform_array": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
