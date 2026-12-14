"""Reproduce the paper's DOA setup and compare the closed form with its polynomial fit.

Run from this directory:

    python experiments.py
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

from adaptive import (
    adaptive_covariance,
    correlation_components,
    fisher_utility,
    fixed_closed_form_covariance,
    one_bit_covariance,
    optimal_normalized_threshold,
    paper_covariance,
    unquantized_covariance,
)
from arrays import (
    CoarrayMUSIC,
    coprime_positions,
    nested_positions,
    rmse,
    sensor_power,
    simulate_snapshots,
    source_angles,
    theoretical_correlation,
)
from quantizer import g_exact, output_entropy, paper_f, quantize_real, tables

warnings.filterwarnings("ignore", message="divide by zero encountered in matmul")
warnings.filterwarnings("ignore", message="overflow encountered in matmul")
warnings.filterwarnings("ignore", message="invalid value encountered in matmul")

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RESULTS = HERE / "results"
PAPER_ALPHA = {"nested": 0.15, "coprime": 0.3}
METHODS = ("unquantized", "one_bit", "paper", "closed_form", "adaptive")
METHOD_LABELS = {
    "unquantized": "Unquantized",
    "one_bit": "1-bit",
    "paper": "Polynomial, fixed threshold",
    "closed_form": "Closed form, fixed threshold",
    "adaptive": "Closed form, adaptive threshold",
}
COLORS = {
    "unquantized": "#222222",
    "one_bit": "#d95f02",
    "paper": "#7570b3",
    "closed_form": "#1b9e77",
    "adaptive": "#e7298a",
}


def block_size_for(n_snapshots: int) -> int:
    """Enough blocks for the threshold to move, and enough samples to read u."""
    return max(20, n_snapshots // 10)


def covariance_for(method: str, snapshots: np.ndarray, array_name: str) -> np.ndarray:
    if method == "unquantized":
        cov = unquantized_covariance(snapshots)
    elif method == "one_bit":
        cov = one_bit_covariance(snapshots)
    elif method == "paper":
        cov = paper_covariance(snapshots, PAPER_ALPHA[array_name])
    elif method == "closed_form":
        cov, _ = fixed_closed_form_covariance(snapshots, PAPER_ALPHA[array_name])
    elif method == "adaptive":
        cov = adaptive_covariance(
            snapshots, block_size=block_size_for(snapshots.shape[1])
        )["covariance"]
    else:
        raise KeyError(method)
    if not np.isfinite(cov).all():
        raise RuntimeError(f"{method} covariance is not finite")
    return cov


def collect_rmse(
    array_name: str,
    positions: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    n_trials: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    truth = source_angles()
    music = CoarrayMUSIC(positions, len(truth))
    per_trial = {method: [] for method in METHODS}
    for _ in range(n_trials):
        snapshots = simulate_snapshots(positions, truth, snr_db, n_snapshots, rng)
        for method in METHODS:
            cov = covariance_for(method, snapshots, array_name)
            per_trial[method].append(rmse(music.estimate(cov), truth))
    summary = {}
    for method, values in per_trial.items():
        errors = np.asarray(values, dtype=float)
        summary[method] = {
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "median": float(np.median(errors)),
            "failure_rate": float(np.mean(errors > 5.0)),
        }
    return summary


def correlation_recovery_error(
    array_name: str,
    positions: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    n_trials: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Relative off-diagonal error of the normalized spatial correlation."""
    truth_angles = source_angles()
    reference = theoretical_correlation(positions, truth_angles, snr_db)
    ref = reference.copy()
    np.fill_diagonal(ref, 0.0)
    denom = np.linalg.norm(ref)
    totals = {method: [] for method in METHODS}
    for _ in range(n_trials):
        snapshots = simulate_snapshots(
            positions, truth_angles, snr_db, n_snapshots, rng
        )
        for method in METHODS:
            cov = covariance_for(method, snapshots, array_name)
            if method == "unquantized":
                scale = np.mean(np.real(np.diag(cov)))
                cov = cov / scale
            err = cov - reference
            np.fill_diagonal(err, 0.0)
            totals[method].append(np.linalg.norm(err) / denom)
    return {method: float(np.mean(values)) for method, values in totals.items()}


def least_squares_scale(u: float, rho: np.ndarray) -> float:
    """Best constant f in f * arcsin(rho) ~= g(rho, u), rho away from 0 and ±1."""
    mask = (np.abs(rho) > 0.05) & (np.abs(rho) < 0.98)
    basis = np.arcsin(rho[mask])
    target = g_exact(rho[mask], u)
    return float(np.dot(basis, target) / np.dot(basis, basis))


def figure_correlation_curves() -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    rho = np.linspace(-0.98, 0.98, 197)
    thresholds = [0.0, 0.3, 0.6, 1.0]
    rng = np.random.default_rng(0)
    n_mc = 20000
    mc_rho = np.linspace(-0.9, 0.9, 7)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    summary = {}
    for u, color in zip(thresholds, ("#444444", "#1b9e77", "#d95f02", "#7570b3")):
        exact = g_exact(rho, u)
        fitted = paper_f(u) * np.arcsin(rho)
        ax.plot(rho, exact, color=color, label=fr"Closed form, $u={u:.1f}$")
        ax.plot(rho, fitted, color=color, linestyle="--", linewidth=1.0)
        samples = []
        for value in mc_rho:
            latent = rng.standard_normal((2, n_mc))
            paired = np.vstack(
                [
                    latent[0],
                    value * latent[0] + np.sqrt(1.0 - value**2) * latent[1],
                ]
            )
            quantized = quantize_real(paired, u)
            samples.append(float(np.mean(quantized[0] * quantized[1])))
        ax.scatter(mc_rho, samples, s=18, color=color, zorder=3)
        rel = np.abs(exact - fitted) / np.maximum(np.abs(exact), 1e-3)
        summary[f"{u:.1f}"] = {
            "paper_f": paper_f(u),
            "least_squares_f": least_squares_scale(u, rho),
            "max_abs_error": float(np.max(np.abs(exact - fitted))),
            "median_relative_error": float(np.median(rel)),
        }
    ax.plot([], [], color="black", linestyle="--", label=r"Paper $f(u)\arcsin\rho$")
    ax.scatter([], [], color="black", s=18, label="Sample correlation")
    ax.set_xlabel(r"Normalized correlation $\rho$")
    ax.set_ylabel(r"Quantized correlation $g(\rho,u)$")
    ax.set_title("Closed form, polynomial fit, and Monte Carlo")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "correlation_curves.png", dpi=140)
    plt.close(fig)
    return summary


def figure_fit_ratio(fit_summary: dict) -> None:
    rho = np.linspace(0.05, 0.98, 120)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    for u, color in zip((0.15, 0.3, 0.6), colors):
        ratio = g_exact(rho, u) / np.arcsin(rho)
        ax.plot(rho, ratio, color=color, label=fr"$g/\arcsin\rho$, $u={u:.2f}$")
        ax.axhline(
            paper_f(u),
            color=color,
            linestyle="--",
            linewidth=1.0,
            label=fr"Paper $f({u:.2f})={paper_f(u):.3f}$",
        )
    ax.set_xlabel(r"Normalized correlation $\rho$")
    ax.set_ylabel(r"$g(\rho,u)\,/\,\arcsin\rho$")
    ax.set_title("The scale is not independent of the correlation")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fit_ratio.png", dpi=140)
    plt.close(fig)
    fit_summary["ratio_note"] = (
        "Dashed lines in fit_ratio.png are the paper polynomial f(u)."
    )


def figure_utility() -> dict:
    truth = source_angles()
    snr_db = -10.0
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    u_grid = np.linspace(0.0, 1.5, 76)
    found = {}
    _, _, total = sensor_power(len(truth), snr_db)
    real_std = float(np.sqrt(total / 2.0))
    for name, positions in (
        ("nested", nested_positions()),
        ("coprime", coprime_positions()),
    ):
        rhos = correlation_components(
            theoretical_correlation(positions, truth, snr_db)
        )
        scores = np.array([fisher_utility(rhos, float(u)) for u in u_grid])
        u_star = float(u_grid[int(np.argmax(scores))])
        found[name] = {
            "u_star": u_star,
            "paper_alpha": PAPER_ALPHA[name],
            "paper_alpha_as_u": PAPER_ALPHA[name] / real_std,
            "utility_at_star": float(scores.max()),
            "utility_at_paper_u": float(
                fisher_utility(rhos, PAPER_ALPHA[name] / real_std)
            ),
        }
        ax.plot(u_grid, scores / scores.max(), label=f"{name}, $u^\\star={u_star:.2f}$")
    ax.axvline(0.15, color="#7570b3", linestyle=":", label="Paper threshold 0.15")
    ax.axvline(0.30, color="#d95f02", linestyle=":", label="Paper threshold 0.30")
    ax.set_xlabel(r"Normalized threshold $u=\alpha/\sigma$")
    ax.set_ylabel(r"Correlation Fisher utility $U(u)/U(u^\star)$")
    ax.set_title("Fisher threshold at −10 dB, 12 sources")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fisher_utility.png", dpi=140)
    plt.close(fig)
    found["real_std_at_minus_10db"] = real_std
    return found


def figure_rmse(curves: dict, xlabel: str, filename: str, statistic: str = "rmse") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    ylabel = {
        "rmse": "DOA RMSE (degrees)",
        "median": "Median trial RMSE (degrees)",
    }[statistic]
    for ax, array_name in zip(axes, ("nested", "coprime")):
        for method in METHODS:
            xs = curves[array_name]["x"]
            ys = [row[method][statistic] for row in curves[array_name]["rows"]]
            ax.plot(xs, ys, marker="o", color=COLORS[method], label=METHOD_LABELS[method])
        ax.set_title(array_name.capitalize())
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=140)
    plt.close(fig)


def figure_alpha_trace(n_trials: int = 40) -> dict:
    truth = source_angles()
    rng = np.random.default_rng(11)
    n_snapshots = 800
    block = block_size_for(n_snapshots)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    summary = {"n_snapshots": n_snapshots, "block_size": block, "n_trials": n_trials}
    for ax, name, positions in (
        (axes[0], "nested", nested_positions()),
        (axes[1], "coprime", coprime_positions()),
    ):
        traces = []
        for _ in range(n_trials):
            snapshots = simulate_snapshots(positions, truth, -10.0, n_snapshots, rng)
            out = adaptive_covariance(snapshots, block_size=block)
            traces.append(out["alpha"])
        stacked = np.vstack(traces)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        blocks = np.arange(1, mean.size + 1)
        ax.plot(blocks, mean, color="#e7298a", label="Mean threshold")
        ax.fill_between(blocks, mean - std, mean + std, color="#e7298a", alpha=0.2)
        ax.axhline(PAPER_ALPHA[name], color="#7570b3", linestyle="--", label="Paper fixed threshold")
        ax.set_title(name.capitalize())
        ax.set_xlabel("Block index")
        ax.grid(True, alpha=0.3)
        summary[name] = {
            "final_mean_alpha": float(mean[-1]),
            "final_std_alpha": float(std[-1]),
        }
    axes[0].set_ylabel(r"Comparator threshold $\alpha$")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "alpha_trace.png", dpi=140)
    plt.close(fig)
    return summary


def figure_recovery(recovery: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = list(recovery)
    x = np.arange(len(METHODS))
    width = 0.35
    for offset, array_name in ((-width / 2, names[0]), (width / 2, names[1])):
        vals = [recovery[array_name][method] for method in METHODS]
        ax.bar(x + offset, vals, width=width, label=array_name.capitalize())
    ax.set_xticks(x, [METHOD_LABELS[m] for m in METHODS], rotation=18, ha="right")
    ax.set_ylabel("Relative off-diagonal correlation error")
    ax.set_title("Normalized correlation error at −10 dB, 200 snapshots")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "correlation_recovery.png", dpi=140)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("Building correlation tables and checking the polynomial...", flush=True)
    tables()
    fit_summary = figure_correlation_curves()
    figure_fit_ratio(fit_summary)
    utility = figure_utility()
    print("utility", json.dumps(utility), flush=True)

    n_trials = 100
    rng = np.random.default_rng(2026)
    arrays = {
        "nested": nested_positions(),
        "coprime": coprime_positions(),
    }
    snr_grid = [-10, -5, 0, 5, 10]
    snapshot_grid = [100, 200, 400, 800]
    snr_curves = {}
    for name, positions in arrays.items():
        rows = []
        for snr in snr_grid:
            row = collect_rmse(name, positions, snr, 200, n_trials, rng)
            rows.append(row)
            print(f"SNR {name} {snr} dB", row, flush=True)
        snr_curves[name] = {"x": snr_grid, "rows": rows}
    figure_rmse(snr_curves, "SNR (dB)", "rmse_snr.png", "rmse")
    figure_rmse(snr_curves, "SNR (dB)", "rmse_snr_median.png", "median")

    snap_curves = {}
    for name, positions in arrays.items():
        rows = []
        for n_snapshots in snapshot_grid:
            row = collect_rmse(name, positions, -10.0, n_snapshots, n_trials, rng)
            rows.append(row)
            print(f"snapshots {name} {n_snapshots}", row, flush=True)
        snap_curves[name] = {"x": snapshot_grid, "rows": rows}
    figure_rmse(snap_curves, "Number of snapshots", "rmse_snapshots.png", "rmse")
    figure_rmse(snap_curves, "Number of snapshots", "rmse_snapshots_median.png", "median")

    print("Correlation recovery...", flush=True)
    recovery = {}
    for name, positions in arrays.items():
        recovery[name] = correlation_recovery_error(
            name, positions, -10.0, 200, n_trials, rng
        )
        print(name, recovery[name], flush=True)
    figure_recovery(recovery)

    print("Threshold trajectories...", flush=True)
    traces = figure_alpha_trace()
    summary = {
        "n_trials": n_trials,
        "paper_alpha": PAPER_ALPHA,
        "entropy_bits": {
            "u_0": output_entropy(0.0),
            "u_0.3": output_entropy(0.3),
            "extra_at_0.3": output_entropy(0.3) - output_entropy(0.0),
        },
        "fit": fit_summary,
        "utility": utility,
        "rmse_snr": snr_curves,
        "rmse_snapshots": snap_curves,
        "correlation_recovery": recovery,
        "alpha_trace": traces,
        "block_size_rule": "max(20, n_snapshots // 10)",
        "adaptive_step": {"mu": 0.5, "alpha0": 0.05, "factor_clip": [0.5, 2.0]},
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Wrote", RESULTS / "summary.json", flush=True)


if __name__ == "__main__":
    main()
