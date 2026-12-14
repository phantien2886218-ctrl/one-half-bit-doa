"""Threshold choice for 1.5-bit correlation and DOA, then sparse direct MUSIC.

The journal paper fixes the normalized threshold at 0.4 when the sensor
variance is known.  This study separates that choice into a correlation
criterion and a DOA criterion, then removes the known-variance assumption
and checks direct coarray MUSIC on nested and coprime arrays.

Run from this directory:

    python threshold_study.py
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

from adaptive import correlation_components, optimal_normalized_threshold, update_threshold
from arrays import (
    coprime_positions,
    nested_positions,
    rmse,
    sensor_power,
    simulate_snapshots,
    source_angles,
    theoretical_correlation,
)
from quantizer import (
    dg_drho,
    estimate_normalized_threshold,
    multinomial_information,
    pair_probabilities,
    quantize_complex,
    recover_closed_form,
    tables,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "threshold_study.json"
KAPPA_GRID = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
TSP_KAPPA = 0.4


def real_std(n_sources: int, snr_db: float) -> float:
    _, _, total = sensor_power(n_sources, snr_db)
    return float(np.sqrt(total / 2.0))


def moment_information(u: float, rho: float) -> float:
    slope = float(dg_drho(rho, u))
    cells = pair_probabilities(u, rho)
    mean = 0.0
    second = 0.0
    for (a, b), prob in cells.items():
        prod = a * b
        mean += prod * prob
        second += (prod * prod) * prob
    var = max(second - mean * mean, 1e-10)
    return slope * slope / var


def correlation_criteria() -> dict:
    rhos = [0.2, 0.5, 0.8]
    u_grid = np.linspace(0.0, 1.4, 29)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharex=True)
    found = {}
    for rho in rhos:
        multi = np.array([multinomial_information(float(u), rho) for u in u_grid])
        moment = np.array([moment_information(float(u), rho) for u in u_grid])
        axes[0].plot(u_grid, multi / multi.max(), label=fr"$\rho={rho}$")
        axes[1].plot(u_grid, moment / moment.max(), label=fr"$\rho={rho}$")
        found[str(rho)] = {
            "u_multinomial": float(u_grid[int(np.argmax(multi))]),
            "u_moment": float(u_grid[int(np.argmax(moment))]),
        }
    for ax, title in zip(
        axes,
        ("Full ternary Fisher information", "Moment-method information"),
    ):
        ax.axvline(TSP_KAPPA, color="black", linestyle="--", linewidth=1.0, label=r"TSP $\kappa=0.4$")
        ax.set_xlabel(r"Normalized threshold $\kappa$")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Information / its maximum")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "correlation_information.png", dpi=140)
    plt.close(fig)
    return found


class PhysicalMUSIC:
    """MUSIC on a physical array.  Positions are in units of a half wavelength."""

    def __init__(self, positions: np.ndarray, n_sources: int) -> None:
        self.positions = np.asarray(positions, dtype=float)
        self.n_sources = n_sources
        self.grid_deg = np.linspace(-90.0, 90.0, 1801)
        ang = np.deg2rad(self.grid_deg)
        self.manifold = np.exp(
            -1j * np.pi * self.positions[:, None] * np.sin(ang)[None, :]
        )

    def estimate(self, cov: np.ndarray) -> np.ndarray:
        cov = 0.5 * (cov + cov.conj().T)
        _, eigvecs = np.linalg.eigh(cov)
        noise = eigvecs[:, : cov.shape[0] - self.n_sources]
        proj = noise.conj().T @ self.manifold
        spec = 1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-15)
        peaks = np.zeros(spec.shape, dtype=bool)
        peaks[1:-1] = (spec[1:-1] > spec[:-2]) & (spec[1:-1] >= spec[2:])
        idx = np.flatnonzero(peaks)
        if idx.size < self.n_sources:
            extra = np.argsort(spec)[-self.n_sources :]
            idx = np.unique(np.concatenate([idx, extra])) if idx.size else extra
        chosen = idx[np.argsort(spec[idx])[-self.n_sources :]]
        return np.sort(self.grid_deg[chosen])


def _sample_cov(snapshots: np.ndarray) -> np.ndarray:
    cov = snapshots @ snapshots.conj().T / snapshots.shape[1]
    return 0.5 * (cov + cov.conj().T)


def correlation_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    err = estimate - truth
    np.fill_diagonal(err, 0.0)
    ref = truth.copy()
    np.fill_diagonal(ref, 0.0)
    return float(np.linalg.norm(err) / np.linalg.norm(ref))


def summarize(errors: list[float]) -> dict:
    arr = np.asarray(errors, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(arr**2))),
        "median": float(np.median(arr)),
        "failure_rate": float(np.mean(arr > 5.0)),
    }


def evaluate_kappa(
    positions: np.ndarray,
    angles: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    n_trials: int,
    rng: np.random.Generator,
    music,
    use_coarray: bool,
) -> dict:
    """Known-variance sweep.  The comparator is kappa times the true real std."""
    sigma = real_std(len(angles), snr_db)
    truth = theoretical_correlation(positions, angles, snr_db)
    rows = []
    for kappa in KAPPA_GRID:
        direct_err = []
        recon_err = []
        corr_err = []
        alpha = float(kappa) * sigma
        for _ in range(n_trials):
            snapshots = simulate_snapshots(positions, angles, snr_db, n_snapshots, rng)
            quantized = quantize_complex(snapshots, alpha)
            ry = _sample_cov(quantized)
            direct_err.append(rmse(music.estimate(ry), angles))
            recovered = recover_closed_form(ry, float(kappa))
            recon_err.append(rmse(music.estimate(recovered), angles))
            corr_err.append(correlation_error(recovered, truth))
        rows.append(
            {
                "kappa": float(kappa),
                "direct": summarize(direct_err),
                "recon": summarize(recon_err),
                "correlation_error": float(np.mean(corr_err)),
            }
        )
    unquant = []
    for _ in range(n_trials):
        snapshots = simulate_snapshots(positions, angles, snr_db, n_snapshots, rng)
        unquant.append(rmse(music.estimate(_sample_cov(snapshots)), angles))
    return {
        "sigma_real": sigma,
        "unquantized": summarize(unquant),
        "rows": rows,
        "coarray": use_coarray,
    }


def best_kappa(rows: list[dict], method: str, field: str = "median") -> float:
    return float(min(rows, key=lambda row: row[method][field])["kappa"])


def plot_kappa_sweep(cases: dict, filename: str, title: str) -> None:
    names = list(cases)
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 4.0), sharey=False)
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        rows = cases[name]["rows"]
        kappas = [row["kappa"] for row in rows]
        ax.plot(kappas, [row["direct"]["median"] for row in rows], "o-", label="Direct MUSIC")
        ax.plot(kappas, [row["recon"]["median"] for row in rows], "s--", label="Invert, then MUSIC")
        ax.axvline(TSP_KAPPA, color="black", linestyle=":", label=r"TSP $\kappa=0.4$")
        ax.set_title(name)
        ax.set_xlabel(r"Normalized threshold $\kappa$")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Median trial RMSE (degrees)")
    axes[-1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=140)
    plt.close(fig)


def plot_correlation_error(cases: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, case in cases.items():
        rows = case["rows"]
        ax.plot(
            [row["kappa"] for row in rows],
            [row["correlation_error"] for row in rows],
            marker="o",
            label=name,
        )
    ax.axvline(TSP_KAPPA, color="black", linestyle=":", label=r"TSP $\kappa=0.4$")
    ax.set_xlabel(r"Normalized threshold $\kappa$")
    ax.set_ylabel("Relative off-diagonal correlation error")
    ax.set_title("Known variance: correlation recovery versus threshold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "correlation_error_vs_kappa.png", dpi=140)
    plt.close(fig)


def online_frozen(
    snapshots: np.ndarray,
    target: str,
    truth_cov: np.ndarray,
) -> dict:
    """Adapt on the first half, freeze the comparator, estimate on the second half.

    ``target`` is ``tsp`` (drive the normalized threshold to 0.4) or ``fisher``
    (drive it to the moment-information peak of the correlations recovered so far).
    """
    n_snapshots = snapshots.shape[1]
    pilot = n_snapshots // 2
    block = max(25, pilot // 6)
    alpha = 0.05
    u_trace = []
    alpha_trace = []
    for start in range(0, pilot, block):
        piece = snapshots[:, start : start + block]
        quantized = quantize_complex(piece, alpha)
        u_hat = estimate_normalized_threshold(quantized)
        if target == "tsp":
            u_star = TSP_KAPPA
        else:
            ry = _sample_cov(quantized)
            recovered = recover_closed_form(ry, u_hat)
            u_star = optimal_normalized_threshold(correlation_components(recovered))
        u_trace.append(u_hat)
        alpha_trace.append(alpha)
        alpha = update_threshold(alpha, u_hat, u_star, mu=0.7)
    holdout = snapshots[:, pilot:]
    quantized = quantize_complex(holdout, alpha)
    u_final = estimate_normalized_threshold(quantized)
    ry = _sample_cov(quantized)
    recovered = recover_closed_form(ry, u_final)
    return {
        "alpha": alpha,
        "u_final": u_final,
        "u_trace": u_trace,
        "alpha_trace": alpha_trace,
        "direct_cov": ry,
        "recon_cov": recovered,
        "correlation_error": correlation_error(recovered, truth_cov),
    }


def run_online(
    positions: np.ndarray,
    angles: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    n_trials: int,
    rng: np.random.Generator,
    music,
) -> dict:
    truth = theoretical_correlation(positions, angles, snr_db)
    sigma = real_std(len(angles), snr_db)
    out = {
        target: {"direct": [], "recon": [], "u_final": [], "correlation_error": []}
        for target in ("tsp", "fisher")
    }
    traces = {target: [] for target in ("tsp", "fisher")}
    oracle = {
        "tsp": {"direct": [], "recon": []},
        "fisher": {"direct": [], "recon": []},
    }
    fisher_kappa = optimal_normalized_threshold(correlation_components(truth))
    for _ in range(n_trials):
        snapshots = simulate_snapshots(positions, angles, snr_db, n_snapshots, rng)
        for target, kappa in (("tsp", TSP_KAPPA), ("fisher", fisher_kappa)):
            adapted = online_frozen(snapshots, target, truth)
            out[target]["direct"].append(rmse(music.estimate(adapted["direct_cov"]), angles))
            out[target]["recon"].append(rmse(music.estimate(adapted["recon_cov"]), angles))
            out[target]["u_final"].append(adapted["u_final"])
            out[target]["correlation_error"].append(adapted["correlation_error"])
            traces[target].append(adapted["u_trace"])
            alpha = kappa * sigma
            quantized = quantize_complex(snapshots[:, n_snapshots // 2 :], alpha)
            ry = _sample_cov(quantized)
            oracle[target]["direct"].append(rmse(music.estimate(ry), angles))
            recovered = recover_closed_form(ry, kappa)
            oracle[target]["recon"].append(rmse(music.estimate(recovered), angles))
    summary = {}
    for target in ("tsp", "fisher"):
        summary[target] = {
            "online_direct": summarize(out[target]["direct"]),
            "online_recon": summarize(out[target]["recon"]),
            "oracle_direct": summarize(oracle[target]["direct"]),
            "oracle_recon": summarize(oracle[target]["recon"]),
            "u_final_mean": float(np.mean(out[target]["u_final"])),
            "u_final_std": float(np.std(out[target]["u_final"])),
            "correlation_error": float(np.mean(out[target]["correlation_error"])),
            "intended_kappa": TSP_KAPPA if target == "tsp" else fisher_kappa,
        }
    return {"summary": summary, "traces": traces, "fisher_kappa_true": fisher_kappa}


def plot_online(traces: dict, summary: dict, filename: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for target, color in (("tsp", "#7570b3"), ("fisher", "#e7298a")):
        width = min(len(row) for row in traces[target])
        stacked = np.vstack([np.asarray(row)[:width] for row in traces[target]])
        mean = stacked.mean(axis=0)
        ax.plot(np.arange(1, width + 1), mean, color=color, label=f"Online toward {target}")
        ax.axhline(summary[target]["intended_kappa"], color=color, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Pilot block")
    ax.set_ylabel(r"Estimated normalized threshold $\hat u$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=140)
    plt.close(fig)


def plot_sparse_bars(sparse: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for ax, array_name in zip(axes, ("nested", "coprime")):
        snrs = sparse[array_name]["snr"]
        x = np.arange(len(snrs))
        width = 0.35
        direct = [row["direct"]["median"] for row in sparse[array_name]["rows"]]
        recon = [row["recon"]["median"] for row in sparse[array_name]["rows"]]
        ax.bar(x - width / 2, direct, width, label="Direct")
        ax.bar(x + width / 2, recon, width, label="Invert first")
        ax.set_xticks(x, [str(snr) for snr in snrs])
        ax.set_xlabel("SNR (dB)")
        ax.set_title(array_name.capitalize() + r", $\kappa=0.4$")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Median trial RMSE (degrees)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Six sources on a 10-sensor sparse array")
    fig.tight_layout()
    fig.savefig(FIG / "sparse_direct_vs_recon.png", dpi=140)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("Building tables and correlation criteria...", flush=True)
    tables()
    criteria = correlation_criteria()
    print(json.dumps(criteria), flush=True)

    rng = np.random.default_rng(21)
    n_trials = 40
    n_snapshots = 200
    ula = np.arange(10)

    print("ULA threshold sweep...", flush=True)
    ula_cases = {}
    ula_specs = {
        "K=2, -10 dB": (np.array([-10.0, 3.5]), -10.0),
        "K=2, 10 dB": (np.array([-10.0, 3.5]), 10.0),
        "K=6, -10 dB": (source_angles(6), -10.0),
        "K=6, 10 dB": (source_angles(6), 10.0),
    }
    for name, (angles, snr) in ula_specs.items():
        music = PhysicalMUSIC(ula, len(angles))
        ula_cases[name] = evaluate_kappa(
            ula, angles, snr, n_snapshots, n_trials, rng, music, False
        )
        best_direct = best_kappa(ula_cases[name]["rows"], "direct")
        best_recon = best_kappa(ula_cases[name]["rows"], "recon")
        best_corr = float(
            min(ula_cases[name]["rows"], key=lambda row: row["correlation_error"])["kappa"]
        )
        ula_cases[name]["best_direct_kappa"] = best_direct
        ula_cases[name]["best_recon_kappa"] = best_recon
        ula_cases[name]["best_correlation_kappa"] = best_corr
        print(name, "direct", best_direct, "recon", best_recon, "corr", best_corr, flush=True)
    plot_kappa_sweep(ula_cases, "ula_kappa.png", "ULA, known variance, 200 snapshots")
    plot_correlation_error(
        {name: ula_cases[name] for name in ("K=2, -10 dB", "K=6, -10 dB", "K=6, 10 dB")}
    )

    print("Sparse direct versus inversion at kappa=0.4...", flush=True)
    sparse = {}
    for array_name, positions in (
        ("nested", nested_positions()),
        ("coprime", coprime_positions()),
    ):
        from arrays import CoarrayMUSIC

        angles = source_angles(6)
        music = CoarrayMUSIC(positions, len(angles), grid_deg=np.linspace(-90.0, 90.0, 1801))
        rows = []
        for snr in (-10.0, 0.0, 10.0):
            case = evaluate_kappa(
                positions, angles, snr, n_snapshots, n_trials, rng, music, True
            )
            chosen = dict(next(row for row in case["rows"] if row["kappa"] == TSP_KAPPA))
            chosen["unquantized"] = case["unquantized"]
            chosen["best_direct_kappa"] = best_kappa(case["rows"], "direct")
            chosen["best_recon_kappa"] = best_kappa(case["rows"], "recon")
            chosen["best_correlation_kappa"] = float(
                min(case["rows"], key=lambda row: row["correlation_error"])["kappa"]
            )
            chosen["sweep"] = case["rows"]
            rows.append(chosen)
            print(array_name, snr, chosen["direct"]["median"], chosen["recon"]["median"], flush=True)
        sparse[array_name] = {"snr": [-10, 0, 10], "rows": rows, "k": 6}
    plot_sparse_bars(sparse)

    print("Twelve-source sparse check at 0 dB...", flush=True)
    heavy = {}
    for array_name, positions in (
        ("nested", nested_positions()),
        ("coprime", coprime_positions()),
    ):
        from arrays import CoarrayMUSIC

        angles = source_angles(12)
        music = CoarrayMUSIC(positions, 12, grid_deg=np.linspace(-90.0, 90.0, 1801))
        case = evaluate_kappa(positions, angles, 0.0, n_snapshots, n_trials, rng, music, True)
        chosen = next(row for row in case["rows"] if row["kappa"] == TSP_KAPPA)
        heavy[array_name] = {
            "kappa_0.4": chosen,
            "best_direct_kappa": best_kappa(case["rows"], "direct"),
            "best_recon_kappa": best_kappa(case["rows"], "recon"),
            "sweep_median_direct": [row["direct"]["median"] for row in case["rows"]],
            "sweep_median_recon": [row["recon"]["median"] for row in case["rows"]],
            "kappas": [float(k) for k in KAPPA_GRID],
        }
        print(array_name, heavy[array_name], flush=True)

    print("Online threshold, variance unknown...", flush=True)
    online = {}
    online_specs = {
        "ula_k6_0db": (ula, source_angles(6), 0.0, False),
        "nested_k6_0db": (nested_positions(), source_angles(6), 0.0, True),
        "coprime_k6_0db": (coprime_positions(), source_angles(6), 0.0, True),
    }
    for name, (positions, angles, snr, is_sparse) in online_specs.items():
        if is_sparse:
            from arrays import CoarrayMUSIC

            music = CoarrayMUSIC(positions, len(angles), grid_deg=np.linspace(-90.0, 90.0, 1801))
        else:
            music = PhysicalMUSIC(positions, len(angles))
        result = run_online(positions, angles, snr, 400, 30, rng, music)
        plot_online(result["traces"], result["summary"], f"online_{name}.png", name)
        online[name] = {
            "summary": result["summary"],
            "fisher_kappa_true": result["fisher_kappa_true"],
        }
        print(name, json.dumps(result["summary"]), flush=True)

    payload = {
        "n_trials_kappa": n_trials,
        "n_trials_online": 30,
        "snapshots_kappa": n_snapshots,
        "snapshots_online": 400,
        "tsp_kappa": TSP_KAPPA,
        "correlation_criteria": criteria,
        "ula": {
            name: {
                "best_direct_kappa": case["best_direct_kappa"],
                "best_recon_kappa": case["best_recon_kappa"],
                "best_correlation_kappa": case["best_correlation_kappa"],
                "unquantized": case["unquantized"],
                "rows": case["rows"],
            }
            for name, case in ula_cases.items()
        },
        "sparse_k6": sparse,
        "sparse_k12_0db": heavy,
        "online": online,
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
