"""Zero-rate threshold update when the sensor power is unknown and changing.

February 2027 step.  The fraction of exact zeros estimates the current
normalized threshold.  The next block's comparator is moved toward kappa = 0.4.
Earlier blocks are not requantized.  The journal's noisy-variance trial is run
only as a reference: it still sets the voltage from a perturbed sigma.

Run from this directory:

    python february_threshold.py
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

from arrays import rmse, simulate_snapshots
from quantizer import (
    estimate_normalized_threshold,
    quantize_complex,
    quantize_real,
    recover_closed_form,
)
from ula_baseline import (
    ULAMusic,
    component_threshold,
    sample_covariance,
    summarize,
    uniform_angles,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "february_threshold.json"
TARGET = 0.4
N_SENSORS = 10
BLOCK = 200
N_TRIALS = 500
# Two blocks at each power, so the update can be seen to settle after a jump.
SNR_SCHEDULE = (-10.0, -10.0, 0.0, 0.0, 10.0, 10.0)
N_SOURCES = 6


def component_std(n_sources: int, snr_db: float) -> float:
    return component_threshold(n_sources, snr_db, 1.0)


def next_voltage(alpha: float, kappa_hat: float, target: float = TARGET) -> float:
    """One causal step.  The factor is capped so a bad zero count cannot run away."""
    factor = target / max(float(kappa_hat), 1e-3)
    factor = float(np.clip(factor, 0.2, 5.0))
    return float(np.clip(alpha * factor, 1e-4, 80.0))


def quantize_per_sensor(snapshots: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """1.5-bit quantization with a separate comparator voltage on each sensor."""
    level = np.asarray(alpha, dtype=float)[:, None]
    real = quantize_real(np.real(snapshots), level)
    imag = quantize_real(np.imag(snapshots), level)
    return (real + 1j * imag) / np.sqrt(2.0)


def zero_rate_check(rng: np.random.Generator) -> list[dict]:
    """Known power, fixed kappa.  The zero rate should read that kappa back."""
    angles = uniform_angles(N_SOURCES)
    rows = []
    for kappa in (0.2, 0.4, 0.6, 0.8):
        alpha = component_threshold(N_SOURCES, 0.0, kappa)
        estimates = []
        for _ in range(N_TRIALS):
            snapshots = simulate_snapshots(
                np.arange(N_SENSORS), angles, 0.0, BLOCK, rng
            )
            estimates.append(
                estimate_normalized_threshold(quantize_complex(snapshots, alpha))
            )
        values = np.asarray(estimates)
        rows.append(
            {
                "kappa": kappa,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
        )
        print(f"zero rate kappa={kappa:.1f}  mean={rows[-1]['mean']:.3f}  std={rows[-1]['std']:.3f}", flush=True)
    return rows


def run_blocks(rng: np.random.Generator) -> dict:
    angles = uniform_angles(N_SOURCES)
    music = ULAMusic(N_SENSORS, N_SOURCES)
    n_blocks = len(SNR_SCHEDULE)
    true_kappa = np.zeros((N_TRIALS, n_blocks))
    hat_kappa = np.zeros((N_TRIALS, n_blocks))
    voltage = np.zeros((N_TRIALS, n_blocks))
    frozen_kappa = np.zeros((N_TRIALS, n_blocks))
    err_track = np.zeros((N_TRIALS, n_blocks))
    err_frozen = np.zeros((N_TRIALS, n_blocks))
    err_known = np.zeros((N_TRIALS, n_blocks))
    # The node does not know the power.  The first voltage is the 0 dB, kappa=0.4 setting.
    alpha0 = component_threshold(N_SOURCES, 0.0, TARGET)
    for trial in range(N_TRIALS):
        alpha = alpha0
        for index, snr in enumerate(SNR_SCHEDULE):
            snapshots = simulate_snapshots(
                np.arange(N_SENSORS), angles, snr, BLOCK, rng
            )
            sigma = component_std(N_SOURCES, snr)
            quantized = quantize_complex(snapshots, alpha)
            hat = estimate_normalized_threshold(quantized)
            true_kappa[trial, index] = alpha / sigma
            hat_kappa[trial, index] = hat
            voltage[trial, index] = alpha
            err_track[trial, index] = rmse(music.estimate(sample_covariance(quantized)), angles)
            frozen = quantize_complex(snapshots, alpha0)
            frozen_kappa[trial, index] = alpha0 / sigma
            err_frozen[trial, index] = rmse(
                music.estimate(sample_covariance(frozen)), angles
            )
            known_alpha = TARGET * sigma
            known = quantize_complex(snapshots, known_alpha)
            err_known[trial, index] = rmse(music.estimate(sample_covariance(known)), angles)
            alpha = next_voltage(alpha, hat, TARGET)
        if trial == 0 or (trial + 1) % 25 == 0:
            print(f"tracking trial {trial + 1}", flush=True)
    blocks = []
    for index, snr in enumerate(SNR_SCHEDULE):
        blocks.append(
            {
                "block": index + 1,
                "snr_db": snr,
                "true_kappa_mean": float(np.mean(true_kappa[:, index])),
                "true_kappa_std": float(np.std(true_kappa[:, index])),
                "hat_kappa_mean": float(np.mean(hat_kappa[:, index])),
                "hat_kappa_std": float(np.std(hat_kappa[:, index])),
                "voltage_mean": float(np.mean(voltage[:, index])),
                "frozen_kappa": float(np.mean(frozen_kappa[:, index])),
                "tracking": summarize(err_track[:, index].tolist()),
                "frozen": summarize(err_frozen[:, index].tolist()),
                "known_variance": summarize(err_known[:, index].tolist()),
            }
        )
        print(
            f"block {index + 1} SNR={snr:g}  "
            f"kappa {blocks[-1]['true_kappa_mean']:.3f}  "
            f"hat {blocks[-1]['hat_kappa_mean']:.3f}  "
            f"rmse track {blocks[-1]['tracking']['rmse_deg']:.3f}  "
            f"frozen {blocks[-1]['frozen']['rmse_deg']:.3f}  "
            f"known {blocks[-1]['known_variance']['rmse_deg']:.3f}",
            flush=True,
        )
    return {"alpha0": alpha0, "blocks": blocks}


def journal_reference(rng: np.random.Generator) -> list[dict]:
    """Section V-F: each sensor uses sigma_hat = (1+eps) sigma, eps ~ N(0, se^2)."""
    n_sources = 5
    angles = uniform_angles(n_sources)
    music = ULAMusic(N_SENSORS, n_sources)
    sigma = component_std(n_sources, 0.0)
    rows = []
    for se in (0.0, 0.05, 0.10, 0.15, 0.20):
        direct_err = []
        recon_err = []
        recon_scaled_err = []
        for _ in range(N_TRIALS):
            snapshots = simulate_snapshots(
                np.arange(N_SENSORS), angles, 0.0, BLOCK, rng
            )
            eps = rng.normal(0.0, se, size=N_SENSORS)
            eps = np.clip(eps, -0.8, None)
            alpha = TARGET * sigma * (1.0 + eps)
            quantized = quantize_per_sensor(snapshots, alpha)
            cov = sample_covariance(quantized)
            direct_err.append(rmse(music.estimate(cov), angles))
            # The receiver still inverts at the designed kappa, not at the true one.
            recovered = recover_closed_form(cov, TARGET)
            recon_err.append(rmse(music.estimate(recovered), angles))
            # TSP 2025 eq. (32): full covariance estimate D_hat @ R_bar @ D_hat using noisy stds.
            d_hat = np.diag(1.0 + eps)
            recon_scaled = d_hat @ recovered @ d_hat
            recon_scaled_err.append(rmse(music.estimate(recon_scaled), angles))
        rows.append(
            {
                "sigma_epsilon": se,
                "direct": summarize(direct_err),
                "recon": summarize(recon_err),
                "recon_scaled": summarize(recon_scaled_err),
            }
        )
        print(
            f"reference se={se:.2f}  direct {rows[-1]['direct']['rmse_deg']:.3f}  "
            f"recon {rows[-1]['recon']['rmse_deg']:.3f}  "
            f"recon_scaled {rows[-1]['recon_scaled']['rmse_deg']:.3f}",
            flush=True,
        )
    return rows


def plot_zero_rate(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    kappa = [row["kappa"] for row in rows]
    mean = [row["mean"] for row in rows]
    std = [row["std"] for row in rows]
    ax.errorbar(
        kappa,
        mean,
        yerr=std,
        fmt="o",
        color="#1b9e77",
        markersize=6,
        capsize=3,
        label="zero-rate estimate",
    )
    ax.plot([0.15, 0.85], [0.15, 0.85], color="black", linestyle="--", linewidth=1.1, label="exact")
    ax.set_xlabel(r"True normalized threshold $\kappa$")
    ax.set_ylabel(r"Estimate from the zero rate")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, handlelength=3.0)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "zero_rate.png", dpi=140)
    plt.close(fig)


def plot_tracking(result: dict) -> None:
    blocks = result["blocks"]
    x = np.arange(1, len(blocks) + 1)
    labels = [f"{int(row['snr_db'])}" for row in blocks]
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 6.4), sharex=True)
    axes[0].axhline(TARGET, color="0.4", linestyle=":", linewidth=1.1, label=r"target $\kappa=0.4$")
    axes[0].plot(
        x,
        [row["frozen_kappa"] for row in blocks],
        color="#7570b3",
        linestyle="--",
        marker="^",
        linewidth=1.4,
        label="frozen voltage, true $\\kappa$",
    )
    axes[0].plot(
        x,
        [row["true_kappa_mean"] for row in blocks],
        color="#222222",
        linestyle="-",
        marker="o",
        linewidth=1.4,
        label="updated voltage, true $\\kappa$",
    )
    axes[0].errorbar(
        x,
        [row["hat_kappa_mean"] for row in blocks],
        yerr=[row["hat_kappa_std"] for row in blocks],
        fmt="s",
        color="#d95f02",
        markerfacecolor="white",
        markeredgecolor="#d95f02",
        linestyle="none",
        capsize=3,
        label="zero-rate $\\hat\\kappa$",
    )
    axes[0].set_ylabel(r"Normalized threshold")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, handlelength=3.2, loc="upper right")

    axes[1].plot(
        x,
        [row["known_variance"]["rmse_deg"] for row in blocks],
        color="#222222",
        marker="o",
        linestyle="-",
        linewidth=1.4,
        label="known variance",
    )
    axes[1].plot(
        x,
        [row["tracking"]["rmse_deg"] for row in blocks],
        color="#d95f02",
        marker="s",
        markerfacecolor="white",
        markeredgecolor="#d95f02",
        linestyle="--",
        linewidth=1.4,
        label="zero-rate update",
    )
    axes[1].plot(
        x,
        [row["frozen"]["rmse_deg"] for row in blocks],
        color="#7570b3",
        marker="^",
        linestyle=":",
        linewidth=1.4,
        label="frozen voltage",
    )
    axes[1].set_ylabel("Direct 1.5-bit RMSE (degrees)")
    axes[1].set_xlabel("Block (label is the block SNR in dB)")
    axes[1].set_xticks(x, labels)
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8, handlelength=3.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "tracking.png", dpi=140)
    plt.close(fig)


def plot_reference(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    se = [row["sigma_epsilon"] for row in rows]
    ax.plot(
        se,
        [row["direct"]["rmse_deg"] for row in rows],
        color="#222222",
        marker="o",
        linestyle="-",
        linewidth=1.4,
        label="Direct",
    )
    ax.plot(
        se,
        [row["recon"]["rmse_deg"] for row in rows],
        color="#d95f02",
        marker="s",
        markerfacecolor="white",
        markeredgecolor="#d95f02",
        linestyle="--",
        linewidth=1.4,
        label="Recon (normalized)",
    )
    ax.plot(
        se,
        [row["recon_scaled"]["rmse_deg"] for row in rows],
        color="#1b9e77",
        marker="^",
        linestyle=":",
        linewidth=1.4,
        label=r"Recon ($\hat{D}_x \bar{R}_x \hat{D}_x$)",
    )
    ax.set_xlabel(r"Std. of the relative variance error $\sigma_\varepsilon$")
    ax.set_ylabel("RMSE (degrees)")
    ax.set_ylim(0.0, 0.5)
    ax.set_title("Journal reference only: noisy variance")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, handlelength=3.2)
    fig.tight_layout()
    fig.savefig(FIG / "journal_reference.png", dpi=140)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(2027)
    checked = zero_rate_check(rng)
    tracked = run_blocks(rng)
    reference = journal_reference(rng)
    plot_zero_rate(checked)
    plot_tracking(tracked)
    plot_reference(reference)
    payload = {
        "target_kappa": TARGET,
        "first_voltage": "Lambda for kappa=0.4 at 0 dB, not the true power",
        "snr_schedule_db": list(SNR_SCHEDULE),
        "block_snapshots": BLOCK,
        "n_trials": N_TRIALS,
        "zero_rate": checked,
        "tracking": tracked,
        "journal_reference": reference,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
