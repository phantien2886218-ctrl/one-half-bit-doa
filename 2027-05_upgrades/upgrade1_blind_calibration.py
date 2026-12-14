"""Upgrade 1: Blind per-sensor calibration, asymmetric 1.5-bit recovery, and CRB.

Directly addresses the channel variance/gain mismatch bottleneck exposed in
Lu, Liu, and Alomainy, IEEE TSP 2025, Section V-F (Fig. 9):
1. Empirical vs. closed-form CRB for blind std sigma_hat = Lambda / kappa_hat,
   and plug-in asymmetric correlation variance under unequal (u_j, u_k).
2. Flattening TSP 2025 Fig. 9 variance mismatch via blind per-sensor zero-rate
   calibration + asymmetric inversion (500 Monte Carlo trials).
3. Blind recovery under heterogeneous channel gains g_q = exp(eps_q) with a
   fixed comparator voltage Lambda.

Run from repository root:
    python 2027-05_upgrades/upgrade1_blind_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401

import json
import math
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arrays import rmse, simulate_snapshots
from february_threshold import component_std, quantize_per_sensor
from quantizer import (
    asymptotic_var_asymmetric_rho,
    crb_threshold_and_std,
    estimate_normalized_threshold,
    invert_asymmetric,
    quantize_complex,
    quantize_real,
    recover_blind_asymmetric,
    recover_closed_form,
)
from ula_baseline import ULAMusic, sample_covariance, summarize, uniform_angles

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "results" / "upgrade1_blind_calibration.json"

TARGET = 0.4
N_TRIALS = 500


def run_crb_verification(rng: np.random.Generator) -> dict:
    """Verify blind std CRB and asymmetric plug-in correlation asymptotic variance."""
    sigma_true = 1.8
    kappa_grid = (0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.2)
    sigma_rows = []
    for n_snap in (200, 1000):
        for kappa in kappa_grid:
            lam = kappa * sigma_true
            sigma_hats = []
            for _ in range(N_TRIALS):
                # 1 complex sensor -> 2*n_snap i.i.d. real Gaussian samples
                x = (sigma_true) * (
                    rng.standard_normal(n_snap) + 1j * rng.standard_normal(n_snap)
                )
                y = quantize_complex(x, lam)
                k_hat = max(estimate_normalized_threshold(y), 1e-3)
                sigma_hats.append(lam / k_hat)
            arr = np.asarray(sigma_hats, dtype=float)
            crb = crb_threshold_and_std(kappa, sigma_true, n_snap)
            sigma_rows.append(
                {
                    "n_snapshots": n_snap,
                    "kappa": kappa,
                    "sigma_true": sigma_true,
                    "mean_sigma_hat": float(np.mean(arr)),
                    "emp_std_sigma": float(np.std(arr)),
                    "crb_std_sigma": crb["std_sigma"],
                    "emp_rel_std": float(np.std(arr) / sigma_true),
                    "crb_rel_std": crb["rel_std_sigma"],
                }
            )
            print(
                f"CRB P={n_snap} kappa={kappa:.2f}  emp_rel={sigma_rows[-1]['emp_rel_std']:.4f}  "
                f"crb_rel={crb['rel_std_sigma']:.4f}",
                flush=True,
            )

    # Asymmetric plug-in correlation variance check: (u_j=0.3, u_k=0.7), P=1000
    u_j, u_k = 0.3, 0.7
    n_snap_corr = 1000
    corr_rows = []
    for rho_true in (0.2, 0.5, 0.8):
        rho_known = []
        rho_plugin = []
        for _ in range(N_TRIALS):
            z1 = rng.standard_normal((2, n_snap_corr))
            z2 = rng.standard_normal((2, n_snap_corr))
            x_j = z1
            x_k = rho_true * z1 + math.sqrt(1.0 - rho_true * rho_true) * z2
            y_j = quantize_real(x_j, u_j)
            y_k = quantize_real(x_k, u_k)
            s_hat = float(np.mean(y_j * y_k))
            p0_j = float(np.mean(np.abs(y_j) <= 1e-12))
            p0_k = float(np.mean(np.abs(y_k) <= 1e-12))
            from quantizer import normalized_u_from_zero_rate

            uj_hat = max(normalized_u_from_zero_rate(p0_j), 1e-3)
            uk_hat = max(normalized_u_from_zero_rate(p0_k), 1e-3)
            rho_known.append(float(invert_asymmetric(s_hat, u_j, u_k)))
            rho_plugin.append(float(invert_asymmetric(s_hat, uj_hat, uk_hat)))
        asym = asymptotic_var_asymmetric_rho(rho_true, u_j, u_k, n_snap_corr)
        corr_rows.append(
            {
                "rho_true": rho_true,
                "u_j": u_j,
                "u_k": u_k,
                "n_snapshots": n_snap_corr,
                "emp_std_known_u": float(np.std(rho_known)),
                "theory_std_known_u": asym["std_known_u"],
                "emp_std_plugin": float(np.std(rho_plugin)),
                "theory_std_plugin": asym["std_plug_in"],
            }
        )
        print(
            f"Asym rho={rho_true:.1f}  emp_known={corr_rows[-1]['emp_std_known_u']:.4f} "
            f"(th {asym['std_known_u']:.4f})  emp_plugin={corr_rows[-1]['emp_std_plugin']:.4f} "
            f"(th {asym['std_plug_in']:.4f})",
            flush=True,
        )
    return {"sigma_crb": sigma_rows, "asymmetric_rho_var": corr_rows}


def run_tsp_fig9_fixed(rng: np.random.Generator) -> list[dict]:
    """TSP 2025 Section V-F (Fig. 9): fix Recon collapse via blind per-sensor calibration."""
    n_sensors = 10
    n_sources = 5
    n_snapshots = 200
    snr_db = 0.0
    angles = uniform_angles(n_sources)
    music = ULAMusic(n_sensors, n_sources)
    sigma_true = component_std(n_sources, snr_db)
    rows = []

    for se in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
        buckets = {
            k: []
            for k in (
                "unquantized",
                "direct_1bit",
                "direct_1p5",
                "tsp_recon_scaled",
                "blind_asym_corr",
                "blind_asym_scaled",
            )
        }
        power_rel_rmse = []
        for _ in range(N_TRIALS):
            snapshots = simulate_snapshots(
                np.arange(n_sensors), angles, snr_db, n_snapshots, rng
            )
            eps = np.clip(rng.normal(0.0, se, size=n_sensors), -0.75, None)
            alpha = TARGET * sigma_true * (1.0 + eps)
            quantized_1p5 = quantize_per_sensor(snapshots, alpha)
            cov_1p5 = sample_covariance(quantized_1p5)
            cov_1bit = sample_covariance(quantize_complex(snapshots, 0.0))

            buckets["unquantized"].append(
                rmse(music.estimate(sample_covariance(snapshots)), angles)
            )
            buckets["direct_1bit"].append(rmse(music.estimate(cov_1bit), angles))
            buckets["direct_1p5"].append(rmse(music.estimate(cov_1p5), angles))

            # TSP baseline: invert assuming nominal kappa=0.4 and scale by noisy (1+eps)
            nom_corr = recover_closed_form(cov_1p5, TARGET)
            d_noisy = np.diag(1.0 + eps)
            buckets["tsp_recon_scaled"].append(
                rmse(music.estimate(d_noisy @ nom_corr @ d_noisy), angles)
            )

            # Proposed Upgrade 1: blind per-sensor kappa_q, sigma_q = alpha_q / kappa_q, asymmetric g
            blind = recover_blind_asymmetric(quantized_1p5, alpha, psd=False)
            buckets["blind_asym_corr"].append(
                rmse(music.estimate(blind["corr_matrix"]), angles)
            )
            buckets["blind_asym_scaled"].append(
                rmse(music.estimate(blind["cov_matrix"]), angles)
            )
            power_rel_rmse.append(
                float(np.sqrt(np.mean(((blind["sigmas"] - sigma_true) / sigma_true) ** 2)))
            )

        row = {"sigma_epsilon": se, "blind_std_rel_rmse": float(np.mean(power_rel_rmse))}
        for key, vals in buckets.items():
            row[key] = summarize(vals)
        rows.append(row)
        print(
            f"Fig9 se={se:.2f}  direct15={row['direct_1p5']['rmse_deg']:.3f}  "
            f"tsp_scaled={row['tsp_recon_scaled']['rmse_deg']:.3f}  "
            f"blind_corr={row['blind_asym_corr']['rmse_deg']:.3f}  "
            f"blind_scaled={row['blind_asym_scaled']['rmse_deg']:.3f}  "
            f"std_err={row['blind_std_rel_rmse']:.3f}",
            flush=True,
        )
    return rows


def run_heterogeneous_gains(rng: np.random.Generator) -> list[dict]:
    """Fixed comparator voltage Lambda under unknown heterogeneous sensor gains."""
    n_sensors = 10
    n_sources = 5
    n_snapshots = 200
    snr_db = 5.0
    angles = uniform_angles(n_sources)
    music = ULAMusic(n_sensors, n_sources)
    sigma0 = component_std(n_sources, snr_db)
    lam_fixed = TARGET * sigma0
    rows = []

    for se in (0.0, 0.10, 0.20, 0.30, 0.40):
        buckets = {
            k: []
            for k in (
                "unquantized_raw",
                "unquantized_norm",
                "direct_1bit",
                "direct_1p5",
                "nominal_recon_1p5",
                "blind_asym_corr",
            )
        }
        gain_rel_rmse = []
        for _ in range(N_TRIALS):
            snapshots = simulate_snapshots(
                np.arange(n_sensors), angles, snr_db, n_snapshots, rng
            )
            gains = np.exp(rng.normal(0.0, se, size=n_sensors))
            x_gained = gains[:, None] * snapshots
            true_sigmas = gains * sigma0

            cov_unq = sample_covariance(x_gained)
            d_inv = np.diag(1.0 / np.sqrt(np.maximum(np.real(np.diag(cov_unq)), 1e-12)))
            cov_unq_norm = d_inv @ cov_unq @ d_inv

            q_1bit = quantize_complex(x_gained, 0.0)
            q_1p5 = quantize_complex(x_gained, lam_fixed)
            cov_1bit = sample_covariance(q_1bit)
            cov_1p5 = sample_covariance(q_1p5)

            buckets["unquantized_raw"].append(rmse(music.estimate(cov_unq), angles))
            buckets["unquantized_norm"].append(rmse(music.estimate(cov_unq_norm), angles))
            buckets["direct_1bit"].append(rmse(music.estimate(cov_1bit), angles))
            buckets["direct_1p5"].append(rmse(music.estimate(cov_1p5), angles))
            buckets["nominal_recon_1p5"].append(
                rmse(music.estimate(recover_closed_form(cov_1p5, TARGET)), angles)
            )

            blind = recover_blind_asymmetric(q_1p5, lam_fixed, psd=False)
            buckets["blind_asym_corr"].append(
                rmse(music.estimate(blind["corr_matrix"]), angles)
            )
            gain_rel_rmse.append(
                float(np.sqrt(np.mean(((blind["sigmas"] - true_sigmas) / true_sigmas) ** 2)))
            )

        row = {"sigma_gain": se, "blind_gain_rel_rmse": float(np.mean(gain_rel_rmse))}
        for key, vals in buckets.items():
            row[key] = summarize(vals)
        rows.append(row)
        print(
            f"Gains se={se:.2f}  unq_raw={row['unquantized_raw']['rmse_deg']:.3f}  "
            f"direct15={row['direct_1p5']['rmse_deg']:.3f}  "
            f"nom_rec={row['nominal_recon_1p5']['rmse_deg']:.3f}  "
            f"blind_asym={row['blind_asym_corr']['rmse_deg']:.3f}  "
            f"gain_err={row['blind_gain_rel_rmse']:.3f}",
            flush=True,
        )
    return rows


def plot_crb(crb_data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    for n_snap, color, marker in ((200, "#d95f02", "o"), (1000, "#1b9e77", "s")):
        sub = [r for r in crb_data["sigma_crb"] if r["n_snapshots"] == n_snap]
        k = [r["kappa"] for r in sub]
        axes[0].plot(
            k,
            [r["crb_rel_std"] for r in sub],
            color=color,
            linestyle="-",
            linewidth=1.5,
            label=rf"CRB ($P={n_snap}$)",
        )
        axes[0].plot(
            k,
            [r["emp_rel_std"] for r in sub],
            color=color,
            linestyle="none",
            marker=marker,
            markerfacecolor="white",
            markersize=5.5,
            label=rf"Empirical ($P={n_snap}$)",
        )
    axes[0].axvline(TARGET, color="0.4", linestyle=":", linewidth=1.0)
    axes[0].set_xlabel(r"Normalized threshold $\kappa$")
    axes[0].set_ylabel(r"Relative std $\mathrm{Std}(\hat\sigma)/\sigma$")
    axes[0].set_title(r"Blind power estimator $\hat\sigma = \Lambda/\hat\kappa$ vs. CRB")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=7.5)

    corr = crb_data["asymmetric_rho_var"]
    rhos = [r["rho_true"] for r in corr]
    axes[1].plot(
        rhos,
        [r["theory_std_known_u"] for r in corr],
        "k-",
        linewidth=1.4,
        label=r"Theory, known $(u_j,u_k)$",
    )
    axes[1].plot(
        rhos,
        [r["emp_std_known_u"] for r in corr],
        "ko",
        markerfacecolor="white",
        markersize=5.5,
        label=r"Empirical, known $(u_j,u_k)$",
    )
    axes[1].plot(
        rhos,
        [r["theory_std_plugin"] for r in corr],
        color="#d95f02",
        linestyle="--",
        linewidth=1.4,
        label=r"Theory, plug-in $(\hat u_j,\hat u_k)$",
    )
    axes[1].plot(
        rhos,
        [r["emp_std_plugin"] for r in corr],
        color="#d95f02",
        linestyle="none",
        marker="s",
        markerfacecolor="white",
        markersize=5.5,
        label=r"Empirical, plug-in $(\hat u_j,\hat u_k)$",
    )
    axes[1].set_xlabel(r"True correlation $\rho$")
    axes[1].set_ylabel(r"Std of correlation estimate $\hat\rho$")
    axes[1].set_title(r"Asymmetric map $(u_j=0.3,\,u_k=0.7,\,P=1000)$")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5)

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_blind_power_crb.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_tsp_fig9_fixed(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    se = [r["sigma_epsilon"] for r in rows]
    styles = (
        ("direct_1bit", "Direct 1-bit", "#7570b3", ":", "v", "white"),
        ("tsp_recon_scaled", r"TSP 2025 Recon ($\hat D_x \bar R_x \hat D_x$)", "#d95f02", "-", "s", "#d95f02"),
        ("direct_1p5", "Direct 1.5-bit", "#222222", "--", "o", "white"),
        ("blind_asym_corr", r"Proposed Blind Asym. ($\hat{\bar R}_x$)", "#1b9e77", "-", "D", "#1b9e77"),
        ("blind_asym_scaled", r"Proposed Blind Asym. ($\hat D_x^{\mathrm{blind}} \hat{\bar R}_x \hat D_x^{\mathrm{blind}}$)", "#e7298a", "--", "^", "white"),
    )
    for key, label, color, ls, marker, face in styles:
        ax.plot(
            se,
            [r[key]["rmse_deg"] for r in rows],
            color=color,
            linestyle=ls,
            marker=marker,
            markerfacecolor=face,
            markeredgecolor=color,
            markersize=5.5,
            linewidth=1.5,
            label=label,
        )
    ax.set_xlabel(r"Threshold calibration error std $\sigma_\varepsilon$")
    ax.set_ylabel("DOA RMSE (degrees)")
    ax.set_title(r"TSP 2025 Fig. 9 scenario ($M=10$, $K=5$, $P=200$, $0\,$dB, 500 trials)")
    ax.set_ylim(0.0, 0.72)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_tsp_fig9_fixed.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_heterogeneous_gains(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
    se = [r["sigma_gain"] for r in rows]
    styles = (
        ("unquantized_norm", "Unquantized (true-normalized)", "#222222", "-", "o", "#222222"),
        ("unquantized_raw", "Unquantized (unnormalized)", "#666666", ":", "x", "#666666"),
        ("direct_1bit", "Direct 1-bit", "#7570b3", "-.", "v", "white"),
        ("direct_1p5", "Direct 1.5-bit", "#d95f02", "--", "s", "white"),
        ("nominal_recon_1p5", r"Nominal Recon ($\kappa=0.4$)", "#e7298a", ":", "^", "white"),
        ("blind_asym_corr", "Proposed Blind Asym. 1.5-bit", "#1b9e77", "-", "D", "#1b9e77"),
    )
    for key, label, color, ls, marker, face in styles:
        axes[0].plot(
            se,
            [r[key]["rmse_deg"] for r in rows],
            color=color,
            linestyle=ls,
            marker=marker,
            markerfacecolor=face,
            markeredgecolor=color,
            markersize=5.2,
            linewidth=1.4,
            label=label,
        )
    axes[0].set_xlabel(r"Log-gain mismatch std $\sigma_g$")
    axes[0].set_ylabel("DOA RMSE (degrees)")
    axes[0].set_title(r"DOA under unknown channel gains ($\Lambda=0.4\sigma_0$, 5 dB)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.3, loc="upper left")

    axes[1].plot(
        se,
        [100.0 * r["blind_gain_rel_rmse"] for r in rows],
        color="#1b9e77",
        marker="D",
        linewidth=1.5,
        label=r"Blind $\hat\sigma_q = \Lambda/\hat\kappa_q$ rel. RMSE (%)",
    )
    axes[1].set_xlabel(r"Log-gain mismatch std $\sigma_g$")
    axes[1].set_ylabel("Relative gain recovery RMSE (%)")
    axes[1].set_title("Blind per-sensor std/gain recovery from zero rates")
    axes[1].set_ylim(0.0, 12.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG / "fig_heterogeneous_gains.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(20270501)
    crb = run_crb_verification(rng)
    fig9 = run_tsp_fig9_fixed(rng)
    gains = run_heterogeneous_gains(rng)
    plot_crb(crb)
    plot_tsp_fig9_fixed(fig9)
    plot_heterogeneous_gains(gains)
    payload = {
        "n_trials": N_TRIALS,
        "seed": 20270501,
        "crb_verification": crb,
        "tsp_fig9_fixed": fig9,
        "heterogeneous_gains": gains,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
