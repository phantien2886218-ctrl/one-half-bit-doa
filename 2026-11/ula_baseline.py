"""Uniform-array baseline at kappa = 0.4.

November step of the dissertation: the array model, 1-bit quantization and
1.5-bit quantization, checked against Lu, Liu and Alomainy, IEEE Trans.
Signal Process., 2025, Section V.

The normalized threshold is kappa = Lambda / sigma, where sigma is the
standard deviation of the real or imaginary part being quantized and Lambda
is set from the known sensor power.  Reconstruction inverts the bivariate
normal map, which is the same Gaussian integral as the journal's Hermite
series.  Direct MUSIC uses the quantized sample covariance with no inversion.

Run from this directory:

    python ula_baseline.py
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

from arrays import rmse, select_music_peaks, sensor_power, simulate_snapshots
from quantizer import (
    g_exact,
    hermite_correlation,
    norm_cdf,
    quantize_complex,
    recover_closed_form,
)

warnings.filterwarnings("ignore", message="divide by zero encountered in matmul")
warnings.filterwarnings("ignore", message="overflow encountered in matmul")
warnings.filterwarnings("ignore", message="invalid value encountered in matmul")

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RESULTS = HERE / "results"
KAPPA = 0.4
# Section V-D quotes these two direct-MUSIC figures at kappa = 0.4, SNR = 10 dB.
PAPER_DIRECT_RMSE = {
    "k2_snr10": {"one_bit": 0.1512, "one_half": 0.0642},
    "k6_snr10": {"one_bit": 0.2696, "one_half": 0.1709},
}


def uniform_angles(n_sources: int) -> np.ndarray:
    """Endpoints included, as in Section V-D for sources in [-60, 60]."""
    if n_sources == 1:
        return np.array([0.0])
    return -60.0 + np.arange(n_sources) * (120.0 / (n_sources - 1))


def component_threshold(n_sources: int, snr_db: float, kappa: float) -> float:
    """Lambda = kappa * sigma, sigma = std of one real or imaginary part."""
    total_power = sensor_power(n_sources, snr_db)[2]
    return kappa * np.sqrt(total_power / 2.0)


def sample_covariance(snapshots: np.ndarray) -> np.ndarray:
    cov = snapshots @ snapshots.conj().T / snapshots.shape[1]
    return 0.5 * (cov + cov.conj().T)


class ULAMusic:
    """Spectral MUSIC on a half-wavelength uniform linear array."""

    def __init__(self, n_sensors: int, n_sources: int, step_deg: float = 0.1) -> None:
        self.n_sensors = n_sensors
        self.n_sources = n_sources
        self.grid = np.linspace(-90.0, 90.0, int(round(180.0 / step_deg)) + 1)
        position = np.arange(n_sensors, dtype=float)[:, None]
        angle = np.deg2rad(self.grid)[None, :]
        self.manifold = np.exp(-1j * np.pi * position * np.sin(angle))

    def estimate(self, cov: np.ndarray) -> np.ndarray:
        cov = 0.5 * (cov + cov.conj().T)
        _, vectors = np.linalg.eigh(cov)
        noise = vectors[:, : self.n_sensors - self.n_sources]
        projected = noise.conj().T @ self.manifold
        spectrum = 1.0 / np.maximum(np.sum(np.abs(projected) ** 2, axis=0), 1e-15)
        return select_music_peaks(spectrum, self.grid, self.n_sources, parabolic=True)


def summarize(errors: list[float]) -> dict[str, float]:
    values = np.asarray(errors, dtype=float)
    return {
        "rmse_deg": float(np.sqrt(np.mean(values**2))),
        "median_deg": float(np.median(values)),
        "failure_rate_gt5": float(np.mean(values > 5.0)),
        "n_trials": int(values.size),
    }


def one_configuration(
    n_sensors: int,
    angles: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    n_trials: int,
    rng: np.random.Generator,
    kappa: float = KAPPA,
) -> dict[str, dict[str, float]]:
    music = ULAMusic(n_sensors, len(angles))
    positions = np.arange(n_sensors)
    alpha = component_threshold(len(angles), snr_db, kappa)
    buckets = {name: [] for name in ("unquantized", "direct_1bit", "recon_1bit", "direct_1p5", "recon_1p5")}
    for _ in range(n_trials):
        snapshots = simulate_snapshots(positions, angles, snr_db, n_snapshots, rng)
        unquantized = sample_covariance(snapshots)
        one_bit = sample_covariance(quantize_complex(snapshots, 0.0))
        one_half = sample_covariance(quantize_complex(snapshots, alpha))
        buckets["unquantized"].append(rmse(music.estimate(unquantized), angles))
        buckets["direct_1bit"].append(rmse(music.estimate(one_bit), angles))
        buckets["recon_1bit"].append(rmse(music.estimate(recover_closed_form(one_bit, 0.0)), angles))
        buckets["direct_1p5"].append(rmse(music.estimate(one_half), angles))
        buckets["recon_1p5"].append(
            rmse(music.estimate(recover_closed_form(one_half, kappa)), angles)
        )
    return {name: summarize(values) for name, values in buckets.items()}


def map_check(kappa: float = KAPPA) -> dict:
    """Journal series at the order used in the paper, against the bivariate map."""
    rho = np.linspace(-0.9, 0.9, 19)
    hermite = hermite_correlation(rho, kappa, order=10)
    exact = g_exact(rho, kappa)
    arcsine = (2.0 / np.pi) * np.arcsin(rho)
    zero = g_exact(rho, 0.0)
    return {
        "kappa": kappa,
        "hermite_order": 10,
        "max_abs_error_abs_rho_le_0.9": float(np.max(np.abs(hermite - exact))),
        "arcsine_max_abs_error": float(np.max(np.abs(arcsine - zero))),
        "dead_zone_probability": float(norm_cdf(kappa) - norm_cdf(-kappa)),
    }


def plot_snr(curve: list[dict], path: Path) -> None:
    # Solid reconstruction is drawn first. Dashed direct estimates go on top,
    # with an open marker, so the two can still be told apart when they overlap.
    styles = [
        ("unquantized", "Unquantized", "#222222", "-", "o", "#222222"),
        ("recon_1bit", "Recon 1-bit", "#d95f02", "-", "s", "#d95f02"),
        ("direct_1bit", "Direct 1-bit", "#d95f02", "--", "o", "white"),
        ("recon_1p5", "Recon 1.5-bit", "#1b9e77", "-", "s", "#1b9e77"),
        ("direct_1p5", "Direct 1.5-bit", "#1b9e77", "--", "o", "white"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    snr = [row["snr_db"] for row in curve]
    for key, label, color, linestyle, marker, face in styles:
        ax.plot(
            snr,
            [row["methods"][key]["rmse_deg"] for row in curve],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markerfacecolor=face,
            markeredgecolor=color,
            markersize=5.5,
            linewidth=1.4,
            label=label,
        )
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("RMSE (degrees)")
    ax.set_title(r"12-element ULA, 6 sources, 200 snapshots, $\kappa=0.4$")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, handlelength=3.2, handleheight=1.2, borderpad=0.6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(2025)
    check = map_check()
    anchors = []
    anchor_specs = [
        ("k2_snr-10", 10, np.array([-10.0, 3.5]), -10.0),
        ("k2_snr10", 10, np.array([-10.0, 3.5]), 10.0),
        ("k6_snr-10", 10, uniform_angles(6), -10.0),
        ("k6_snr10", 10, uniform_angles(6), 10.0),
    ]
    for name, n_sensors, angles, snr in anchor_specs:
        print(f"anchor {name}", flush=True)
        methods = one_configuration(
            n_sensors, angles, snr, n_snapshots=200, n_trials=200, rng=rng
        )
        row = {
            "name": name,
            "n_sensors": n_sensors,
            "n_sources": int(angles.size),
            "angles_deg": angles.tolist(),
            "snr_db": snr,
            "n_snapshots": 200,
            "kappa": KAPPA,
            "methods": methods,
        }
        if name in PAPER_DIRECT_RMSE:
            row["paper_direct_rmse_deg"] = PAPER_DIRECT_RMSE[name]
        anchors.append(row)
        direct = methods["direct_1p5"]["rmse_deg"]
        recon = methods["recon_1p5"]["rmse_deg"]
        one_bit = methods["direct_1bit"]["rmse_deg"]
        print(
            f"  direct 1.5-bit {direct:.4f}  recon {recon:.4f}  direct 1-bit {one_bit:.4f}",
            flush=True,
        )

    curve = []
    angles = uniform_angles(6)
    for snr in (-10, -5, 0, 5, 10, 15, 20):
        print(f"snr curve {snr}", flush=True)
        methods = one_configuration(12, angles, float(snr), 200, n_trials=100, rng=rng)
        curve.append({"snr_db": snr, "methods": methods})
        print(
            f"  direct 1.5-bit {methods['direct_1p5']['rmse_deg']:.4f}  "
            f"recon {methods['recon_1p5']['rmse_deg']:.4f}",
            flush=True,
        )

    FIG.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    figure_path = FIG / "ula_baseline_rmse_snr.png"
    plot_snr(curve, figure_path)
    payload = {
        "kappa": KAPPA,
        "threshold": "Lambda = kappa * std(real or imaginary part), variance known",
        "map_check": check,
        "section_v_d_anchors": anchors,
        "section_v_e_snr": {
            "n_sensors": 12,
            "n_sources": 6,
            "n_snapshots": 200,
            "n_trials": 100,
            "angles_deg": angles.tolist(),
            "curve": curve,
        },
    }
    out = RESULTS / "ula_baseline_kappa04.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    print(f"wrote {figure_path}")
    print("map check", json.dumps(check))


if __name__ == "__main__":
    main()
