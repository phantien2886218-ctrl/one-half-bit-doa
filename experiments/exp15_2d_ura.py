"""Experiment 15: 2D Uniform Rectangular Array (4x4 URA, K=4) Benchmark (500 trials).

Evaluates 1-bit, 1.5-bit (Direct, Table Recon, Pre-Shrink+PSD, Blind Asym.),
2-bit, and unquantized baselines against the 2D Bussgang Stochastic Q-CRB:
(a) SNR sweep (-10 to 20 dB, P=200)
(b) Short snapshots (0 dB, P=25, 40, 60, 200)
(c) Per-sensor 2D channel gain mismatch (0 dB, P=200, sigma_g in {0.0, 0.15, 0.30})
(d) 2D Coarse-to-Fine MUSIC cross-check (50 trials) and representative (u, v) spectrum
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.arrays import (
    URAMusic2D,
    URAUnitaryESPRIT,
    angles_to_uv,
    component_std,
    matched_2d_doa_errors,
    sample_covariance,
    simulate_ura_snapshots,
)
from src.crb import (
    stochastic_2d_crb_quantized,
    stochastic_2d_crb_unquantized,
)
from src.quantizer import (
    quantize_complex,
    quantize_complex_2bit,
    recover_blind_asymmetric,
    recover_closed_form,
    recover_one_bit,
    recover_shrink_psd,
    recover_two_bit,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = ROOT / "results" / "exp15_2d_ura.json"
NX, NY = 4, 4
N_SENSORS = NX * NY
AZ_DEG = np.array([-65.0, -15.0, 40.0, 130.0], dtype=float)
EL_DEG = np.array([30.0, 45.0, 35.0, 50.0], dtype=float)
N_SOURCES = int(AZ_DEG.size)
N_TRIALS = 500
N_MUSIC_TRIALS = 50
KAPPA_1P5 = 0.4
KAPPA_2BIT = 0.7
SNRS_DB = (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
P_GRID = (25, 40, 60, 200)
SIGMA_G_GRID = (0.0, 0.15, 0.30)


def _summarize_2d(records: list[dict[str, float]]) -> dict[str, float]:
    j = np.array([r["joint_rmse_deg"] for r in records], dtype=float)
    a = np.array([r["az_rmse_deg"] for r in records], dtype=float)
    e = np.array([r["el_rmse_deg"] for r in records], dtype=float)
    u = np.array([r["uv_rmse"] for r in records], dtype=float)
    return {
        "joint_rmse_deg": float(np.sqrt(np.mean(j * j))),
        "joint_median_deg": float(np.median(j)),
        "az_rmse_deg": float(np.sqrt(np.mean(a * a))),
        "el_rmse_deg": float(np.sqrt(np.mean(e * e))),
        "uv_rmse": float(np.sqrt(np.mean(u * u))),
        "failure_rate_gt5": float(np.mean(j > 5.0)),
        "n_trials": int(j.size),
    }


def _crb_bundle(snr_db: float, n_snapshots: int) -> dict[str, dict[str, float]]:
    p_vec = np.full(N_SOURCES, 10.0 ** (snr_db / 10.0), dtype=float)
    c_unq = stochastic_2d_crb_unquantized(NX, NY, AZ_DEG, EL_DEG, p_vec, 1.0, n_snapshots)
    c_1b = stochastic_2d_crb_quantized(NX, NY, AZ_DEG, EL_DEG, p_vec, 1.0, n_snapshots, mode="1bit")
    c_15 = stochastic_2d_crb_quantized(NX, NY, AZ_DEG, EL_DEG, p_vec, 1.0, n_snapshots, mode="1.5bit", kappa=KAPPA_1P5)
    c_2b = stochastic_2d_crb_quantized(NX, NY, AZ_DEG, EL_DEG, p_vec, 1.0, n_snapshots, mode="2bit", kappa=KAPPA_2BIT)
    out = {}
    for key, res in (("unquantized", c_unq), ("1bit", c_1b), ("1.5bit", c_15), ("2bit", c_2b)):
        out[key] = {
            "joint_rmse_deg": float(res["joint_rmse_deg"]),
            "az_rmse_deg": float(res["az_rmse_deg"]),
            "el_rmse_deg": float(res["el_rmse_deg"]),
            "uv_rmse": float(res["uv_rmse"]),
        }
    return out


def _eval_7_methods(
    esprit: URAUnitaryESPRIT,
    snap: np.ndarray,
    lam_1p5: float,
    lam_2bit: float,
    include_unq_norm: bool = False,
) -> tuple[dict[str, dict[str, float]], float]:
    q1 = quantize_complex(snap, 0.0)
    q15 = quantize_complex(snap, lam_1p5)
    q2 = quantize_complex_2bit(snap, lam_2bit)

    c_unq = sample_covariance(snap)
    c_15 = sample_covariance(q15)
    c_shrink, _ = recover_shrink_psd(q15, KAPPA_1P5)
    blind = recover_blind_asymmetric(q15, lam_1p5, psd=True)

    covs = {
        "unquantized": c_unq,
        "one_bit": recover_one_bit(sample_covariance(q1)),
        "direct_1p5": c_15,
        "recon_1p5": recover_closed_form(c_15, KAPPA_1P5),
        "shrink_psd_1p5": c_shrink,
        "blind_asym_1p5": blind["corr_matrix"],
        "recon_2bit": recover_two_bit(sample_covariance(q2), KAPPA_2BIT),
    }
    if include_unq_norm:
        d_inv = 1.0 / np.sqrt(np.maximum(np.real(np.diag(c_unq)), 1e-12))
        covs["unquantized_norm"] = (d_inv[:, None] * c_unq) * d_inv[None, :]

    errs = {}
    for name, cov in covs.items():
        az_h, el_h = esprit.estimate(cov)
        errs[name] = matched_2d_doa_errors(az_h, el_h, AZ_DEG, EL_DEG)
    return errs, float(np.mean(blind["sigmas"]))


def main() -> None:
    rng = np.random.default_rng(20271501)
    esprit = URAUnitaryESPRIT(NX, NY, N_SOURCES)
    music2d = URAMusic2D(NX, NY, N_SOURCES, coarse_grid_n=81, fine_half_span=0.03, fine_n=21, min_sep_uv=0.15)
    methods_7 = ("unquantized", "one_bit", "direct_1p5", "recon_1p5", "shrink_psd_1p5", "blind_asym_1p5", "recon_2bit")

    # (a) SNR sweep at P = 200
    print("Running (a) 2D URA SNR sweep...")
    snr_rows = []
    for snr_db in SNRS_DB:
        sig = component_std(N_SOURCES, snr_db)
        lam15 = KAPPA_1P5 * sig
        lam2 = KAPPA_2BIT * sig
        buckets: dict[str, list[dict[str, float]]] = {m: [] for m in methods_7}
        for _ in range(N_TRIALS):
            snap = simulate_ura_snapshots(NX, NY, AZ_DEG, EL_DEG, snr_db, 200, rng)
            errs, _ = _eval_7_methods(esprit, snap, lam15, lam2)
            for m in methods_7:
                buckets[m].append(errs[m])
        snr_rows.append(
            {
                "snr_db": float(snr_db),
                "n_snapshots": 200,
                "crb_2d": _crb_bundle(snr_db, 200),
                "methods": {m: _summarize_2d(buckets[m]) for m in methods_7},
            }
        )

    # (b) Short snapshots at SNR = 0 dB
    print("Running (b) 2D URA short snapshots...")
    sig0 = component_std(N_SOURCES, 0.0)
    lam15_0 = KAPPA_1P5 * sig0
    lam2_0 = KAPPA_2BIT * sig0
    short_rows = []
    for n_snap in P_GRID:
        buckets = {m: [] for m in methods_7}
        for _ in range(N_TRIALS):
            snap = simulate_ura_snapshots(NX, NY, AZ_DEG, EL_DEG, 0.0, n_snap, rng)
            errs, _ = _eval_7_methods(esprit, snap, lam15_0, lam2_0)
            for m in methods_7:
                buckets[m].append(errs[m])
        short_rows.append(
            {
                "snr_db": 0.0,
                "n_snapshots": int(n_snap),
                "crb_2d": _crb_bundle(0.0, n_snap),
                "methods": {m: _summarize_2d(buckets[m]) for m in methods_7},
            }
        )

    # (c) Per-sensor 2D channel gain mismatch at SNR = 0 dB, P = 200
    print("Running (c) 2D URA channel gain mismatch...")
    methods_8 = methods_7 + ("unquantized_norm",)
    mismatch_rows = []
    for sigma_g in SIGMA_G_GRID:
        buckets = {m: [] for m in methods_8}
        rel_sigma_errs = []
        for _ in range(N_TRIALS):
            base = simulate_ura_snapshots(NX, NY, AZ_DEG, EL_DEG, 0.0, 200, rng)
            gains = np.exp(rng.normal(0.0, sigma_g, size=N_SENSORS)) if sigma_g > 0.0 else np.ones(N_SENSORS)
            snap = gains[:, None] * base
            true_sigmas = gains * sig0
            q15 = quantize_complex(snap, lam15_0)
            blind_sig = recover_blind_asymmetric(q15, lam15_0, psd=False)["sigmas"]
            rel_sigma_errs.append(float(np.sqrt(np.mean(((blind_sig - true_sigmas) / true_sigmas) ** 2))))

            errs, _ = _eval_7_methods(esprit, snap, lam15_0, lam2_0, include_unq_norm=True)
            for m in methods_8:
                buckets[m].append(errs[m])
        mismatch_rows.append(
            {
                "sigma_g": float(sigma_g),
                "snr_db": 0.0,
                "n_snapshots": 200,
                "blind_std_rel_rmse": float(np.mean(rel_sigma_errs)),
                "methods": {m: _summarize_2d(buckets[m]) for m in methods_8},
            }
        )

    # (d) 2D Coarse-to-Fine MUSIC cross-check (50 trials) + representative spectrum
    print("Running (d) 2D MUSIC cross-check and spectrum...")
    m_keys = ("unquantized", "one_bit", "shrink_psd_1p5")
    b_music = {m: [] for m in m_keys}
    b_esp = {m: [] for m in m_keys}
    demo_snap = None
    for idx in range(N_MUSIC_TRIALS):
        snap = simulate_ura_snapshots(NX, NY, AZ_DEG, EL_DEG, 0.0, 200, rng)
        if idx == 0:
            demo_snap = snap
        c_unq = sample_covariance(snap)
        c_1b = recover_one_bit(sample_covariance(quantize_complex(snap, 0.0)))
        c_sh, _ = recover_shrink_psd(quantize_complex(snap, lam15_0), KAPPA_1P5)
        for m, cov in (("unquantized", c_unq), ("one_bit", c_1b), ("shrink_psd_1p5", c_sh)):
            az_m, el_m = music2d.estimate(cov)
            az_e, el_e = esprit.estimate(cov)
            b_music[m].append(matched_2d_doa_errors(az_m, el_m, AZ_DEG, EL_DEG))
            b_esp[m].append(matched_2d_doa_errors(az_e, el_e, AZ_DEG, EL_DEG))

    assert demo_snap is not None
    c_demo, _ = recover_shrink_psd(quantize_complex(demo_snap, lam15_0), KAPPA_1P5)
    u_ax, v_ax, spec_2d = music2d.spectrum_uv(c_demo, n_grid=81)
    peak_val = max(float(np.max(spec_2d)), 1e-12)
    spec_db = np.where(spec_2d > 0.0, 10.0 * np.log10(np.maximum(spec_2d, 1e-12) / peak_val), -45.0)
    spec_db = np.clip(spec_db, -45.0, 0.0)
    est_u, est_v = music2d.estimate_uv(c_demo)
    true_u, true_v = angles_to_uv(AZ_DEG, EL_DEG)

    payload = {
        "nx": NX,
        "ny": NY,
        "n_sensors": N_SENSORS,
        "n_sources": N_SOURCES,
        "az_deg": AZ_DEG.tolist(),
        "el_deg": EL_DEG.tolist(),
        "true_u": true_u.tolist(),
        "true_v": true_v.tolist(),
        "kappa_1p5": KAPPA_1P5,
        "kappa_2bit": KAPPA_2BIT,
        "n_trials": N_TRIALS,
        "n_music_trials": N_MUSIC_TRIALS,
        "snr_sweep": snr_rows,
        "short_snapshots": short_rows,
        "gain_mismatch": mismatch_rows,
        "music_2d_demo": {
            "snr_db": 0.0,
            "n_snapshots": 200,
            "music_2d": {m: _summarize_2d(b_music[m]) for m in m_keys},
            "unitary_esprit": {m: _summarize_2d(b_esp[m]) for m in m_keys},
            "u_axis": [float(v) for v in u_ax],
            "v_axis": [float(v) for v in v_ax],
            "spec_db_shrink_psd": [[float(val) for val in row] for row in spec_db],
            "est_u": [float(v) for v in est_u],
            "est_v": [float(v) for v in est_v],
            "true_u": [float(v) for v in true_u],
            "true_v": [float(v) for v in true_v],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
