"""Experiment 4: Pre- vs. Post-Inversion Shrink-PSD ablation & clipping diagnostics.

Compares 5 estimators at 500 trials on 10-sensor Nested and Coprime arrays
(12 sources, SNR in {0, 10} dB, P in {25, 40, 60, 100, 200, 400}):
  1. direct_1p5       : un-inverted 1.5-bit covariance
  2. raw_recon        : exact table inversion g^{-1}(R_y)
  3. recon_psd        : g^{-1}(R_y) + PSD projection
  4. post_shrink_psd  : (1-lam)*g^{-1}(R_y) + lam*I + PSD projection
  5. pre_shrink_psd   : Proposed g^{-1}((1-lam)*R_y + lam*mu*I) + PSD projection

Also records off-diagonal boundary-clipping rates, negative-eigenvalue energy
ratios before PSD projection, and mean Ledoit-Wolf shrinkage factors lambda_hat.

Run from repository root:
    python 2027-06_ieee_submission/exp4_shrink_ablation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401

import json
import warnings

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
    ledoit_wolf_shrink_cov,
    norm_sf,
    project_psd,
    quantize_complex,
    recover_closed_form,
)
from ula_baseline import component_threshold, sample_covariance, summarize

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "exp4_shrink_ablation.json"

KAPPA = 0.4
N_SOURCES = 12
N_TRIALS = 500
SNR_SET = (0.0, 10.0)
SNAPSHOT_GRID = (25, 40, 60, 100, 200, 400)
ARRAYS = {
    "nested": nested_positions(),
    "coprime": coprime_positions(),
}
METHODS = (
    "direct_1p5",
    "raw_recon",
    "recon_psd",
    "post_shrink_psd",
    "pre_shrink_psd",
)


def _neg_eig_ratio(mat: np.ndarray) -> float:
    herm = 0.5 * (mat + mat.conj().T)
    eigs = np.linalg.eigvalsh(herm)
    neg = float(np.sum(np.maximum(-eigs, 0.0)))
    tot = float(np.sum(np.abs(eigs)))
    return 0.0 if tot <= 1e-15 else neg / tot


def _clip_rate(cov: np.ndarray, g_max: float) -> float:
    m = cov.shape[0]
    rows, cols = np.triu_indices(m, k=1)
    vals = np.concatenate([np.real(cov[rows, cols]), np.imag(cov[rows, cols])])
    return float(np.mean(np.abs(vals) >= g_max - 1e-9))


def main() -> None:
    rng = np.random.default_rng(20270604)
    angles = source_angles(N_SOURCES)
    g_max = 2.0 * norm_sf(KAPPA)
    rows = []

    for arr_name, positions in ARRAYS.items():
        music = CoarrayMUSIC(positions, N_SOURCES)
        for snr_db in SNR_SET:
            alpha = component_threshold(N_SOURCES, snr_db, KAPPA)
            for n_snap in SNAPSHOT_GRID:
                buckets = {m: [] for m in METHODS}
                clip_raw = []
                clip_pre = []
                neg_raw = []
                neg_pre = []
                lam_vals = []

                for _ in range(N_TRIALS):
                    snap = simulate_snapshots(positions, angles, snr_db, n_snap, rng)
                    q = quantize_complex(snap, alpha)
                    ry = sample_covariance(q)
                    ry_pre, lam = ledoit_wolf_shrink_cov(q)

                    rec_raw = recover_closed_form(ry, KAPPA)
                    rec_psd = project_psd(rec_raw)
                    post_shrink = project_psd(
                        (1.0 - lam) * rec_raw + lam * np.eye(positions.size, dtype=complex)
                    )
                    rec_pre_raw = recover_closed_form(ry_pre, KAPPA)
                    rec_pre_psd = project_psd(rec_pre_raw)

                    buckets["direct_1p5"].append(rmse(music.estimate(ry), angles))
                    buckets["raw_recon"].append(rmse(music.estimate(rec_raw), angles))
                    buckets["recon_psd"].append(rmse(music.estimate(rec_psd), angles))
                    buckets["post_shrink_psd"].append(rmse(music.estimate(post_shrink), angles))
                    buckets["pre_shrink_psd"].append(rmse(music.estimate(rec_pre_psd), angles))

                    clip_raw.append(_clip_rate(ry, g_max))
                    clip_pre.append(_clip_rate(ry_pre, g_max))
                    neg_raw.append(_neg_eig_ratio(rec_raw))
                    neg_pre.append(_neg_eig_ratio(rec_pre_raw))
                    lam_vals.append(lam)

                row = {
                    "array": arr_name,
                    "snr_db": snr_db,
                    "n_snapshots": n_snap,
                    "methods": {m: summarize(buckets[m]) for m in METHODS},
                    "diagnostics": {
                        "mean_lw_lambda": float(np.mean(lam_vals)),
                        "clip_rate_raw": float(np.mean(clip_raw)),
                        "clip_rate_pre_shrunk": float(np.mean(clip_pre)),
                        "neg_eig_ratio_raw": float(np.mean(neg_raw)),
                        "neg_eig_ratio_pre_shrunk": float(np.mean(neg_pre)),
                    },
                }
                rows.append(row)
                print(
                    f"Ablation {arr_name:7s} {int(snr_db):2d}dB P={n_snap:3d}  "
                    f"raw={row['methods']['raw_recon']['median_deg']:.2f}  "
                    f"psd={row['methods']['recon_psd']['median_deg']:.2f}  "
                    f"post={row['methods']['post_shrink_psd']['median_deg']:.2f}  "
                    f"pre={row['methods']['pre_shrink_psd']['median_deg']:.2f}  "
                    f"clip={row['diagnostics']['clip_rate_raw']:.3f}->{row['diagnostics']['clip_rate_pre_shrunk']:.3f}",
                    flush=True,
                )

    payload = {
        "n_trials": N_TRIALS,
        "kappa": KAPPA,
        "n_sources": N_SOURCES,
        "ablation": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
