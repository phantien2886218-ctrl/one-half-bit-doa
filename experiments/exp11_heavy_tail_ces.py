"""Experiment 11: 500-trial Heavy-Tail Complex Elliptically Symmetric (CES) Robustness."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.arrays import (
    CoarrayMUSIC,
    ULAMusic,
    component_std,
    nested_positions,
    rmse,
    sample_covariance,
    simulate_ces_snapshots,
    source_angles,
    summarize,
)
from src.quantizer import (
    quantize_complex,
    recover_blind_asymmetric,
    recover_closed_form,
    recover_one_bit,
    recover_shrink_psd,
)

OUT = ROOT / "results" / "exp11_heavy_tail_ces.json"
N_TRIALS = 500
KAPPA = 0.4


def _run_ces_sweep(
    label: str,
    pos: np.ndarray,
    angles: np.ndarray,
    is_ula: bool,
    snr_db: float,
    n_snap: int,
    nus: tuple[float, ...],
    rng: np.random.Generator,
) -> list[dict]:
    estimator = ULAMusic(len(pos), len(angles)) if is_ula else CoarrayMUSIC(pos, len(angles))
    sig_scatter = component_std(len(angles), snr_db)
    lam = KAPPA * sig_scatter

    methods = (
        "unquantized_scm",
        "one_bit_ces_cobasl",
        "direct_1p5",
        "recon_1p5",
        "shrink_psd_1p5",
        "blind_asym_1p5",
    )

    rows = []
    for nu in nus:
        errs: dict[str, list[float]] = {m: [] for m in methods}
        p0_vals = []
        k_hats = []
        sig_rel_sq = []

        for _ in range(N_TRIALS):
            snap = simulate_ces_snapshots(pos, angles, snr_db, n_snap, rng, nu=nu)
            cov_u = sample_covariance(snap)
            cov_1b = recover_one_bit(sample_covariance(quantize_complex(snap, 0.0)))

            q15 = quantize_complex(snap, lam)
            p0_vals.append(
                float(0.5 * (np.mean(np.abs(np.real(q15)) <= 1e-12) + np.mean(np.abs(np.imag(q15)) <= 1e-12)))
            )
            ry15 = sample_covariance(q15)
            cov_recon = recover_closed_form(ry15, KAPPA)
            cov_sh, _ = recover_shrink_psd(q15, KAPPA)
            blind = recover_blind_asymmetric(q15, lam)
            k_hats.append(float(np.mean(blind["kappas"])))
            sig_rel_sq.append(float(np.mean(((blind["sigmas"] - sig_scatter) / sig_scatter) ** 2)))

            errs["unquantized_scm"].append(rmse(estimator.estimate(cov_u), angles))
            errs["one_bit_ces_cobasl"].append(rmse(estimator.estimate(cov_1b), angles))
            errs["direct_1p5"].append(rmse(estimator.estimate(ry15), angles))
            errs["recon_1p5"].append(rmse(estimator.estimate(cov_recon), angles))
            errs["shrink_psd_1p5"].append(rmse(estimator.estimate(cov_sh), angles))
            errs["blind_asym_1p5"].append(rmse(estimator.estimate(blind["corr_matrix"]), angles))

        is_inf = math.isinf(float(nu))
        row = {
            "geometry": label,
            "snr_db": snr_db,
            "n_snapshots": n_snap,
            "nu": None if is_inf else float(nu),
            "nu_label": "inf" if is_inf else str(int(nu)),
            "mean_p0": float(np.mean(p0_vals)),
            "mean_kappa_hat": float(np.mean(k_hats)),
            "sigma_rel_rmse_vs_scatter": float(math.sqrt(np.mean(sig_rel_sq))),
            "methods": {m: summarize(errs[m]) for m in methods},
        }
        rows.append(row)
        print(
            f"[exp11] {label:12s} nu={row['nu_label']:>3s} p0={row['mean_p0']:.3f} kap={row['mean_kappa_hat']:.3f} | "
            f"unq={row['methods']['unquantized_scm']['median_deg']:.3f} "
            f"1b={row['methods']['one_bit_ces_cobasl']['median_deg']:.3f} "
            f"sh15={row['methods']['shrink_psd_1p5']['median_deg']:.3f} "
            f"bl15={row['methods']['blind_asym_1p5']['median_deg']:.3f}",
            flush=True,
        )
    return rows


def main() -> None:
    rng = np.random.default_rng(20271101)
    rows: list[dict] = []
    rows.extend(
        _run_ces_sweep(
            "ula_k5",
            np.arange(10),
            np.linspace(-50.0, 50.0, 5),
            True,
            5.0,
            200,
            (2.0, 3.0, 5.0, 10.0, float("inf")),
            rng,
        )
    )
    rows.extend(
        _run_ces_sweep(
            "nested_k12",
            nested_positions(),
            source_angles(12),
            False,
            5.0,
            200,
            (3.0, 5.0, 10.0, float("inf")),
            rng,
        )
    )
    rows.extend(
        _run_ces_sweep(
            "ula_k5_p1000",
            np.arange(10),
            np.linspace(-50.0, 50.0, 5),
            True,
            5.0,
            1000,
            (3.0, 5.0, 10.0, float("inf")),
            rng,
        )
    )

    payload = {
        "n_trials": N_TRIALS,
        "kappa_nominal": KAPPA,
        "ces_sweep": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
