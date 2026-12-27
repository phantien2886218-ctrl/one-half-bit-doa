"""Experiment 14: Online Adaptive Comparator Threshold Controllers (500 trials).

Evaluates strictly causal adaptive comparator controllers across three dynamic
non-stationary regimes (each 500 trials, T=800 snapshots = 4 x 200 windows):
1. Step SNR jump (-10 -> 0 -> +10 -> -5 dB) on ULA (M=10, K=5) plus a companion
   sparse Nested array check (M=10, K=12) and a kappa=0.6 target check.
2. Continuous time-varying fading SNR trajectory on ULA (M=10, K=5).
3. Heterogeneous per-sensor RF gain drift on ULA (M=10, K=5) at nominal 0 dB.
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
    CoarrayMUSIC,
    ULAMusic,
    component_std,
    component_threshold,
    nested_positions,
    rmse,
    sample_covariance,
    simulate_snapshots,
    source_angles,
    steering,
    summarize,
    uniform_angles,
)
from src.quantizer import (
    estimate_normalized_threshold,
    quantize_complex,
    recover_one_bit,
    recover_shrink_psd,
)
from src.solvers import (
    OnlineRobbinsMonroController,
    PerSensorAdaptiveController,
    TARGET_KAPPA,
    next_voltage,
    target_dead_zone_prob,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = ROOT / "results" / "exp14_adaptive_threshold.json"
N_TRIALS = 500
SEG_LEN = 200
N_SEGS = 4
TOTAL_SNAP = SEG_LEN * N_SEGS
TRAJ_STRIDE = 2
STEP_SNRS_DB = (-10.0, 0.0, 10.0, -5.0)
RM_STEP = 0.25
PS_STEP = 0.12
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _quantize_time_varying(x: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Quantize (M, T) complex snapshots with (T,) or (M, T) positive thresholds."""
    thr = thresholds[None, :] if thresholds.ndim == 1 else thresholds
    xr = np.real(x)
    xi = np.imag(x)
    yr = (xr > thr).astype(float) - (xr < -thr).astype(float)
    yi = (xi > thr).astype(float) - (xi < -thr).astype(float)
    return (yr + 1j * yi) * _INV_SQRT2


def _blockwise_stream(
    snap: np.ndarray,
    init_voltage: float,
    target_kappa: float = TARGET_KAPPA,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal blockwise quantization using next_voltage between 200-snap blocks."""
    m_sensors, n_snap = snap.shape
    y_out = np.empty((m_sensors, n_snap), dtype=complex)
    voltages = np.empty(n_snap, dtype=float)
    alpha = float(init_voltage)
    for b in range(N_SEGS):
        t0 = b * SEG_LEN
        t1 = t0 + SEG_LEN
        voltages[t0:t1] = alpha
        y_blk = quantize_complex(snap[:, t0:t1], alpha)
        y_out[:, t0:t1] = y_blk
        k_hat = estimate_normalized_threshold(y_blk)
        alpha = next_voltage(alpha, k_hat, target_kappa)
    return y_out, voltages


def _estimate_segment_doa(
    estimator: ULAMusic | CoarrayMUSIC,
    y_seg: np.ndarray,
    method: str,
    angles_true: np.ndarray,
    target_kappa: float = TARGET_KAPPA,
) -> float:
    if method == "one_bit":
        cov = recover_one_bit(sample_covariance(y_seg))
    elif method == "oracle":
        cov, _ = recover_shrink_psd(y_seg, target_kappa)
    else:
        k_hat = estimate_normalized_threshold(y_seg)
        cov, _ = recover_shrink_psd(y_seg, k_hat)
    return rmse(estimator.estimate(cov), angles_true)


def _settling_time_10pct(
    mean_kappa: np.ndarray,
    seg_idx: int,
    target: float = TARGET_KAPPA,
) -> int | None:
    """First offset dt in [0, SEG_LEN) where |k_bar - k*|/k* <= 10% and tail <= 12%."""
    s0 = seg_idx * SEG_LEN
    s1 = s0 + SEG_LEN
    seg_rel = np.abs(mean_kappa[s0:s1] - target) / target
    for dt in range(SEG_LEN):
        if seg_rel[dt] <= 0.10 and bool(np.all(seg_rel[dt:] <= 0.12)):
            return int(dt)
    return None


def _run_step_snr(
    pos: np.ndarray,
    angles: np.ndarray,
    estimator: ULAMusic | CoarrayMUSIC,
    rng: np.random.Generator,
    include_k06: bool,
) -> dict:
    n_sensors = int(len(pos))
    n_sources = int(len(angles))
    alpha0 = component_threshold(n_sources, 0.0, TARGET_KAPPA)
    alpha0_k06 = component_threshold(n_sources, 0.0, 0.6)
    methods = ["frozen", "one_bit", "blockwise", "online_rm", "per_sensor", "oracle"]
    if include_k06:
        methods.append("online_rm_k06")
    tracked = ["frozen", "blockwise", "online_rm", "per_sensor"] + (["online_rm_k06"] if include_k06 else [])

    snr_traj = np.empty(TOTAL_SNAP, dtype=float)
    sigma_traj = np.empty(TOTAL_SNAP, dtype=float)
    for b, snr in enumerate(STEP_SNRS_DB):
        snr_traj[b * SEG_LEN : (b + 1) * SEG_LEN] = snr
        sigma_traj[b * SEG_LEN : (b + 1) * SEG_LEN] = component_std(n_sources, snr)

    k_sum = {m: np.zeros(TOTAL_SNAP, dtype=float) for m in tracked}
    k_sq_sum = {m: np.zeros(TOTAL_SNAP, dtype=float) for m in tracked}
    mae_acc = {m: 0.0 for m in tracked}
    mse_acc = {m: 0.0 for m in tracked}
    errs = {m: np.zeros((N_TRIALS, N_SEGS), dtype=float) for m in methods}

    for trial in range(N_TRIALS):
        chunks = [simulate_snapshots(pos, angles, snr, SEG_LEN, rng) for snr in STEP_SNRS_DB]
        snap = np.concatenate(chunks, axis=1)

        y_map: dict[str, np.ndarray] = {}
        k_map: dict[str, np.ndarray] = {}

        # Frozen threshold
        y_map["frozen"] = quantize_complex(snap, alpha0)
        k_map["frozen"] = alpha0 / sigma_traj

        # 1-bit reference
        y_map["one_bit"] = quantize_complex(snap, 0.0)

        # Blockwise causal
        y_blk, v_blk = _blockwise_stream(snap, alpha0, TARGET_KAPPA)
        y_map["blockwise"] = y_blk
        k_map["blockwise"] = v_blk / sigma_traj

        # Online Robbins-Monro (target kappa = 0.4)
        rm_ctrl = OnlineRobbinsMonroController(alpha0, target_kappa=TARGET_KAPPA, step_size=RM_STEP, mini_batch=1)
        y_rm, v_rm = rm_ctrl.quantize_stream(snap)
        y_map["online_rm"] = y_rm
        k_map["online_rm"] = v_rm / sigma_traj

        # Per-sensor adaptive (target kappa = 0.4)
        ps_ctrl = PerSensorAdaptiveController(alpha0, n_sensors=n_sensors, target_kappa=TARGET_KAPPA, step_size=PS_STEP, mini_batch=1)
        y_ps, v_ps = ps_ctrl.quantize_stream(snap)
        y_map["per_sensor"] = y_ps
        k_map["per_sensor"] = np.mean(v_ps, axis=0) / sigma_traj

        # Oracle known-sigma
        y_map["oracle"] = _quantize_time_varying(snap, TARGET_KAPPA * sigma_traj)

        if include_k06:
            rm06 = OnlineRobbinsMonroController(alpha0_k06, target_kappa=0.6, step_size=RM_STEP, mini_batch=1)
            y_06, v_06 = rm06.quantize_stream(snap)
            y_map["online_rm_k06"] = y_06
            k_map["online_rm_k06"] = v_06 / sigma_traj

        for m in tracked:
            tgt = 0.6 if m == "online_rm_k06" else TARGET_KAPPA
            kv = k_map[m]
            k_sum[m] += kv
            k_sq_sum[m] += kv * kv
            mae_acc[m] += float(np.mean(np.abs(kv - tgt)))
            mse_acc[m] += float(np.mean((kv - tgt) ** 2))

        for m in methods:
            ym = y_map[m]
            for b in range(N_SEGS):
                y_seg = ym[:, b * SEG_LEN : (b + 1) * SEG_LEN]
                errs[m][trial, b] = _estimate_segment_doa(estimator, y_seg, m, angles, TARGET_KAPPA)

    t_idx = np.arange(0, TOTAL_SNAP, TRAJ_STRIDE)
    trajectories = {}
    tracking_metrics = {}
    for m in tracked:
        tgt = 0.6 if m == "online_rm_k06" else TARGET_KAPPA
        mean_k = k_sum[m] / N_TRIALS
        var_k = np.maximum(k_sq_sum[m] / N_TRIALS - mean_k * mean_k, 0.0)
        std_k = np.sqrt(var_k)
        trajectories[m] = {
            "kappa_mean": [float(v) for v in mean_k[t_idx]],
            "kappa_std": [float(v) for v in std_k[t_idx]],
        }
        tracking_metrics[m] = {
            "target_kappa": float(tgt),
            "mae_kappa": float(mae_acc[m] / N_TRIALS),
            "rmse_kappa": float(math.sqrt(mse_acc[m] / N_TRIALS)),
            "settling_snapshots_10pct": [_settling_time_10pct(mean_k, b, tgt) for b in range(N_SEGS)],
        }

    doa_segments = {
        m: [
            {
                "segment": b + 1,
                "snr_db": float(STEP_SNRS_DB[b]),
                **summarize(errs[m][:, b].tolist()),
            }
            for b in range(N_SEGS)
        ]
        for m in methods
    }
    doa_overall = {m: summarize(errs[m].ravel().tolist()) for m in methods}

    return {
        "n_sensors": n_sensors,
        "n_sources": n_sources,
        "snr_schedule_db": [float(v) for v in STEP_SNRS_DB],
        "alpha0": float(alpha0),
        "t_grid": [int(v) for v in t_idx],
        "snr_db_traj": [float(v) for v in snr_traj[t_idx]],
        "true_sigma_traj": [float(v) for v in sigma_traj[t_idx]],
        "trajectories": trajectories,
        "tracking_metrics": tracking_metrics,
        "doa_segments": doa_segments,
        "doa_overall": doa_overall,
    }


def _run_continuous_fading(rng: np.random.Generator) -> dict:
    n_sensors, n_sources = 10, 5
    pos = np.arange(n_sensors)
    angles = uniform_angles(n_sources)
    man = steering(pos, angles)
    estimator = ULAMusic(n_sensors, n_sources)

    t_all = np.arange(TOTAL_SNAP, dtype=float)
    snr_traj = -5.0 + 15.0 * (t_all / 799.0) + 7.0 * np.sin(2.0 * math.pi * t_all / 400.0)
    p_s = 10.0 ** (snr_traj / 10.0)
    amp_s = np.sqrt(p_s)
    sigma_traj = np.sqrt((float(n_sources) * p_s + 1.0) / 2.0)
    alpha0 = component_threshold(n_sources, 0.0, TARGET_KAPPA)

    methods = ["frozen", "one_bit", "blockwise", "online_rm", "per_sensor", "oracle"]
    tracked = ["frozen", "blockwise", "online_rm", "per_sensor"]
    k_sum = {m: np.zeros(TOTAL_SNAP, dtype=float) for m in tracked}
    k_sq_sum = {m: np.zeros(TOTAL_SNAP, dtype=float) for m in tracked}
    mae_acc = {m: 0.0 for m in tracked}
    mse_acc = {m: 0.0 for m in tracked}
    errs = {m: np.zeros((N_TRIALS, N_SEGS), dtype=float) for m in methods}

    for trial in range(N_TRIALS):
        unit_s = _INV_SQRT2 * (
            rng.standard_normal((n_sources, TOTAL_SNAP))
            + 1j * rng.standard_normal((n_sources, TOTAL_SNAP))
        )
        noise = _INV_SQRT2 * (
            rng.standard_normal((n_sensors, TOTAL_SNAP))
            + 1j * rng.standard_normal((n_sensors, TOTAL_SNAP))
        )
        snap = man @ (unit_s * amp_s[None, :]) + noise

        y_blk, v_blk = _blockwise_stream(snap, alpha0, TARGET_KAPPA)
        rm_ctrl = OnlineRobbinsMonroController(alpha0, target_kappa=TARGET_KAPPA, step_size=RM_STEP, mini_batch=1)
        y_rm, v_rm = rm_ctrl.quantize_stream(snap)
        ps_ctrl = PerSensorAdaptiveController(alpha0, n_sensors=n_sensors, target_kappa=TARGET_KAPPA, step_size=PS_STEP, mini_batch=1)
        y_ps, v_ps = ps_ctrl.quantize_stream(snap)

        y_map = {
            "frozen": quantize_complex(snap, alpha0),
            "one_bit": quantize_complex(snap, 0.0),
            "blockwise": y_blk,
            "online_rm": y_rm,
            "per_sensor": y_ps,
            "oracle": _quantize_time_varying(snap, TARGET_KAPPA * sigma_traj),
        }
        k_map = {
            "frozen": alpha0 / sigma_traj,
            "blockwise": v_blk / sigma_traj,
            "online_rm": v_rm / sigma_traj,
            "per_sensor": np.mean(v_ps, axis=0) / sigma_traj,
        }

        for m in tracked:
            kv = k_map[m]
            k_sum[m] += kv
            k_sq_sum[m] += kv * kv
            mae_acc[m] += float(np.mean(np.abs(kv - TARGET_KAPPA)))
            mse_acc[m] += float(np.mean((kv - TARGET_KAPPA) ** 2))

        for m in methods:
            ym = y_map[m]
            for b in range(N_SEGS):
                y_seg = ym[:, b * SEG_LEN : (b + 1) * SEG_LEN]
                errs[m][trial, b] = _estimate_segment_doa(estimator, y_seg, m, angles, TARGET_KAPPA)

    t_idx = np.arange(0, TOTAL_SNAP, TRAJ_STRIDE)
    trajectories = {}
    tracking_metrics = {}
    for m in tracked:
        mean_k = k_sum[m] / N_TRIALS
        var_k = np.maximum(k_sq_sum[m] / N_TRIALS - mean_k * mean_k, 0.0)
        trajectories[m] = {
            "kappa_mean": [float(v) for v in mean_k[t_idx]],
            "kappa_std": [float(v) for v in np.sqrt(var_k[t_idx])],
        }
        tracking_metrics[m] = {
            "mae_kappa": float(mae_acc[m] / N_TRIALS),
            "rmse_kappa": float(math.sqrt(mse_acc[m] / N_TRIALS)),
        }

    doa_segments = {
        m: [
            {
                "window": b + 1,
                "snr_db_mean": float(np.mean(snr_traj[b * SEG_LEN : (b + 1) * SEG_LEN])),
                **summarize(errs[m][:, b].tolist()),
            }
            for b in range(N_SEGS)
        ]
        for m in methods
    }
    doa_overall = {m: summarize(errs[m].ravel().tolist()) for m in methods}

    return {
        "n_sensors": n_sensors,
        "n_sources": n_sources,
        "alpha0": float(alpha0),
        "t_grid": [int(v) for v in t_idx],
        "snr_db_traj": [float(v) for v in snr_traj[t_idx]],
        "true_sigma_traj": [float(v) for v in sigma_traj[t_idx]],
        "trajectories": trajectories,
        "tracking_metrics": tracking_metrics,
        "doa_segments": doa_segments,
        "doa_overall": doa_overall,
    }


def _run_per_sensor_drift(rng: np.random.Generator) -> dict:
    n_sensors, n_sources = 10, 5
    pos = np.arange(n_sensors)
    angles = uniform_angles(n_sources)
    estimator = ULAMusic(n_sensors, n_sources)

    t_norm = np.arange(TOTAL_SNAP, dtype=float) / 799.0
    phase_base = 2.0 * math.pi * np.arange(TOTAL_SNAP, dtype=float) / 400.0
    sigma0 = component_std(n_sources, 0.0)
    alpha0 = TARGET_KAPPA * sigma0

    methods = ["frozen", "one_bit", "blockwise", "online_rm", "per_sensor", "oracle"]
    tracked = ["frozen", "blockwise", "online_rm", "per_sensor"]

    k_mean_sum = {m: np.zeros(TOTAL_SNAP, dtype=float) for m in tracked}
    k_sstd_sum = {m: np.zeros(TOTAL_SNAP, dtype=float) for m in tracked}
    k_p10_sum = {m: np.zeros(TOTAL_SNAP, dtype=float) for m in tracked}
    k_p90_sum = {m: np.zeros(TOTAL_SNAP, dtype=float) for m in tracked}
    mae_all_acc = {m: 0.0 for m in tracked}
    mae_steady_acc = {m: 0.0 for m in tracked}
    sstd_steady_acc = {m: 0.0 for m in tracked}
    errs = {m: np.zeros((N_TRIALS, N_SEGS), dtype=float) for m in methods}

    for trial in range(N_TRIALS):
        base_snap = simulate_snapshots(pos, angles, 0.0, TOTAL_SNAP, rng)
        a_q = rng.normal(0.0, 0.40, size=(n_sensors, 1))
        b_q = rng.uniform(-0.7, 0.7, size=(n_sensors, 1))
        psi_q = rng.uniform(0.0, 2.0 * math.pi, size=(n_sensors, 1))
        g_mat = np.clip(
            np.exp(a_q + b_q * t_norm[None, :] + 0.45 * np.sin(phase_base[None, :] + psi_q)),
            0.15,
            6.0,
        )
        snap = g_mat * base_snap
        sigma_qt = g_mat * sigma0

        y_blk, v_blk = _blockwise_stream(snap, alpha0, TARGET_KAPPA)
        rm_ctrl = OnlineRobbinsMonroController(alpha0, target_kappa=TARGET_KAPPA, step_size=RM_STEP, mini_batch=1)
        y_rm, v_rm = rm_ctrl.quantize_stream(snap)
        ps_ctrl = PerSensorAdaptiveController(alpha0, n_sensors=n_sensors, target_kappa=TARGET_KAPPA, step_size=PS_STEP, mini_batch=1)
        y_ps, v_ps = ps_ctrl.quantize_stream(snap)

        y_map = {
            "frozen": quantize_complex(snap, alpha0),
            "one_bit": quantize_complex(snap, 0.0),
            "blockwise": y_blk,
            "online_rm": y_rm,
            "per_sensor": y_ps,
            "oracle": _quantize_time_varying(snap, TARGET_KAPPA * sigma_qt),
        }
        k_qt_map = {
            "frozen": alpha0 / sigma_qt,
            "blockwise": v_blk[None, :] / sigma_qt,
            "online_rm": v_rm[None, :] / sigma_qt,
            "per_sensor": v_ps / sigma_qt,
        }

        for m in tracked:
            kqt = k_qt_map[m]
            k_mean_sum[m] += np.mean(kqt, axis=0)
            sstd_t = np.std(kqt, axis=0)
            k_sstd_sum[m] += sstd_t
            k_p10_sum[m] += np.percentile(kqt, 10.0, axis=0)
            k_p90_sum[m] += np.percentile(kqt, 90.0, axis=0)
            mae_all_acc[m] += float(np.mean(np.abs(kqt - TARGET_KAPPA)))
            mae_steady_acc[m] += float(np.mean(np.abs(kqt[:, SEG_LEN:] - TARGET_KAPPA)))
            sstd_steady_acc[m] += float(np.mean(sstd_t[SEG_LEN:]))

        for m in methods:
            ym = y_map[m]
            for b in range(N_SEGS):
                y_seg = ym[:, b * SEG_LEN : (b + 1) * SEG_LEN]
                errs[m][trial, b] = _estimate_segment_doa(estimator, y_seg, m, angles, TARGET_KAPPA)

    t_idx = np.arange(0, TOTAL_SNAP, TRAJ_STRIDE)
    trajectories = {}
    tracking_metrics = {}
    for m in tracked:
        trajectories[m] = {
            "kappa_mean": [float(v) for v in (k_mean_sum[m][t_idx] / N_TRIALS)],
            "kappa_sensor_std": [float(v) for v in (k_sstd_sum[m][t_idx] / N_TRIALS)],
            "kappa_p10": [float(v) for v in (k_p10_sum[m][t_idx] / N_TRIALS)],
            "kappa_p90": [float(v) for v in (k_p90_sum[m][t_idx] / N_TRIALS)],
        }
        tracking_metrics[m] = {
            "mae_kappa_all": float(mae_all_acc[m] / N_TRIALS),
            "mae_kappa_steady": float(mae_steady_acc[m] / N_TRIALS),
            "sensor_std_steady": float(sstd_steady_acc[m] / N_TRIALS),
        }

    doa_segments = {
        m: [{"window": b + 1, **summarize(errs[m][:, b].tolist())} for b in range(N_SEGS)]
        for m in methods
    }
    doa_overall = {m: summarize(errs[m].ravel().tolist()) for m in methods}
    doa_steady = {m: summarize(errs[m][:, 1:].ravel().tolist()) for m in methods}

    return {
        "n_sensors": n_sensors,
        "n_sources": n_sources,
        "nominal_snr_db": 0.0,
        "alpha0": float(alpha0),
        "t_grid": [int(v) for v in t_idx],
        "trajectories": trajectories,
        "tracking_metrics": tracking_metrics,
        "doa_segments": doa_segments,
        "doa_overall": doa_overall,
        "doa_steady_w2_w4": doa_steady,
    }


def main() -> None:
    rng = np.random.default_rng(20271401)
    print("Running Scenario 1: Step SNR Jump (ULA M=10, K=5)...")
    step_ula = _run_step_snr(np.arange(10), uniform_angles(5), ULAMusic(10, 5), rng, include_k06=True)
    print("Running Scenario 1b: Step SNR Jump (Nested M=10, K=12)...")
    nested_pos = nested_positions()
    step_nested = _run_step_snr(nested_pos, source_angles(12), CoarrayMUSIC(nested_pos, 12), rng, include_k06=False)
    print("Running Scenario 2: Continuous Fading (ULA M=10, K=5)...")
    fading = _run_continuous_fading(rng)
    print("Running Scenario 3: Heterogeneous Per-Sensor Drift (ULA M=10, K=5)...")
    drift = _run_per_sensor_drift(rng)

    payload = {
        "n_trials": N_TRIALS,
        "seg_len": SEG_LEN,
        "n_segs": N_SEGS,
        "total_snapshots": TOTAL_SNAP,
        "target_kappa": TARGET_KAPPA,
        "target_p0": target_dead_zone_prob(TARGET_KAPPA),
        "controllers": {
            "online_rm": {"step_size": RM_STEP, "mini_batch": 1, "step_decay": 0.0},
            "per_sensor": {"step_size": PS_STEP, "mini_batch": 1, "step_decay": 0.0},
        },
        "step_snr": step_ula,
        "step_snr_nested": step_nested,
        "continuous_fading": fading,
        "per_sensor_drift": drift,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
