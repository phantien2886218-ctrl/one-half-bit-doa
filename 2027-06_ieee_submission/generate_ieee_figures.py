"""Generate all 9 IEEE double-column vector figures (.pdf, .eps, .png).

Reads verified 500-trial JSON artifacts from:
  - 2027-04/results/sparse_extensions.json
  - 2027-05_upgrades/results/upgrade1_blind_calibration.json
  - 2027-05_upgrades/results/upgrade2_shrink_psd_coarray.json
  - 2027-05_upgrades/results/upgrade3_ieee_benchmark.json
  - 2027-06_ieee_submission/results/exp1_doa_crb.json
  - 2027-06_ieee_submission/results/exp2_robustness_suite.json
  - 2027-06_ieee_submission/results/exp3_nonmusic_baseline.json
  - 2027-06_ieee_submission/results/exp4_shrink_ablation.json

Outputs to:
  one_half_bit_closed_form/paper/figures/<stem>.{pdf,eps,png}

Run from repository root:
    python 2027-06_ieee_submission/generate_ieee_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from ieee_style import (
    DOUBLE_COL,
    DOUBLE_COL_TALL,
    PALETTE,
    apply_ieee_style,
    save_ieee_figure,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper" / "figures"


def _load(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def fig1_ula_coarray_crb() -> None:
    d = _load("2027-06_ieee_submission/results/exp1_doa_crb.json")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL[0], 2.55), sharey=False)

    # (a) 12-sensor ULA, K=6
    snrs = [r["snr_db"] for r in d["ula_12x6"]]
    emp_specs = (
        ("unquantized", "Unq. MUSIC", PALETTE["unq"], "-", "o"),
        ("recon_1bit", "1-bit MUSIC", PALETTE["1bit"], "-", "s"),
        ("recon_1p5", "1.5-bit MUSIC", PALETTE["1p5_proposed"], "-", "D"),
        ("recon_2bit", "2-bit MUSIC", PALETTE["2bit"], "-", "^"),
    )
    crb_specs = (
        ("unquantized", "Unq. CRB", PALETTE["unq"]),
        ("1bit", "1-bit CRB", PALETTE["1bit"]),
        ("1.5bit", "1.5-bit CRB", PALETTE["1p5_proposed"]),
        ("2bit", "2-bit CRB", PALETTE["2bit"]),
    )
    ax = axes[0]
    for k, lbl, c, ls, mk in emp_specs:
        ax.plot(
            snrs,
            [r["methods"][k]["rmse_deg"] for r in d["ula_12x6"]],
            color=c,
            linestyle=ls,
            marker=mk,
            markerfacecolor="white",
            markeredgecolor=c,
            label=lbl,
        )
    for k, lbl, c in crb_specs:
        ax.plot(
            snrs,
            [r["stochastic_crb_deg"][k] for r in d["ula_12x6"]],
            color=c,
            linestyle="--",
            linewidth=1.1,
            label=lbl,
        )
    ax.set_yscale("log")
    ax.set_title("(a) ULA (M=12, K=6)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("DOA Error / CRB (deg)")
    ax.grid(True, which="both")

    # (b) Nested & (c) Coprime Coarrays, K=12
    co_specs = (
        ("unquantized", PALETTE["unq"], "-", "o"),
        ("recon_1bit", PALETTE["1bit"], "-", "s"),
        ("recon_1p5", PALETTE["1p5_proposed"], "-", "D"),
        ("recon_2bit", PALETTE["2bit"], "-", "^"),
    )
    co_crb = (
        ("unquantized", PALETTE["unq"]),
        ("1bit", PALETTE["1bit"]),
        ("1.5bit", PALETTE["1p5_proposed"]),
        ("2bit", PALETTE["2bit"]),
    )
    for ax, (arr_key, title) in zip(
        axes[1:],
        (("nested", "(b) Nested Coarray (M=10, K=12)"), ("coprime", "(c) Coprime Coarray (M=10, K=12)")),
    ):
        rows = d["coarray_10x12"][arr_key]
        sn = [r["snr_db"] for r in rows]
        for k, c, ls, mk in co_specs:
            ax.plot(
                sn,
                [r["empirical_500_trials"][k]["median_deg"] for r in rows],
                color=c,
                linestyle=ls,
                marker=mk,
                markerfacecolor="white",
                markeredgecolor=c,
            )
        for k, c in co_crb:
            ax.plot(
                sn,
                [r["stochastic_crb_deg"][k] for r in rows],
                color=c,
                linestyle="--",
                linewidth=1.1,
            )
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    save_ieee_figure(fig, OUT_DIR, "fig1_ula_coarray_crb")


def fig2_blind_crb_and_fig9() -> None:
    d = _load("2027-05_upgrades/results/upgrade1_blind_calibration.json")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL[0], 2.55))

    # (a) Blind std CRB
    ax = axes[0]
    for n_snap, c, mk in ((200, PALETTE["1bit"], "o"), (1000, PALETTE["1p5_proposed"], "s")):
        sub = [r for r in d["crb_verification"]["sigma_crb"] if r["n_snapshots"] == n_snap]
        ks = [r["kappa"] for r in sub]
        ax.plot(ks, [r["crb_rel_std"] for r in sub], color=c, linestyle="-", label=f"CRB P={n_snap}")
        ax.plot(
            ks,
            [r["emp_rel_std"] for r in sub],
            color=c,
            linestyle="none",
            marker=mk,
            markerfacecolor="white",
            markeredgecolor=c,
            label=f"Emp. P={n_snap}",
        )
    ax.set_yscale("log")
    ax.set_title(r"(a) Blind Std $\hat{\sigma}_q$ CRB")
    ax.set_xlabel(r"Normalized threshold $\kappa$")
    ax.set_ylabel(r"Relative std $\mathrm{std}(\hat{\sigma})/\sigma$")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=6.4)

    # (b) Plug-in vs known-(u_j, u_k) std
    ax = axes[1]
    ar = d["crb_verification"]["asymmetric_rho_var"]
    rhos = [r["rho_true"] for r in ar]
    ax.plot(rhos, [r["theory_std_known_u"] for r in ar], color=PALETTE["1bit"], linestyle="--", label="Known (u) theory")
    ax.plot(rhos, [r["emp_std_known_u"] for r in ar], color=PALETTE["1bit"], linestyle="none", marker="o", markerfacecolor="white", label="Known (u) emp.")
    ax.plot(rhos, [r["theory_std_plugin"] for r in ar], color=PALETTE["1p5_proposed"], linestyle="-", label="Plug-in theory")
    ax.plot(rhos, [r["emp_std_plugin"] for r in ar], color=PALETTE["1p5_proposed"], linestyle="none", marker="D", markerfacecolor="white", label="Plug-in emp.")
    ax.set_title(r"(b) Asymmetric $\hat{\rho}$ Std ($u_j=0.3,u_k=0.7$)")
    ax.set_xlabel(r"True correlation $\rho$")
    ax.set_ylabel(r"Std($\hat{\rho}$) at $P=1000$")
    ax.set_ylim(0.008, 0.032)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=6.4)

    # (c) TSP Fig. 9 variance mismatch fixed
    ax = axes[2]
    f9 = d["tsp_fig9_fixed"]
    se = [r["sigma_epsilon"] for r in f9]
    specs = (
        ("unquantized", "Unquantized", PALETTE["unq"], "-", "o"),
        ("tsp_recon_scaled", "TSP Recon (scaled)", PALETTE["1bit"], "--", "^"),
        ("direct_1p5", "Direct 1.5-bit", PALETTE["1p5_direct"], "-.", "v"),
        ("blind_asym_corr", "Blind Asym. (corr)", PALETTE["1p5_proposed"], "-", "D"),
        ("blind_asym_scaled", "Blind Asym. (scaled)", PALETTE["2bit"], ":", "s"),
    )
    for k, lbl, c, ls, mk in specs:
        ax.plot(
            se,
            [r[k]["rmse_deg"] for r in f9],
            color=c,
            linestyle=ls,
            marker=mk,
            markerfacecolor="white",
            markeredgecolor=c,
            label=lbl,
        )
    ax.set_title("(c) TSP Fig. 9 Mismatch Repaired")
    ax.set_xlabel(r"Std. perturbation $\sigma_\varepsilon$")
    ax.set_ylabel("DOA RMSE (deg)")
    ax.set_ylim(0.14, 0.62)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.0)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig2_blind_crb_and_fig9")


def fig3_shrink_pre_vs_post_ablation() -> None:
    d = _load("2027-06_ieee_submission/results/exp4_shrink_ablation.json")
    rows = d["ablation"]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL_TALL[0], 4.25), sharex=True)

    styles = (
        ("direct_1p5", "Direct 1.5-bit", PALETTE["1p5_direct"], "--", "s"),
        ("raw_recon", "Raw Recon", PALETTE["1p5_recon"], ":", "^"),
        ("recon_psd", "Recon + PSD", PALETTE["2bit"], "-.", "v"),
        ("post_shrink_psd", "Post-Shrink + PSD", PALETTE["1bit"], "--", "o"),
        ("pre_shrink_psd", "Pre-Shrink + PSD (Prop.)", PALETTE["1p5_proposed"], "-", "D"),
    )
    for col, arr_name in enumerate(("nested", "coprime")):
        sub = sorted(
            [r for r in rows if r["array"] == arr_name and r["snr_db"] == 10.0],
            key=lambda r: r["n_snapshots"],
        )
        snaps = [r["n_snapshots"] for r in sub]
        for k, lbl, c, ls, mk in styles:
            axes[0, col].plot(
                snaps,
                [r["methods"][k]["median_deg"] for r in sub],
                color=c,
                linestyle=ls,
                marker=mk,
                markerfacecolor="white",
                markeredgecolor=c,
                label=lbl,
            )
            axes[1, col].plot(
                snaps,
                [r["methods"][k]["failure_rate_gt5"] for r in sub],
                color=c,
                linestyle=ls,
                marker=mk,
                markerfacecolor="white",
                markeredgecolor=c,
            )
        axes[0, col].set_xscale("log")
        axes[0, col].set_yscale("log")
        axes[0, col].set_title(f"{arr_name.capitalize()} Coarray (K=12, 10 dB)")
        axes[0, col].grid(True, which="both")
        axes[1, col].set_xscale("log")
        axes[1, col].set_xlabel("Snapshots P")
        axes[1, col].set_ylim(-0.02, 0.72)
        axes[1, col].set_xticks(snaps)
        axes[1, col].set_xticklabels([str(s) for s in snaps])
        axes[1, col].xaxis.set_minor_formatter(mticker.NullFormatter())
        axes[1, col].grid(True)

    axes[0, 0].set_ylabel("Median DOA Error (deg)")
    axes[1, 0].set_ylabel("Failure Rate (>5 deg)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    save_ieee_figure(fig, OUT_DIR, "fig3_shrink_pre_vs_post_ablation")


def fig4_asymptotic_zero_bias() -> None:
    d = _load("2027-05_upgrades/results/upgrade2_shrink_psd_coarray.json")
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

    # (a) Zero-lag bias table
    zl = d["zero_lag_bias_table"]
    ks = [r["kappa"] for r in zl]
    ax = axes[0]
    ax.plot(ks, [r["zero_lag_excess"] for r in zl], color=PALETTE["1bit"], linestyle="-", marker="o", markerfacecolor="white", label=r"Excess $(1-p_0)-c$")
    ax.plot(ks, [r["effective_noise_floor"] for r in zl], color=PALETTE["1p5_direct"], linestyle="--", marker="s", markerfacecolor="white", label=r"Eff. floor $((1-p_0)-c)/c$")
    ax.axvline(0.4, color="#555555", linestyle=":", linewidth=1.0, label=r"$\kappa=0.4$")
    ax.set_title("(a) Difference-Coarray Zero-Lag Excess")
    ax.set_xlabel(r"Normalized threshold $\kappa$")
    ax.set_ylabel("Bias Magnitude")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.6)

    # (b) Asymptotic bias elimination on k6_asym & k12_asym
    ax = axes[1]
    asym = d["asymptotic_and_high_corr"]["asymptotic_20db"]
    x_lbls = ["k6\nnested", "k6\ncoprime", "k12\nnested", "k12\ncoprime"]
    x = np.arange(len(x_lbls))
    w = 0.25
    b1 = ax.bar(x - w, [r["direct_1p5_deg"] for r in asym], w, color=PALETTE["1bit"], label="Direct 1.5-bit")
    b2 = ax.bar(x, [r["recon_1p5_deg"] for r in asym], w, color=PALETTE["1p5_recon"], label="Raw Recon 1.5-bit")
    b3 = ax.bar(x + w, [r["shrink_psd_asym_deg"] for r in asym], w, color=PALETTE["1p5_proposed"], label=r"Shrink-PSD ($P\to\infty$)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.05:
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.12, f"{h:.3f}°", ha="center", va="bottom", fontsize=5.8)
    ax.set_ylim(0.0, 8.6)
    ax.set_xticks(x, x_lbls)
    ax.set_title(r"(b) Asymptotic Bias ($P\to\infty$, 20 dB)")
    ax.set_ylabel("DOA RMSE (deg)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=6.6)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig4_asymptotic_zero_bias")


def fig5_1_1p5_2bit_sparse() -> None:
    d = _load("2027-05_upgrades/results/upgrade3_ieee_benchmark.json")
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

    # (a) 200-snapshot SNR sweep medians (Nested & Coprime)
    ax = axes[0]
    for arr_name, ls, lbl_prefix in (("nested", "-", "Nested"), ("coprime", "--", "Coprime")):
        sub = sorted([r for r in d["sparse_500_snr"] if r["array"] == arr_name], key=lambda r: r["snr_db"])
        snrs = [r["snr_db"] for r in sub]
        for m_key, lbl, c, mk in (
            ("direct_1bit", "1-bit", PALETTE["1bit"], "o"),
            ("shrink_psd_1p5", "1.5-bit (Shrink-PSD)", PALETTE["1p5_proposed"], "D"),
            ("recon_2bit", "2-bit", PALETTE["2bit"], "^"),
        ):
            ax.plot(
                snrs,
                [r[m_key]["median_deg"] for r in sub],
                color=c,
                linestyle=ls,
                marker=mk,
                markerfacecolor="white",
                markeredgecolor=c,
                label=f"{lbl_prefix} {lbl}",
            )
    ax.set_yscale("log")
    ax.set_title("(a) 1 / 1.5 / 2-bit Median vs SNR (P=200)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=6.0, ncol=2)

    # (b) Snapshot failure rate at 0 dB on Nested
    ax = axes[1]
    sub = sorted([r for r in d["sparse_500_snapshots"] if r["array"] == "nested"], key=lambda r: r["n_snapshots"])
    snaps = [r["n_snapshots"] for r in sub]
    specs = (
        ("direct_1bit", "1-bit Direct", PALETTE["1bit"], ":", "o"),
        ("recon_1p5", "1.5-bit Raw Recon", PALETTE["1p5_recon"], "-.", "^"),
        ("direct_1p5", "1.5-bit Direct", PALETTE["1p5_direct"], "--", "s"),
        ("shrink_psd_1p5", "1.5-bit Shrink-PSD", PALETTE["1p5_proposed"], "-", "D"),
        ("recon_2bit", "2-bit Recon", PALETTE["2bit"], "-", "v"),
    )
    for k, lbl, c, ls, mk in specs:
        ax.plot(
            snaps,
            [r[k]["failure_rate_gt5"] for r in sub],
            color=c,
            linestyle=ls,
            marker=mk,
            markerfacecolor="white",
            markeredgecolor=c,
            label=lbl,
        )
    ax.set_xscale("log")
    ax.set_xticks(snaps)
    ax.set_xticklabels([str(s) for s in snaps])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_title("(b) Nested 0 dB Failure Rate vs P")
    ax.set_xlabel("Snapshots P")
    ax.set_ylabel("Failure Rate (>5 deg)")
    ax.set_ylim(-0.02, 0.72)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.3)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig5_1_1p5_2bit_sparse")


def fig6_nonmusic_spice_iaa() -> None:
    d = _load("2027-06_ieee_submission/results/exp3_nonmusic_baseline.json")
    rows = d["nonmusic_benchmark"]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL[0], 2.55))

    specs = (
        ("direct_1p5_music", "Direct MUSIC", PALETTE["1p5_direct"], "--", "s"),
        ("raw_recon_1p5_music", "Raw Recon MUSIC", PALETTE["1p5_recon"], ":", "^"),
        ("shrink_psd_1p5_music", "Shrink-PSD MUSIC", PALETTE["1p5_proposed"], "-", "D"),
        ("coarray_iaa_shrink_1p5", "Coarray IAA (Shrink)", PALETTE["2bit"], "-.", "o"),
        ("coarray_spice_shrink_1p5", "Coarray SPICE (Shrink)", PALETTE["1bit"], "-", "v"),
    )
    for ax, arr_name, snr_val, title in (
        (axes[0], "nested", 0.0, "(a) Nested (0 dB)"),
        (axes[1], "coprime", 10.0, "(b) Coprime (10 dB)"),
    ):
        sub = sorted(
            [r for r in rows if r["array"] == arr_name and r["snr_db"] == snr_val],
            key=lambda r: r["n_snapshots"],
        )
        snaps = [r["n_snapshots"] for r in sub]
        for k, lbl, c, ls, mk in specs:
            ax.plot(
                snaps,
                [r["methods"][k]["median_deg"] for r in sub],
                color=c,
                linestyle=ls,
                marker=mk,
                markerfacecolor="white",
                markeredgecolor=c,
                label=lbl,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(snaps)
        ax.set_xticklabels([str(s) for s in snaps])
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_title(title)
        ax.set_xlabel("Snapshots P")
        ax.grid(True, which="both")
    axes[0].set_ylabel("Median DOA Error (deg)")

    # (c) Runtime bar chart
    ax = axes[2]
    rt = d["runtime_comparison"]
    names = ["Nested\n(Ls=30)", "Coprime\n(Ls=18)"]
    x = np.arange(2)
    w = 0.25
    ax.bar(x - w, [r["shrink_psd_music_ms"] for r in rt], w, color=PALETTE["1p5_proposed"], label="Shrink-PSD MUSIC")
    ax.bar(x, [r["coarray_iaa_shrink_ms"] for r in rt], w, color=PALETTE["2bit"], label="Coarray IAA")
    ax.bar(x + w, [r["coarray_spice_shrink_ms"] for r in rt], w, color=PALETTE["1bit"], label="Coarray SPICE")
    ax.set_xticks(x, names)
    ax.set_title("(c) CPU Runtime / Trial")
    ax.set_ylabel("Time (ms / trial)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=6.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.07), fontsize=6.4)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    save_ieee_figure(fig, OUT_DIR, "fig6_nonmusic_spice_iaa")


def fig7_robustness_unequal_mod() -> None:
    d = _load("2027-06_ieee_submission/results/exp2_robustness_suite.json")
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

    # (a) Unequal power weak-source median DOA error (ULA vs Coprime)
    ax = axes[0]
    uq = d["unequal_power"]
    for arr_name, ls, prefix in (("ula", "-", "ULA"), ("coprime", "--", "Coprime")):
        sub = sorted([r for r in uq if r["array"] == arr_name], key=lambda r: r["dynamic_range_db"])
        dps = [r["dynamic_range_db"] for r in sub]
        for k, lbl, c, mk in (
            ("unquantized", "Unq.", PALETTE["unq"], "o"),
            ("direct_1bit", "1-bit", PALETTE["1bit"], "s"),
            ("shrink_psd_1p5", "1.5-bit Shrink-PSD", PALETTE["1p5_proposed"], "D"),
        ):
            ax.plot(
                dps,
                [r["weak_sources"][k]["median_deg"] for r in sub],
                color=c,
                linestyle=ls,
                marker=mk,
                markerfacecolor="white",
                markeredgecolor=c,
                label=f"{prefix} {lbl}",
            )
    ax.set_yscale("log")
    ax.set_xticks([0, 3, 6, 9])
    ax.set_title(r"(a) Weak-Source Error vs Dynamic Range")
    ax.set_xlabel(r"Power Dynamic Range $\Delta P$ (dB)")
    ax.set_ylabel("Weak-Source Median Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=6.0, ncol=2)

    # (b) Modulations at 10 dB across 4 geometries
    ax = axes[1]
    mods = [r for r in d["modulations"] if r["snr_db"] == 10.0]
    geoms = ("ula_k2", "ula_k6", "nested_k12", "coprime_k12")
    g_lbls = ["ULA\nK=2", "ULA\nK=6", "Nested\nK=12", "Coprime\nK=12"]
    x = np.arange(len(geoms))
    w = 0.25
    for offset, mod_name, color, lbl in (
        (-w, "gaussian", PALETTE["unq"], "Gaussian (Blind 1.5b)"),
        (0.0, "qpsk", PALETTE["1p5_direct"], "QPSK (Blind 1.5b)"),
        (w, "16qam", PALETTE["1p5_proposed"], "16-QAM (Blind 1.5b)"),
    ):
        vals = [
            next(r["methods"]["blind_asym_1p5"]["median_deg"] for r in mods if r["geometry"] == g and r["modulation"] == mod_name)
            for g in geoms
        ]
        ax.bar(x + offset, vals, w, color=color, label=lbl)
    ax.set_xticks(x, g_lbls)
    ax.set_title("(b) Non-Gaussian Modulations (10 dB)")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=6.4)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig7_robustness_unequal_mod")


def fig8_robustness_dc_offset() -> None:
    d = _load("2027-06_ieee_submission/results/exp2_robustness_suite.json")["dc_offset"]
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

    # (a) Analytical first-order immunity
    ax = axes[0]
    an = d["analytical_curve"]
    deltas = [r["delta_norm"] for r in an]
    ax.plot(deltas, [r["p0_exact"] for r in an], color=PALETTE["1p5_direct"], linestyle="-", label=r"Exact $p_0(\kappa,\delta)$")
    ax.plot(deltas, [r["p0_taylor2"] for r in an], color=PALETTE["1bit"], linestyle="--", label=r"2nd-order Taylor $p_0-\kappa\phi(\kappa)\delta^2$")
    ax2 = ax.twinx()
    ax2.plot(deltas, [r["kappa_hat_asymptotic"] for r in an], color=PALETTE["1p5_proposed"], linestyle="-.", label=r"Asymp. $\hat{\kappa}$ ($\kappa=0.4$)")
    ax2.set_ylabel(r"Asymptotic $\hat{\kappa}$", color=PALETTE["1p5_proposed"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["1p5_proposed"])
    ax2.set_ylim(0.35, 0.42)
    ax.set_title("(a) Zero-Rate First-Order DC Immunity")
    ax.set_xlabel(r"Normalized DC offset $\delta/\sigma$")
    ax.set_ylabel(r"Dead-zone rate $p_0$")
    ax.set_ylim(0.285, 0.320)
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.2)

    # (b) 500-trial Monte Carlo DC offset sweep
    ax = axes[1]
    mc = d["monte_carlo"]
    for geom, ls, lbl in (("ula_k5", "-", "ULA (K=5)"), ("nested_k12", "--", "Nested (K=12)")):
        sub = sorted([r for r in mc if r["geometry"] == geom], key=lambda r: r["dc_std_norm"])
        xs = [r["dc_std_norm"] for r in sub]
        ax.plot(
            xs,
            [r["methods"]["blind_asym_1p5"]["rmse_deg"] for r in sub],
            color=PALETTE["1p5_proposed"],
            linestyle=ls,
            marker="D",
            markerfacecolor="white",
            label=f"{lbl} Blind DOA",
        )
    ax2_r = ax.twinx()
    sub_n = sorted([r for r in mc if r["geometry"] == "nested_k12"], key=lambda r: r["dc_std_norm"])
    ax2_r.plot(
        [r["dc_std_norm"] for r in sub_n],
        [r["sigma_rel_rmse"] for r in sub_n],
        color=PALETTE["1bit"],
        linestyle=":",
        marker="s",
        markerfacecolor="white",
        label=r"Blind $\hat{\sigma}$ Rel. RMSE",
    )
    ax2_r.set_ylabel(r"Rel. RMSE of $\hat{\sigma}_q$", color=PALETTE["1bit"])
    ax2_r.tick_params(axis="y", labelcolor=PALETTE["1bit"])
    ax2_r.set_ylim(0.05, 0.14)
    ax.set_title("(b) Empirical DC-Offset Robustness (0 dB)")
    ax.set_xlabel(r"Per-rail DC offset std $\sigma_\delta/\sigma$")
    ax.set_ylabel("DOA RMSE (deg)")
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.2)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig8_robustness_dc_offset")


def fig9_tracking_and_runtime() -> None:
    ext = _load("2027-04/results/sparse_extensions.json")["sparse_tracking"]
    u3 = _load("2027-05_upgrades/results/upgrade3_ieee_benchmark.json")["cpu_complexity_benchmark"]
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

    # (a) 500-trial causal tracking on 12-source sparse arrays
    ax = axes[0]
    blocks = ext["arrays"]["nested"]["blocks"]
    xs = [b["block"] for b in blocks]
    x_lbls = [f"B{b['block']}\n({int(b['snr_db'])})" for b in blocks]
    for arr_name, ls, prefix in (("nested", "-", "Nested"), ("coprime", "--", "Coprime")):
        blks = ext["arrays"][arr_name]["blocks"]
        ax.plot(
            xs,
            [b["tracking"]["median_deg"] for b in blks],
            color=PALETTE["1p5_proposed"],
            linestyle=ls,
            marker="D",
            markerfacecolor="white",
            label=f"{prefix} Tracked",
        )
        ax.plot(
            xs,
            [b["known_variance"]["median_deg"] for b in blks],
            color=PALETTE["unq"],
            linestyle=ls,
            marker="o",
            markerfacecolor="white",
            label=f"{prefix} Known Var.",
        )
        ax.plot(
            xs,
            [b["frozen"]["median_deg"] for b in blks],
            color=PALETTE["1bit"],
            linestyle=":",
            marker="^",
            markerfacecolor="white",
            label=f"{prefix} Frozen",
        )
    ax.set_yscale("log")
    ax.set_xticks(xs, x_lbls)
    ax.set_title("(a) 500-Trial Sparse Tracking (K=12)")
    ax.set_xlabel("Block (SNR in dB)")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=5.8, ncol=2)

    # (b) CPU Runtime bar chart vs TSP Algorithm 1 (order strictly mapped by algorithm name)
    ax = axes[1]
    fast_map = {r["algorithm"]: r["avg_time_s"] * 1000.0 for r in u3["fast_methods"]}
    tsp = u3["tsp_algorithm1"][-1]
    bar_specs = [
        ("Direct 1.5b", fast_map["Direct 1.5-bit MUSIC"], PALETTE["1p5_direct"]),
        ("Table Recon 1.5b", fast_map["Table Recon 1.5-bit MUSIC (Ours)"], PALETTE["1p5_proposed"]),
        ("Table Recon 2b", fast_map["Table Recon 2-bit MUSIC (Ours)"], PALETTE["2bit"]),
        ("Shrink-PSD 1.5b", fast_map["Shrink-PSD 1.5-bit MUSIC (Ours)"], PALETTE["alt"]),
        ("Blind Asym 1.5b", fast_map["Blind Asym. Recon 1.5-bit MUSIC (Ours)"], PALETTE["1p5_recon"]),
        ("TSP Alg1 (Pre)", tsp["avg_time_precomputed_s"] * 1000.0, PALETTE["1bit"]),
        ("TSP Alg1 (Fly)", tsp["avg_time_on_the_fly_s"] * 1000.0, PALETTE["unq"]),
    ]
    labels = [b[0] for b in bar_specs]
    vals_ms = [b[1] for b in bar_specs]
    colors = [b[2] for b in bar_specs]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals_ms, color=colors)
    ax.set_xscale("log")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.08, 14.0)
    for bar, val in zip(bars, vals_ms):
        ax.text(val * 1.12, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f} ms", va="center", fontsize=6.5)
    ax.set_title("(b) CPU Runtime vs TSP Table I")
    ax.set_xlabel("Average Time per Trial (ms, log scale)")
    ax.grid(True, axis="x")

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig9_tracking_and_runtime")


def main() -> None:
    apply_ieee_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_ula_coarray_crb()
    fig2_blind_crb_and_fig9()
    fig3_shrink_pre_vs_post_ablation()
    fig4_asymptotic_zero_bias()
    fig5_1_1p5_2bit_sparse()
    fig6_nonmusic_spice_iaa()
    fig7_robustness_unequal_mod()
    fig8_robustness_dc_offset()
    fig9_tracking_and_runtime()
    print(f"Generated all 9 IEEE vector figure sets (.pdf/.eps/.png) in {OUT_DIR}")


if __name__ == "__main__":
    main()
