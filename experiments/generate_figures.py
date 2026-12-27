"""Generate all 13 IEEE double-column vector figures (.pdf, .eps, .png).

Reads verified 500-trial JSON artifacts from results/ and exports publication
figures to figures/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from src.ieee_style import (
    DOUBLE_COL,
    DOUBLE_COL_TALL,
    PALETTE,
    apply_ieee_style,
    save_ieee_figure,
)

RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def _load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def fig1_ula_coarray_crb() -> None:
    d = _load("exp1_doa_crb.json")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL[0], 2.55), sharey=False)

    snrs = [r["snr_db"] for r in d["ula_12x6"]]
    emp_specs = (
        ("unquantized", "Unq. MUSIC", PALETTE["unq"], "-", "o"),
        ("recon_1bit", "1-bit MUSIC", PALETTE["1bit"], "-", "s"),
        ("recon_1p5", "1.5-bit MUSIC", PALETTE["1p5_proposed"], "-", "D"),
        ("recon_2bit", "2-bit MUSIC", PALETTE["2bit"], "-", "^"),
    )
    crb_specs = (
        ("unquantized", "Unq. S-CRB", PALETTE["unq"]),
        ("1bit", "1-bit Bussgang Q-CRB", PALETTE["1bit"]),
        ("1.5bit", "1.5-bit Bussgang Q-CRB", PALETTE["1p5_proposed"]),
        ("2bit", "2-bit Bussgang Q-CRB", PALETTE["2bit"]),
    )
    ax = axes[0]
    for k, lbl, c, ls, mk in emp_specs:
        ax.plot(snrs, [r["methods"][k]["rmse_deg"] for r in d["ula_12x6"]], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c, label=lbl)
    for k, lbl, c in crb_specs:
        ax.plot(snrs, [r["stochastic_crb_deg"][k] for r in d["ula_12x6"]], color=c, linestyle="--", linewidth=1.1, label=lbl)
    ax.set_yscale("log")
    ax.set_title("(a) ULA (M=12, K=6)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("DOA Error / CRB (deg)")
    ax.grid(True, which="both")

    co_specs = (
        ("unquantized", PALETTE["unq"], "-", "o"),
        ("recon_1bit", PALETTE["1bit"], "-", "s"),
        ("recon_1p5", PALETTE["1p5_proposed"], "-", "D"),
        ("recon_2bit", PALETTE["2bit"], "-", "^"),
    )
    for ax, (arr_key, title) in zip(
        axes[1:],
        (("nested", "(b) Nested Coarray (M=10, K=12)"), ("coprime", "(c) Coprime Coarray (M=10, K=12)")),
    ):
        rows = d["coarray_10x12"][arr_key]
        sn = [r["snr_db"] for r in rows]
        for k, c, ls, mk in co_specs:
            ax.plot(sn, [r["empirical_500_trials"][k]["median_deg"] for r in rows], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c)
        for k, _, c in crb_specs:
            ax.plot(sn, [r["stochastic_crb_deg"][k] for r in rows], color=c, linestyle="--", linewidth=1.1)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, which="both")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    save_ieee_figure(fig, OUT_DIR, "fig1_ula_coarray_crb")


def fig2_blind_crb_and_fig9() -> None:
    d = _load("upgrade1_blind_calibration.json")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL[0], 2.55))

    ax = axes[0]
    for n_snap, c, mk in ((200, PALETTE["1bit"], "o"), (1000, PALETTE["1p5_proposed"], "s")):
        sub = [r for r in d["crb_verification"]["sigma_crb"] if r["n_snapshots"] == n_snap]
        ks = [r["kappa"] for r in sub]
        ax.plot(ks, [r["crb_rel_std"] for r in sub], color=c, linestyle="-", label=f"CRB P={n_snap}")
        ax.plot(ks, [r["emp_rel_std"] for r in sub], color=c, linestyle="none", marker=mk, markerfacecolor="white", markeredgecolor=c, label=f"Emp. P={n_snap}")
    ax.set_yscale("log")
    ax.set_title(r"(a) Blind Std $\hat{\sigma}_q$ CRB")
    ax.set_xlabel(r"Normalized threshold $\kappa$")
    ax.set_ylabel(r"Relative std $\mathrm{std}(\hat{\sigma})/\sigma$")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=6.4)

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
        ax.plot(se, [r[k]["rmse_deg"] for r in f9], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c, label=lbl)
    ax.set_title("(c) TSP Fig. 9 Mismatch Repaired")
    ax.set_xlabel(r"Std. perturbation $\sigma_\varepsilon$")
    ax.set_ylabel("DOA RMSE (deg)")
    ax.set_ylim(0.14, 0.62)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.0)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig2_blind_crb_and_fig9")


def fig3_shrink_pre_vs_post_ablation() -> None:
    d = _load("exp4_shrink_ablation.json")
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
        sub = sorted([r for r in rows if r["array"] == arr_name and r["snr_db"] == 10.0], key=lambda r: r["n_snapshots"])
        snaps = [r["n_snapshots"] for r in sub]
        for k, lbl, c, ls, mk in styles:
            axes[0, col].plot(snaps, [r["methods"][k]["median_deg"] for r in sub], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c, label=lbl)
            axes[1, col].plot(snaps, [r["methods"][k]["failure_rate_gt5"] for r in sub], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c)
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
    d = _load("upgrade2_shrink_psd_coarray.json")
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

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
    d = _load("upgrade3_ieee_benchmark.json")
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

    ax = axes[0]
    for arr_name, ls, lbl_prefix in (("nested", "-", "Nested"), ("coprime", "--", "Coprime")):
        sub = sorted([r for r in d["sparse_500_snr"] if r["array"] == arr_name], key=lambda r: r["snr_db"])
        snrs = [r["snr_db"] for r in sub]
        for m_key, lbl, c, mk in (
            ("direct_1bit", "1-bit", PALETTE["1bit"], "o"),
            ("shrink_psd_1p5", "1.5-bit (Shrink-PSD)", PALETTE["1p5_proposed"], "D"),
            ("recon_2bit", "2-bit", PALETTE["2bit"], "^"),
        ):
            ax.plot(snrs, [r[m_key]["median_deg"] for r in sub], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c, label=f"{lbl_prefix} {lbl}")
    ax.set_yscale("log")
    ax.set_title("(a) 1 / 1.5 / 2-bit Median vs SNR (P=200)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=6.0, ncol=2)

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
        ax.plot(snaps, [r[k]["failure_rate_gt5"] for r in sub], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c, label=lbl)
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
    d = _load("exp3_nonmusic_baseline.json")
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
        sub = sorted([r for r in rows if r["array"] == arr_name and r["snr_db"] == snr_val], key=lambda r: r["n_snapshots"])
        snaps = [r["n_snapshots"] for r in sub]
        for k, lbl, c, ls, mk in specs:
            ax.plot(snaps, [r["methods"][k]["median_deg"] for r in sub], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c, label=lbl)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(snaps)
        ax.set_xticklabels([str(s) for s in snaps])
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_title(title)
        ax.set_xlabel("Snapshots P")
        ax.grid(True, which="both")
    axes[0].set_ylabel("Median DOA Error (deg)")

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
    d = _load("exp2_robustness_suite.json")
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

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
            ax.plot(dps, [r["weak_sources"][k]["median_deg"] for r in sub], color=c, linestyle=ls, marker=mk, markerfacecolor="white", markeredgecolor=c, label=f"{prefix} {lbl}")
    ax.set_yscale("log")
    ax.set_xticks([0, 3, 6, 9])
    ax.set_title("(a) Weak-Source Error vs Dynamic Range")
    ax.set_xlabel(r"Power Dynamic Range $\Delta P$ (dB)")
    ax.set_ylabel("Weak-Source Median Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=6.0, ncol=2)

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
        vals = [next(r["methods"]["blind_asym_1p5"]["median_deg"] for r in mods if r["geometry"] == g and r["modulation"] == mod_name) for g in geoms]
        ax.bar(x + offset, vals, w, color=color, label=lbl)
    ax.set_xticks(x, g_lbls)
    ax.set_title("(b) Non-Gaussian Modulations (10 dB)")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=6.4)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig7_robustness_unequal_mod")


def fig8_robustness_dc_offset() -> None:
    d = _load("exp2_robustness_suite.json")["dc_offset"]
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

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

    ax = axes[1]
    mc = d["monte_carlo"]
    for geom, ls, lbl in (("ula_k5", "-", "ULA (K=5)"), ("nested_k12", "--", "Nested (K=12)")):
        sub = sorted([r for r in mc if r["geometry"] == geom], key=lambda r: r["dc_std_norm"])
        xs = [r["dc_std_norm"] for r in sub]
        ax.plot(xs, [r["methods"]["blind_asym_1p5"]["rmse_deg"] for r in sub], color=PALETTE["1p5_proposed"], linestyle=ls, marker="D", markerfacecolor="white", label=f"{lbl} Blind DOA")
    ax2_r = ax.twinx()
    sub_n = sorted([r for r in mc if r["geometry"] == "nested_k12"], key=lambda r: r["dc_std_norm"])
    ax2_r.plot([r["dc_std_norm"] for r in sub_n], [r["sigma_rel_rmse"] for r in sub_n], color=PALETTE["1bit"], linestyle=":", marker="s", markerfacecolor="white", label=r"Blind $\hat{\sigma}$ Rel. RMSE")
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
    ext = _load("sparse_extensions.json")["sparse_tracking"]
    u3 = _load("upgrade3_ieee_benchmark.json")["cpu_complexity_benchmark"]
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)

    ax = axes[0]
    blocks = ext["arrays"]["nested"]["blocks"]
    xs = [b["block"] for b in blocks]
    x_lbls = [f"B{b['block']}\n({int(b['snr_db'])})" for b in blocks]
    for arr_name, ls, prefix in (("nested", "-", "Nested"), ("coprime", "--", "Coprime")):
        blks = ext["arrays"][arr_name]["blocks"]
        ax.plot(xs, [b["tracking"]["median_deg"] for b in blks], color=PALETTE["1p5_proposed"], linestyle=ls, marker="D", markerfacecolor="white", label=f"{prefix} Tracked")
        ax.plot(xs, [b["known_variance"]["median_deg"] for b in blks], color=PALETTE["unq"], linestyle=ls, marker="o", markerfacecolor="white", label=f"{prefix} Known Var.")
        ax.plot(xs, [b["frozen"]["median_deg"] for b in blks], color=PALETTE["1bit"], linestyle=":", marker="^", markerfacecolor="white", label=f"{prefix} Frozen")
    ax.set_yscale("log")
    ax.set_xticks(xs, x_lbls)
    ax.set_title("(a) 500-Trial Sparse Tracking (K=12)")
    ax.set_xlabel("Block (SNR in dB)")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=5.8, ncol=2)

    ax = axes[1]
    fast_map = {r["algorithm"]: r["avg_time_s"] * 1000.0 for r in u3["fast_methods"]}
    tsp = u3["tsp_algorithm1"][-1]
    bar_specs = [
        ("Direct 1.5b", fast_map["Direct 1.5-bit MUSIC"], PALETTE["1p5_direct"]),
        ("Table Recon 1.5b", fast_map["Table Recon 1.5-bit MUSIC (Ours)"], PALETTE["1p5_proposed"]),
        ("Table Recon 2b", fast_map["Table Recon 2-bit MUSIC (Ours)"], PALETTE["2bit"]),
        ("Shrink-PSD 1.5b", fast_map["Shrink-PSD 1.5-bit MUSIC (Ours)"], PALETTE["alt"]),
        ("Blind Asym 1.5b", fast_map["Blind Asym. Recon 1.5-bit MUSIC (Ours)"], PALETTE["1p5_recon"]),
        ("TSP Alg1 Vec (Pre)", tsp["avg_time_precomputed_s"] * 1000.0, PALETTE["1bit"]),
        ("TSP Alg1 Vec (Fly)", tsp["avg_time_on_the_fly_s"] * 1000.0, PALETTE["unq"]),
    ]
    labels = [b[0] for b in bar_specs]
    vals_ms = [b[1] for b in bar_specs]
    colors = [b[2] for b in bar_specs]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals_ms, color=colors)
    ax.set_xscale("log")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.08, 6.8)
    for bar, val in zip(bars, vals_ms):
        ax.text(val * 1.12, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f} ms", va="center", fontsize=6.5)
    ax.set_title("(b) CPU Runtime vs TSP Table I")
    ax.set_xlabel("Average Time per Trial (ms, log scale)")
    ax.grid(True, axis="x")

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig9_tracking_and_runtime")


def fig10_pareto_toeplitz() -> None:
    d = _load("exp09_pareto_toeplitz.json")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 2.7))

    # (a) Nested 0 dB snapshot sweep comparing ADMM-Toep / ADMM-SPA vs Pre-Shrink+PSD
    ax = axes[0]
    nest_rows = sorted(
        [r for r in d["accuracy_rows"] if r["array"] == "nested" and r["snr_db"] == 0.0],
        key=lambda r: r["n_snapshots"],
    )
    snaps = [r["n_snapshots"] for r in nest_rows]
    specs_a = (
        ("direct_1p5_music", "Direct 1.5b MUSIC", PALETTE["1p5_direct"], "--", "o"),
        ("raw_recon_1p5_music", "Raw Recon 1.5b MUSIC", PALETTE["1p5_recon"], ":", "^"),
        ("shrink_psd_1p5_music", "Pre-Shrink+PSD MUSIC (Ours)", PALETTE["1p5_proposed"], "-", "D"),
        ("shrink_admm_toep_music", "Shrink+ADMM-Toep (Ours)", PALETTE["alt"], "-.", "s"),
        ("shrink_admm_spa_music", "Shrink+ADMM-SPA (Ours)", PALETTE["unq"], "-", "P"),
    )
    for key, lbl, col, ls, mk in specs_a:
        ax.plot(
            snaps,
            [r["methods"][key]["median_deg"] for r in nest_rows],
            color=col,
            linestyle=ls,
            marker=mk,
            markerfacecolor="white",
            label=lbl,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(snaps, [str(p) for p in snaps])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_title("(a) Nested 0 dB Short-Snapshot Accuracy (K=12)")
    ax.set_xlabel("Snapshots P")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=6.0)

    # (b) Accuracy vs CPU Runtime Pareto Plane (Coprime 10 dB P=200)
    ax = axes[1]
    rt_cop = next(r["avg_time_ms"] for r in d["runtime_rows"] if r["array"] == "coprime" and r["n_snapshots"] == 200)
    acc_cop = next(
        r["methods"]
        for r in d["accuracy_rows"]
        if r["array"] == "coprime" and r["snr_db"] == 10.0 and r["n_snapshots"] == 200
    )
    pareto_pts = [
        ("direct_1p5_music", "Direct", PALETTE["1p5_direct"], "o", (-10, 8)),
        ("raw_recon_1p5_music", "Raw Recon", PALETTE["1p5_recon"], "^", (-8, -13)),
        ("shrink_psd_1p5_music", "Shrink-PSD", PALETTE["1p5_proposed"], "D", (6, 6)),
        ("shrink_dykstra_toep_music", "Dykstra-Toep", PALETTE["2bit"], "v", (4, -10)),
        ("shrink_admm_toep_music", "ADMM-Toep", PALETTE["alt"], "s", (-16, 7)),
        ("shrink_admm_spa_music", "ADMM-SPA", PALETTE["unq"], "P", (-16, -12)),
    ]
    for key, short, col, mk, offset in pareto_pts:
        x_ms = rt_cop[key]
        y_deg = acc_cop[key]["median_deg"]
        ax.scatter([x_ms], [y_deg], color=col, marker=mk, s=42, zorder=4)
        ax.annotate(short, (x_ms, y_deg), xytext=offset, textcoords="offset points", fontsize=6.0, color=col)

    # Shaded CVX/SDPT3 literature SDP runtime band (Pen26, Che26, Liu26b: 0.60 - 18 s)
    ax.axvspan(600.0, 18000.0, color="#EEEEEE", zorder=1)
    ax.axvline(600.0, color="#888888", linestyle="--", linewidth=0.9, zorder=2)
    ax.text(3200.0, 0.365, "Literature SDP\n(Pen26 / Che26 / Liu26b)\n0.60–18 s", ha="center", va="center", fontsize=6.2, color="#444444")
    ax.set_xscale("log")
    ax.set_xlim(0.15, 28000.0)
    ax.set_ylim(0.26, 0.44)
    ax.set_title("(b) Accuracy-Runtime Pareto (Coprime 10 dB, P=200)")
    ax.set_xlabel("Runtime per Trial (ms, log scale)")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, which="both")

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig10_pareto_toeplitz")


def fig11_coherent_and_mismatch() -> None:
    d = _load("exp10_coherent_and_mismatch.json")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL[0], 2.6))

    # (a) Coherent ULA+FBSS P-sweep (rho=1.0, K=3, sigma_max/sigma_min = 2.13)
    ax = axes[0]
    p_rows = sorted(d["coherent_ula_p_sweep"], key=lambda r: r["n_snapshots"])
    ps = [r["n_snapshots"] for r in p_rows]
    for key, lbl, col, ls, mk in (
        ("one_bit_fbss", "1-bit FBSS", PALETTE["1bit"], "--", "s"),
        ("per_sensor_blind_corr_fbss", "Blind Corr (Unit Diag)", PALETTE["1p5_recon"], ":", "^"),
        ("global_blind_1p5_fbss", "Global Blind (Che26)", PALETTE["1p5_direct"], "-.", "o"),
        ("per_sensor_blind_scaled_fbss", "Blind Scaled (Ours)", PALETTE["1p5_proposed"], "-", "D"),
        ("unquantized_fbss", "Unq. FBSS", PALETTE["unq"], "--", "x"),
    ):
        ax.plot(
            ps,
            [r["methods"][key]["median_deg"] for r in p_rows],
            color=col,
            linestyle=ls,
            marker=mk,
            markerfacecolor="white",
            label=lbl,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ps, [str(p) for p in ps])
    ax.set_title("(a) Coherent ULA+FBSS (rho=1.0)")
    ax.set_xlabel("Snapshots P")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=5.6)

    # (b) Correlated Nested Array (rho sweep, K=5)
    ax = axes[1]
    n_rows = sorted(d["correlated_nested"], key=lambda r: r["rho"])
    rhos = [r["rho"] for r in n_rows]
    for key, lbl, col, ls, mk in (
        ("global_blind_1p5_coarray", "Global Blind (Che26)", PALETTE["1p5_direct"], "-.", "o"),
        ("shrink_psd_1p5_coarray", "Shrink-PSD (Norm)", PALETTE["alt"], ":", "s"),
        ("per_sensor_blind_scaled_coarray", "Blind Scaled (Ours)", PALETTE["1p5_proposed"], "-", "D"),
        ("unquantized_coarray", "Unquantized", PALETTE["unq"], "--", "x"),
    ):
        ax.plot(
            rhos,
            [r["methods"][key]["median_deg"] for r in n_rows],
            color=col,
            linestyle=ls,
            marker=mk,
            markerfacecolor="white",
            label=lbl,
        )
    ax.set_yscale("log")
    ax.set_title("(b) Correlated Nested (K=5, 10 dB)")
    ax.set_xlabel(r"Source correlation $\rho$")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=5.6)

    # (c) Source-count mismatch K_hat in {5, 6, 7} on Coprime 10 dB (true K=6)
    ax = axes[2]
    mm_rows = sorted(
        [r for r in d["source_count_mismatch"] if r["array"] == "coprime" and r["snr_db"] == 10.0],
        key=lambda r: r["k_hat"],
    )
    khats = [r["k_hat"] for r in mm_rows]
    for key, lbl, col, ls, mk in (
        ("direct_1bit", "Direct 1-bit", PALETTE["1bit"], "--", "s"),
        ("raw_recon_1p5", "Raw Recon 1.5b", PALETTE["1p5_recon"], ":", "^"),
        ("shrink_psd_1p5", "Shrink-PSD 1.5b", PALETTE["1p5_proposed"], "-", "D"),
        ("shrink_admm_toep", "Shrink+ADMM-Toep", PALETTE["unq"], "-.", "P"),
    ):
        ax.plot(
            khats,
            [r["methods"][key]["matched_median_deg"] for r in mm_rows],
            color=col,
            linestyle=ls,
            marker=mk,
            markerfacecolor="white",
            label=lbl,
        )
    ax.set_xticks(khats, ["5 (K-1)", "6 (K)", "7 (K+1)"])
    ax.set_ylim(0.10, 0.31)
    ax.set_title("(c) Coprime Mismatch (K=6, 10 dB)")
    ax.set_xlabel(r"Assumed source count $\hat{K}$")
    ax.set_ylabel("Matched Median Error (deg)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=5.6)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig11_coherent_and_mismatch")


def fig12_heavy_tail_ces() -> None:
    d = _load("exp11_heavy_tail_ces.json")["ces_sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 2.7))

    def _plot_ces(ax, geom: str, title: str, show_ylabel: bool):
        rows = [r for r in d if r["geometry"] == geom]
        labels = [r"$\infty$" if r["nu_label"] == "inf" else r["nu_label"] for r in rows]
        xs = np.arange(len(rows))
        for key, lbl, col, ls, mk in (
            ("unquantized_scm", "Unq. SCM", PALETTE["unq"], "--", "o"),
            ("one_bit_ces_cobasl", "1-bit CES-COBASL (Liu20)", PALETTE["1bit"], "-.", "s"),
            ("shrink_psd_1p5", "Shrink-PSD 1.5b", PALETTE["1p5_proposed"], "-", "D"),
            ("blind_asym_1p5", "Blind Asym. 1.5b", PALETTE["1p5_recon"], ":", "^"),
        ):
            ax.plot(
                xs,
                [r["methods"][key]["median_deg"] for r in rows],
                color=col,
                linestyle=ls,
                marker=mk,
                markerfacecolor="white",
                label=lbl,
            )
        ax2 = ax.twinx()
        ax2.plot(xs, [r["mean_kappa_hat"] for r in rows], color=PALETTE["alt"], linestyle=":", marker="v", markerfacecolor="white", label=r"Estimated $\hat{\kappa}$")
        ax2.set_ylim(0.30, 0.43)
        ax2.tick_params(axis="y", labelcolor=PALETTE["alt"])
        if not show_ylabel:
            ax2.set_ylabel(r"Estimated $\hat{\kappa}$", color=PALETTE["alt"])
        ax.set_xticks(xs, labels)
        ax.set_title(title)
        ax.set_xlabel(r"Complex-$t$ shape parameter $\nu$")
        if show_ylabel:
            ax.set_ylabel("Median DOA Error (deg)")
        ax.grid(True)
        return ax, ax2

    ax_l, ax2_l = _plot_ces(axes[0], "ula_k5", "(a) ULA CES Clutter (M=10, K=5, P=200)", True)
    _plot_ces(axes[1], "nested_k12", "(b) Nested CES Clutter (M=10, K=12, P=200)", False)

    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax2_l.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.04), fontsize=6.4)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    save_ieee_figure(fig, OUT_DIR, "fig12_heavy_tail_ces")


def fig13_bit_budget_and_ci() -> None:
    d = _load("exp12_bit_budget_and_ci.json")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL[0], 2.85), gridspec_kw={"width_ratios": [1.0, 1.32]})

    # (a) Equal Total Bit Budget on Nested 0 dB (Sed21)
    ax = axes[0]
    rows = sorted(
        [r for r in d["bit_budget_sparse"] if r["array"] == "nested" and r["snr_db"] == 0.0],
        key=lambda r: r["total_bits_B"],
    )
    bs = [r["total_bits_B"] / 1000.0 for r in rows]
    for key, lbl, col, ls, mk in (
        ("recon_1bit", "Recon 1-bit (b=1.0)", PALETTE["1bit"], "--", "s"),
        ("shrink_psd_1p5_entropy", r"1.5-bit Entropy Shrink-PSD ($b=\log_2 3$)", PALETTE["1p5_proposed"], "-", "D"),
        ("shrink_psd_1p5_bus2", "1.5-bit Uncoded Shrink-PSD (b=2.0)", PALETTE["1p5_recon"], ":", "o"),
        ("recon_2bit", "Recon 2-bit (b=2.0)", PALETTE["2bit"], "-.", "^"),
    ):
        ax.plot(
            bs,
            [r["methods"][key]["median_deg"] for r in rows],
            color=col,
            linestyle=ls,
            marker=mk,
            markerfacecolor="white",
            label=lbl,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(bs, [f"{b:.1f}" for b in bs])
    ax.set_title("(a) Equal Total Bit Budget (Nested 0 dB)")
    ax.set_xlabel(r"Total bit budget $B = 2MPb$ (kbits)")
    ax.set_ylabel("Median DOA Error (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=5.3)

    # (b) Forest plot of 20k Paired Bootstrap 95% CIs for median differences
    ax = axes[1]
    cis = d["paired_bootstrap_cis"]
    short_labels = [
        "TSP Fig.9 Mismatch (ULA)",
        "Nested P=25 vs Raw Recon",
        "Nested P=25 vs Direct",
        "Nested P=40 vs Raw Recon",
        "Coprime P=25 vs Raw Recon",
        "Nested Steady vs 1-bit",
        "Coprime Steady vs 1-bit",
        "Coherent FBSS vs Global",
        "Coherent FBSS vs 1-bit",
        "Nested Corr vs Global",
    ]
    y = np.arange(len(cis))
    pts = np.array([r["median_diff_a_minus_b"]["point_diff"] for r in cis])
    lo = np.array([r["median_diff_a_minus_b"]["ci95_low"] for r in cis])
    hi = np.array([r["median_diff_a_minus_b"]["ci95_high"] for r in cis])
    xerr = np.vstack([pts - lo, hi - pts])

    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    ax.errorbar(pts, y, xerr=xerr, fmt="D", color=PALETTE["1p5_proposed"], ecolor=PALETTE["1p5_direct"], elinewidth=1.3, capsize=2.5, markersize=4.0)
    ax.set_xscale("symlog", linthresh=0.03)
    ax.set_xlim(-9.5, 0.04)
    ax.set_yticks(y, short_labels, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_title("(b) 20k Paired Bootstrap 95% CIs (Method A - B)")
    ax.set_xlabel(r"$\Delta$ Median DOA Error (deg, $<0 \Rightarrow$ A better)")
    ax.grid(True, axis="x")

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig13_bit_budget_and_ci")


def fig14_kappa_optimality() -> None:
    d = _load("exp13_kappa_optimality.json")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL[0], 2.75))

    # (a) ULA (M=10, K=5, P=200): Bussgang Q-CRB + 500-trial Shrink-PSD RMSE
    ax = axes[0]
    snr_styles = (
        (-10.0, "-10 dB", PALETTE["1bit"], "s"),
        (0.0, "0 dB", PALETTE["1p5_proposed"], "D"),
        (10.0, "10 dB", PALETTE["1p5_direct"], "o"),
    )
    ax.axvspan(0.45, 0.75, color="#E8F5F0", zorder=0, label=r"2% valley $[0.45,0.75]$")
    ax.axvline(0.4, color="#555555", linestyle=":", linewidth=0.95, zorder=1)
    ax.axvline(0.6, color=PALETTE["1p5_proposed"], linestyle="-.", linewidth=0.75, zorder=1)
    for snr, lbl, col, mk in snr_styles:
        th = next(r for r in d["theory_dense"] if r["geometry"] == "ula" and r["snr_db"] == snr)
        mc = next(r for r in d["empirical_mc"] if r["geometry"] == "ula" and r["snr_db"] == snr)
        ax.plot([p["kappa"] for p in th["curve"]], [p["bussgang_qcrb_deg"] for p in th["curve"]], color=col, linestyle="--", linewidth=1.05)
        ax.plot([p["kappa"] for p in mc["points"]], [p["shrink_psd"]["rmse_deg"] for p in mc["points"]], color=col, linestyle="-", marker=mk, markerfacecolor="white", markersize=3.6, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.22)
    ax.set_ylim(0.11, 3.8)
    ax.set_title("(a) ULA (M=10, K=5, P=200)")
    ax.set_xlabel(r"Normalized threshold $\kappa = \Lambda/\sigma$")
    ax.set_ylabel("DOA RMSE / Q-CRB (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper center", ncol=2, fontsize=5.0, title="Solid: Emp., Dash: Q-CRB", title_fontsize=4.8)

    # (b) Sparse Coarrays (Nested & Coprime, K=12, P=200): 0 dB & 10 dB
    ax = axes[1]
    ax.axvspan(0.45, 0.75, color="#E8F5F0", zorder=0)
    ax.axvline(0.4, color="#555555", linestyle=":", linewidth=0.95, zorder=1)
    ax.axvline(0.6, color=PALETTE["1p5_proposed"], linestyle="-.", linewidth=0.75, zorder=1)
    co_specs = (
        ("nested", 0.0, "Nested 0 dB", PALETTE["1p5_proposed"], "D"),
        ("nested", 10.0, "Nested 10 dB", PALETTE["1p5_direct"], "o"),
        ("coprime", 0.0, "Coprime 0 dB", PALETTE["1bit"], "s"),
        ("coprime", 10.0, "Coprime 10 dB", PALETTE["1p5_recon"], "^"),
    )
    for geom, snr, lbl, col, mk in co_specs:
        th = next(r for r in d["theory_dense"] if r["geometry"] == geom and r["snr_db"] == snr)
        mc = next(r for r in d["empirical_mc"] if r["geometry"] == geom and r["snr_db"] == snr)
        ax.plot([p["kappa"] for p in th["curve"]], [p["bussgang_qcrb_deg"] for p in th["curve"]], color=col, linestyle="--", linewidth=1.0)
        ax.plot([p["kappa"] for p in mc["points"]], [p["shrink_psd"]["median_deg"] for p in mc["points"]], color=col, linestyle="-", marker=mk, markerfacecolor="white", markersize=3.5, label=lbl)
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.22)
    ax.set_ylim(0.14, 0.80)
    ax.set_title("(b) Sparse Coarrays (M=10, K=12)")
    ax.set_xlabel(r"Normalized threshold $\kappa = \Lambda/\sigma$")
    ax.set_ylabel("Median Error / Q-CRB (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper center", ncol=2, fontsize=5.0)

    # (c) Normalized Q-CRB overhead vs Theorem 1 Blind Power CRB & p0(kappa) at 0 dB
    ax = axes[2]
    ax.axvspan(0.45, 0.75, color="#E8F5F0", zorder=0)
    ax.axvline(0.4, color="#555555", linestyle=":", linewidth=0.95, zorder=1)
    ax.axvline(0.6, color=PALETTE["1p5_proposed"], linestyle="-.", linewidth=0.75, zorder=1)
    for geom, lbl, col, ls in (
        ("ula", "ULA Q-CRB ratio", PALETTE["1p5_direct"], "-"),
        ("nested", "Nested Q-CRB ratio", PALETTE["1p5_proposed"], "-."),
        ("coprime", "Coprime Q-CRB ratio", PALETTE["1p5_recon"], ":"),
    ):
        th = next(r for r in d["theory_dense"] if r["geometry"] == geom and r["snr_db"] == 0.0)
        ks = np.array([p["kappa"] for p in th["curve"]], dtype=float)
        vs = np.array([p["bussgang_qcrb_deg"] for p in th["curve"]], dtype=float)
        ax.plot(ks, vs / np.min(vs), color=col, linestyle=ls, label=lbl)
    th_u = next(r for r in d["theory_dense"] if r["geometry"] == "ula" and r["snr_db"] == 0.0)
    c_pts = th_u["ula_conditional_qcrb"]
    c_k = np.array([p["kappa"] for p in c_pts], dtype=float)
    c_v = np.array([p["cond_qcrb_deg"] for p in c_pts], dtype=float)
    ax.plot(c_k, c_v / np.min(c_v), color=PALETTE["unq"], linestyle="--", marker="x", markersize=3.2, label="ULA Cond. Q-CRB")
    ax.set_ylim(0.98, 1.48)
    ax.set_xlim(-0.02, 1.22)
    ax.set_xlabel(r"Normalized threshold $\kappa = \Lambda/\sigma$")
    ax.set_ylabel(r"Relative $\mathrm{CRB}(\kappa) / \mathrm{CRB}(\kappa^*)$")
    ax.set_title("(c) 0 dB DOA vs. Blind-Power Trade-Off")
    ax.grid(True)

    ax2 = ax.twinx()
    bp = d["blind_power_tradeoff"]
    bp_k = [p["kappa"] for p in bp if p["blind_sigma_rel_crb"] is not None]
    bp_s = [p["blind_sigma_rel_crb"] for p in bp if p["blind_sigma_rel_crb"] is not None]
    ax2.plot(bp_k, bp_s, color=PALETTE["1bit"], linestyle="-", linewidth=1.15, label=r"Thm. 1 $\mathrm{CRB}(\hat{\sigma})/\sigma$")
    ax2.set_ylim(0.0, 0.36)
    ax2.set_ylabel(r"Blind $\hat{\sigma}_q$ Rel. CRB ($P=200$)", color=PALETTE["1bit"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["1bit"])

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=5.1, ncol=1, bbox_to_anchor=(0.55, 0.99))

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig14_kappa_optimality")


def fig15_adaptive_threshold() -> None:
    d = _load("exp14_adaptive_threshold.json")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL[0], 4.65))
    tgt = float(d["target_kappa"])

    # (a) Step SNR Jump (-10 -> 0 -> +10 -> -5 dB): kappa(t) tracking
    ax = axes[0, 0]
    s1 = d["step_snr"]
    t = np.asarray(s1["t_grid"], dtype=float)
    for xb in (200, 400, 600):
        ax.axvline(xb, color="#BBBBBB", linestyle="--", linewidth=0.65, zorder=0)
    ax.axhline(tgt, color="#444444", linestyle=":", linewidth=0.9, label=r"Target $\kappa^*=0.4$", zorder=1)
    styles = (
        ("frozen", "Frozen", PALETTE["2bit"], "--"),
        ("blockwise", "Blockwise", PALETTE["1p5_recon"], "-."),
        ("online_rm", "Online RM", PALETTE["1p5_direct"], "-"),
        ("per_sensor", "Per-Sensor", PALETTE["1p5_proposed"], "-"),
    )
    for key, lbl, col, ls in styles:
        vals = np.asarray(s1["trajectories"][key]["kappa_mean"], dtype=float)
        ax.plot(t, vals, color=col, linestyle=ls, linewidth=1.25, label=lbl)
    for xc, snr_lbl in ((100, "-10 dB"), (300, "0 dB"), (500, "+10 dB"), (700, "-5 dB")):
        ax.text(xc, 2.02, snr_lbl, ha="center", va="top", fontsize=5.8, color="#444444")
    ax.set_xlim(0, 800)
    ax.set_ylim(0.0, 2.15)
    ax.set_title("(a) Step SNR Jump: $\\kappa(t)$ Tracking")
    ax.set_xlabel("Snapshot index $t$")
    ax.set_ylabel(r"Normalized threshold $\kappa(t)$")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=5.3, ncol=2, bbox_to_anchor=(0.0, 0.89))

    # (b) Continuous Fading: kappa(t) tracking + SNR(t) on twinx
    ax = axes[0, 1]
    s2 = d["continuous_fading"]
    t2 = np.asarray(s2["t_grid"], dtype=float)
    ax.axhline(tgt, color="#444444", linestyle=":", linewidth=0.9, zorder=1)
    for key, lbl, col, ls in styles:
        vals = np.asarray(s2["trajectories"][key]["kappa_mean"], dtype=float)
        ax.plot(t2, vals, color=col, linestyle=ls, linewidth=1.25, label=lbl)
    ax.set_xlim(0, 800)
    ax.set_ylim(0.0, 1.35)
    ax.set_title("(b) Continuous Fading: $\\kappa(t)$ Tracking")
    ax.set_xlabel("Snapshot index $t$")
    ax.set_ylabel(r"Normalized threshold $\kappa(t)$")
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.plot(t2, s2["snr_db_traj"], color="#888888", linestyle="--", linewidth=0.85, alpha=0.8, label="SNR(t)")
    ax2.set_ylim(-14, 22)
    ax2.set_ylabel("SNR (dB)", color="#666666")
    ax2.tick_params(axis="y", labelcolor="#666666")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=5.2, ncol=2)

    # (c) Heterogeneous Per-Sensor Drift: Cross-sensor [p10, p90] spread
    ax = axes[1, 0]
    s3 = d["per_sensor_drift"]
    t3 = np.asarray(s3["t_grid"], dtype=float)
    ax.axhline(tgt, color="#444444", linestyle=":", linewidth=0.9, label=r"Target $\kappa^*=0.4$", zorder=1)
    rm_tr = s3["trajectories"]["online_rm"]
    ps_tr = s3["trajectories"]["per_sensor"]
    fr_tr = s3["trajectories"]["frozen"]
    ax.fill_between(t3, rm_tr["kappa_p10"], rm_tr["kappa_p90"], color=PALETTE["1p5_direct"], alpha=0.16, label="Online RM [p10, p90]")
    ax.plot(t3, rm_tr["kappa_mean"], color=PALETTE["1p5_direct"], linestyle="--", linewidth=1.15, label="Online RM mean")
    ax.fill_between(t3, ps_tr["kappa_p10"], ps_tr["kappa_p90"], color=PALETTE["1p5_proposed"], alpha=0.28, label="Per-Sensor [p10, p90]")
    ax.plot(t3, ps_tr["kappa_mean"], color=PALETTE["1p5_proposed"], linestyle="-", linewidth=1.25, label="Per-Sensor mean")
    ax.plot(t3, fr_tr["kappa_mean"], color=PALETTE["2bit"], linestyle=":", linewidth=1.1, label="Frozen mean")
    ax.set_xlim(0, 800)
    ax.set_ylim(0.05, 1.02)
    ax.set_title(r"(c) Per-Sensor Drift: Cross-Sensor $\kappa_{q,t}$ Spread")
    ax.set_xlabel("Snapshot index $t$")
    ax.set_ylabel(r"Per-sensor threshold $\kappa_{q,t}$")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=5.1, ncol=2)

    # (d) Dynamic DOA RMSE across key benchmarks (500 trials)
    ax = axes[1, 1]
    groups = ["Step S4\n(-5 dB)", "Step\nOverall", "Cont.\nFading", "Per-Sensor\n(W2–W4)"]
    bar_methods = (
        ("frozen", "Frozen", PALETTE["2bit"]),
        ("one_bit", "1-bit", PALETTE["1bit"]),
        ("blockwise", "Blockwise", PALETTE["1p5_recon"]),
        ("online_rm", "Online RM", PALETTE["1p5_direct"]),
        ("per_sensor", "Per-Sensor", PALETTE["1p5_proposed"]),
        ("oracle", "Oracle", PALETTE["unq"]),
    )
    x = np.arange(len(groups), dtype=float)
    w = 0.13
    for i, (mkey, mlbl, mcol) in enumerate(bar_methods):
        vals = [
            s1["doa_segments"][mkey][3]["rmse_deg"],
            s1["doa_overall"][mkey]["rmse_deg"],
            s2["doa_overall"][mkey]["rmse_deg"],
            s3["doa_steady_w2_w4"][mkey]["rmse_deg"],
        ]
        ax.bar(x + (i - 2.5) * w, vals, width=w, color=mcol, edgecolor="white", linewidth=0.3, label=mlbl)
    ax.set_yscale("log")
    ax.set_ylim(0.18, 22.0)
    ax.set_xticks(x, groups, fontsize=6.6)
    ax.set_ylabel("DOA RMSE (deg)")
    ax.set_title("(d) Dynamic DOA Accuracy (500 Trials)")
    ax.grid(True, axis="y", which="both")
    ax.legend(loc="upper right", fontsize=5.0, ncol=2)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig15_adaptive_threshold")


def fig16_2d_ura() -> None:
    d = _load("exp15_2d_ura.json")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL[0], 4.8))

    # (a) SNR sweep vs 2D Bussgang Q-CRB
    ax = axes[0, 0]
    snrs = [r["snr_db"] for r in d["snr_sweep"]]
    m_specs = (
        ("unquantized", "Unq", PALETTE["unq"], "o", "-"),
        ("recon_2bit", "2-bit", PALETTE["2bit"], "^", "-"),
        ("shrink_psd_1p5", "1.5-bit Shrink+PSD", PALETTE["1p5_proposed"], "D", "-"),
        ("blind_asym_1p5", "1.5-bit Blind Asym.", PALETTE["alt"], "v", "-."),
        ("recon_1p5", "1.5-bit Recon", PALETTE["1p5_recon"], "P", ":"),
        ("direct_1p5", "1.5-bit Direct", PALETTE["1p5_direct"], "x", "-"),
        ("one_bit", "1-bit", PALETTE["1bit"], "s", "-"),
    )
    for key, lbl, col, mk, ls in m_specs:
        ax.plot(snrs, [r["methods"][key]["joint_rmse_deg"] for r in d["snr_sweep"]], color=col, marker=mk, linestyle=ls, markerfacecolor="white", markersize=3.5, label=lbl)
    for ckey, col in (("unquantized", PALETTE["unq"]), ("2bit", PALETTE["2bit"]), ("1.5bit", PALETTE["1p5_proposed"]), ("1bit", PALETTE["1bit"])):
        ax.plot(snrs, [r["crb_2d"][ckey]["joint_rmse_deg"] for r in d["snr_sweep"]], color=col, linestyle="--", linewidth=0.85, alpha=0.85)
    ax.set_yscale("log")
    ax.set_title(r"(a) 4$\times$4 URA ($K=4, P=200$): RMSE vs. 2D Q-CRB")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Joint 2D DOA RMSE (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=4.8, ncol=2)

    # (b) Short snapshots (0 dB, P=25..200)
    ax = axes[0, 1]
    ps = [r["n_snapshots"] for r in d["short_snapshots"]]
    for key, lbl, col, mk, ls in (
        ("unquantized", "Unq", PALETTE["unq"], "o", "-"),
        ("recon_2bit", "2-bit", PALETTE["2bit"], "^", "-"),
        ("shrink_psd_1p5", "1.5-bit Shrink+PSD", PALETTE["1p5_proposed"], "D", "-"),
        ("recon_1p5", "1.5-bit Recon", PALETTE["1p5_recon"], "P", ":"),
        ("direct_1p5", "1.5-bit Direct", PALETTE["1p5_direct"], "x", "-"),
        ("one_bit", "1-bit", PALETTE["1bit"], "s", "-"),
    ):
        ax.plot(ps, [r["methods"][key]["joint_rmse_deg"] for r in d["short_snapshots"]], color=col, marker=mk, linestyle=ls, markerfacecolor="white", markersize=3.7, label=lbl)
    ax.plot(ps, [r["crb_2d"]["1.5bit"]["joint_rmse_deg"] for r in d["short_snapshots"]], color=PALETTE["1p5_proposed"], linestyle="--", linewidth=0.9, label="1.5-bit 2D Q-CRB")
    ax.set_yscale("log")
    ax.set_xticks(ps, [str(p) for p in ps])
    ax.set_title("(b) Short Snapshots (0 dB, 500 Trials)")
    ax.set_xlabel("Number of snapshots $P$")
    ax.set_ylabel("Joint 2D DOA RMSE (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=4.9, ncol=2)

    # (c) 2D Per-Sensor Channel Gain Mismatch (0 dB, P=200)
    ax = axes[1, 0]
    sgs = [r["sigma_g"] for r in d["gain_mismatch"]]
    for key, lbl, col, mk, ls in (
        ("unquantized", "Unq (raw)", PALETTE["unq"], "o", "-"),
        ("unquantized_norm", "Unq (norm)", "#666666", "o", "--"),
        ("recon_2bit", "2-bit", PALETTE["2bit"], "^", "-"),
        ("blind_asym_1p5", "1.5-bit Blind Asym.", PALETTE["1p5_proposed"], "D", "-"),
        ("shrink_psd_1p5", "1.5-bit Shrink+PSD", PALETTE["alt"], "v", "-."),
        ("recon_1p5", "1.5-bit Recon", PALETTE["1p5_recon"], "P", ":"),
        ("direct_1p5", "1.5-bit Direct", PALETTE["1p5_direct"], "x", "-"),
        ("one_bit", "1-bit", PALETTE["1bit"], "s", "-"),
    ):
        ax.plot(sgs, [r["methods"][key]["joint_rmse_deg"] for r in d["gain_mismatch"]], color=col, marker=mk, linestyle=ls, markerfacecolor="white", markersize=3.6, label=lbl)
    ax.set_yscale("log")
    ax.set_xticks(sgs, [f"{v:.2f}" for v in sgs])
    ax.set_title(r"(c) 2D Gain Mismatch ($\sigma_g$, 0 dB, $P=200$)")
    ax.set_xlabel(r"Log-gain mismatch std $\sigma_g$")
    ax.set_ylabel("Joint 2D DOA RMSE (deg)")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=4.7, ncol=2)

    # (d) Representative 2D MUSIC Spatial Spectrum (u, v) for 1.5-bit Pre-Shrink+PSD
    ax = axes[1, 1]
    demo = d["music_2d_demo"]
    u_ax = np.asarray(demo["u_axis"], dtype=float)
    v_ax = np.asarray(demo["v_axis"], dtype=float)
    spec_db = np.asarray(demo["spec_db_shrink_psd"], dtype=float)
    uu, vv = np.meshgrid(u_ax, v_ax, indexing="ij")
    spec_masked = np.ma.masked_where(uu * uu + vv * vv > 0.995**2, spec_db)
    cf = ax.contourf(uu, vv, spec_masked, levels=np.linspace(-36.0, 0.0, 19), cmap="viridis", extend="min")
    theta = np.linspace(0.0, 2.0 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#333333", linewidth=0.75)
    ax.scatter(demo["true_u"], demo["true_v"], s=44, facecolors="none", edgecolors="white", linewidths=1.35, zorder=5)
    ax.scatter([], [], s=40, facecolors="none", edgecolors="#222222", linewidths=1.1, label="True DOA")
    ax.scatter(demo["est_u"], demo["est_v"], s=28, marker="x", color="#FF5E5B", linewidths=1.25, label="2D MUSIC est.", zorder=6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_title("(d) 2D MUSIC Spectrum (1.5-bit Shrink+PSD)")
    ax.set_xlabel(r"$u = \sin\theta\cos\phi$")
    ax.set_ylabel(r"$v = \sin\theta\sin\phi$")
    ax.legend(loc="lower left", fontsize=5.1)
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Power (dB)", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.2)

    fig.tight_layout()
    save_ieee_figure(fig, OUT_DIR, "fig16_2d_ura")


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
    fig10_pareto_toeplitz()
    fig11_coherent_and_mismatch()
    fig12_heavy_tail_ces()
    fig13_bit_budget_and_ci()
    fig14_kappa_optimality()
    fig15_adaptive_threshold()
    fig16_2d_ura()
    print(f"Generated all 16 IEEE vector figure sets (.pdf/.eps/.png) in {OUT_DIR}")


if __name__ == "__main__":
    main()
