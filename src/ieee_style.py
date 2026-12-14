"""Shared Matplotlib styling and vector export utilities for IEEE publications."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

SINGLE_COL = (3.5, 2.55)
SINGLE_COL_TALL = (3.5, 3.35)
DOUBLE_COL = (7.16, 2.75)
DOUBLE_COL_TALL = (7.16, 4.75)

# Colorblind-safe Okabe-Ito palette paired with distinct linestyles & markers
PALETTE = {
    "unq": "#111111",
    "1bit": "#D55E00",
    "1p5_direct": "#0072B2",
    "1p5_recon": "#CC79A7",
    "1p5_proposed": "#009E73",
    "2bit": "#E69F00",
    "alt": "#56B4E9",
}


def apply_ieee_style() -> None:
    """Configure Matplotlib rcParams for IEEE Transactions vector figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "grid.color": "#D8D8D8",
            "grid.alpha": 1.0,
            "lines.linewidth": 1.35,
            "lines.markersize": 4.2,
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.edgecolor": "#CCCCCC",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def save_ieee_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    """Save figure as .pdf, .eps, and 300-dpi .png in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for ext in ("pdf", "eps", "png"):
        target = out_dir / f"{stem}.{ext}"
        kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(target, **kwargs)
        paths.append(target)
    plt.close(fig)
    return paths
