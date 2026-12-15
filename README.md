# 1.5-Bit Quantization Scheme for ULA and Sparse-Array DOA Estimation

Streamlined simulation codebase, analytical Cramér–Rao Bounds, verification suite, IEEE vector figures, and working drafts for the PolyU MSc dissertation project: **Array-Based Sensing with Low-Bit-Resolution Data Samples** (Student: Yuxi Liu, Supervisor: Prof. Wei Liu).

Building on:
- X. Lu, W. Liu, and A. Alomainy, *"A 1.5-bit quantization scheme and its application to sparse array direction estimation,"* in Proc. IEEE ISWCS, 2024.
- X. Lu, W. Liu, and A. Alomainy, *"A 1.5-bit quantization scheme and its application to direction estimation,"* IEEE Trans. Signal Process., vol. 73, pp. 4364–4378, 2025.

## Repository Layout

```text
one_half_bit_closed_form/
├── README.md                  # Project overview & quick start
├── 目录.md                    # Chinese project timeline & monthly progress index
├── verify_all.py              # Self-contained unit, CRB, solver, JSON & figure verifier
├── src/                       # Core zero-scipy library
│   ├── quantizer.py           # 1/1.5/2-bit Price maps, blind calibration, CRB, Shrink-PSD, DC offset, TSP Alg. 1
│   ├── arrays.py              # ULA/Nested/Coprime arrays, Gaussian/QPSK/16-QAM/CES/coherent snapshots, FBSS & MUSIC
│   ├── crb.py                 # Bussgang / Gaussian-surrogate Stochastic & Exact Multinomial Conditional DOA-CRB (1/1.5/2-bit)
│   ├── solvers.py             # Pure-NumPy Coarray IAA/SPICE, Dykstra/ADMM-Toep/ADMM-SPA solvers & tracking helpers
│   └── ieee_style.py          # IEEE double-column Matplotlib styling & .pdf/.eps/.png export
├── experiments/               # Self-contained 500-trial benchmark & figure scripts
│   ├── exp01_ula_coarray_crb.py
│   ├── exp02_threshold_fisher.py
│   ├── exp03_blind_calibration.py
│   ├── exp04_shrink_psd_coarray.py
│   ├── exp05_1_1p5_2bit_runtime.py
│   ├── exp06_nonmusic_baselines.py
│   ├── exp07_robustness_suite.py
│   ├── exp08_causal_tracking.py
│   ├── exp09_pareto_toeplitz.py
│   ├── exp10_coherent_and_mismatch.py
│   ├── exp11_heavy_tail_ces.py
│   ├── exp12_bit_budget_and_ci.py
│   └── generate_figures.py
├── results/                   # Stored 500-trial JSON outputs (15 files)
├── figures/                   # 13 IEEE double-column figure sets (.pdf, .eps, .png)
└── docs/
    ├── manuscript_draft.md    # Integrated IEEE & dissertation draft
    ├── experiments_summary.md # Consolidated 500-trial tables & benchmarks
    └── monthly_logs/          # Preserved Nov 2026 – Jun 2027 milestone logs
```

## Dependencies

- Python 3.10+
- `numpy`
- `matplotlib`
- `mpmath` (used in `verify_all.py` for 40-digit quadrature checks; **no `scipy` required**)

## Quick Start

Verify all mathematical derivations, CRBs, solvers, JSON results, vector figures, and preserved docs:

```bash
python verify_all.py
```

Regenerate all 13 IEEE vector figure sets (`.pdf`, `.eps`, `.png`) from `results/`:

```bash
python experiments/generate_figures.py
```

Run any individual experiment from the repository root (for example, DOA-CRB or Shrink-PSD ablation):

```bash
python experiments/exp01_ula_coarray_crb.py
python experiments/exp04_shrink_psd_coarray.py
```
