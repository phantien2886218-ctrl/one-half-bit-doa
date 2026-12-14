# 1.5-Bit Quantization Scheme for ULA and Sparse-Array DOA Estimation

Simulation code, analytical Cramér–Rao Bounds, verification suite, IEEE vector figures, and working drafts for the PolyU MSc dissertation project: **Array-Based Sensing with Low-Bit-Resolution Data Samples** (Student: Yuxi Liu, Supervisor: Prof. Wei Liu).

Building on:
- X. Lu, W. Liu, and A. Alomainy, *"A 1.5-bit quantization scheme and its application to sparse array direction estimation,"* in Proc. IEEE ISWCS, 2024.
- X. Lu, W. Liu, and A. Alomainy, *"A 1.5-bit quantization scheme and its application to direction estimation,"* IEEE Trans. Signal Process., vol. 73, pp. 4364–4378, 2025.

## Repository Structure

- `quantizer.py` — Exact symmetric & asymmetric bivariate normal correlation maps $g(\rho, \kappa_j, \kappa_k)$ via 64-pt Gauss–Legendre quadrature of Price's identity, lookup-table & safeguarded Newton–Bisection inversion, 2-bit exact algebraic map, TSP 2025 Algorithm 1 reference, closed-form blind power CRB & plug-in variance, Ledoit–Wolf Pre-Inversion `recover_shrink_psd`, and comparator DC-offset helpers.
- `crb.py` — Quantized DOA Cramér–Rao Bounds (no `scipy`): Slepian–Bangs Stochastic Q-CRB for 1/1.5/2-bit on both ULA ($K<M$) and underdetermined sparse coarrays ($K\ge M$), plus exact conditional multinomial Q-CRB on ULA.
- `arrays.py` — Nested (`N1=N2=5`) and extended coprime (`M1=3, M2=5`) array geometries, complex snapshot generator (Gaussian, QPSK, 16-QAM, arbitrary unequal source powers), vectorized spatially smoothed difference-coarray MUSIC (`CoarrayMUSIC`), and shared peak selector (`select_music_peaks`).
- `ieee_style.py` — Shared Matplotlib IEEE double-column styling and `.pdf`/`.eps`/`.png` vector export utilities (TrueType 42 fonts, zero EPS transparency warnings).
- `adaptive.py` — Block Fisher threshold update helpers.
- `bootstrap.py` — Import path setup across monthly and submission experiment folders.
- `verify_all.py` — Self-contained verification suite covering mathematical identities, `mpmath` cross-checks, CRB low-SNR ratios, sparse solvers, 500-trial consistency, JSON integrity, and `.pdf/.eps/.png` figure checks.
- `目录.md` — Chinese index of all experiment folders.
- `2026-11/` — 500-trial ULA 1-bit & 1.5-bit baseline at $\kappa = 0.4$ (`ula_baseline.py`).
- `2026-12_2027-01/` — Single-correlation Fisher information vs. $\kappa=0.4$ on ULA (`fisher_kappa.py`).
- `2027-02/` — 500-trial unknown/time-varying sensor power with causal zero-rate tracking (`february_threshold.py`).
- `2027-03/` — Initial 40-trial 12-source sparse-array comparison (`march_sparse.py`).
- `2027-04/` — 300-trial sparse-array log (`april_monte_carlo.py`), 500-trial sparse-array tracking & high-correlation stress tests (`sparse_extensions.py`), and updated inverted-narrative manuscript draft (`april2027_draft.md`).
- `2027-05_upgrades/` — Three core upgrades: blind per-sensor calibration & asymmetric CRB (`upgrade1_blind_calibration.py`), zero-lag coarray bias & `Shrink-PSD` estimator (`upgrade2_shrink_psd_coarray.py`), and 500-trial 1/1.5/2-bit benchmarks + TSP Table I CPU runtime comparison (`upgrade3_ieee_benchmark.py`, `upgrades_summary.md`).
- `2027-06_ieee_submission/` — IEEE reviewer-readiness suite: quantized DOA-CRB (`exp1_doa_crb.py`), unequal-power / QPSK & 16-QAM / DC-offset robustness suite (`exp2_robustness_suite.py`), Coarray IAA/SPICE baselines & bit-rate fairness (`exp3_nonmusic_baseline.py`), Pre- vs. Post-inversion Shrink-PSD ablation (`exp4_shrink_ablation.py`), vector figure generator (`generate_ieee_figures.py`), and summary (`ieee_experiments_summary.md`).
- `paper/figures/` — 9 publication-grade IEEE double-column vector figure sets (`.pdf`, `.eps`, `.png`).
- `预备/` — Exploratory studies and earlier thesis draft (`experiments.py`, `threshold_study.py`, `thesis/`).

## Dependencies

- Python 3.10+
- `numpy`
- `matplotlib`
- `mpmath` (used in `verify_all.py` for high-precision quadrature verification; no `scipy` required)

## Quick Start

Run the full verification suite (math unit tests + CRB/extension checks + output JSON & vector figure integrity):

```bash
python verify_all.py
```

Regenerate all 9 IEEE vector figure sets from stored 500-trial JSON results:

```bash
python 2027-06_ieee_submission/generate_ieee_figures.py
```
