# 1.5-Bit Quantization Scheme for ULA and Sparse-Array DOA Estimation

Simulation code, experimental outputs, verification suite, and dissertation drafts for the PolyU MSc dissertation project: **Array-Based Sensing with Low-Bit-Resolution Data Samples** (Student: Yuxi Liu, Supervisor: Prof. Wei Liu).

Building on:
- X. Lu, W. Liu, and A. Alomainy, *"A 1.5-bit quantization scheme and its application to sparse array direction estimation,"* in Proc. IEEE ISWCS, 2024.
- X. Lu, W. Liu, and A. Alomainy, *"A 1.5-bit quantization scheme and its application to direction estimation,"* IEEE Trans. Signal Process., vol. 73, pp. 4364–4378, 2025.

## Repository Structure

- `quantizer.py` — Exact bivariate normal correlation map $g(\rho, \kappa)$ via Gauss-Legendre quadrature of Price's identity, lookup-table inversion, analytical 1-bit arcsine limit, Price derivatives, normalized-recurrence Hermite series, multinomial Fisher information, and zero-rate threshold estimation.
- `arrays.py` — Nested (`N1=N2=5`) and extended coprime (`M1=3, M2=5`) array geometries, circular complex Gaussian snapshot generator, spatially smoothed difference-coarray MUSIC (`CoarrayMUSIC`), and shared peak selector (`select_music_peaks`).
- `adaptive.py` — Block Fisher threshold update helpers.
- `bootstrap.py` — Import path setup across monthly experiment folders.
- `verify_all.py` — Self-contained verification suite covering mathematical identities, `mpmath` cross-checks, MUSIC recovery, and output JSON/figure integrity.
- `目录.md` — Index of monthly experiment folders.
- `2026-11/` — ULA 1-bit & 1.5-bit baseline at $\kappa = 0.4$ (`ula_baseline.py`).
- `2026-12_2027-01/` — Single-correlation Fisher information vs. $\kappa=0.4$ on ULA (`fisher_kappa.py`).
- `2027-02/` — Unknown/time-varying sensor power with causal zero-rate threshold tracking (`february_threshold.py`).
- `2027-03/` — 12-source sparse-array comparison: direct coarray MUSIC vs. 2025 map inversion (`march_sparse.py`).
- `2027-04/` — 300-trial sparse-array Monte Carlo with 1-bit baselines, causal zero-rate tracking on sparse arrays, high-correlation stress tests, and dissertation draft (`april_monte_carlo.py`, `sparse_extensions.py`, `april2027_draft.md`).
- `2027-05_upgrades/` — IEEE TSP-grade upgrades: blind per-sensor power/threshold calibration & asymmetric CRB (`upgrade1_blind_calibration.py`), Ledoit-Wolf pre-inversion shrinkage + PSD coarray estimator (`upgrade2_shrink_psd_coarray.py`), and 500-trial 1/1.5/2-bit sparse benchmarks + CPU runtime comparison (`upgrade3_ieee_benchmark.py`, `upgrades_summary.md`).
- `预备/` — Exploratory studies and earlier thesis draft (`experiments.py`, `threshold_study.py`, `thesis/`).

## Dependencies

- Python 3.10+
- `numpy`
- `matplotlib`
- `mpmath` (used in `verify_all.py` for high-precision quadrature verification; no `scipy` required)

## Quick Start

Run the full verification suite (math unit tests + output JSON/PNG integrity):

```bash
python verify_all.py
```

Run individual monthly experiments (from the repository root or each folder):

```bash
python 2026-11/ula_baseline.py
python 2026-12_2027-01/fisher_kappa.py
python 2027-02/february_threshold.py
python 2027-03/march_sparse.py
python 2027-04/april_monte_carlo.py
python 2027-04/sparse_extensions.py
```
