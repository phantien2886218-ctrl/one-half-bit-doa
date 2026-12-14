# Array-Based Sensing with Low-Bit-Resolution Data Samples

Updated dissertation & IEEE manuscript draft (June 2027 integration). Student: Yuxi LIU (26051684g). Supervisor: Prof. LIU Wei.

This unified working draft restructures the project around its core methodological and theoretical contributions rather than treating it solely as a reproduction report. Earlier benchmark reproductions and boundary probes serve as the **motivation**, while the main body presents: (i) **fast Price-exact lookup inversion** (24.9× faster than gradient-descent Hermite series), (ii) **blind per-sensor threshold calibration, channel-power recovery, and asymmetric covariance inversion** (solving the channel-mismatch breakdown in Section V-F/Fig. 9 of Lu, Liu, and Alomainy, IEEE TSP 2025, with closed-form CRB and plug-in asymptotic variance), (iii) **difference-coarray zero-lag bias analysis and a parameter-free Pre-Inversion Shrink-PSD estimator** (resolving both short-snapshot inversion degradation and high-correlation asymptotic bias), and (iv) **quantized DOA Cramér–Rao Bounds (1/1.5/2-bit), bit-rate/hardware fairness analysis, and robustness under unequal powers, QPSK/16-QAM modulations, comparator DC offsets, and non-MUSIC coarray solvers**. All primary Monte Carlo benchmarks use **500 independent trials** unless explicitly noted for the April historical log (`300` trials), and every failure rate counts trials whose sorted DOA RMSE exceeds `5°`.

---

## 1. System Model, Fast Exact Mapping, and Motivation

The array follows the far-field narrowband model of Lu, Liu, and Alomainy (*IEEE Trans. Signal Process.*, vol. 73, 2025). With \(K\) uncorrelated sources at angles \(\boldsymbol{\theta}=[\theta_1,\dots,\theta_K]^\top\) and \(M\) sensors at half-wavelength positions \(\{p_m\}\),

\[\mathbf{x}(t) = \mathbf{A}(\boldsymbol{\theta})\,\mathbf{s}(t) + \mathbf{n}(t),\]

where \([\mathbf{a}(\theta)]_m = \exp(-j\pi p_m\sin\theta)\), noise is spatially white \(\mathcal{CN}(\mathbf{0}, \mathbf{I}_M)\), and when sources are equal-power Gaussian, \(\mathrm{SNR} = 10\log_{10} p_s\) dB. A symmetric 1.5-bit comparator quantizes real and imaginary parts separately via \(Q(x,\Lambda)\in\{-1,0,+1\}\) with dead zone \([-\Lambda,\Lambda]\), producing \(\mathbf{y}(t)=(Q(\mathrm{Re}\,\mathbf{x})+\mathrm{j}Q(\mathrm{Im}\,\mathbf{x}))/\sqrt{2}\) with normalized threshold \(\kappa=\Lambda/\sigma\), where \(\sigma\) is the real/imaginary component standard deviation (\(\kappa=0\) reduces to 1-bit quantization).

For jointly normal components with correlation \(\rho\) and normalized thresholds \((\kappa_j,\kappa_k)\), Price’s theorem yields the exact correlation map

\[g(\rho,\kappa_j,\kappa_k) = \frac{1}{\pi}\int_{0}^{\arcsin\rho} \!\left[\exp\!\left(-\frac{(\kappa_j-\kappa_k)^2}{2\cos^2 t}-\frac{\kappa_j\kappa_k}{1+\sin t}\right) + \exp\!\left(-\frac{(\kappa_j-\kappa_k)^2}{2\cos^2 t}-\frac{\kappa_j\kappa_k}{1-\sin t}\right)\right]\mathrm{d}t,\]

which matches the bivariate normal orthant probability \(2[\Phi_2(-\kappa_j,-\kappa_k;\rho)-\Phi_2(-\kappa_j,-\kappa_k;-\rho)]\) and the infinite Hermite series of TSP 2025 without truncation error (a 10th-order truncation leaves \(3.89\times 10^{-4}\) error for \(|\rho|\le 0.9\) at \(\kappa=0.4\)). Precomputed 64-point Gauss–Legendre lookup interpolation accelerates covariance reconstruction on the TSP Section V-G Table I ULA setup (\(M=10, K=6, P=200, -10\text{ dB}\)) from **`4.99 ms/trial`** (on-the-fly Algorithm 1, \(N=10, M_{\max}=200\)) and `1.77 ms/trial` (precomputed Hermite) down to **`0.201 ms/trial` (`24.9×` speedup)**. Similarly, using the exact algebraic decomposition \(Q_2(x,u) = Q_{1.5}(x,0) + 2 Q_{1.5}(x,u)\), the 2-bit correlation map simplifies to \(g_2(\rho,u) = g(\rho,0,0) + 4g(\rho,0,u) + 4g(\rho,u,u)\) and inverts in `0.221 ms/trial` (`22.6×` speedup).

### Motivation from Baseline Reproduction & Stress Boundaries
1. **Threshold selection (\(\kappa=0.4\) vs. \(\kappa_F\))**: The single-pair moment Fisher maximizer peaks near \(\kappa\approx 0.58\) at \(\rho=0.2\), `0.40` at \(\rho=0.5\), and `0.20` at \(\rho=0.8\) (while full 9-cell multinomial information peaks at `0.62 / 0.60 / 0.46`). On ULA with strong sources (`2 sources, 10 dB`), the summed correlation maximizer drops to \(\kappa_F=0.16\), yet DOA RMSE at \(\kappa=0.4\) (`0.077°`) remains better than at \(\kappa_F=0.16\) (`0.094°`, 120 trials). Thus \(\kappa^*=0.4\) is retained.
2. **Channel-variance mismatch breakdown (TSP Fig. 9)**: When sensor standard deviations suffer log-perturbation \(1+\varepsilon\) (\(\sigma_\varepsilon \le 0.30\)) and the receiver rescales the normalized correlation matrix using noisy scales \(\hat{\mathbf{D}}_x\bar{\mathbf{R}}_x\hat{\mathbf{D}}_x\) under uniform \(\kappa=0.4\) inversion, 500-trial ULA DOA RMSE (`M=10, K=5, 0 dB`) climbs steeply from `0.306°` at \(\sigma_\varepsilon=0\) to `0.459°` at \(\sigma_\varepsilon=0.20\) and `0.584°` at \(\sigma_\varepsilon=0.30\) (`upgrade1_blind_calibration.json`), confirming the engineering bottleneck in TSP 2025 Section V-F.
3. **Sparse-array short-snapshot reversal & high-correlation bias**: On 10-sensor nested (`{1..6,12,18,24,30}`) and extended coprime (`{0,3,5,6,9,10,12,15,20,25}`) arrays with 12 sources (`-60°` to `60°`), 500-trial benchmarks (`upgrade3_ieee_benchmark.json`) show that direct and reconstructed 1.5-bit coarray MUSIC agree within `0.01°` at \(P=200\), yet **raw inversion fails worse than direct MUSIC at short snapshots** (\(P=25\) nested `0 dB`: median `6.62°` / failure `0.67` vs. direct `5.67°` / `0.58`; `10 dB, P=40`: `3.06°` vs. `0.85°`). Conversely, under closely packed asymmetric sectors (`k6_asym` \(5^\circ\text{--}30^\circ\) with \(\max|\rho|=0.972\); `k12_asym` \(-10^\circ\text{--}45^\circ\) with \(\max|\rho|=0.654\)), direct coprime coarray MUSIC exhibits an asymptotic bias of `0.324°` (`k6_asym`) and `7.585°` (`k12_asym`).

---

## 2. Blind Per-Sensor Calibration, Power Recovery, and Asymmetric Inversion

### Algorithm & Closed-Form Variance Bounds
Given known comparator voltages \(\Lambda_q\) on sensor \(q\), the empirical dead-zone zero fraction \(\hat p_{0,q}\) computed over real and imaginary rails yields the per-sensor normalized threshold and component standard deviation estimates:

\[\hat\kappa_q = Q^{-1}\!\left(\frac{1-\hat p_{0,q}}{2}\right), \qquad \hat\sigma_q = \frac{\Lambda_q}{\hat\kappa_q},\]

which 1-bit quantization (\(\Lambda_q = 0\)) cannot perform in principle. Pairwise correlations \(\hat\rho_{jk}^R, \hat\rho_{jk}^I\) are then recovered from \(\mathrm{Re}([\hat{\mathbf{R}}_y]_{jk})\) and \(\mathrm{Im}([\hat{\mathbf{R}}_y]_{jk})\) by solving \(g(\rho, \hat\kappa_j, \hat\kappa_k) = y\) via vectorized safeguarded Newton–Bisection (`invert_asymmetric`, `<1e-11` tolerance).

- **Theorem 1 (Blind Threshold & Power CRB)**: Under circular complex Gaussian snapshots of length \(P\),
  \[\mathrm{CRB}(\hat\sigma_q) = \frac{\sigma_q^2}{\kappa_q^2}\,\frac{p_{0,q}(1-p_{0,q})}{8P\,\phi(\kappa_q)^2}.\]
  Across 500 Monte Carlo trials (`upgrade1_blind_calibration.json`), empirical relative stds match CRB tightly: `0.0811` vs. CRB `0.0785` at \((\kappa=0.4, P=200)\), `0.0343` vs. `0.0351` at \((0.4, 1000)\), and `0.0240` vs. `0.0238` at \((0.8, 1000)\).
- **Theorem 2 (Plug-in Asymptotic Variance & Control-Variate Cancellation)**: Using the exact joint covariance of \((\hat S_{jk}, \hat p_{0,j}, \hat p_{0,k})\) and the multivariate delta method (`asymptotic_var_asymmetric_rho`), plug-in estimation at \((u_j=0.3, u_k=0.7, P=1000)\) achieves empirical stds `0.0278 / 0.0234 / 0.0127` at \(\rho=0.2, 0.5, 0.8\), matching closed-form predictions `0.0277 / 0.0228 / 0.0130`. Because \(\mathrm{Cov}(Q_j Q_k, \mathbb{I}[Q_j=0]) = -g(\rho, u_j, u_k)p_{0,j} < 0\) cancels common dead-zone fluctuation, **blind plug-in estimation achieves `40%` lower std than known-threshold inversion (`0.0218`) at \(\rho=0.8\)**.
- **Proposition 1 (First-Order DC-Offset Immunity)**: Under normalized comparator DC offset \(\delta = \Delta/\sigma\), \(p_0(\kappa,\delta) = \Phi(\kappa-\delta)-\Phi(-\kappa-\delta) = p_0(\kappa,0) - \kappa\phi(\kappa)\delta^2 + \mathcal{O}(\delta^4)\), whose linear term vanishes identically.

### Experimental Validation
- **TSP Fig. 9 Mismatch Repaired (`upgrade1_blind_calibration.json`, 500 trials)**: Under random per-sensor scale perturbation up to \(\sigma_\varepsilon=0.30\), `blind_asym_corr` remains completely flat (`0.305° -> 0.301° -> 0.306°`), `blind_asym_scaled` stays at `0.316° -> 0.312° -> 0.321°` (versus `tsp_recon_scaled` climbing to `0.584°`), and blind std recovery keeps `7.6%–8.5%` relative RMSE without pilots.
- **Heterogeneous Channel Gains**: With log-normal gains \(g_q=\exp(\varepsilon_q)\) (\(\sigma_g=0.40\), fixed \(\Lambda=0.4\sigma_0\), `5 dB`), unnormalized full-precision covariance degrades to `0.498°`, direct 1.5-bit to `0.288°`, nominal \(\kappa=0.4\) inversion to `0.251°`, while `blind_asym_corr` reaches `0.239°` and blindly estimates every channel’s relative gain (`8.1%` relative RMSE).
- **Causal Blockwise Tracking (500 trials)**: On 10-sensor ULA (`february_threshold.json`) and 12-source nested/coprime arrays (`sparse_extensions.json`) across stepping SNR blocks `[-10, -10, 0, 0, 10, 10] dB`, updating \(\Lambda_{\text{next}} = \Lambda_{\text{curr}}(0.4/\hat\kappa)\) clipped to \([0.2, 5]\) restores \(\kappa\in[0.400, 0.402]\) immediately after every step without requantizing stored blocks, matching known-variance DOA accuracy (`0.219°` vs `0.220°` on ULA block 6; `0.240°` vs `0.237°` on nested block 6; `0.392°` vs `0.392°` on coprime block 6) and outperforming frozen thresholds and 1-bit across all settled blocks.

---

## 3. Coarray Zero-Lag Bias & Pre-Inversion Shrink-PSD Estimator

### Zero-Lag Coarray Mechanism & Convexity Analysis
Expanding \(g(\rho,\kappa) = c(\kappa)\rho + \mathcal{O}(\rho^3)\) with \(c(\kappa) = \frac{2}{\pi}e^{-\kappa^2}\), the 1.5-bit output covariance satisfies

\[\mathbf{R}_y = c(\kappa)\bar{\mathbf{R}}_x + \big[(1-p_0(\kappa)) - c(\kappa)\big]\mathbf{I}_M + \mathcal{O}(\rho_{\max}^3).\]

At \(\kappa=0.4\), \(c=0.5425\), diagonal variance \(1-p_0=0.6892\), leaving a zero-lag excess of **`0.1467`** (effective noise floor `0.2704`). While this excess acts as benign diagonal loading on a ULA, difference-coarray vectorization maps lag-0 into a non-identity Hankel matrix after spatial smoothing, explaining direct coprime asymptotic bias (`7.585°` on `k12_asym`).

To eliminate both short-snapshot breakdown and asymptotic bias with zero tuning hyperparameters, **`recover_shrink_psd`** applies analytical Ledoit–Wolf shrinkage to the **quantized** sample covariance prior to inversion, \(\hat{\mathbf{R}}_y^{\text{LW}} = (1-\hat\lambda)\hat{\mathbf{R}}_y + \hat\lambda\mu\mathbf{I}_M\), followed by exact lookup inversion \(g^{-1}(\cdot, \kappa)\) and PSD cone projection.
- **Proposition 3 (Pre-Inversion vs. Post-Inversion Shrinkage)**: Because \(g^{-1}(y,\kappa)\) is strictly convex on \(y>0\), large finite-snapshot fluctuations get nonlinearly amplified by the steep upper slope before linear shrinkage in post-inversion regularization. Shrinking *before* inversion pulls off-diagonal correlations toward the linear core first, suppressing convex variance inflation and eliminating negative eigenvalues prior to PSD projection.

### 500-Trial Ablation, Asymptotic Bias Removal, and Non-MUSIC Baselines
- **Ablation (`exp4_shrink_ablation.json`, 500 trials, 12 sources)**: PSD projection alone barely changes short-snapshot medians (`Nested 0 dB, P=40`: raw `3.53°` vs. `Recon+PSD` `3.47°`), whereas shrinkage drives the rescue (`Post-Shrink+PSD` `1.45°`, **`Pre-Shrink+PSD` `1.29°`**, `Direct` `1.45°`). Across all short-snapshot cells, `Pre-Shrink+PSD` achieves `0.0000` negative-eigenvalue energy ratio prior to projection (vs. `0.0085–0.0124` for unshrunk inversion) and beats both Direct and Raw Recon (`Nested 10 dB, P=25`: `3.74°` vs. `4.85°` Direct / `6.32°` Raw; `Coprime 10 dB, P=25`: `1.91°` vs. `2.39°` Direct / `5.49°` Raw).
- **Asymptotic High-Correlation Recovery (`upgrade2_shrink_psd_coarray.json`)**: As \(P\to\infty\), \(\hat\lambda=\mathcal{O}(1/P)\to 0\), reducing `coprime k6_asym` (`0.324°`) and `coprime k12_asym` (`7.585°`) direct biases cleanly to **`0.000°`**.
- **Non-MUSIC Baselines (`exp3_nonmusic_baseline.json`, 500 trials)**: On the 10-sensor nested array (\(L_s=30\), unit-redundancy outer lags), `Shrink-PSD MUSIC` outperforms pure-NumPy covariance-domain `Coarray IAA` and `Coarray SPICE` across all snapshot counts (`0 dB, P=25`: `4.37°` vs. `6.39°` / `9.16°`; `P=40`: `1.26°` vs. `4.12°` / `8.04°`) while running **`3.6×` faster than IAA and `6.6×` faster than SPICE** (`1.25 ms` vs. `4.48 ms` / `8.29 ms`). On the higher-redundancy coprime array (\(L_s=18\)), feeding `Shrink-PSD` covariances to `Coarray SPICE` lowers ultra-short-snapshot medians (`10 dB, P=25`: `1.29°` vs. `1.79°`), at `12.2×` CPU cost (`4.12 ms` vs. `0.34 ms`) and slightly higher `P=60` failure rate (`0.142` vs. `0.060`).

---

## 4. Quantized DOA-CRB, 1 / 1.5 / 2-Bit Trade-Offs, and Model Robustness

### Stochastic & Conditional Quantized DOA-CRB (`src/crb.py`, `results/exp1_doa_crb.json`)
Applying the Slepian–Bangs Fisher Information Matrix to the exact quantized covariance \(\mathbf{R}_y(\boldsymbol{\theta}, \mathbf{p})\) yields a unified **Stochastic Q-CRB** valid for both ULA (\(K<M\)) and underdetermined sparse coarrays (\(K>M\)), supplemented by an exact per-snapshot multinomial conditional Q-CRB for ULA.
- **Low-SNR (\(-20\text{ dB}\)) Efficiency Verification**: Numerical Q-CRB / unquantized-CRB ratios match exact theory \(d(\kappa)/c(\kappa)\): `1.568–1.587` vs. \(\pi/2 = 1.571\) (`+1.96 dB`) for 1-bit; `1.269–1.283` vs. `1.270` (`+1.04 dB`) for 1.5-bit (\(\kappa=0.4\)); and `1.162–1.173` vs. `1.163` (`+0.65 dB`) for 2-bit (\(\kappa=0.7\)).
- **500-Trial Empirical vs. Q-CRB Alignment**: On 12-sensor ULA (`K=6, P=200, 0.01°` fine grid), 1/1.5/2-bit MUSIC tightly tracks its respective Stochastic Q-CRB error floor up to `20 dB` (`1-bit`: `0.253°` vs. CRB `0.231°`; `1.5-bit`: `0.157°` vs. `0.148°`; `2-bit`: `0.118°` vs. `0.112°`; unquantized `0.0118°` vs. `0.0119°`). On 10-sensor sparse arrays (`K=12, P=200, 10 dB`), Stochastic Coarray Q-CRB bounds sit at `0.225° / 0.166° / 0.143°` (nested) and `0.318° / 0.229° / 0.193°` (coprime), mirroring 500-trial empirical medians (`0.304° / 0.246° / 0.226°` and `0.496° / 0.382° / 0.352°`).

### Hardware Fairness & 1 / 1.5 / 2-Bit Benchmark (`upgrade3_ieee_benchmark.json`, `exp3_nonmusic_baseline.json`)
While fixed-width uncoded buses carry 2 bits/rail for both 3-level (1.5-bit) and 4-level (2-bit) outputs, 1.5-bit requires **`33%` fewer comparators per rail (`2` vs. `3`)**, achieves entropy rate \(\log_2 3 = 1.585\) bits/component (`H(0.4) = 1.583` bits vs. `1.999` bits for 2-bit), and spends **`31.1%` of samples in the dead-zone zero state** where switching power vanishes. Yet across 500 trials (`K=12, P=200, 10 dB`), 1.5-bit closes most of the 1-bit-to-2-bit gap (`nested`: `0.304° -> 0.246°`, `-19%`, vs. `0.226°` for 2-bit; `coprime`: `0.496° -> 0.382°`, `-23%`, vs. `0.352°`), and at `0 dB, P=25` nested snapshots, `Shrink-PSD 1.5-bit` achieves `0.472` failure rate—matching 2-bit (`0.474`) and beating 1-bit (`0.656`).

### Signal-Model & Hardware Non-Ideality Robustness (`exp2_robustness_suite.json`, 500 trials)
1. **Unequal-Power Sources (\(\Delta P \in [0, 9]\text{ dB}\))**: On weak sources at \(\Delta P=9\text{ dB}\) (ULA `K=6`), 1.5-bit Shrink-PSD (`0.642°`) and Blind Asym. (`0.631°`) nearly halve 1-bit median error (`1.145°`); on sparse arrays (`nested 6 dB`: `0.591°` vs. 1-bit `2.927°`; `coprime 9 dB`: `2.610°` vs. Blind `3.678°` / 1-bit `6.654°`), Shrink-PSD significantly protects weak sources.
2. **Non-Gaussian Modulations (QPSK & 16-QAM)**: Even at the extreme `K=2, 10 dB` discrete-constellation limit (`QPSK` \(\hat\kappa=0.434\)), `blind_asym_1p5` (`0.074°`) outperforms nominal inversion (`0.079°`). By `K=6` and `K=12`, multi-source superposition aligns zero-rate estimates (`0.384–0.397`) and DOA accuracy within `0.004°–0.019°` of circular complex Gaussian sources.
3. **Comparator DC Offset**: Across independent per-rail DC offsets up to \(\sigma_\delta/\sigma = 0.10\), zero-rate threshold bias stays within `0.002` (`0.398` vs. `0.400`), blind std relative RMSE stays at `8.0%–8.4%`, and nested DOA RMSE stays flat (`0.271°` to `0.279°`), confirming Proposition 1’s first-order immunity.

---

## 5. Verification & Reproducibility

Every mathematical derivation, CRB Jacobian/ratio, sparse solver, 500-trial JSON output, and 9 double-column IEEE vector figure sets (`.pdf`, `.eps`, `.png` in `figures/`) is automatically verified with zero `scipy` dependency via:

```bash
python verify_all.py
```

The current repository passes all four verification stages (`quantizer math`, `arrays and MUSIC`, `CRB and IEEE extensions`, `output JSON and figures`) with exit code `0`.
