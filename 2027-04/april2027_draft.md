# Array-Based Sensing with Low-Bit-Resolution Data Samples

April 2027 draft. Student: Yuxi LIU (26051684g). Supervisor: LIU Wei.

This file is the writing block named in the programme of work: the signal model, the threshold rule, the sparse-array results, and the limits. Cover page, originality statement, and the oral are left for May. The numbers come from the Monte Carlo already run for November 2026 through February 2027, from the 300-trial sparse-array set completed this month (`2027-04/results/april_monte_carlo.json`), and from the 200-trial sparse-array tracking and high-correlation extensions (`2027-04/results/sparse_extensions.json`). A trial is counted as a failure when the root-mean-square error of the sorted angle estimates exceeds 5°.

## 1. Model

The array follows the far-field narrowband model in Lu, Liu, and Alomainy, IEEE Transactions on Signal Processing, 2025. With \(K\) sources and \(M\) sensors,

\[
\mathbf{x}(t) = \mathbf{A}(\boldsymbol{\theta})\,\mathbf{s}(t) + \mathbf{n}(t).
\]

The sources are uncorrelated, circular complex Gaussian, and of equal power. The noise is spatially white with variance 1. The signal-to-noise ratio is the power of one source. Sensor positions are in units of a half wavelength, so the \(m\)-th entry of a steering vector is \(\exp(-j\pi p_m \sin\theta)\).

A 1.5-bit measurement quantizes the real part and the imaginary part separately. The comparator returns \(+1\) above \(\Lambda\), \(0\) inside \([-\Lambda,\Lambda]\), and \(-1\) below \(-\Lambda\). The complex snapshot is \((Q(\mathrm{Re})+jQ(\mathrm{Im}))/\sqrt{2}\). The normalized threshold is \(\kappa=\Lambda/\sigma\), where \(\sigma\) is the standard deviation of the component being quantized. When the sensor power \(p\) is known, \(\sigma=\sqrt{p/2}\) and \(\Lambda=\kappa\sigma\). One-bit quantization is the same rule at \(\kappa=0\): only the sign is kept.

For two jointly normal components with correlation \(\rho\), the expected product of the ternary outputs is a scalar map \(g(\rho,\kappa)\). It is the bivariate normal probability

\[
g(\rho,\kappa)=2\big[\Phi_2(-\kappa,-\kappa;\rho)-\Phi_2(-\kappa,-\kappa;-\rho)\big].
\]

The Hermite series in the 2025 paper is the same integral. At \(\kappa=0.4\), truncating that series at order 10 leaves a maximum absolute error of \(3.9\times 10^{-4}\) for \(|\rho|\le 0.9\). At \(\kappa=0\) the map reduces to \((2/\pi)\arcsin\rho\). Reconstruction inverts \(g(\cdot,\kappa)\) on the real part and on the imaginary part of the sample correlation. The 2024 conference fit, which replaces this inversion by \(\sin(R_y/f(\alpha))\) with a quadratic \(f\) that does not depend on \(\rho\), is not used.

Three covariances are passed to MUSIC. The first is the sample covariance of the unquantized snapshots. The second is the sample covariance of the quantized snapshots, with no inversion (direct). The third is that quantized covariance after the 2025 inversion (reconstruction). On a uniform line the MUSIC grid is 0.1° with parabolic interpolation of each peak. On a nested or coprime array the covariance is vectorized onto the hole-free central difference coarray, spatially smoothed, and searched on the same 0.1° grid without the parabolic step. Direction error is the root-mean-square error after both angle sets are sorted.

The November check uses the journal’s known-variance setting \(\kappa=0.4\). On a 10-element uniform array, 200 snapshots, and 200 trials, the root-mean-square errors in degrees are:

| Case | Unquantized | Direct 1-bit | Recon. 1-bit | Direct 1.5-bit | Recon. 1.5-bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 sources, −10 dB | 0.51 | 0.82 | 0.82 | 0.66 | 0.66 |
| 2 sources, 10 dB | 0.032 | 0.115 | 0.116 | 0.081 | 0.084 |
| 6 sources, −10 dB | 0.76 | 1.36 | 1.36 | 1.06 | 1.05 |
| 6 sources, 10 dB | 0.051 | 0.336 | 0.337 | 0.225 | 0.224 |

The journal quotes, at 10 dB, direct 1-bit / 1.5-bit errors of 0.151° / 0.064° for two sources and 0.270° / 0.171° for six sources. The ordering matches. The absolute gap is about 0.02° to 0.06°, which is expected: TSP 2025 Section V-A uses 500 Monte Carlo trials, a 0.1° grid without parabolic peak interpolation, and a 10th-order gradient-descent polynomial inversion, whereas our baseline uses 200 trials with parabolic peak interpolation and bivariate-normal table inversion. The failure rate is 0 in all four rows. On the 12-element, 6-source signal-to-noise curve (100 trials), direct and reconstructed 1.5-bit errors lie on top of each other from −10 dB to 20 dB (0.71°, 0.36°, 0.23°, 0.18°, 0.16°, 0.15°, 0.15°). The only nonzero failure rate in that uniform-array set is 0.01, for 1-bit at −10 dB, and it is the same with or without reconstruction.

## 2. Threshold rule

The comparator is one voltage for the whole array. For a single correlation, the information in the product moment is \((\partial g/\partial\rho)^2/\mathrm{Var}(Q_i Q_j)\). Price’s theorem gives the derivative

\[
\frac{\partial g}{\partial\rho}
= \frac{1}{\pi\sqrt{1-\rho^2}}
\left[\exp\!\left(\frac{-\kappa^2}{1+\rho}\right)+\exp\!\left(\frac{-\kappa^2}{1-\rho}\right)\right].
\]

The full nine-cell multinomial information is computed only as a check. After each curve is scaled by its own maximum, the peaks are:

| \(\rho\) | Full information | Moment information |
| ---: | ---: | ---: |
| 0.2 | 0.62 | 0.58 |
| 0.5 | 0.60 | 0.40 |
| 0.8 | 0.46 | 0.20 |

The journal value 0.4 is the moment peak at \(\rho\approx 0.5\). Stronger correlation moves that peak down. The conference voltages 0.15 and 0.3 lie on this \(\kappa\) axis only when the component standard deviation is 1. They are not retuned when the signal-to-noise ratio changes, and they are not used as operating points below.

On a 10-element uniform array the same \(\kappa\) has to serve every sensor pair, so the moment information is summed over the off-diagonal real and imaginary parts. The maximizer \(\kappa_F\) stays near 0.56–0.60 whenever many pairs are weakly correlated. It drops when the array is small and the sources are strong: two sources at 10 dB give \(\kappa_F=0.16\). Direction error does not follow that drop. At that one point, \(\kappa=0.4\) has root-mean-square error 0.077° and \(\kappa_F=0.16\) has 0.094° (120 trials, 200 snapshots, failure rate 0). Everywhere else in the December–January table the two errors differ by at most a few hundredths of a degree. The correlation-information maximizer is therefore not used in place of 0.4 for direction finding. The target kept by the update below is 0.4.

When the sensor power is unknown, the fraction of exact zeros estimates the current \(\kappa\). For a normal component that fraction equals \(2\Phi(\kappa)-1\), and the estimate inverts it, pooling the real and imaginary zeros. On the 10-element array, six sources, 0 dB, 200 snapshots, and 100 trials, the estimates of 0.2, 0.4, 0.6, and 0.8 are 0.199, 0.402, 0.600, and 0.799, with standard deviations from 0.007 to 0.017.

The update is causal. The voltage for a block is fixed before that block is taken, and earlier blocks are not requantized. The next voltage is the current voltage times \(0.4/\hat\kappa\), with the factor clipped to \([0.2,5]\). Starting from the voltage that would be correct at 0 dB, and with the true signal-to-noise ratio stepping through \(-10,-10,0,0,10,10\) dB, the normalized threshold and the direction error in degrees are:

| Block | SNR | True \(\kappa\) after the update | Zero-rate \(\hat\kappa\) | Updated | Frozen voltage | Known variance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | −10 | 0.837 | 0.835 | 1.13 | 1.13 | 1.10 |
| 2 | −10 | 0.401 | 0.402 | 1.07 | 1.10 | 1.09 |
| 3 | 0 | 0.191 | 0.190 | 0.36 | 0.32 | 0.32 |
| 4 | 0 | 0.402 | 0.403 | 0.31 | 0.31 | 0.31 |
| 5 | 10 | 0.135 | 0.135 | 0.29 | 0.29 | 0.22 |
| 6 | 10 | 0.401 | 0.401 | 0.22 | 0.28 | 0.21 |

The zero rate reads the threshold that was actually used. Because the voltage is one block late, \(\kappa\) leaves 0.4 on the block where the power jumps, and returns on the next block. Once it has returned, the direction error matches the known-variance estimator. A voltage frozen at the 0 dB setting is right only at 0 dB; at 10 dB it remains at 0.28° while the updated rule reaches 0.22°. The failure rate on these six blocks is 0.

The journal’s Section V-F trial is kept as a reference and is not the update. Each sensor’s standard deviation is multiplied by \(1+\varepsilon\) with \(\varepsilon\) normal of standard deviation up to 0.2, the comparator is set from that wrong scale at \(\kappa=0.4\), and the inversion still assumes 0.4. On a 10-element array, five sources, 0 dB, and 200 snapshots, direct MUSIC and the normalized correlation matrix \(\bar{\mathbf{R}}_x\) both stay between 0.29° and 0.33° (diagonal normalization absorbs per-sensor scale errors). When the receiver instead rescales \(\bar{\mathbf{R}}_x\) by its noisy standard deviations \(\hat{\mathbf{D}}_x\bar{\mathbf{R}}_x\hat{\mathbf{D}}_x\) as in Eq. (32) of the journal paper, the error rises steeply with \(\sigma_\varepsilon\) from 0.309° at \(\sigma_\varepsilon=0\) to 0.436° at \(\sigma_\varepsilon=0.15\) and 0.468° at \(\sigma_\varepsilon=0.20\), reproducing the steep degradation of Figure 9 in the journal paper.

## 3. Sparse-array results

The arrays are the 10-element nested array at positions \(1,2,3,4,5,6,12,18,24,30\) and the extended coprime array at \(0,3,5,6,9,10,12,15,20,25\). Twelve sources sit at \(-60+(i-1)\cdot(120/11)\) degrees, the geometry used in the 2024 conference paper. Both coarrays are long enough for twelve sources. The comparator uses the known component variance at \(\kappa=0.4\), alongside direct and reconstructed 1-bit baselines. Each configuration has 300 independent trials (seed 202704). March had already located the split with 40 trials; the boundaries below are the 300-trial ones. Direct and reconstructed 1.5-bit MUSIC are called separated when their median direction errors differ by at least 0.15°.

On this geometry the largest off-diagonal \(|\rho|\) is 0.282 at −10 dB, 0.478 at 0 dB, 0.513 at 10 dB, and 0.517 at 20 dB, on both arrays. The 1.5-bit map is close to linear over that range.

At 200 snapshots, 1.5-bit consistently outperforms 1-bit across the entire SNR range, while direct and reconstructed 1.5-bit MUSIC do not separate at any signal-to-noise ratio from −10 dB to 20 dB. The largest median gap between direct and reconstructed 1.5-bit is under 0.01°. At −10 dB, failure rates are 0.06 for 1.5-bit (both direct and reconstructed, nested and coprime) versus 0.24 / 0.24 (nested) and 0.21 / 0.21 (coprime) for 1-bit (`2027-04/figures/failure_vs_snr.png`). From −5 dB upward, 1.5-bit failure rates are 0 (save a single 1/300 = 0.003 trial at 0 dB nested and −5 dB coprime). From 0 dB to 20 dB, median errors level off near 0.23°–0.26° (nested 1.5-bit) and 0.38°–0.43° (coprime 1.5-bit), compared with 0.29°–0.32° and 0.49°–0.56° for 1-bit.

They separate when the record is short. At 0 dB and 10 dB, the median-error gap stays above 0.15° up to 40 snapshots on the nested array and up to 25 snapshots on the coprime array. Reconstruction is the worse of the two, and 1-bit degrades substantially faster. Medians, degrees (with 1-bit direct medians in the last column):

| Array | SNR | 25 snapshots, direct / recon. | 40 snapshots, direct / recon. | 25 snapshots, 1-bit direct |
| --- | ---: | --- | --- | ---: |
| Nested | 0 dB | 5.06 / 6.60 | 1.13 / 3.40 | 6.55 |
| Nested | 10 dB | 4.82 / 6.68 | 0.82 / 3.37 | 6.51 |
| Coprime | 0 dB | 2.42 / 5.58 | 1.17 / 1.30 | 5.99 |
| Coprime | 10 dB | 1.80 / 4.97 | 0.95 / 1.07 | 5.64 |

The 1.5-bit failure rates in the same cells are 0.50 / 0.70, 0.49 / 0.64, 0.42 / 0.55, and 0.34 / 0.50 at 25 snapshots (vs. 0.67, 0.66, 0.58, and 0.56 for direct 1-bit), and 0.22 / 0.37, 0.26 / 0.40, 0.26 / 0.30, and 0.13 / 0.24 at 40 snapshots. At 60 snapshots the medians have met, but the failure rate of reconstruction is still higher (nested 0 dB: 0.10 against 0.16; nested 10 dB: 0.08 against 0.13; coprime 10 dB: 0.05 against 0.10). By 100 snapshots the failure rate is 0 to 0.02, and by 200 snapshots it is 0 at both 0 dB and 10 dB. The vertical line in `2027-04/figures/failure_vs_snapshots.png` and `2027-04/figures/doa_vs_snapshots.png` is drawn at the last grid point at which the median errors separate (40 snapshots on nested, 25 on coprime).

Root-mean-square error and the median answer different questions on the coprime array. At 10 dB and 25 snapshots the medians are 1.80° and 4.97°, while the root-mean-square errors are 5.17° and 6.59°. A few trials with very large errors still raise the square well above the median. Reporting only the root-mean-square error would hide the fact that the typical trial is a few degrees off, and would also make the 40-snapshot coprime gap look larger than the median gap that was used to mark the split. Both numbers are kept.

With enough snapshots the covariance fit does separate, in the other direction, and the angles do not. At 400 snapshots and 10 dB the off-diagonal correlation error is 0.475 for direct 1.5-bit and 0.283 (nested) / 0.288 (coprime) for reconstructed 1.5-bit, while the median direction errors agree (0.17° nested, 0.28° coprime). Inversion pulls the scale of \(R_y\) back toward \(R_x\). On this geometry that correction does not move the spatially smoothed subspace enough to change the angles.

The causal zero-rate threshold update also transfers directly to these 12-source sparse arrays (`2027-04/results/sparse_extensions.json`, 200 trials, 200 snapshots per block, SNR stepping through \(-10,-10,0,0,10,10\) dB). After each power jump, \(\kappa\) returns to \(0.400\text{--}0.402\) on the very next block without requantizing earlier blocks. In block 2 (−10 dB), nested median error drops from 0.562° to 0.504° (known variance 0.499°, frozen 0.574°, direct 1-bit 1.062°) and coprime drops from 0.871° to 0.770° (known variance 0.768°, frozen 0.881°, direct 1-bit 1.138°). In block 6 (10 dB), tracking reaches 0.234° (nested) and 0.392° (coprime), matching known variance (0.232° and 0.389°) and beating frozen voltages (0.269° and 0.440°) and 1-bit (0.304° and 0.490°), with zero failures (`2027-04/figures/sparse_tracking.png`).

To stress the high-\(|\rho|\) boundary where Lemma 4's small-correlation assumption breaks, `2027-04/sparse_extensions.py` tests packed asymmetric geometries: `k6_asym` (\(5^\circ\text{--}30^\circ\), 5° step; \(\max|\rho|=0.972\) nested, \(0.911\) coprime at 20 dB) and `k12_asym` (\(-10^\circ\text{--}45^\circ\), 5° step; \(\max|\rho|=0.654\)). On exact asymptotic expectations (`SNR = 20 dB`), direct coarray MUSIC on the coprime array does exhibit bias (`0.324°` on `k6_asym` and `7.585°` on `k12_asym`) that 2025-map reconstruction eliminates (`0.000°` on both). In finite-snapshot Monte Carlo (`200` trials at `P = 200` and `P = 1000`), however, a sharp aperture dichotomy appears: on the nested array (half-length 29), both direct and reconstructed 1.5-bit MUSIC resolve all sources cleanly down to 0.129° (`k6_asym`) and 0.230° (`k12_asym`) at `P = 200`, `20 dB`, agreeing within 0.01°; on the shorter coprime array (half-length 17), even unquantized coarray MUSIC fails on these tightly packed sectors (`6.54°` median at `P = 1000`, `20 dB` for `k6_asym`; `16.47°` for `k12_asym`), and nonlinear inversion through the steep inverse slope of \(g\) near \(|\rho|\to 1\) amplifies sample variance and performs worse than direct MUSIC (`8.54°` vs. `6.69°` at `P = 1000`, `20 dB` on `k6_asym`, `2027-04/figures/high_corr_k6_asym.png`, `2027-04/figures/high_corr_k12_asym.png`).

## 4. Limits

The main 12-source comparison covers the uniform \([-60^\circ, 60^\circ]\) geometry where \(|\rho|\) saturates near 0.52, while the stress extension probes asymmetric sectors up to \(\max|\rho|=0.972\). Although asymptotic theory shows that high-correlation asymmetric coprime coarrays suffer bias under direct MUSIC, finite-snapshot simulations reveal that wherever the coarray aperture can stably resolve the packed sources (nested), direct 1.5-bit MUSIC remains virtually indistinguishable from reconstruction; where the coarray aperture is already stressed at finite snapshots (coprime), inversion amplifies estimation noise rather than rescuing the spectrum.

Lemma 4 of the 2025 paper says that, for small \(|\rho|\) and equal sensor power, the quantized covariance is a scaled copy of the unquantized covariance plus a multiple of the identity, so a uniform array keeps the same eigenvectors. After coarray vectorization and spatial smoothing that constant is no longer an identity load. The shared-eigenvector argument therefore does not transfer by itself. On the 12-source geometry actually simulated, the map is still nearly linear and the two coarray estimators agree once the sample correlation is stable. The place they come apart is short records: sample correlations fall outside the range of \(g\), the inversion clips them, and both the median error and the failure rate get worse for reconstruction than for the direct covariance (up to 40 snapshots on the nested array and 25 on the coprime array by the 0.15° median rule). From 60 snapshots the medians agree; the failure rate of reconstruction stays a little higher until about 100 snapshots.

The moment-information maximizer is not a direction threshold. Replacing 0.4 by \(\kappa_F\) made the two-source, 10 dB uniform-array error worse. The zero-rate rule realizes a chosen target, and that target remains 0.4; it transfers cleanly to 12-source sparse arrays, is late by one block when the power jumps, and does not requantize stored blocks. In the noisy-variance reference trial on the 10-element array, normalized correlation reconstruction shows no split from direct MUSIC up to \(\sigma_\varepsilon=0.20\), whereas rescaling the reconstructed correlation matrix by the noisy sensor standard deviations \(\hat{\mathbf{D}}_x\bar{\mathbf{R}}_x\hat{\mathbf{D}}_x\) reproduces the steep degradation observed in Figure 9 of the 2025 journal paper.

Uniform-array root-mean-square errors sit 0.02° to 0.06° away from the two 10 dB figures quoted in the journal. TSP 2025 Section V-A specifies 500 Monte Carlo runs, a 0.1° grid, and gradient-descent polynomial inversion, whereas our baseline uses 200 runs (100 for the SNR sweep) with parabolic peak interpolation and bivariate-normal table inversion; the figures serve as an ordering check rather than a digit-level match. Coarray peaks are reported on a 0.1° grid. The split marked above is several degrees, so the missing parabolic step does not create it.

All of the trials are Monte Carlo draws from the circular complex Gaussian model. There is no measured radio front-end. Sources stay uncorrelated and equal in power. Three hundred trials fix a failure rate to within roughly 0.03 in the worst cells (and 200 trials in the sparse extensions); they are stable for medians and failure rates, though extreme tail RMSE values at 25 snapshots remain sensitive to rare outlier trials. The May revision can add the cover, the declaration, and any extra formatting or literature expansion the supervisor asks for. It should not move the operating threshold from 0.4 to \(\kappa_F\), and it should not put the 2024 polynomial back in as the reconstruction.
