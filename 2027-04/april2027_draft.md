# Array-Based Sensing with Low-Bit-Resolution Data Samples

April 2027 draft. Student: Yuxi LIU (26051684g). Supervisor: LIU Wei.

This file is the writing block named in the programme of work: the signal model, the threshold rule, the sparse-array results, and the limits. Cover page, originality statement, and the oral are left for May. The numbers come from the Monte Carlo already run for November 2026 through February 2027, and from the 100-trial sparse-array set completed this month (`2027-04/results/april_monte_carlo.json`). A trial is counted as a failure when the root-mean-square error of the sorted angle estimates exceeds 5°.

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

The arrays are the 10-element nested array at positions \(1,2,3,4,5,6,12,18,24,30\) and the extended coprime array at \(0,3,5,6,9,10,12,15,20,25\). Twelve sources sit at \(-60+(i-1)\cdot(120/11)\) degrees, the geometry used in the 2024 conference paper. Both coarrays are long enough for twelve sources. The comparator uses the known component variance at \(\kappa=0.4\). Each configuration has 100 independent trials (seed 202704). March had already located the split with 40 trials; the boundaries below are the 100-trial ones. Direct and reconstructed MUSIC are called separated when their median direction errors differ by at least 0.15°.

On this geometry the largest off-diagonal \(|\rho|\) is 0.282 at −10 dB, 0.478 at 0 dB, 0.513 at 10 dB, and 0.517 at 20 dB, on both arrays. The 1.5-bit map is close to linear over that range.

At 200 snapshots the two methods do not separate at any signal-to-noise ratio from −10 dB to 20 dB. The largest median gap is under 0.02°. Root-mean-square errors agree to 0.01°. Failure rates agree as well: 0.03 on the nested array at −10 dB, 0.07 on the coprime array at −10 dB, and 0 from −5 dB upward (`2027-04/figures/failure_vs_snr.png`). Median errors level off near 0.24° (nested) and 0.38° (coprime).

They separate when the record is short. At 0 dB and at 10 dB, on both arrays, the median-error gap stays above 0.15° for 25 and 40 snapshots and falls below it at 60 snapshots. Reconstruction is the worse of the two. Medians, degrees:

| Array | SNR | 25 snapshots, direct / recon. | 40 snapshots, direct / recon. |
| --- | ---: | --- | --- |
| Nested | 0 dB | 6.06 / 7.27 | 1.93 / 3.37 |
| Nested | 10 dB | 5.18 / 6.82 | 0.78 / 3.29 |
| Coprime | 0 dB | 4.05 / 5.28 | 1.19 / 1.41 |
| Coprime | 10 dB | 2.76 / 6.00 | 0.96 / 1.20 |

The failure rates in the same cells are 0.62 / 0.75, 0.52 / 0.73, 0.45 / 0.53, and 0.39 / 0.56 at 25 snapshots, and 0.34 / 0.38, 0.24 / 0.39, 0.22 / 0.32, and 0.15 / 0.34 at 40 snapshots. At 60 snapshots the medians have met, but the failure rate of reconstruction is still higher (nested 0 dB: 0.12 against 0.20; coprime 10 dB: 0.07 against 0.18). By 100 snapshots the failure rate is 0 or 0.02, and by 200 snapshots it is 0 at both 0 dB and 10 dB. The vertical line in `2027-04/figures/failure_vs_snapshots.png` and `2027-04/figures/doa_vs_snapshots.png` is drawn at 40 snapshots, the last grid point at which the median errors are separated.

Root-mean-square error and the median answer different questions on the coprime array. At 10 dB and 25 snapshots the medians are 2.76° and 6.00°, while the root-mean-square errors are 5.52° and 6.93°. A few trials with very large errors still raise the square well above the median. Reporting only the root-mean-square error would hide the fact that the typical trial is a few degrees off, and would also make the 40-snapshot coprime gap look larger than the median gap that was used to mark the split. Both numbers are kept.

With enough snapshots the covariance fit does separate, in the other direction, and the angles do not. At 400 snapshots and 10 dB the off-diagonal correlation error is about 0.47 for the direct covariance and 0.28 for the reconstructed covariance, while the median direction errors agree (0.17° nested, 0.28° coprime). Inversion pulls the scale of \(R_y\) back toward \(R_x\). On this geometry that correction does not move the spatially smoothed subspace enough to change the angles.

The 40-trial run in March had drawn the nested 10 dB line and the coprime 0 dB line at 25 snapshots rather than 40. Those two cells sit close to the 0.15° rule, and the error distribution has a heavy tail, so 40 trials moved the median. The dissertation uses the 100-trial line: both arrays, both at 0 dB and at 10 dB, separate for 40 snapshots and below.

## 4. Limits

The comparison is for this 12-source geometry. Because \(|\rho|\) saturates near 0.52, a different angle set that packs the sources and pushes \(|\rho|\) toward 0.9 could move the signal-to-noise boundary. That case was not part of the assigned experiment, and it is not claimed here.

Lemma 4 of the 2025 paper says that, for small \(|\rho|\) and equal sensor power, the quantized covariance is a scaled copy of the unquantized covariance plus a multiple of the identity, so a uniform array keeps the same eigenvectors. After coarray vectorization and spatial smoothing that constant is no longer an identity load. The shared-eigenvector argument therefore does not transfer by itself. On the geometry actually simulated, the map is still nearly linear and the two coarray estimators agree once the sample correlation is stable. The place they come apart is short records: sample correlations fall outside the range of \(g\), the inversion clips them, and both the median error and the failure rate get worse for reconstruction than for the direct covariance. From 60 snapshots the medians agree; the failure rate of reconstruction stays a little higher until about 100 snapshots.

The moment-information maximizer is not a direction threshold. Replacing 0.4 by \(\kappa_F\) made the two-source, 10 dB uniform-array error worse. The zero-rate rule realizes a chosen target, and that target remains 0.4. It is late by one block when the power jumps, and it does not requantize stored blocks. In the noisy-variance reference trial on the 10-element array, normalized correlation reconstruction shows no split from direct MUSIC up to \(\sigma_\varepsilon=0.20\), whereas rescaling the reconstructed correlation matrix by the noisy sensor standard deviations \(\hat{\mathbf{D}}_x\bar{\mathbf{R}}_x\hat{\mathbf{D}}_x\) reproduces the steep degradation observed in Figure 9 of the 2025 journal paper.

Uniform-array root-mean-square errors sit 0.02° to 0.06° away from the two 10 dB figures quoted in the journal. TSP 2025 Section V-A specifies 500 Monte Carlo runs, a 0.1° grid, and gradient-descent polynomial inversion, whereas our baseline uses 200 runs (100 for the SNR sweep) with parabolic peak interpolation and bivariate-normal table inversion; the figures serve as an ordering check rather than a digit-level match. Coarray peaks are reported on a 0.1° grid. The split marked above is several degrees, so the missing parabolic step does not create it.

All of the trials are Monte Carlo draws from the circular complex Gaussian model. There is no measured radio front-end. Sources stay uncorrelated and equal in power. One hundred trials fix a failure rate to about 0.05 in the worst cells; they do not replace the longer runs a journal would use for a root-mean-square error in the far tail. The May revision can add the cover, the declaration, and any extra geometry the supervisor asks for. It should not move the operating threshold from 0.4 to \(\kappa_F\), and it should not put the 2024 polynomial back in as the reconstruction.
