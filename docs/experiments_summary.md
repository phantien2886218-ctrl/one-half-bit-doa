# 全量 500-Trial 实验结果总汇（1.5-bit 量化 DOA 估计）

本文档合并原 `2027-05_upgrades/upgrades_summary.md` 与 `2027-06_ieee_submission/ieee_experiments_summary.md` 的全部核心结论，对应数据存于 [results/](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/results/)，出版级双栏矢量图存于 [figures/](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/figures/)。

---

## 一、核心升级 1：逐阵元盲门限/功率校准与非对称重构（Fig. 2）

- 对应脚本：[exp03_blind_calibration.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/experiments/exp03_blind_calibration.py) | 结果：[upgrade1_blind_calibration.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/results/upgrade1_blind_calibration.json) | 图：`figures/fig2_blind_crb_and_fig9.{pdf,eps,png}`
- **盲功率 CRB 验证（500 trials）**：$P=200,\kappa=0.4$ 时相对标准差实测 `0.0811` vs CRB `0.0785`；$P=1000,\kappa=0.4$ 时实测 `0.0343` vs CRB `0.0351`（$\kappa=0.8$ 时 `0.0240` vs `0.0238`）。
- **非对称插件相关估计方差（$(u_j=0.3,u_k=0.7),P=1000$）**：$\rho=0.2, 0.5, 0.8$ 时实测 `0.0278 / 0.0234 / 0.0127` 与闭式 Delta 公式 `0.0277 / 0.0228 / 0.0130` 吻合；$\rho=0.8$ 时因共模死区噪声抵消，**比已知 $(u_j,u_k)$ 理论值（`0.0218`）低 `40%`**。
- **彻底修平 TSP 2025 Fig. 9 崩溃曲线**（$M=10,K=5,P=200,0\text{ dB}$）：`tsp_recon_scaled` 从 `0.306°` 陡升至 `0.459°`（$\sigma_\varepsilon=0.20$）和 `0.584°`（$0.30$）；所提 `blind_asym_corr` 全程稳定在 `0.305° → 0.301° → 0.306°`，盲幅度相对 RMSE `7.6%–8.5%`。
- **未知非均匀通道增益 $g_q=\exp(\varepsilon_q)$（$\sigma_g=0.40, 5\text{ dB}$）**：`unquantized_raw = 0.498°`、`direct_1p5 = 0.288°`、`nominal_recon_1p5 = 0.251°`，所提 `blind_asym_corr` 保持 `0.239°`（增益盲恢复相对 RMSE `8.1%`）。

---

## 二、核心升级 2：共阵零滞后偏差与 Pre-Inversion Shrink-PSD（Fig. 3–4）

- 对应脚本：[exp04_shrink_psd_coarray.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/experiments/exp04_shrink_psd_coarray.py) | 结果：[upgrade2_shrink_psd_coarray.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/results/upgrade2_shrink_psd_coarray.json)、[exp4_shrink_ablation.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/results/exp4_shrink_ablation.json) | 图：`fig3_shrink_pre_vs_post_ablation`、`fig4_asymptotic_zero_bias`
- **零滞后偏置机理**：$\kappa=0.4$ 时 $c=0.5425, 1-p_0=0.6892$，零滞后多余项 `0.1467`（等效噪底 `0.2704`）。
- **Pre vs. Post-Inversion 消融（Nested `0 dB, P=40`，500 trials）**：`Raw Recon` `3.53°` → 仅 PSD 投影 `Recon+PSD` `3.47°` → `Post-Shrink+PSD` `1.45°` → **`Pre-Shrink+PSD` `1.29°`**；同时将反演前负特征值能量比从 `0.0085–0.0124` 全部消零至 `0.0000`。
- **高相关渐近偏差归零（$P\to\infty, 20\text{ dB}$）**：互质阵 `k6_asym`（`0.324°`）与 `k12_asym`（`7.585°`）的直接法偏差被 `Shrink-PSD` 彻底消除至 **`0.000°`**。

---

## 三、核心升级 3：1 / 1.5 / 2-bit 对照、量化 DOA-CRB 与 CPU 基准（Fig. 1, 5, 9）

- 对应脚本：[exp01_ula_coarray_crb.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/experiments/exp01_ula_coarray_crb.py)、[exp05_1_1p5_2bit_runtime.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/experiments/exp05_1_1p5_2bit_runtime.py) | 结果：[exp1_doa_crb.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/results/exp1_doa_crb.json)、[upgrade3_ieee_benchmark.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/results/upgrade3_ieee_benchmark.json)
- **低信噪比（-20 dB）DOA-CRB 效率比**：1-bit `1.568–1.587`（理论 `1.571`，`+1.96 dB`）、1.5-bit `1.269–1.283`（理论 `1.270`，`+1.04 dB`）、2-bit `1.162–1.173`（理论 `1.163`，`+0.65 dB`）。
- **12 阵元 ULA（6 源，$0.01^\circ$ 细网格，500 trials）vs. 随机 DOA-CRB**：
  - `10 dB`：Unq `0.039°` (`CRB 0.038°`)，1-bit `0.250°` (`0.237°`)，1.5-bit `0.159°` (`0.155°`)，2-bit `0.123°` (`0.120°`)
  - `20 dB`：Unq `0.0118°` (`0.0119°`)，1-bit `0.253°` (`0.231°`)，1.5-bit `0.157°` (`0.148°`)，2-bit `0.118°` (`0.112°`)
- **500-Trial 稀疏阵对比（$K=12, P=200, 10\text{ dB}$）**：Nested 1-bit `0.304°` → 1.5-bit `0.246°` → 2-bit `0.226°`；Coprime `0.496°` → `0.382°` → `0.352°`。Nested `0 dB, P=25` 上 `Shrink-PSD 1.5-bit` 失败率 **`0.472`** 追平 2-bit（`0.474`）。
- **CPU 单次耗时（TSP Section V-G Table I）**：Direct 1.5b `0.159 ms`（`31.4×`）、Table Recon 1.5b `0.201 ms`（**`24.9×`**）、Table Recon 2b `0.221 ms`（`22.6×`）、Shrink-PSD `0.273 ms`（`18.3×`）、Blind Asym `1.153 ms`（`4.3×`） vs TSP Alg. 1 `4.990 ms`（on-the-fly）/ `1.770 ms`（precomputed）。

---

## 四、非 MUSIC 基线、比特率公平性与模型/硬件鲁棒性（Fig. 6–8）

- 对应脚本：[exp06_nonmusic_baselines.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/experiments/exp06_nonmusic_baselines.py)、[exp07_robustness_suite.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/experiments/exp07_robustness_suite.py) | 结果：[exp3_nonmusic_baseline.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/results/exp3_nonmusic_baseline.json)、[exp2_robustness_suite.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/results/exp2_robustness_suite.json)
- **Coarray IAA / SPICE 对照（500 trials）**：Nested 阵上 `Shrink-PSD MUSIC` 全快拍胜出且仅耗时 `1.25 ms`（快 `3.6×–6.6×`）；Coprime 超短快拍 SPICE 中位数略优（`1.29°` vs `1.79°`）但耗时长 `12.2×` 且 $P=60$ 失败率更高。
- **硬件公平性**：1.5-bit 比较器比 2-bit 减少 **`33%`**（每支路 2 vs 3 个），信息熵率 $\log_2 3 = 1.585$ / $H(0.4)=1.583$ bits（vs `1.999` bits），且 **`31.1%`** 采样落入零电平死区消除切换功耗。
- **不等功率 / QPSK-16QAM / DC 失调（500 trials）**：$\Delta P=9\text{ dB}$ 弱源中位 ULA `0.631°` vs 1-bit `1.145°`、Coprime `Shrink-PSD 2.610°` vs 1-bit `6.654°`；$K\ge 6$ 时 QPSK/16-QAM DOA 仅距高斯 `0.004°–0.019°`；$\sigma_\delta/\sigma \le 0.10$ 时 DC 失调一阶免疫验证成立（Nested RMSE `0.271°–0.279°`）。
