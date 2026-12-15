# 三项 IEEE TSP 级核心升级总结

目录 `2027-05_upgrades/` 针对导师 IEEE TSP 2025 论文及稀疏阵共阵实验留下的核心痛点，完成了三项可直接写入学位论文和后续期刊投稿的理论推导、算法实现与 500 次蒙特卡洛验证。

---

## 升级 1：非均匀/未知通道方差下的逐阵元盲门限校准与非对称 1.5-bit 重构

- 程序：`upgrade1_blind_calibration.py` | 结果：`results/upgrade1_blind_calibration.json` | 图：`fig_blind_power_crb.png`、`fig_tsp_fig9_fixed.png`、`fig_heterogeneous_gains.png`
- 核心理论与实现（见 `quantizer.py`）：
  1. **逐阵元盲门限与盲功率恢复**：已知各通道物理比较器电压 \(\Lambda_q\)，仅从量化流 \(y_q(t)\) 实/虚部零电平比例 \(\hat p_{0,q}\) 反解 \(\hat\kappa_q = Q^{-1}((1-\hat p_{0,q})/2)\)，进而盲恢复每通道分量标准差 \(\hat\sigma_q = \Lambda_q / \hat\kappa_q\)（1-bit 零门限在信息论上完全丢失幅度，无法做到）。
  2. **非对称双门限二元正态映射与保护牛顿-二分反演**：基于 Price 定理的三角积分形式写出任意双门限 \((\kappa_j,\kappa_k)\) 下的精确正变换 \(g(\rho,\kappa_j,\kappa_k)\) 及其解析导数 `dg_drho_asymmetric`，并用向量化保护牛顿-二分法 `invert_asymmetric` 求解（收敛精度 \(<10^{-11}\)，与 40 位精度 `mpmath` 积分误差 \(<10^{-13}\)）。
  3. **闭式 CRB 与插值（Plug-in）渐近方差**：`crb_threshold_and_std` 给出 \(\mathrm{CRB}(\hat\sigma_q)=\frac{\sigma_q^2}{\kappa_q^2}\frac{p_{0,q}(1-p_{0,q})}{8P\,\phi(\kappa_q)^2}\)；`asymptotic_var_asymmetric_rho` 基于三元样本向量 \((\hat S,\hat Z_j,\hat Z_k)\) 的精确联合协方差与 Delta 方法给出插值估计 \(\hat\rho\) 的渐近方差。

### 验证结果（500 次蒙特卡洛）

1. **CRB 与插值渐近方差验证**：
   - \(P=200\)、\(\kappa=0.4\) 时，\(\hat\sigma\) 相对标准差实测 `0.0811` vs CRB `0.0785`；\(P=1000\) 时实测 `0.0343` vs CRB `0.0351`（\(\kappa=0.8\) 时 `0.0240` vs `0.0238`）。
   - 非对称对 \((u_j=0.3, u_k=0.7),\,P=1000\) 上，\(\rho=0.2, 0.5, 0.8\) 的插值估计标准差实测为 `0.0278, 0.0234, 0.0127`，理论 Delta 公式分别为 `0.0277, 0.0228, 0.0130`；因死区比例与样本乘积负相关产生的共同噪声抵消效应，\(\rho=0.8\) 时的插值标准差比已知 \((u_j, u_k)\) 理论值（`0.0218`）低 **40%**。
2. **彻底修平 TSP 2025 Fig. 9 通道失配崩溃曲线**（\(M=10, K=5, P=200, 0\text{ dB}\)）：
   - TSP 按名义 \(\kappa=0.4\) 反演并乘回带噪标准差（`tsp_recon_scaled`）的 RMSE 从 \(\sigma_\varepsilon=0\) 的 `0.306°` 陡升至 `0.459°`（\(\sigma_\varepsilon=0.20\)）和 `0.584°`（\(\sigma_\varepsilon=0.30\)）。
   - 本文盲非对称校准彻底拉平曲线：\(\sigma_\varepsilon=0.20\) 时 `blind_asym_corr` 为 `0.301°`、`blind_asym_scaled` 为 `0.312°`；\(\sigma_\varepsilon=0.30\) 时仍稳定在 `0.306°` 与 `0.321°`，同时盲功率恢复相对 RMSE 全程保持在 `7.6%–8.5%`。
3. **未知非均匀通道增益 \(g_q=\exp(\varepsilon_q)\)（固定比较器电压 \(\Lambda=0.4\sigma_0\)，\(5\text{ dB}\)）**：
   - 当 \(\sigma_g=0.40\) 时，未归一化的全精度协方差 DOA RMSE 恶化至 `0.498°`，直接 1.5-bit 升至 `0.288°`，名义 \(\kappa=0.4\) 反演为 `0.251°`，而 `blind_asym_corr` 保持 `0.239°`，并以 `8.1%` 相对 RMSE 盲恢复出所有阵元的未知增益比例。

---

## 升级 2：差分共阵零滞后偏差与 Ledoit-Wolf 预反演收缩 + PSD 投影估计器

- 程序：`upgrade2_shrink_psd_coarray.py` | 结果：`results/upgrade2_shrink_psd_coarray.json` | 图：`fig_shrink_psd_snapshots.png`、`fig_shrink_psd_asymptotic.png`
- 核心机理：
  1. **显式零滞后偏差公式**（`coarray_zero_lag_bias`）：1.5-bit 量化协方差可写为 \(\mathbf{R}_y = c\bar{\mathbf{R}}_x + [(1-p_0)-c]\mathbf{I} + \mathcal{O}(\rho_{\max}^3)\)，其中 \(c=\frac{2}{\pi}e^{-\kappa^2}\)。在 \(\kappa=0.4\) 时，\(c=0.5425\)，对角线方差 \(1-p_0=0.6892\)，零滞后多余项 \((1-p_0)-c = 0.1467\)；在 ULA 上这是纯单位阵加载，但经过差分共阵向量化与空间平滑后变为非单位阵的 Hankel 块偏置，在紧密非对称源下导致互质阵渐近失效（`k12_asym` 下 `7.585°`）。
  2. **参数无关的 `Shrink-PSD` 估计器**（`recover_shrink_psd`）：先对量化样本协方差做解析 Ledoit-Wolf 收缩 \(\hat{\mathbf{R}}_y^{\text{LW}} = (1-\hat\lambda)\hat{\mathbf{R}}_y + \hat\lambda\mu\mathbf{I}\)（压制小快拍下越界异常相关并保留非零滞后比值），再做精确查表反演与半正定（PSD）特征值地板投影。

### 验证结果（500 次蒙特卡洛）

| 场景 | Direct 1.5-bit 中位数 (失败率) | Raw Recon 1.5-bit 中位数 (失败率) | **Shrink-PSD 1.5-bit 中位数 (失败率)** |
| --- | ---: | ---: | ---: |
| 嵌套阵, 0 dB, \(P=25\) | 5.67° (0.58) | 6.62° (0.67) | **5.00° (0.50)** |
| 嵌套阵, 0 dB, \(P=40\) | 1.79° (0.31) | 4.19° (0.44) | **1.66° (0.29)** |
| 嵌套阵, 10 dB, \(P=25\) | 4.85° (0.48) | 6.26° (0.65) | **3.62° (0.39)** |
| 嵌套阵, 10 dB, \(P=40\) | 0.85° (0.23) | 3.06° (0.38) | **0.78° (0.21)** |
| 互质阵, 0 dB, \(P=25\) | 3.64° (0.44) | 5.86° (0.56) | **3.41° (0.43)** |
| 互质阵, 10 dB, \(P=25\) | 2.39° (0.41) | 5.38° (0.52) | **1.78° (0.37)** |
| 互质阵, 10 dB, \(P=40\) | 1.03° (0.21) | 1.28° (0.32) | **1.03° (0.19)** |

- 当 \(P \ge 100\) 时，`Shrink-PSD` 的收缩系数 \(\hat\lambda \to 0\)，性能与直接法和反演法完全重合（`0.17°–0.27°` 嵌套，`0.28°–0.42°` 互质，失败率 `0.00`）。
- 在 \(P \to \infty\) 渐近高相关非对称测试（20 dB）上，互质阵 `k6_asym`（`0.324°`）和 `k12_asym`（`7.585°`）的直接法偏差均被 `Shrink-PSD` 彻底消除至 **`0.000°`**。

---

## 升级 3：对齐 IEEE 顶刊标准的 500 次 1 / 1.5 / 2-bit 全对照与 CPU 复杂度基准

- 程序：`upgrade3_ieee_benchmark.py` | 结果：`results/upgrade3_ieee_benchmark.json` | 图：`fig_1_1p5_2bit_snr.png`、`fig_1_1p5_2bit_snapshots.png`、`fig_cpu_runtime.png`
- 精确 2-bit 映射（`quantizer.py`）：利用 \(Q_2(x,u) = Q_{1.5}(x,0) + 2 Q_{1.5}(x,u)\) 的精确代数分解得到 \(g_2(\rho,u)=g(\rho,0,0)+4g(\rho,0,u)+4g(\rho,u,u)\)，无需数值二重积分即可构建高速 2-bit 查表反演器（\(\kappa_2=0.7\)）。

### 500 次 1 / 1.5 / 2-bit 稀疏阵全对比（12 源）

- **200 拍 SNR 曲线**：
  - **−10 dB 失败率**：嵌套阵 1-bit `0.238` → 1.5-bit `0.090` → 2-bit `0.030`；互质阵 1-bit `0.196` → 1.5-bit `0.064` → 2-bit `0.034`。
  - **10 dB 中位误差**：嵌套阵 1-bit `0.304°` → 1.5-bit `0.246°`（相比 1-bit 下降 19%）→ 2-bit `0.226°`（仅再降 `0.020°`）；互质阵 1-bit `0.496°` → 1.5-bit `0.382°`（下降 23%）→ 2-bit `0.352°`（仅再降 `0.030°`）。
- **0 dB 短快拍（\(P=25\)）**：嵌套阵上 `Shrink-PSD 1.5-bit` 的失败率降至 **`0.472`**，已追平 2-bit（`0.474`），显著优于 1-bit（`0.656`）、直接 1.5-bit（`0.546`）和原始反演 1.5-bit（`0.674`）。

### 实测 CPU 单次试验运行时间（TSP Section V-G Table I 同工况：\(M=10, K=6, P=200, -10\text{ dB}\)）

> 注：下表为早期 TSP 2025 Alg. 1 纯 Python 标量循环历史快照；消除循环开销后的现行公平 NumPy 向量化基准（查表法相对向量化 TSP Alg. 1 实测加速 **`2.30×`**）以 [manuscript_draft.md](../manuscript_draft.md) 与 [experiments_summary.md](../experiments_summary.md) 为准。

| 算法 | 平均 CPU 耗时 (ms / trial) | 相对 TSP Alg.1 (\(N=10, M_{\max}=200\)) 加速比 |
| --- | ---: | ---: |
| Direct 1.5-bit MUSIC | **0.159** | **31.4×** |
| Table Recon 1.5-bit MUSIC (Ours) | **0.201** | **24.9×** |
| Table Recon 2-bit MUSIC (Ours) | **0.221** | **22.6×** |
| Shrink-PSD 1.5-bit MUSIC (Ours) | **0.273** | **18.3×** |
| Blind Asym. Recon 1.5-bit MUSIC (Ours) | **1.153** | **4.3×** |
| TSP 2025 Alg. 1 (\(N=10, M_{\max}=200\), precomputed) | 1.770 | 2.8× |
| TSP 2025 Alg. 1 (\(N=10, M_{\max}=200\), on-the-fly) | 4.990 | 1.0× |
