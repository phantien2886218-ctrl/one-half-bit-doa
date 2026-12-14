# IEEE 投稿级补充实验汇总（2027-06）

目录 `2027-06_ieee_submission/` 在 `2027-05_upgrades/` 的三项核心创新基础上，进一步补齐了面向 IEEE 审稿标准的 **量化 DOA Cramér–Rao Bound（Q-CRB）**、**模型泛化与硬件非理想鲁棒性验证**、**非 MUSIC 稀疏基线（Coarray IAA / SPICE）与比特率公平性分析**、**预反演 vs. 反演后收缩机理消融**，并将全项目核心仿真统一至 **500 次蒙特卡洛**、输出 9 组 **IEEE 双栏矢量图**（`paper/figures/*.{pdf,eps,png}`）。

---

## 实验 1：1 / 1.5 / 2-bit 量化 DOA-CRB 与 500-Trial 对照

- 核心库：[crb.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/crb.py) | 脚本：[exp1_doa_crb.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/exp1_doa_crb.py) | 结果：[exp1_doa_crb.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/results/exp1_doa_crb.json) | 图：`paper/figures/fig1_ula_coarray_crb.{pdf,eps,png}`
- **低信噪比（-20 dB）Bussgang 量化效率惩罚验证**（理论比值 $d(\kappa)/c(\kappa)$ vs. 数值 CRB 比值）：
  - **1-bit**：理论 `1.571`（`+1.96 dB`），数值 `1.568`（ULA）/ `1.573`（Nested）/ `1.587`（Coprime）
  - **1.5-bit**（$\kappa=0.4$）：理论 `1.270`（`+1.04 dB`），数值 `1.269`（ULA）/ `1.272`（Nested）/ `1.283`（Coprime）
  - **2-bit**（$\kappa=0.7$）：理论 `1.163`（`+0.65 dB`），数值 `1.162`（ULA）/ `1.164`（Nested）/ `1.173`（Coprime）
- **12 阵元 ULA（6 源，$P=200$，$0.01^\circ$ 细网格，500 trials）RMSE vs. 随机 DOA-CRB**：
  - `-10 dB`：Unq `0.550°` (`CRB 0.503°`)，1-bit `0.958°` (`0.816°`)，1.5-bit `0.727°` (`0.653°`)，2-bit `0.665°` (`0.594°`)
  - `0 dB`：Unq `0.126°` (`0.124°`)，1-bit `0.328°` (`0.301°`)，1.5-bit `0.230°` (`0.216°`)，2-bit `0.196°` (`0.182°`)
  - `10 dB`：Unq `0.039°` (`0.038°`)，1-bit `0.250°` (`0.237°`)，1.5-bit `0.159°` (`0.155°`)，2-bit `0.123°` (`0.120°`)
  - `20 dB`：Unq `0.0118°` (`0.0119°`)，1-bit `0.253°` (`0.231°`)，1.5-bit `0.157°` (`0.148°`)，2-bit `0.118°` (`0.112°`)
- **欠定稀疏共阵随机 Q-CRB（$M=10, K=12, P=200$）**：
  - Nested `10 dB`：Unq CRB `0.103°`，2-bit CRB `0.143°`，1.5-bit CRB `0.166°`，1-bit CRB `0.225°`（对应 500-trial 实测中位误差 `0.20° / 0.23° / 0.25° / 0.30°`）
  - Coprime `10 dB`：Unq CRB `0.112°`，2-bit CRB `0.193°`，1.5-bit CRB `0.229°`，1-bit CRB `0.318°`（实测中位 `0.31° / 0.35° / 0.38° / 0.50°`）

---

## 实验 2：审稿人防御鲁棒性套件（500 Trials）

- 脚本：[exp2_robustness_suite.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/exp2_robustness_suite.py) | 结果：[exp2_robustness_suite.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/results/exp2_robustness_suite.json) | 图：`fig7_robustness_unequal_mod`、`fig8_robustness_dc_offset`

1. **不等功率强弱源共存**（基线 `5 dB`，强弱源交替动态范围 $\Delta P \in \{0, 3, 6, 9\}\text{ dB}$）：
   - **ULA ($M=10, K=6$) 弱源中位误差**：$\Delta P=9\text{ dB}$ 时，1-bit `1.145°` → Blind 1.5-bit `0.631°` / Shrink-PSD `0.642°`（误差近乎减半）。
   - **Nested ($K=12$) $\Delta P=6\text{ dB}$ 弱源中位**：1-bit `2.927°` → Blind 1.5-bit `0.665°` → **Shrink-PSD 1.5-bit `0.591°`**（Unq `0.380°`，2-bit `0.524°`）。
   - **Coprime ($K=12$) $\Delta P=9\text{ dB}$ 弱源中位**：1-bit `6.654°` → Blind 1.5-bit `3.678°` → **Shrink-PSD 1.5-bit `2.610°`**。
2. **非高斯调制信号鲁棒性**（Gaussian vs. QPSK vs. 16-QAM）：
   - 极端少源（ULA $K=2, 10\text{ dB}$）：QPSK 下零率估计呈现轻微离散偏置（$\hat\kappa=0.434$，标准差相对 RMSE `0.213`），但 `blind_asym_1p5` DOA 中位 `0.074°` 仍优于固定名义反演 `0.079°`；16-QAM 为 `0.070°`（与高斯一致）。
   - 多源（$K=6, 12$）：受中心极限定理叠加效应保护，$K=12$ 嵌套/互质阵在 `10 dB` 下 QPSK 与 16-QAM 的 $\hat\kappa$ 为 `0.384–0.396`，DOA 误差仅距高斯基准 `0.004°–0.019°`。
3. **比较器直流失调一阶免疫验证**：
   - 解析定理：`zero_rate_with_dc_offset` 证实 $p_0(\kappa, \delta) = p_0(\kappa, 0) - \kappa\phi(\kappa)\delta^2 + \mathcal{O}(\delta^4)$，一阶线性项严格为零。
   - 500-trial 扫参（$0\text{ dB}$）：在每路独立 DC 失调标准差 $\sigma_\delta/\sigma \le 0.10$ 时，盲门限均值保持 `0.398`（真值 `0.400`），$\hat\sigma_q$ 相对 RMSE 稳定在 `8.0%–8.4%`，Nested $K=12$ DOA RMSE 保持 `0.271°–0.279°`。

---

## 实验 3：非 MUSIC 稀疏基线（Coarray IAA / SPICE）与硬件公平性

- 脚本：[exp3_nonmusic_baseline.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/exp3_nonmusic_baseline.py) | 结果：[exp3_nonmusic_baseline.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/results/exp3_nonmusic_baseline.json) | 图：`fig6_nonmusic_spice_iaa`
- **短快拍与计算效率权衡（500 trials）**：
  - **Nested 阵（$L_s=30$，外圈滞后冗余度为 1）**：`Shrink-PSD MUSIC` 在全快拍段显著胜出 `Coarray IAA` 与 `Coarray SPICE`（`0 dB, P=25`: `4.37°` vs `6.39° / 9.16°`；`0 dB, P=40`: `1.26°` vs `4.12° / 8.04°`），同时每 trial 耗时仅 **`1.25 ms`**（比 IAA `4.48 ms` 快 `3.6×`，比 SPICE `8.29 ms` 快 `6.6×`）。
  - **Coprime 阵（$L_s=18$，更高滞后冗余度）**：超短快拍（$P=25, 40$）上把 `Shrink-PSD` 协方差喂给 `Coarray SPICE` 可获得更低中位误差（`10 dB, P=25`: `1.29°` vs `1.79°`），但耗时达 **`4.12 ms`（是 `Shrink-PSD MUSIC` `0.34 ms` 的 `12.2×`）** 且在 $P=60$ 时失败率高于 MUSIC（`0.142` vs `0.060`）。
- **比特率与硬件开销公平性对照**：

| 方案 | 每支路电平数 | I/Q 比较器总计 | 原始定宽总线 | 理想编码熵率 ($\kappa$ 工作点) | 死区零电平比例 $p_0$ | 盲功率恢复 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 1-bit | 2 | 2 | 1 bit/rail | 1.000 bits/rail | 0.0% | 否 |
| **1.5-bit ($\kappa=0.4$)** | **3** | **4（比 2-bit 少 33%）** | 2 bit/rail | **1.585 ($\log_2 3$) / 1.583 ($H$)** | **31.1%** | **是** |
| 2-bit ($\kappa=0.7$) | 4 | 6 | 2 bit/rail | 2.000 / 1.999 bits/rail | 0.0% | 是 |

---

## 实验 4：Pre-Inversion vs. Post-Inversion Shrink-PSD 机理消融（500 Trials）

- 脚本：[exp4_shrink_ablation.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/exp4_shrink_ablation.py) | 结果：[exp4_shrink_ablation.json](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/results/exp4_shrink_ablation.json) | 图：`fig3_shrink_pre_vs_post_ablation`
- **关键科学结论**：
  1. **仅做 PSD 投影几乎无效**：在 Nested `0 dB, P=40` 下，`Raw Recon` 中位 `3.53°`、`Recon+PSD` 仅 `3.47°`；真正带来质变的是收缩正则化（降至 `1.29°`）。
  2. **Pre-Inversion 严格优于 Post-Inversion**：由于反演映射 $g^{-1}(y)$ 在 $y>0$ 上严格凸，样本波动大的非对角项若先过 $g^{-1}$ 再线性收缩，会被尾部高曲率放大方差；Pre-Inversion 先按 $\hat\lambda=\mathcal{O}(1/P)$ 将样本相关拉回近线性核，使得 Nested `0 dB, P=40` 从 `Post = 1.45°` 降至 **`Pre = 1.29°`**（`10 dB, P=25` 从 `3.87°` 降至 **`3.74°`**），并把反演前负特征值能量比 `neg_eig_ratio_raw`（`0.0085–0.0124`）**全部消零至 `neg_eig_ratio_pre_shrunk = 0.0000`**。

---

## 全量 500-Trial 统一与 IEEE 双栏矢量图目录

- **前期脚本已全部统一至 500 trials 并重跑校验**：
  - [ula_baseline.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2026-11/ula_baseline.py)、[february_threshold.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-02/february_threshold.py)、[sparse_extensions.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-04/sparse_extensions.py)（以及跨月表同步的 [april_monte_carlo.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-04/april_monte_carlo.py)）。
- **出版级双栏矢量图**（由 [generate_ieee_figures.py](file:///c:/Users/1/Desktop/08_文献论文/DOA_Beamforming文献/one_half_bit_closed_form/2027-06_ieee_submission/generate_ieee_figures.py) 导出至 `paper/figures/`，均含 `.pdf`、`.eps`、`.png` 三格式，TrueType 42 字体、零透明警告）：
  1. `fig1_ula_coarray_crb` — ULA 与 Nested/Coprime DOA-CRB（1/1.5/2-bit 与全精度）
  2. `fig2_blind_crb_and_fig9` — 盲功率 CRB、非对称插值方差降 40%、TSP Fig. 9 修复
  3. `fig3_shrink_pre_vs_post_ablation` — Pre- vs. Post-Inversion Shrink-PSD 5 组消融
  4. `fig4_asymptotic_zero_bias` — 差分共阵零滞后偏置曲线与高相关渐近归零（`7.585° -> 0.000°`）
  5. `fig5_1_1p5_2bit_sparse` — 500-Trial 1 / 1.5 / 2-bit 稀疏阵 SNR 与短快拍权衡
  6. `fig6_nonmusic_spice_iaa` — Shrink-PSD MUSIC vs. Coarray IAA / SPICE 精度与耗时对照
  7. `fig7_robustness_unequal_mod` — 不等功率弱源表现与 QPSK/16-QAM 非高斯鲁棒性
  8. `fig8_robustness_dc_offset` — 比较器 DC 失调一阶免疫解析曲线与 500-Trial 扫参
  9. `fig9_tracking_and_runtime` — 12 源稀疏阵因果跟踪与 TSP Table I CPU 耗时基准
