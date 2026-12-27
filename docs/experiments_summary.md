# 全量 500-Trial 实验结果总汇（1.5-bit 量化 DOA 估计）

本文档汇总仓库全部 500-trial 基准与 IEEE 投稿扩展结论（已纳入 TSP Alg. 1 NumPy 向量化公平耗时基准、盲协方差 `2×` 复功率尺度修正、共阵 MUSIC 统一抛物线峰值插值与 Bussgang Stochastic Q-CRB 严谨命名），对应数据存于 [results/](../results/)，出版级双栏矢量图存于 [figures/](../figures/)。

---

## 一、核心升级 1：逐阵元盲门限/功率校准与非对称重构（Fig. 2）

- 对应脚本：[exp03_blind_calibration.py](../experiments/exp03_blind_calibration.py) | 结果：[upgrade1_blind_calibration.json](../results/upgrade1_blind_calibration.json) | 图：`figures/fig2_blind_crb_and_fig9.{pdf,eps,png}`
- **盲功率 CRB 验证（500 trials）**：$P=200,\kappa=0.4$ 时分量标准差 $\hat{\sigma}_q=\Lambda_q/\hat{\kappa}_q$ 相对标准差实测 `0.0811` vs CRB `0.0785`；$P=1000,\kappa=0.4$ 时实测 `0.0343` vs CRB `0.0351`（$\kappa=0.8$ 时 `0.0240` vs `0.0238`）。复协方差重构按复功率尺度补齐因子 $2.0$：$\hat{\mathbf{R}}_x = 2\,\mathrm{diag}(\hat{\boldsymbol{\sigma}})\,\hat{\mathbf{C}}_x\,\mathrm{diag}(\hat{\boldsymbol{\sigma}})$。
- **非对称插件相关估计方差（$(u_j=0.3,u_k=0.7),P=1000$）**：$\rho=0.2, 0.5, 0.8$ 时实测 `0.0278 / 0.0234 / 0.0127` 与闭式 Delta 公式 `0.0277 / 0.0228 / 0.0130` 吻合；$\rho=0.8$ 时因共模死区噪声抵消，**比已知 $(u_j,u_k)$ 理论值（`0.0218`）低 `41%`（实测 `0.0127` vs `0.0221` 低 `42%`）**。
- **彻底修平 TSP 2025 Fig. 9 崩溃曲线**（$M=10,K=5,P=200,0\text{ dB}$）：`tsp_recon_scaled` 从 `0.306°` 陡升至 `0.459°`（$\sigma_\varepsilon=0.20$）和 `0.584°`（$0.30$）；所提 `blind_asym_corr` 全程稳定在 `0.305° → 0.301° → 0.306°`（`blind_asym_scaled` 为 `0.316° → 0.312° → 0.321°`），盲幅度相对 RMSE `7.6%–8.5%`。
- **未知非均匀通道增益 $g_q=\exp(\varepsilon_q)$（$\sigma_g=0.40, 5\text{ dB}$）**：`unquantized_raw = 0.498°`、`direct_1p5 = 0.288°`、`nominal_recon_1p5 = 0.251°`，所提 `blind_asym_corr` 保持 `0.239°`（增益盲恢复相对 RMSE `8.1%`）。

---

## 二、核心升级 2：共阵零滞后偏差与 Pre-Inversion Shrink-PSD（Fig. 3–4）

- 对应脚本：[exp04_shrink_psd_coarray.py](../experiments/exp04_shrink_psd_coarray.py) | 结果：[upgrade2_shrink_psd_coarray.json](../results/upgrade2_shrink_psd_coarray.json)、[exp4_shrink_ablation.json](../results/exp4_shrink_ablation.json) | 图：`fig3_shrink_pre_vs_post_ablation`、`fig4_asymptotic_zero_bias`
- **零滞后偏置机理**：$\kappa=0.4$ 时 $c=0.5425, 1-p_0=0.6892$，零滞后多余项 `0.1467`（等效噪底 `0.2704`）。
- **Pre vs. Post-Inversion 消融（统一切至抛物线插值 `parabolic=True`，500 trials）**：
  - Nested `0 dB, P=25`：`Raw Recon` `6.45°`（失败率 `0.658`）→ `Recon+PSD` `6.43°`（`0.654`）→ `Post-Shrink+PSD` `4.71°`（`0.470`）→ **`Pre-Shrink+PSD` `4.67°`（`0.466`，胜过 `Direct` `5.59° / 0.552`）**；
  - Nested `0 dB, P=40`：`Raw Recon` `3.53°` → `Recon+PSD` `3.47°` → `Post-Shrink+PSD` `1.46°` → **`Pre-Shrink+PSD` `1.30°`**；
  - Coprime `10 dB, P=25`：`Raw Recon` `5.49°` → **`Pre-Shrink+PSD` `1.90°`**（胜过 `Direct` `2.72°`）；同时 `Pre-Shrink+PSD` 将反演前负特征值能量比从 `0.0085–0.0124` 全部消零至 `0.0000`。
- **高相关渐近偏差归零（$P\to\infty, 20\text{ dB}$）**：互质阵 `k6_asym`（`0.333°`）与 `k12_asym`（`7.582°`）的直接法偏差被 `Shrink-PSD` 彻底消除至 **`0.000°`**。

---

## 三、核心升级 3：1 / 1.5 / 2-bit 对照、Bussgang Q-CRB 与公平 CPU 基准（Fig. 1, 5, 9）

- 对应脚本：[exp01_ula_coarray_crb.py](../experiments/exp01_ula_coarray_crb.py)、[exp05_1_1p5_2bit_runtime.py](../experiments/exp05_1_1p5_2bit_runtime.py) | 结果：[exp1_doa_crb.json](../results/exp1_doa_crb.json)、[upgrade3_ieee_benchmark.json](../results/upgrade3_ieee_benchmark.json)
- **CRB 口径区分（`src/crb.py`）**：`stochastic_doa_crb_quantized` 严格定义为 **Bussgang / Gaussian-surrogate Stochastic Q-CRB**（利用一阶量化输出协方差 $\mathbf{R}_y(\boldsymbol{\theta},\mathbf{p})$ 的 Slepian–Bangs FIM，统一适用于 $K<M$ ULA 与 $K>M$ 稀疏共阵）；`exact_conditional_doa_crb_quantized` 则对应 ULA 下精确多分类对数似然的 **Exact Multinomial Conditional Q-CRB**。
- **低信噪比（-20 dB）Q-CRB 效率比**：1-bit `1.568–1.587`（理论 `1.571`，`+1.96 dB`）、1.5-bit `1.269–1.283`（理论 `1.270`，`+1.04 dB`）、2-bit `1.162–1.173`（理论 `1.163`，`+0.65 dB`）。
- **12 阵元 ULA（6 源，$0.01^\circ$ 细网格，500 trials）vs. Bussgang 随机 Q-CRB**：
  - `10 dB`：Unq `0.039°` (`S-CRB 0.038°`)，1-bit `0.250°` (`0.237°`)，1.5-bit `0.159°` (`0.155°`)，2-bit `0.123°` (`0.120°`)
  - `20 dB`：Unq `0.0118°` (`0.0119°`)，1-bit `0.253°` (`0.231°`)，1.5-bit `0.157°` (`0.148°`)，2-bit `0.118°` (`0.112°`)
- **500-Trial 稀疏阵对比（$K=12, P=200, 10\text{ dB}$，`parabolic=True`）**：Nested 1-bit `0.305°` → 1.5-bit `0.246°`（Bussgang Q-CRB `0.166°`）→ 2-bit `0.224°`（`0.143°`）；Coprime `0.503°` → `0.381°`（`0.229°`）→ `0.352°`（`0.193°`）。Nested `0 dB, P=25` 上 `Shrink-PSD 1.5-bit` 中位 `4.84°`、失败率 **`0.472`**，追平 `Direct 2-bit`（`4.76°`，`0.474`）并显著优于 `Raw Recon 1.5-bit`（`6.69°`，`0.674`）与 `Recon 2-bit`（`6.08°`，`0.596`）。
- **公平 NumPy 向量化 CPU 单次耗时（TSP Section V-G Table I）**：将 `recover_tsp_algorithm1` 改为完全 NumPy 向量化实现消除 Python 标量循环开销后，TSP Alg. 1（$N=10, M_{\max}=200$）实测为 `0.564 ms`（on-the-fly）/ `0.563 ms`（precomputed）；所提查表插值 `Table Recon 1.5b` 为 `0.245 ms`（仍保 **`2.30×`** 实测加速且无 Hermite 截断误差）、`Direct 1.5b` `0.200 ms`（`2.81×`）、`Table Recon 2b` `0.331 ms`、`Shrink-PSD 1.5b` `0.336 ms`（`1.68×`）、`Blind Asym 1.5b` `2.519 ms`（含逐阵元盲幂/不对称牛顿反演）。

---

## 四、非 MUSIC 基线、比特率公平性与模型/硬件鲁棒性（Fig. 6–8）

- 对应脚本：[exp06_nonmusic_baselines.py](../experiments/exp06_nonmusic_baselines.py)、[exp07_robustness_suite.py](../experiments/exp07_robustness_suite.py) | 结果：[exp3_nonmusic_baseline.json](../results/exp3_nonmusic_baseline.json)、[exp2_robustness_suite.json](../results/exp2_robustness_suite.json)
- **Coarray IAA / SPICE 对照（500 trials，`parabolic=True`）**：Nested 阵上 `Shrink-PSD MUSIC` 全快拍胜出（`0 dB, P=25`: `4.38°` vs `IAA 6.39°` / `SPICE 9.16°`；`P=40`: `1.26°` vs `4.12°` / `8.04°`）且仅耗时 `1.66 ms`（比 IAA 快 **`3.4×`**、比 SPICE 快 **`9.2×`**）；Coprime 超短快拍（`10 dB, P=25`）`Coarray SPICE (Shrink-PSD)` 中位数略优（`1.29°` vs `1.79°`）但耗时长 **`11.0×`**（`5.56 ms` vs `0.50 ms`）且 $P=60$ 失败率更高（`0.142` vs `0.060`）。
- **硬件公平性**：1.5-bit 比较器比 2-bit 减少 **`33%`**（每支路 2 vs 3 个），信息熵率 $\log_2 3 = 1.585$ / $H(0.4)=1.583$ bits（vs `1.999` bits），且 **`31.1%`** 采样落入零电平死区消除切换功耗。
- **不等功率 / QPSK-16QAM / DC 失调（500 trials）**：$\Delta P=9\text{ dB}$ 弱源中位 ULA `Blind Asym 0.631°` / `Shrink-PSD 0.642°` vs 1-bit `1.145°`、Coprime `Shrink-PSD 2.614°` vs 1-bit `6.659°`（Nested `6 dB`: `0.585°` vs `2.934°`）；$K\ge 6$ 时 QPSK/16-QAM DOA 中位数仅距高斯 `0.001°–0.022°`；$\sigma_\delta/\sigma \le 0.10$ 时 DC 失调一阶免疫验证成立（零率门限偏差 $\le 0.002$，Nested 12 源 DOA RMSE 稳定于 `0.270°–0.279°`）。

---

## 五、精度–耗时帕累托与 Toeplitz / ADMM-SPA 对比（`exp09`，Fig. 10）

- 对应脚本：[exp09_pareto_toeplitz.py](../experiments/exp09_pareto_toeplitz.py) | 结果：[exp09_pareto_toeplitz.json](../results/exp09_pareto_toeplitz.json) | 图：`figures/fig10_pareto_toeplitz.{pdf,eps,png}`
- **短快拍与稳态精度（500 trials，`parabolic=True`）**：
  - Nested `0 dB, P=40`：`Raw Recon 4.242°` → `Direct 1.801°` → `Pre-Shrink+PSD 1.629°` → `Shrink+ADMM-Toep 1.513°` → **`Shrink+ADMM-SPA 0.980°`**；`10 dB, P=200` 下 `Pre-Shrink+PSD 0.246°` 经纯 NumPy `ADMM-Toep`（`0.229°`）/ `ADMM-SPA`（**`0.194°`**）进一步突破。
  - Coprime 阵揭示鲜明分段规律：极短快拍 `P=25`（`0 / 10 dB`）下缺洞插值过拟合，`Pre-Shrink+PSD`（**`3.317° / 1.896°`**）显著优于全孔径插值 `ADMM-Toep`（`5.577° / 4.507°`）与 `ADMM-SPA`（`5.885° / 3.822°`）；而当 $P \ge 40$ 时，`Shrink+ADMM-SPA` 补全缺洞并收敛至 `0.294°`（`10 dB, P=200`，对比 `Pre-Shrink+PSD 0.396°`）。
- **帕累托速度优势（`100 timing trials` vs. 文献 CVX/SDPT3 SDP）**：`Pre-Shrink+PSD MUSIC` 在 Coprime / Nested 上仅需 **`0.49–0.50 ms` / `1.61–1.77 ms`**；纯 NumPy `ADMM-Toep`（`7.88–20.03 ms`）与 `ADMM-SPA`（`23.63–33.41 ms`）相比文献 SDP（`Pen26` `4.0–18.0 s`、`Che26` `0.60–10.71 s`、`Liu26b` `0.76–28.9 s`）仍保持 **`20×–1000×` 实测速度优势**。

---

## 六、相干/相关信源与信源数失配 $\hat{K} = K \pm 1$（`exp10`，Fig. 11）

- 对应脚本：[exp10_coherent_and_mismatch.py](../experiments/exp10_coherent_and_mismatch.py) | 结果：[exp10_coherent_and_mismatch.json](../results/exp10_coherent_and_mismatch.json) | 图：`figures/fig11_coherent_and_mismatch.{pdf,eps,png}`
- **相干 ULA + FBSS（`Xia23` 非均匀阵元功率效应，$\rho=1.0, K=3, \max\sigma_q/\min\sigma_q=2.13, 10\text{ dB}$）**：`P=200` 时逐阵元功率方差与偏差近似抵消（`Global Blind 0.1339°` vs `Blind Scaled 0.1527°` vs `1-bit 0.2207°`）；但随快拍增加至 `P=1000 / 2000`，`1-bit FBSS`（`0.1304° → 0.1254°`）与单位对角线 `Blind Corr`（`0.1199° → 0.1153°`）出现驻波归一化偏置下界，所提 **`Per-Sensor Blind Scaled`** 突破下界并超越 `Global Blind (Che26 Eq. 15)`（`P=1000`: **`0.0701°`** vs `0.0737°`；`P=2000`: **`0.0533°`** vs `0.0661°`）。
- **相关信源稀疏嵌套阵（`Che26` Fig. 14 构型，$K=5, P=200, 10\text{ dB}$）**：$\rho=0.60$ 时归一化平滑反占优势（`Shrink-PSD 0.088°` / `Global Blind 0.097°`）；而当 $\rho=0.99$ 时，所有忽略阵元间功率差的方案均出现严重崩溃（`Global Blind` 中位 `8.726°`、失败率 `95.8%`；`Shrink-PSD` `8.706°`、失败率 `58.4%`；`ADMM-Toep` `8.744°`、失败率 `91.8%`），而所提 **`Per-Sensor Blind Scaled`** 显著抑制崩溃，将失败率降至 `32.0%`（RMSE `8.029°`），且中位数（**`2.369°`**）逼近未量化基准（`2.352°`）。
- **信源数失配 $\hat{K} = K \pm 1$（`Liu26b` Table 1，$K=6, \Delta_{\min}=20^\circ, P=200$）**：低估 $\hat{K}=5$ 时 `Shrink-PSD`（`0.136°–0.235°`）与 `ADMM-Toep`（`0.123°–0.177°`）稳定捕获主导 5 源；高估 $\hat{K}=7$ 时匹配中位误差与真阶完全一致（Nested `10 dB`: `0.125°` vs `0.125°`；Coprime `10 dB`: `0.185°` vs `0.183°`），全面优于 1-bit（`0.150°–0.287°`），远端虚警率 `0.146–0.306`。

---

## 七、重尾复 $t$ 分布（CES）鲁棒性边界（`exp11`，Fig. 12）

- 对应脚本：[exp11_heavy_tail_ces.py](../experiments/exp11_heavy_tail_ces.py) | 结果：[exp11_heavy_tail_ces.json](../results/exp11_heavy_tail_ces.json) | 图：`figures/fig12_heavy_tail_ces.{pdf,eps,png}`
- **理论与实测权衡（500 trials，$\nu \in \{2, 3, 5, 10, \infty\}$）**：零门限 `1-bit CES-COBASL (Liu20)` 在所有 $\nu$ 下严格保持尺度不变性（ULA `K=5, P=200`: `0.244°–0.253°`；Nested `K=12`: `0.309°–0.321°`）；未量化 SCM 在重尾尖峰下急剧恶化（ULA $\nu=2$: `0.216°` vs 高斯 `0.073°`；Nested $\nu=3$: `0.487°` vs `0.201°`）。尽管 1.5-bit 零率随尾部变重发生偏移（$\hat{\kappa}: 0.401 \to 0.349$ at $\nu=2$），**`Shrink-PSD 1.5b` 与 `Blind Asym. 1.5b` 在全部 $\nu \ge 2$ 上均优于 `1-bit [Liu20]`，且在重尾区**（ULA $\nu=2$: `0.188°–0.191°` vs `0.216°`；Nested $\nu \le 5$: `0.259°` / `0.255°–0.258°` vs `0.487°` / `0.293°`）**反超未量化 SCM**，而在轻尾/高斯区（ULA $\nu \ge 3$、Nested $\nu \ge 10$）未量化 SCM 仍保持全精度精度优势（ULA `0.073°–0.149°`、Nested `0.201°–0.233°`）。

---

## 八、等总比特预算权衡与 20k 配对 Bootstrap 显著性（`exp12`，Fig. 13）

- 对应脚本：[exp12_bit_budget_and_ci.py](../experiments/exp12_bit_budget_and_ci.py) | 结果：[exp12_bit_budget_and_ci.json](../results/exp12_bit_budget_and_ci.json) | 图：`figures/fig13_bit_budget_and_ci.{pdf,eps,png}`
- **等总比特预算 $B = 2MPb$（`Sed21` Fig. 3，500 trials）**：Fig. 13a 中 `1-bit` / `2-bit` 曲线对应协方差重构管线（`Recon 1-bit` / `Recon 2-bit`）。按信息熵 $b = \log_2 3 = 1.585\text{ bits}$ 编码时，低/中比特预算下 `1.5-bit Shrink-PSD` 领先或追平 `Recon 1-bit` 与 `Recon 2-bit`（Nested `0 dB, B=1600`: **`0.702°`** vs `Recon 1-bit 0.870°` / `Recon 2-bit 1.574°`；Coprime `0 dB, B=1600`: **`0.927°`** vs `0.984°` / `1.015°`）。若对比不做反演重构的 `Direct 1-bit`，在 Nested `0 dB, B=1600` 上 1-bit 凭 $1.58\times$ 快拍数略占优（`0.636°` vs `1.5-bit Entropy 0.702°`，与 `Sed21` 一致），而熵编码 1.5-bit 在 Coprime `10 dB` 中高比特预算（`B=6400..9600`: `0.391° / 0.313°` vs `Direct 1-bit 0.396° / 0.317°`）仍持平或小幅反超 `Direct 1-bit`。若按未编码 2-bit 总线（$b=2.0$）计费且 $B \ge 4000$，1-bit（双倍快拍数）与 2-bit（多 1 个比较器）占优；固定阵列+快拍总预算 $B_{\text{rail}}=MPb \approx 1200$ 下的阵列规模–位宽对比中，`(M=12, 1-bit, P=100)` 为 `0.284°` 对比 `(M=10, 2-bit, P=60)` `0.323°` 与 `(M=10, 1.5-bit ent, P=76)` `0.329°`。
- **20,000 次配对 Bootstrap 95% 置信区间（`Liu26b`，500 paired trials）**：全部 10 项核心对比的差异 95% CI 严格位于零点以下（**`significant_95 = True`**），包括：TSP Fig. 9 失配（`dMed = -0.2163° [-0.2573, -0.1903]`）、Nested `P=25` vs Raw（`-1.6898° [-2.2335, -1.0912]`）、Nested `P=25` vs Direct（`-0.7728° [-1.0775, -0.1972]`）、Coprime `P=25` vs Raw（`-3.5992° [-4.1363, -2.7648]`）、相干 `ULA+FBSS P=1000` vs Global Blind（`-0.0078° [-0.0126, -0.0032]`）及强相关嵌套阵 $\rho=0.99$ vs Global Blind（`-6.3627° [-6.3690, -6.3554]`）。

---

## 九、归一化门限 $\kappa$ 最优性系统论证（`exp13`，Fig. 14）

- 对应脚本：[exp13_kappa_optimality.py](../experiments/exp13_kappa_optimality.py) | 结果：[exp13_kappa_optimality.json](../results/exp13_kappa_optimality.json) | 图：`figures/fig14_kappa_optimality.{pdf,eps,png}`
- **扫描设置**：$\kappa \in [0.0, 1.2]$，覆盖 ULA（$M=10, K=5$）、Nested（$M=10, K=12$）与 Coprime（$M=10, K=12$），SNR $\in \{-10, 0, 10\}\text{ dB}$，$P=200$，500 trials。
- **Bussgang Q-CRB 与实测 `Pre-Shrink+PSD` MUSIC**：全部 9 组 `(阵型, SNR)` 配置下理论最优点集中于 **$\kappa^*_{\text{CRB}} = 0.55\text{–}0.60$**（2% 平坦谷 `[0.45, 0.75]`，与 `[Che26]` 的 `0.545` 及三电平 Max–Lloyd 门限 `0.612` 一致）；实测中位数最优点 $\kappa^*_{\text{emp}} \in \{0.5, 0.6\}$。沿用 `[Lu25b]` 基准 $\kappa=0.4$ 仅带来 **`2.84%–4.06%`** Bussgang Q-CRB 损失（实测中位数损失 `0.24%–4.63%`），但已获取相对 1-bit（$\kappa=0$）总增益的 **`19.68%–34.36%`**。
- **多准则权衡（熵 / 精确条件 Q-CRB / 盲功率 CRB）**：
  - 香农熵峰值在 $\kappa=0.45$（`1.584 bits`）；$\kappa=0.4$ 达 **`1.583 bits`**（$p_0=0.311$），高于 $\kappa=0.6$（`1.542 bits`）。
  - ULA 精确多项条件 Q-CRB 在 `-10 dB` 与 `0 dB` 处最小值位于 $\kappa=0.6$（`0.6055°` / `0.2648°`），而在高信噪比 **`10 dB` 处严格在 $\kappa=0.4$ 取最小值 `0.2555°`**（对比 `0.5` 的 `0.2624°`、`0.6` 的 `0.2844°` 及 1-bit 的 `0.9624°`）。
  - Theorem 1 盲功率相对 CRB（$P=200$）随 $\kappa$ 增大单调改善：`0.1` `17.05%` → `0.2` `11.67%` → **`0.4` `7.85%`** → **`0.6` `6.22%`** → `0.8` `5.33%` → `1.2` `4.52%`；但 $\kappa \ge 0.8$ 时死区占比 $p_0 \ge 57.6\%$，DOA 精度与熵明显恶化。

---

## 十、在线自适应比较器门限控制器（`exp14`，Fig. 15）

- 对应脚本：[exp14_adaptive_threshold.py](../experiments/exp14_adaptive_threshold.py) | 结果：[exp14_adaptive_threshold.json](../results/exp14_adaptive_threshold.json) | 图：`figures/fig15_adaptive_threshold.{pdf,eps,png}`
- **严格因果控制器（`src/solvers.py`）**：新增 `OnlineRobbinsMonroController`（$\Lambda_{t+1}=\Lambda_t\exp(\eta_t(p_0^*-\hat{p}_{0,t}))$，$p_0^*=1-2Q(\kappa^*)\approx 0.3108$）与 `PerSensorAdaptiveController`（逐阵元独立维护 $\Lambda_{q,t}$），仅利用当前/历史量化输出中的零死区指示，绝不回溯重采样。
- **动态场景结果（500 trials，$T=800=4\times 200$ 快拍）**：
  1. **阶跃 SNR 跳变（`-10 → 0 → +10 → -5 dB`）**：`Blockwise` 因 200 快拍整块滞后在骤降段（Seg 4）触发 $\kappa\approx 1.78$ 过门限尖峰，ULA Seg 4 恶化至 `8.6107°`（总 `4.3772°`），Nested Seg 4 崩至 **`36.3000°`**（总 `18.2063°`）。**`Online RM`** 在 ULA 上 **`23 / 29 / 37 / 30` 快拍**内收敛至 10%（$\mathrm{MAE}(\kappa)=0.0467$），总 RMSE **`0.5949°`**（紧贴 `Oracle 0.5901°`，优于 `Frozen 0.8198°` 与 `1-bit 0.7956°`）；Nested 阵上同样仅用 `26 / 34 / 38 / 31` 快拍收敛（总 RMSE **`1.2299°`** vs `Oracle 1.2733°`、`1-bit 2.3084°`）。以 $\kappa^*=0.6$ 为目标的对照 `online_rm_k06` 在 `18 / 21 / 26 / 25` 快拍内收敛，总 RMSE 进一步降至 **`0.5834°`**（中位数 `0.3300°`）。
  2. **连续时变衰落（ULA）**：`Online RM` 将 $\mathrm{MAE}(\kappa)$ 压至 **`0.0425`**（vs `Frozen 0.1530`、`Blockwise 0.2260`），总 RMSE **`0.3022°`**（中位数 `0.2492°`），与 `Oracle`（`0.3012°` / `0.2482°`）几乎重合，显著优于 `1-bit`（`0.4239°`）。
  3. **逐阵元异构增益漂移（ULA `0 dB`）**：单标量 `Online RM` 无法消除通道间增益差异（稳态跨阵元 $\mathrm{std}_q(\kappa)=0.2251$，W2–W4 RMSE `0.3433°`）；**`Per-Sensor Adaptive`** 将跨阵元离散度压至 **`0.0729`**（$\mathrm{MAE}(\kappa)=0.0639$），W2–W4 RMSE 降至 **`0.3081°`**（逼近 `Oracle 0.3030°`，优于 `Frozen 0.3545°` 与 `1-bit 0.4200°`）。

---

## 十一、二维均匀面阵 2D URA 拓展（`exp15`，Fig. 16）

- 对应脚本：[exp15_2d_ura.py](../experiments/exp15_2d_ura.py) | 结果：[exp15_2d_ura.json](../results/exp15_2d_ura.json) | 图：`figures/fig16_2d_ura.{pdf,eps,png}`
- **零 `scipy` 2D 算法与 2D Q-CRB**：在 $4\times 4$ 半波长 URA（$M=16, K=4$）上实现闭式自动配对 `URAUnitaryESPRIT`（无噪联合 RMSE `1.97e-14°`）、粗到细平滑零谱插值 `URAMusic2D` 与 `stochastic_2d_crb_quantized`（`-30 dB` 效率比 `1.568 / 1.269 / 1.162` 精确吻合理论 $\pi/2, 1.270, 1.163$）。
- **SNR 扫描（$P=200$，500 trials）**：`1.5-bit Pre-Shrink+PSD` 紧贴 2D Q-CRB（`-10 / 0 / 10 / 20 dB`：`2.200° / 0.586° / 0.373° / 0.349°` vs Q-CRB `1.608° / 0.508° / 0.324° / 0.301°`），相对 `1-bit`（`2.941° / 0.788° / 0.555° / 0.526°`）稳定降低 **`25%–34%`** 联合 2D RMSE。
- **短快拍与 2D 增益失配（`0 dB`）**：`P=25 / 40` 时 `1.5-bit Pre-Shrink+PSD` 领跑全部 1.5-bit 管线（`1.973° / 1.445°` vs `Recon 1.975° / 1.447°`、`Direct 1.985° / 1.452°`、`1-bit 2.975° / 2.093°`）。在 $\sigma_g=0.30$ 通道失配下，未归一化 `Unq` 崩溃至 `1.880°`、`Direct 1.5b` 升至 `0.629°`、`2-bit` 升至 `0.535°`、`Recon 1.5b` 升至 `0.586°`、`1-bit` 为 `0.773°`，而 **`1.5-bit Blind Asym.`** 保持完全平坦 **`0.574°`**（vs $\sigma_g=0$ 的 `0.577°`），并将 16 通道功率标准差盲恢复至 **`8.27%`** 相对 RMSE。
- **2D MUSIC 交叉验证（50 trials, `0 dB, P=200`）**：`URAMusic2D` 取得 `Unq 0.3644°`、**`1.5-bit Shrink+PSD 0.5223°`**（更贴近 2D Q-CRB `0.508°`）、`1-bit 0.7214°`（对应 `ESPRIT`：`0.3867°` / `0.5611°` / `0.7782°`）。
