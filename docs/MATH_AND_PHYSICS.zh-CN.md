# `thermokin-rs` 数学与物理原理推导全书

[English](MATH_AND_PHYSICS.md) · **简体中文** · [← 返回主页](../README.zh-CN.md)

`thermokin-rs` 并非机械地将 Python 函数改写为 Rust：每一个计算内核都将热力学、相平衡、化学动力学、电解质统计力学、流体力学与传热学的第一性原理严格映射为无 GIL、Rayon 并行的精确实现，并在多个关键求解器中彻底消除了上游 Python 库原有的灾难性相消、下溢失效与过早停机缺陷。

本文所有方程、无量纲常数与数值加固分析均与 [`crates/tk-*`](../crates/) 中的 Rust 源码严格一致，并由 [`scripts/verify_math.py`](../scripts/verify_math.py) 执行 **24 项独立数值与定理验证**，同时由 [`scripts/check_math.mjs`](../scripts/check_math.mjs) 对每条公式进行 MathJax 语法与版宽检查。

---

## 目录

1. [多参数 Helmholtz 自由能状态方程与 Maxwell–Akasaka 饱和求解（`tk-coolprop`）](#1-多参数-helmholtz-自由能状态方程与-maxwellakasaka-饱和求解tk-coolprop)
2. [立方型状态方程、Michelsen 切平面稳定性与 Rachford–Rice 闪蒸（`tk-thermo`, `tk-chemicals`, `tk-core`）](#2-立方型状态方程michelsen-切平面稳定性与-rachfordrice-闪蒸tk-thermo-tk-chemicals-tk-core)
3. [过量吉布斯自由能与基团贡献活度系数模型（`tk-thermo`）](#3-过量吉布斯自由能与基团贡献活度系数模型tk-thermo)
4. [电解质统计力学：Debye–Hückel、Davies 与 Pitzer 离子相互作用理论（`tk-pyeql`）](#4-电解质统计力学debyehückeldavies-与-pitzer-离子相互作用理论tk-pyeql)
5. [二元 CALPHAD 相平衡：Redlich–Kister、下凸包与公切线牛顿精修（`tk-calphad`）](#5-二元-calphad-相平衡redlichkister下凸包与公切线牛顿精修tk-calphad)
6. [化学平衡对偶严格凸规划与刚性质量作用 NDF/BDF 积分（`tk-chempy`, `tk-core`）](#6-化学平衡对偶严格凸规划与刚性质量作用-ndfbdf-积分tk-chempy-tk-core)
7. [燃烧化学动力学、Lindemann–Troe 压力衰减与绝热定压反应器（`tk-cantera`）](#7-燃烧化学动力学lindemanntroe-压力衰减与绝热定压反应器tk-cantera)
8. [流体力学：无消去 Colebrook、Lambert W₋₁(−e⁻ʸ) 管流与 1976 标准大气（`tk-fluids`, `tk-core`）](#8-流体力学无消去-colebrook-lambert-w₋₁e⁻ʸ-管流与-1976-标准大气tk-fluids-tk-core)
9. [传热学原理：ε-NTU 热力学排序、错流 I₀(v) 积分与湍流边界层类比（`tk-ht`, `tk-core`）](#9-传热学原理ε-ntu-热力学排序错流-i₀v-积分与湍流边界层类比tk-ht-tk-core)
10. [热物性关联式、核心数值内核与「理论 ↔ 代码 ↔ 验证」总表（`tk-chemicals`, `tk-core`）](#10-热物性关联式核心数值内核与理论--代码--验证总表tk-chemicals-tk-core)

---

## 1. 多参数 Helmholtz 自由能状态方程与 Maxwell–Akasaka 饱和求解（`tk-coolprop`）

### 1.1 无量纲亥姆霍兹势与热力学导数全集

[`crates/tk-coolprop/src/eos.rs`](../crates/tk-coolprop/src/eos.rs) 支持全部 137 种纯质与准纯质流体，均以对比密度 $`\delta = \rho / \rho_r`$ 与倒对比温度 $`\tau = T_r / T`$ 为自然自变量，构造无量纲摩尔亥姆霍兹自由能 $`\alpha(\delta, \tau)`$：

```math
\alpha(\delta, \tau) \;:=\; \frac{a(T, \rho)}{R T} \;=\; \alpha^{0}(\delta, \tau) + \alpha^{r}(\delta, \tau),
```

其中 $`\alpha^0`$ 为理想气体项（含 Planck–Einstein 振子模、Aly–Lee 理想热容积分、幂函数与对数项），$`\alpha^r`$ 为残余贡献（包含幂指数项、高斯钟形项、双指数 `Lemmon2005` 项、氨气 `GaoB` 项以及 IAPWS-95 临界区非解析项）。对于任意指数型核函数 $`a_k = \exp(L_k(\delta, \tau))`$，辅助函数 `acc` 利用精确对数链式法则同步累加一阶与二阶偏导：

```math
\frac{\partial a_k}{\partial \delta} = a_k L_\delta, \qquad
\frac{\partial^2 a_k}{\partial \delta^2} = a_k \bigl(L_{\delta\delta} + L_\delta^2\bigr), \qquad
\frac{\partial^2 a_k}{\partial \delta\partial \tau} = a_k \bigl(L_{\delta\tau} + L_\delta L_\tau\bigr).
```

由热力学基本微分 $`da = -s\,dT + \frac{p}{\rho^2}\,d\rho`$、压强关系 $`p = \rho^2 (\partial a/\partial \rho)_T`$ 以及勒让德变换（$`u = a + T s`$、$`h = u + p/\rho`$、$`g = a + p/\rho`$），`Fluid::props_Trho` 直接以 $`\alpha`$ 及其偏导 $`\alpha_\delta^r, \alpha_{\delta\delta}^r, \alpha_\tau, \alpha_{\tau\tau}, \alpha_{\delta\tau}^r`$ 精确解析算出全部单相热力学状态量：

```math
\begin{aligned}
\frac{p}{\rho R T} &= 1 + \delta \alpha_\delta^r, &
\frac{u}{R T} &= \tau\bigl(\alpha_\tau^0 + \alpha_\tau^r\bigr), \\
\frac{h}{R T} &= 1 + \tau\bigl(\alpha_\tau^0 + \alpha_\tau^r\bigr) + \delta \alpha_\delta^r, &
\frac{s}{R} &= \tau\bigl(\alpha_\tau^0 + \alpha_\tau^r\bigr) - \alpha^0 - \alpha^r, \\
\frac{c_v}{R} &= -\tau^2\bigl(\alpha_{\tau\tau}^0 + \alpha_{\tau\tau}^r\bigr), &
\frac{c_p}{R} &= \frac{c_v}{R} + \frac{\bigl(1 + \delta\alpha_\delta^r - \delta\tau\alpha_{\delta\tau}^r\bigr)^2}{1 + 2\delta\alpha_\delta^r + \delta^2\alpha_{\delta\delta}^r}.
\end{aligned}
```

### 1.2 Mayer 热容差恒等式与等熵声速

由热力学偏导链式关系 $`c_p - c_v = \frac{T}{\rho^2} \frac{(\partial p/\partial T)_\rho^2}{(\partial p/\partial \rho)_T}`$，定义两个无量纲弹性模量组合

```math
N(\delta,\tau) := \frac{1}{\rho R}\left(\frac{\partial p}{\partial T}\right)_\rho = 1 + \delta\alpha_\delta^r - \delta\tau\alpha_{\delta\tau}^r, \qquad
D(\delta,\tau) := \frac{1}{R T}\left(\frac{\partial p}{\partial \rho}\right)_T = 1 + 2\delta\alpha_\delta^r + \delta^2\alpha_{\delta\delta}^r,
```

即可立即导出定压比热容 $`c_p = c_v + R N^2 / D`$，以及利用绝热压缩率恒等式 $`(\partial p/\partial \rho)_s = \frac{c_p}{c_v}(\partial p/\partial \rho)_T`$ 得到的精确等熵声速平方 $`w^2`$：

```math
w^2 = \left(\frac{\partial p}{\partial \rho_{\mathrm{mass}}}\right)_s = \frac{R T}{M}\left(D - \frac{N^2}{\tau^2(\alpha_{\tau\tau}^0 + \alpha_{\tau\tau}^r)}\right).
```

### 1.3 Maxwell 相平衡与 Akasaka (2008) 解析牛顿系统

沿温度 $`T < T_c`$ 的等温线，纯流体气液饱和平衡等价于力学平衡 $`p_L = p_V`$ 与化学势（比吉布斯自由能）相等 $`g_L = g_V`$。由于理想气体中纯温度项在两相间完全相消而密度部分仅余 $`\ln\delta`$，定义 [`crates/tk-coolprop/src/solve.rs`](../crates/tk-coolprop/src/solve.rs) 中的 Akasaka 无量纲函数 `Fluid::jk`：

```math
J(\delta, \tau) := \frac{p}{\rho_r R T} = \delta(1 + \delta\alpha_\delta^r), \qquad
K(\delta, \tau) := \frac{g^r(\delta,\tau)}{RT} + \ln\delta = \delta\alpha_\delta^r + \alpha^r + \ln\delta,
```

则 Maxwell 等面积条件化为关于饱和气液对比密度 $`(\delta_L, \delta_V)`$ 的精确二维非线性方程组

```math
F_1(\delta_L, \delta_V) = J(\delta_L, \tau) - J(\delta_V, \tau) = 0, \qquad
F_2(\delta_L, \delta_V) = K(\delta_L, \tau) - K(\delta_V, \tau) = 0,
```

其导数满足精确代数关系 $`J_\delta = 1 + 2\delta\alpha_\delta^r + \delta^2\alpha_{\delta\delta}^r`$ 与 $`K_\delta = 2\alpha_\delta^r + \delta\alpha_{\delta\delta}^r + 1/\delta = J_\delta / \delta`$，因此雅可比行列式极其简洁：

```math
\det\begin{pmatrix} J_\delta(\delta_L) & -J_\delta(\delta_V) \\ J_\delta(\delta_L)/\delta_L & -J_\delta(\delta_V)/\delta_V \end{pmatrix}
= J_\delta(\delta_L)\,J_\delta(\delta_V)\left(\frac{1}{\delta_L} - \frac{1}{\delta_V}\right) \neq 0
\qquad (\delta_L > \delta_V).
```

在低温缺乏辅助曲线时，`tk-coolprop` 先求零压近似液相密度 $`p(\rho_L) \approx 0`$，再由低压理想气体逸度平衡极限 $`K(\delta_V)\approx\ln\delta_V = \ln\delta_L + \alpha_L^r + Z_L - 1`$ 构造高精度初值。此外，本库的直接 EOS 验算还揭示了 **CoolProp 8.1.0 丙二醇（PropyleneGlycol）超辅助曲线** 的数值偏离：在 `300 K` 时偏离其自身 Helmholtz EOS 达 `0.3%`，在 `213.5 K` 偏离高达四个数量级；关闭 `ENABLE_SUPERANCILLARIES` 后两者即完全一致。

---

## 2. 立方型状态方程、Michelsen 切平面稳定性与 Rachford–Rice 闪蒸（`tk-thermo`, `tk-chemicals`, `tk-core`）

### 2.1 统一 PR / SRK 立方方程、临界约束与 Cardano–牛顿根精修

[`crates/tk-thermo/src/cubic.rs`](../crates/tk-thermo/src/cubic.rs) 将 **Peng–Robinson (PR, 1976)** 与 **Soave–Redlich–Kwong (SRK, 1972)** 统一为同一双参数构型，并结合范德华单流体混合规则 $`a\alpha = \sum_{i,j} z_i z_j (1 - k_{ij})\sqrt{a\alpha_i\,a\alpha_j}`$ 与 $`b = \sum_i z_i b_i`$：

```math
P = \frac{RT}{V - b} - \frac{a\alpha(T)}{(V + \sigma b)(V + \varepsilon b)}, \qquad
(\sigma, \varepsilon) = \begin{cases} (1+\sqrt{2},\; 1-\sqrt{2}), & \text{PR}, \\ (1,\; 0), & \text{SRK}. \end{cases}
```

施加纯组分临界等温线拐点条件 $`\left(\frac{\partial P}{\partial V}\right)_{T_c} = \left(\frac{\partial^2 P}{\partial V^2}\right)_{T_c} = 0`$ 可唯一解出临界常数 $`\Omega_a, \Omega_b`$（$`b_i = \Omega_b R T_{c,i}/P_{c,i}`$，$`a_i = \Omega_a (R T_{c,i})^2 / P_{c,i}`$）。令 $`A = \frac{a\alpha P}{(RT)^2}`$、$`B = \frac{b P}{RT}`$、$`s = \sigma + \varepsilon`$、$`p = \sigma\varepsilon`$，压缩因子 $`Z = PV/(RT)`$ 满足 `CubicMix::z_roots` 所解的首一三次方程：

```math
Z^3 + (sB - B - 1)Z^2 + (pB^2 - sB^2 - sB + A)Z - (pB^3 + pB^2 + AB) = 0.
```

[`crates/tk-core/src/cubic.rs`](../crates/tk-core/src/cubic.rs) 先用 Vieta 三角形（判别式 $`\Delta \le 0`$ 三实根）或双曲 Cardano 公式求解析实根，随后对每个根执行**两步牛顿迭代抛光**，使 $`Z > B`$ 物理根精确至约 $`1\,\text{ulp}`$。

### 2.2 混合物逸度系数与相态识别参数（PIP）

由残余亥姆霍兹自由能 $`A^{\mathrm{res}}(T,V,\mathbf{n}) = -\int_\infty^V \bigl(P - \frac{nRT}{V'}\bigr)\,dV'`$ 对组分摩尔数 $`n_i`$ 求偏导 $`RT\ln\phi_i = (\partial A^{\mathrm{res}}/\partial n_i)_{T,V} - RT\ln Z`$，直接导出 `CubicMix::lnphis_at_Z` 与 `g_dep_RT` 实现的精确混合物逸度系数：

```math
\ln\phi_i = \frac{b_i}{b}(Z - 1) - \ln(Z - B) - \frac{A}{B(\sigma - \varepsilon)}\ln\!\left(\frac{Z + \sigma B}{Z + \varepsilon B}\right)\!\left(\frac{2\sum_j z_j(a\alpha)_{ij}}{a\alpha} - \frac{b_i}{b}\right),
```

并严格满足欧拉齐次求和关系 $`\sum_i z_i \ln\phi_i = G^{\mathrm{dep}}/(RT)`$。当立方方程仅存单一实根（超临界或近旋节线）时，基于 Venkatarathnam–Oellrich **相态识别参数（PIP）** 判定类液或类气相：

```math
\Pi := V\left[\frac{(\partial^2 P/\partial T\partial V)}{(\partial P/\partial T)_V} - \frac{(\partial^2 P/\partial V^2)_T}{(\partial P/\partial V)_T}\right], \qquad \Pi_{\mathrm{ig}} \equiv 1, \quad \Pi > 1 \implies \text{液相 (Liquid)}.
```

### 2.3 Michelsen 切平面距离（TPD）全局稳定性定理

记进料摩尔化学势偏置 $`d_i := \ln z_i + \ln\phi_i(\mathbf{z})`$，热力学第二定律等价于：单相在 $`(T, P, \mathbf{z})`$ 全局稳定，当且仅当摩尔吉布斯曲面在任意试验组成 $`\mathbf{w}`$ 处均位于切平面上方：

```math
\mathrm{TPD}(\mathbf{w}) \;=\; \sum_{i=1}^{N} w_i\Bigl(\ln w_i + \ln\phi_i(\mathbf{w}) - d_i\Bigr) \;\ge\; 0 \qquad \forall\,\mathbf{w} \in \Delta^{N-1}.
```

对非归一化试验摩尔数 $`W_i \ge 0`$（$`w_i = W_i / \sum_j W_j`$）求驻点条件 $`\ln W_i + \ln\phi_i(\mathbf{w}) - d_i = 0`$，即得到 [`crates/tk-thermo/src/flash.rs`](../crates/tk-thermo/src/flash.rs) 中 `stationary_point` 的定点迭代格式：

```math
\ln W_i^{(k+1)} = d_i - \ln\phi_i\bigl(\mathbf{w}^{(k)}\bigr), \qquad
t_m^* = \min \Bigl(1 - \sum_{i=1}^{N} W_i^*\Bigr) < 0 \;\iff\; \text{发生相分裂！}
```

每 6 步引入 **Crowe–Nishio 主特征值外推加速**，且外层汽液连续替代收敛判据收紧至 $`\sum_i (K_i^{\mathrm{new}}/K_i - 1)^2 < 10^{-26}`$（比上游 `thermo` 的 `1e-13` 更严苛）。

### 2.4 Rachford–Rice 严格单调性与 Leibovici–Nichita (LN2) 对数变换

给定相平衡常数 $`K_i = y_i/x_i`$，物料守恒导出关于气化率 $`\beta = V/F`$ 的 Rachford–Rice 方程：

```math
f(\beta) \;=\; \sum_{i=1}^{N} \frac{z_i (K_i - 1)}{1 + \beta(K_i - 1)} \;=\; 0, \qquad
f'(\beta) \;=\; -\sum_{i=1}^{N} \frac{z_i (K_i - 1)^2}{\bigl[1 + \beta(K_i - 1)\bigr]^2} \;<\; 0.
```

由于 $`f(\beta)`$ 在极点 $`\beta_i^{\mathrm{pole}} = -(K_i - 1)^{-1}`$ 处发散而在正组成 Whitson–Michelsen 区间 $`(\beta_{\min}, \beta_{\max})`$ 上严格单调递减，当真实根距边界仅几个 `ulp` 时极易受极点奇异性干扰。[`crates/tk-chemicals/src/flash.rs`](../crates/tk-chemicals/src/flash.rs) 采用 **Leibovici–Nichita (2008) LN2 逻辑斯蒂变量代换** 将开区间光滑映射至全实轴：

```math
\beta(y) = \beta_{\min} + \frac{\beta_{\max} - \beta_{\min}}{1 + e^{-y}}, \qquad
y \in (-\infty, +\infty),
```

并以二分法护航的三阶 Halley 迭代求解 $`y`$，全程永不在奇异端点处求值。

---

## 3. 过量吉布斯自由能与基团贡献活度系数模型（`tk-thermo`）

由欧拉齐次函数定理，液相组分活度系数 $`\gamma_i`$ 由摩尔过量吉布斯自由能 $`g^E(\mathbf{x}) = G^E/(n RT)`$ 求偏摩尔量 $`\ln\gamma_i = \partial(n g^E)/\partial n_i`$ 导出，自动严格满足恒温恒压 **Gibbs–Duhem 方程** $`\sum_{i=1}^N x_i\,d\ln\gamma_i = 0`$。[`crates/tk-thermo/src/activity.rs`](../crates/tk-thermo/src/activity.rs) 通过预缓存温度状态 `TDep` 实现以下四类模型：

1. **NRTL 模型**：含温度多项式交互参数 $`\tau_{ij}(T)`$、非随机参数 $`\alpha_{ij} = c_{ij} + d_{ij}T`$、$`G_{ij} = \exp(-\alpha_{ij}\tau_{ij})`$ 及局部和 $`S_j = \sum_k x_k G_{kj}`$、$`C_j = \sum_k x_k G_{kj}\tau_{kj}`$：

```math
\frac{G^E}{RT} = \sum_{i=1}^N x_i \frac{C_i}{S_i}, \qquad
\ln\gamma_i = \frac{C_i}{S_i} + \sum_{j=1}^N \frac{x_j G_{ij}}{S_j}\left(\tau_{ij} - \frac{C_j}{S_j}\right).
```

2. **Wilson 模型**：由局部体积能量因子 $`\Lambda_{ij}(T)`$ 与 $`S_i = \sum_j x_j \Lambda_{ij}`$ 给出：

```math
\frac{G^E}{RT} = -\sum_{i=1}^N x_i \ln S_i, \qquad
\ln\gamma_i = 1 - \ln S_i - \sum_{j=1}^N \frac{x_j \Lambda_{ji}}{S_j}.
```

3. **UNIQUAC 与 UNIFAC / Dortmund UNIFAC（全部 6 个版本）**：将 Staverman–Guggenheim 组合熵项（体积分数 $`\phi_i`$、表面积分数 $`\theta_i`$、$`l_i = 5(r_i - q_i) - (r_i - 1)`$）与基团局部表面能量残余项耦合（版本 0–3 使用 $`\psi_{mn} = \exp(-a_{mn}/T - b_{mn} - c_{mn} T)`$，版本 4–5 使用以 $`T_0 = 298.15\,\text{K}`$ 为参考的 Lyngby / NIST-KT 形式）。

---

## 4. 电解质统计力学：Debye–Hückel、Davies 与 Pitzer 离子相互作用理论（`tk-pyeql`）

> *许可证隔离说明*：`tk-pyeql` 采用 `LGPL-3.0-or-later` 许可，独立打包在 [`python-pyeql`](../python-pyeql/)（`thermokin_rs_pyeql`）中；宽松许可的主 wheel `thermokin-rs` 永不链接它。

### 4.1 线性化 Poisson–Boltzmann 屏蔽与 IAPWS 水介电模型

考虑介电常数为 $`\varepsilon(T, \rho)\varepsilon_0`$ 的水溶液中价态为 $`z_i`$ 的中心离子，在电中性条件与小电势展开 $`n_j e^{-z_j e\psi/(k_B T)} \approx n_j(1 - z_j e\psi / k_B T)`$ 下，平均电势 $`\psi(r)`$ 服从**线性化 Poisson–Boltzmann 方程**：

```math
\nabla^2 \psi(r) = \kappa^2 \psi(r), \qquad
\kappa^2 = \frac{2 e^2 N_A \rho_w}{\varepsilon_0 \varepsilon k_B T}\,I = B(T)^2 I, \qquad
I = \frac{1}{2}\sum_i m_i z_i^2.
```

对反离子氛围屏蔽电势执行可逆充电积分 $`w_e = \int_0^{z_i e} \psi_{\mathrm{cloud}}(q)\,dq`$，结合 [`crates/tk-pyeql/src/water.rs`](../crates/tk-pyeql/src/water.rs) 中 **IAPWS-IF97 第一区** 液态水密度与 **IAPWS R8-97** 静态介电常数，即得 [`crates/tk-pyeql/src/lib.rs`](../crates/tk-pyeql/src/lib.rs) 中的 Debye–Hückel 极限斜率：

```math
A^\gamma(T) = \frac{e^3 (2\pi N_A \rho_w)^{1/2}}{(4\pi \varepsilon_0 \varepsilon k_B T)^{3/2}}, \qquad
A^\phi(T) = \frac{A^\gamma(T)}{3}, \qquad
\ln\gamma_i^{\mathrm{DH}} = -A^\gamma z_i^2 \sqrt{I}.
```

随后通过离子有限尺寸修正（Güntelberg）、线性盐溶斥力项（Davies $`-0.2\,I`$）以及完整的 **Pitzer 维里离子相互作用展开** 处理高浓电解质：

```math
\ln\gamma_\pm = -\lvert z_c z_a\rvert A^\phi\left[\frac{\sqrt{I}}{1 + b\sqrt{I}} + \frac{2}{b}\ln(1 + b\sqrt{I})\right]
+ m\frac{2\nu_c\nu_a}{\nu_c+\nu_a}\bigl(B_{MX} + B_{MX}^\phi\bigr)
+ m^2\frac{3(\nu_c\nu_a)^{3/2}}{\nu_c+\nu_a} C^\phi.
```

### 4.2 Pitzer $`f_1(x)`$ 与 $`f_2(x)`$ 函数的无相消泰勒级数

在 Pitzer 第二维里系数 $`B_{MX}(I) = \beta^{(0)} + \beta^{(1)} f_1(\alpha_1\sqrt{I}) + \beta^{(2)} f_1(\alpha_2\sqrt{I})`$ 中，静电屏蔽核函数为

```math
f_1(x) = \frac{2\bigl[1 - (1 + x)e^{-x}\bigr]}{x^2}, \qquad
f_2(x) = \frac{x}{2}f_1'(x) = -\frac{2\bigl[1 - (1 + x + x^2/2)e^{-x}\bigr]}{x^2}.
```

当 $`x = \alpha\sqrt{I} \to 0`$ 时，分子呈 $`O(x^2)`$ 相消而分母除以 $`x^2`$，导致舍入误差 $`u = 2^{-53}`$ 被放大为 $`O(u/x^2)`$（上游 `pyEQL` 在 $`x=10^{-6}`$ 处误差已超过 **`1e-8`**）。`tk-pyeql` 在 $`\lvert x\rvert < 1`$ 区间直接展开 $`e^{-x} = \sum_{k=0}^\infty \frac{(-x)^k}{k!}`$，在解析层面彻底消去 $`k=0, 1`$ 奇异相消项：

```math
\begin{aligned}
f_1(x) &= 2\sum_{k=2}^{\infty} \frac{(-1)^k (k - 1)}{k!}\,x^{k-2} = 1 - \frac{2}{3}x + \frac{1}{4}x^2 - \cdots, \\
f_2(x) &= 2\sum_{k=3}^{\infty} \frac{(-1)^k \bigl(1 - k + \frac{k(k-1)}{2}\bigr)}{k!}\,x^{k-2},
\end{aligned}
```

使全稀溶液区间的相对误差始终稳定在 `float64` 机器精度（$`< 10^{-15}`$）。

### 4.3 对数空间多元酸形态分布与 PHREEQC 温度公式核查

计算多元酸脱除 $`n`$ 个质子的分布分数时，上游 `pyEQL` 直接对高 pH 幂次求指数会导致强酸在高 pH 下溢为 `0.0 / 0.0 = NaN`。`tk-pyeql::alpha` 将各形态转化为以 10 为底的对数 $`\ell_j = -\sum_{i=1}^j \mathrm{p}K_{a,i} - (N - j)\,\mathrm{pH}`$ 并通过减去最大值 $`\ell_{\max}`$ 做 log-sum-exp 归一化，彻底根除下溢。同时，`tk-pyeql` 同时提供与上游 `adjust_temp_pitzer`（含 `+1/T_ref` 符号及 `c2` 复用笔误）完全一致的版本与标准 6 项 `adjust_temp_pitzer_phreeqc` 版本。

---

## 5. 二元 CALPHAD 相平衡：Redlich–Kister、下凸包与公切线牛顿精修（`tk-calphad`）

### 5.1 化合物能量模型（CEF）与同步 Horner 求导递推

在 [`crates/tk-calphad/src/lib.rs`](../crates/tk-calphad/src/lib.rs) 中，含一个混合亚晶格（化学计量比 $`a`$）及若干单物种固定亚晶格（含 $`n_A, n_B`$ 原子，总和 $`n_0 = n_A + n_B`$）的二元相通过 $`x = (ay + n_B)/(a + n_0)`$ 将亚晶格格点分数 $`y \in [0, 1]`$ 线性映射到宏观原子摩尔分数 $`x`$。其每摩尔化学式单位吉布斯自由能为：

```math
\begin{aligned}
G_f(y, T) &= (1 - y)G_A(T) + y G_B(T) + RT\,a\bigl[y\ln y + (1 - y)\ln(1 - y)\bigr] \\
&\quad + y(1 - y)\sum_{k=0}^{m} L_k(T)(1 - 2y)^k,
\end{aligned}
```

记 $`u := 1 - 2y`$。为了单遍同时算出每摩尔原子吉布斯能 $`G_m = G_f/(a + n_0)`$、化学势斜率 $`dG_m/dx = G_f'/a`$ 与相稳定性曲率 $`d^2 G_m/dx^2 = (a + n_0) G_f'' / a^2`$，`PhaseT::gf` 利用**同步 Horner 递推**联立求解 $`S(u) = \sum_k L_k u^k`$ 及其一阶、二阶导数：

```math
S_2 \leftarrow S_2 u + 2 S_1, \qquad S_1 \leftarrow S_1 u + S, \qquad S \leftarrow S u + L_k,
```

从而直接得到 $`E_1 = u S - 2y(1-y) S_1`$ 与 $`E_2 = -2(S + 2u S_1 - 2y(1-y) S_2)`$；单相内部满足旋节线局域凸性条件 $`d^2 G_m / dx^2 > 0`$。

### 5.2 下凸包构造与二阶收敛的公切线牛顿法

在固定温度 $`T`$ 与总成分 $`x`$ 下，系统平衡态要求在所有相与化合物混合物中极小化 $`\sum_p f_p G_m^{(p)}(x_p)`$（满足 $`\sum_p f_p x_p = x`$），这在几何上严格等价于所有相曲线并集 $`\bigcup_p \{(x, G_m^{(p)}(x))\}`$ 的**下凸包（Lower Convex Hull）**。`Model::diagram` 用 Andrew 单调链求得离散下凸包后，对每一条跨越两相的凸包边执行精确 $`2\times 2`$ 公切线牛顿精修（等价于两相化学势相等 $`\mu_A^\alpha = \mu_A^\beta`$ 与 $`\mu_B^\alpha = \mu_B^\beta`$）：

```math
F_1(x_1, x_2) = G_1'(x_1) - G_2'(x_2) = 0, \qquad
F_2(x_1, x_2) = G_1(x_1) + G_1'(x_1)(x_2 - x_1) - G_2(x_2) = 0,
```

其在平衡两相端元处（$`x_1 < x_2`$、$`G_1'' > 0`$、$`G_2'' > 0`$）的雅可比行列式严格为正：

```math
\begin{aligned}
\mathbf{J}(x_1, x_2) &= \begin{pmatrix} G_1''(x_1) & -G_2''(x_2) \\ G_1''(x_1)(x_2 - x_1) & G_1'(x_1) - G_2'(x_2) \end{pmatrix}, \\
\det\mathbf{J} &= G_1''(x_1) G_2''(x_2)(x_2 - x_1) > 0 \qquad (\text{当 } F_1=0),
\end{aligned}
```

从而在局部保证严格的**二阶平方收敛**（在 Al–Zn 网格上较 `pycalphad` 提速 **867×**），并按杠杆定律 $`f_\alpha = (x_2 - x)/(x_2 - x_1)`$ 精确分配相分数。

---

## 6. 化学平衡对偶严格凸规划与刚性质量作用 NDF/BDF 积分（`tk-chempy`, `tk-core`）

### 6.1 Gibbs 对偶严格凸优化定理（`EqSystem`）

直接求解跨 30 个数量级的水溶液多重平衡 $`\prod_{i=1}^N c_i^{\nu_{ji}} = K_j`$ 与线性守恒约束 $`\mathbf{A}\mathbf{c} = \mathbf{A}\mathbf{c}_0`$（其中 $`\mathbf{A}\in\mathbb{R}^{r\times N}`$ 张成反应不变量零空间 $`\ker(\boldsymbol{\nu})`$）极易在原空间遭遇病态尺度。[`crates/tk-chempy/src/equilibrium.rs`](../crates/tk-chempy/src/equilibrium.rs) 将问题转化为**无约束严格凸对偶问题**：

1. 取满足 $`\boldsymbol{\nu}\boldsymbol{\mu}^0 = -\ln\mathbf{K}`$ 的最小范数特解 $`\boldsymbol{\mu}^0`$，并用再正交化修正 Gram–Schmidt 构造 $`\ker(\boldsymbol{\nu})`$ 的标准正交基 $`\mathbf{A}`$；
2. 参数化所有正浓度为 $`\ln\mathbf{c}(\boldsymbol{\lambda}) = -\boldsymbol{\mu}^0 + \mathbf{A}^\top\boldsymbol{\lambda}`$，利用 $`\boldsymbol{\nu}\mathbf{A}^\top = \mathbf{0}`$ 使所有质量作用平衡条件 $`\boldsymbol{\nu}\ln\mathbf{c} = \ln\mathbf{K}`$ 在迭代每一步均**机器精度恒成立**；
3. 构造对偶凸势函数 $`\varphi(\boldsymbol{\lambda})`$，其梯度恰好等于守恒律残差，且其 Hessian 矩阵严格正定：

```math
\begin{aligned}
\varphi(\boldsymbol{\lambda}) &:= \sum_{i=1}^{N} \exp\bigl(-\mu_i^0 + (\mathbf{A}^\top\boldsymbol{\lambda})_i\bigr) - \boldsymbol{\lambda}^\top \mathbf{A}\mathbf{c}_0, \\
\nabla\varphi &= \mathbf{A}\bigl(\mathbf{c}(\boldsymbol{\lambda}) - \mathbf{c}_0\bigr), \qquad
\nabla^2\varphi = \mathbf{A}\,\mathrm{diag}(\mathbf{c})\,\mathbf{A}^\top \succ \mathbf{0}.
\end{aligned}
```

算法预先剔除初态无法生成的不可达物种以保证强制性（coercivity），使 **Armijo 线搜索牛顿法全局收敛**至约 **$`10^{-15}`$** 守恒残差（显著优于原版 ChemPy 遗留的 `1e-11` 残差，碳酸盐滴定提速 **1,703×**）。

### 6.2 质量作用动力学与变阶刚性 NDF/BDF 积分器

针对质量作用动力学方程组 $`\dot{\mathbf{c}} = (\mathbf{P} - \mathbf{R})^\top \mathbf{r}(\mathbf{c})`$（$`r_j = k_j \prod_i c_i^{\alpha_{ji}}`$），[`crates/tk-chempy/src/kinetics.rs`](../crates/tk-chempy/src/kinetics.rs) 直接解析汇编稀疏雅可比 $`J_{ik} = \sum_j \nu_{jk}^{\mathrm{net}} r_j \alpha_{ji}/c_i`$，并接入忠实移植自 SciPy 的 **1–5 阶准定步长 NDF/BDF 刚性微分方程积分器**（[`crates/tk-core/src/ode.rs`](../crates/tk-core/src/ode.rs)，Fenton 自由基体系提速 **348×**）：

```math
\sum_{m=1}^{k} \gamma_m \nabla^m \mathbf{y}_{n+1} - \kappa_k \gamma_k \bigl(\mathbf{y}_{n+1} - \mathbf{y}_{n+1}^{(0)}\bigr) = h\,\mathbf{f}(t_{n+1}, \mathbf{y}_{n+1}),
```

其中 $`\kappa = (-0.1850,\; -1/9,\; -0.0823,\; -0.0415,\; 0)`$ 为 Shampine–Reichelt 数值微分公式稳定化系数。

---

## 7. 燃烧化学动力学、Lindemann–Troe 压力衰减与绝热定压反应器（`tk-cantera`）

### 7.1 NASA-7 多项式、Troe 压力衰减与微观可逆性

[`crates/tk-cantera/src/mech.rs`](../crates/tk-cantera/src/mech.rs) 采用分段 7 系数 NASA 多项式计算理想气体物种热容、焓与熵：

```math
\frac{c_p^\circ}{R} = \sum_{j=0}^{4} a_j T^j, \qquad
\frac{h^\circ}{RT} = \sum_{j=0}^{4} \frac{a_j}{j+1} T^j + \frac{a_5}{T}, \qquad
\frac{s^\circ}{R} = a_0\ln T + \sum_{j=1}^{4} \frac{a_j}{j} T^j + a_6.
```

对单分子压力衰减反应 $`A + M \rightleftharpoons A^* + M,\; A^* \to \text{产物}`$ 应用准稳态近似（QSSA）得到 Lindemann 速率 $`k = k_\infty \frac{P_r}{1 + P_r}`$（$`P_r = k_0[M]/k_\infty`$），**Troe 展宽模型**再乘以精确展宽因子 $`F(T, P_r)`$（与 Cantera 3.2.0 完全一致）：

```math
\log_{10} F(T, P_r) = \frac{\log_{10} F_{\mathrm{cent}}(T)}{1 + \left(\frac{\log_{10} P_r + c}{N - 0.14(\log_{10} P_r + c)}\right)^2}, \qquad
F_{\mathrm{cent}} = (1 - a)e^{-T/T_3} + a\,e^{-T/T_1} + e^{-T/T_2/T},
```

其中 $`c = -0.4 - 0.67\log_{10} F_{\mathrm{cent}}`$、$`N = 0.75 - 1.27\log_{10} F_{\mathrm{cent}}`$，逆反应速率严格满足细致平衡 $`k_r = k_f / K_c(T)`$。

### 7.2 绝热定压反应器守恒律与变平均分子量解析雅可比

对于闭合绝热定压理想气体混合物，总质量守恒（$`\sum_k Y_k = 1`$）与热力学第一定律总比焓守恒（$`dh = \sum_k (h_k dY_k + Y_k c_{p,k} dT) = 0`$）导出 [`crates/tk-cantera/src/reactor.rs`](../crates/tk-cantera/src/reactor.rs) 求解的微分方程组：

```math
\frac{dY_k}{dt} = \frac{\dot{\omega}_k W_k}{\rho}, \qquad
\frac{dT}{dt} = -\frac{\sum_{k=1}^{N} h_k(T)\,\dot{\omega}_k}{\rho\,c_p}, \qquad
\rho = \frac{P \bar{W}}{R T}, \quad \bar{W} = \left(\sum_{i=1}^N \frac{Y_i}{W_i}\right)^{-1}.
```

由于摩尔浓度 $`C_k = \frac{\rho Y_k}{W_k}`$ 通过平均摩尔质量 $`\bar{W}`$ 与全部组分质量分数隐式耦合（$`\frac{\partial \ln \bar{W}}{\partial Y_i} = -\frac{\bar{W}}{W_i}`$），链式求导得到精确的秩-1 密度耦合雅可比矩阵：

```math
\frac{\partial C_j}{\partial Y_i} = \frac{\rho}{W_i}\delta_{ij} - \frac{\bar{W}}{W_i}C_j
\quad\Longrightarrow\quad
\frac{\partial \dot{Y}_k}{\partial Y_i} = \frac{W_k}{\rho}\left(\frac{\rho}{W_i}\frac{\partial\dot{\omega}_k}{\partial C_i} - \frac{\bar{W}}{W_i}\Bigl[\sum_j \frac{\partial\dot{\omega}_k}{\partial C_j} C_j - \dot{\omega}_k\Bigr]\right),
```

与 `reactor.rs` 第 53–66 行逐项吻合。

---

## 8. 流体力学：无消去 Colebrook、Lambert W₋₁(−e⁻ʸ) 管流与 1976 标准大气（`tk-fluids`, `tk-core`）

### 8.1 基于 $`\ln W_0(e^L)`$ 恒等式的无相消 Colebrook–White 精确解

湍流管流 Darcy 摩阻系数 $`f_D`$ 服从隐式 Colebrook–White 方程：

```math
\frac{1}{\sqrt{f_D}} = -2\log_{10}\!\left(\frac{\varepsilon/D}{3.7} + \frac{2.51}{\mathrm{Re}\sqrt{f_D}}\right).
```

令 $`y := \frac{\ln 10}{2\sqrt{f_D}}`$ 并引入 [`crates/tk-fluids/src/friction.rs`](../crates/tk-fluids/src/friction.rs) 中的两个无量纲自然变量：

```math
\begin{aligned}
x_1 &= \frac{\ln 10}{2 \cdot 3.7 \cdot 2.51}\,\frac{\varepsilon}{D}\mathrm{Re} \approx 0.12396818633541755\,\frac{\varepsilon}{D}\mathrm{Re}, \\
x_2 &= \ln\mathrm{Re} - \ln\!\left(\frac{5.02}{\ln 10}\right) \approx \ln\mathrm{Re} - 0.7793974884556819,
\end{aligned}
```

则原方程化为标准形式 $`(x_1 + y)\,e^{x_1 + y} = e^{x_1 + x_2}`$，其主分支精确解即 $`x_1 + y = W_0(e^{x_1 + x_2})`$。上游 `fluids` 直接计算 $`W_0(e^{x_1 + x_2}) - x_1`$，不仅把两个按 $`O((\varepsilon/D)\mathrm{Re})`$ 同步增长的大数相减导致严重有效数字相消（$`(\varepsilon/D)\mathrm{Re} \in [300, 2700]`$ 处丢失两位精度，误差达 `3e-14`），更会在 $`(\varepsilon/D)\mathrm{Re} \approx 2700`$ 处因 $`e^{x_1+x_2}`$ 超过 `f64` 上限而彻底溢出！

利用 Lambert $`W`$ 定义恒等式 $`W_0(e^L) + \ln W_0(e^L) = L = x_1 + x_2`$，`tk-fluids` 在**解析阶段彻底消去大项 $`x_1`$**：

```math
y = W_0(e^{x_1+x_2}) - x_1 = x_2 - \ln W_0(e^{x_1+x_2}), \qquad
f_D = \frac{(\ln 10 / 2)^2}{\bigl(x_2 - \ln W_0(e^{x_1+x_2})\bigr)^2},
```

再通过 [`crates/tk-core/src/special.rs`](../crates/tk-core/src/special.rs) 中的 `lambertw0_exp(L)` 采用 **Fritsch–Shafer–Crowley 四阶迭代**直接求解 $`w + \ln w = L`$，全程永不计算 $`e^L`$，对任意雷诺数与粗糙度均稳定保持 **`4e-15`** 精度（vs 40 位 `mpmath`，并提速 **251×**）。

### 8.2 等温可压缩管流与免下溢 $`W_{-1}(-e^{-y})`$ 求解

对一维定常等温可压缩管流动量积分 $`v\,dv + \frac{dP}{\rho} + f_D\frac{v^2}{2D}dx = 0`$（理想气体 $`\rho = \rho_1 P/P_1`$）求临界壅塞条件 $`d\dot{m}/dP_2 = 0`$，导出声速极限压力满足 $`\frac{P_1^2}{P_{\mathrm{cf}}^2} = 1 + f_D\frac{L}{D} + 2\ln\frac{P_1}{P_{\mathrm{cf}}}`$。令 $`w = -P_1^2/P_{\mathrm{cf}}^2 \le -1`$，即化为 $`w + \ln(-w) = -(1 + f_D L/D) =: y`$，故严格有（[`crates/tk-fluids/src/compressible.rs`](../crates/tk-fluids/src/compressible.rs)）：

```math
P_{\mathrm{cf}} = \frac{P_1}{\sqrt{-W_{-1}(-e^{-(1 + f_D L/D)})}}.
```

在长管道（$`f_D L/D \gtrsim 700`$）中，$`-e^y`$ 会跌入 `f64` 非规格化区间甚至归零，令上游 `fluids` 损失多达 **6 位有效数字（`2e-6`）** 乃至崩溃；`lambertw_m1_neg_exp(y)` 直接在对数空间用 Halley 迭代求解 $`w + \ln(-w) = y`$，彻底杜绝下溢。

### 8.3 1976 美国标准大气模型

[`crates/tk-fluids/src/atmosphere.rs`](../crates/tk-fluids/src/atmosphere.rs) 将几何高度 $`Z`$ 换算为重力位势高度 $`H = \frac{R_0 Z}{R_0 + Z}`$（$`R_0 = 6{,}356{,}766\,\text{m}`$），在 8 层分段线性温度剖面上分别求解等温指数律与恒定直减率幂律流体静力学方程，并同步给出 Sutherland 粘性系数与理想气体声速。

---

## 9. 传热学原理：ε-NTU 热力学排序、错流 I₀(v) 积分与湍流边界层类比（`tk-ht`, `tk-core`）

### 9.1 换热器微分能量守恒与有效度热力学排序

定义热容比 $`C_r = C_{\min}/C_{\max} \in [0, 1]`$ 与传热单元数 $`\mathrm{NTU} = UA/C_{\min}`$，对微元换热方程 $`d\dot{Q} = U(T_h - T_c)\,dA`$ 积分给出 [`crates/tk-ht/src/hx.rs`](../crates/tk-ht/src/hx.rs) 全部 8 种换热构型的正/反算式，其传热有效度严格满足热力学序关系：

```math
\varepsilon_{\mathrm{boiler}} \;\ge\; \varepsilon_{\mathrm{counterflow}} \;\ge\; \varepsilon_{\mathrm{crossflow}} \;\ge\; \varepsilon_{\mathrm{shell\text{-}tube}} \;\ge\; \varepsilon_{\mathrm{parallel}}.
```

其中两侧均未混合错流（unmixed–unmixed crossflow）的二维双曲偏微分方程通过拉普拉斯变换与黎曼函数导出 Triboix (2009) 精确积分形式，由 `crossflow_unmixed` 结合 16 点复合 Gauss–Legendre 求积（[`crates/tk-core/src/quad.rs`](../crates/tk-core/src/quad.rs)）和修正贝塞尔函数 $`I_0(v)`$（[`crates/tk-core/src/special.rs`](../crates/tk-core/src/special.rs)）求解：

```math
\begin{aligned}
\varepsilon_{\mathrm{cross}}(\mathrm{NTU}, C_r) = \frac{1}{C_r} - \frac{e^{-C_r\,\mathrm{NTU}}}{2(C_r\,\mathrm{NTU})^2}\int_{0}^{2\,\mathrm{NTU}\sqrt{C_r}} \!\Bigl(&1 + \mathrm{NTU} - \frac{v^2}{4 C_r\,\mathrm{NTU}}\Bigr) \\
&\times e^{-v^2/(4 C_r\,\mathrm{NTU})}\,v\,I_0(v)\,dv.
\end{aligned}
```

### 9.2 层流等热流解析极值与湍流对流类比

圆管内充分发展层流 Poiseuille 抛物线速度剖面 $`u(r) = 2\bar{u}(1 - r^2/R^2)`$ 在均匀壁面热流 $`q_w''`$ 边界下，对能量方程积分两次得温度分布 $`T(r) - T_m = \frac{q_w'' R}{k}\bigl(\frac{r^2}{R^2} - \frac{r^4}{4 R^4} - \frac{7}{24}\bigr)`$，求混合杯平均温差即严格导出解析极限：

```math
\mathrm{Nu}_q = \frac{2R\,h}{k} = \frac{2R\,q_w''}{k\,(T_w - T_m)} = \left[\frac{11}{48}\right]^{-1} = \frac{48}{11} \approx 4.363636\dots
```

在湍流区（[`crates/tk-ht/src/conv.rs`](../crates/tk-ht/src/conv.rs)），全面实现 Dittus–Boelter、Colburn、Sieder–Tate、**Gnielinski (1976)**（提速 **130×**）、Petukhov–Kirillov–Popov、液态金属 Martinelli（$`\mathrm{Pr} < 0.03`$）与 Churchill–Zajic 关联式。

---

## 10. 热物性关联式、核心数值内核与「理论 ↔ 代码 ↔ 验证」总表（`tk-chemicals`, `tk-core`）

[`crates/tk-chemicals/`](../crates/tk-chemicals/) 涵盖 65 项物性关联式，包括 Lee–Kesler 对比态蒸气压（**171×**）、Wagner 重整化标度蒸气压（$`\tau = 1 - T/T_c`$ 幂次 $`1, 1.5, 2.5, 5`$）、COSTALD 饱和/高压液体体积（**167×**）、Pitzer–Curl 与 Tsonopoulos 第二维里系数以及 Watson/Pitzer 汽化焓；[`crates/tk-core/`](../crates/tk-core/) 统一提供经过 IEEE-754 数值加固的基础数值内核。

| 章节 | 核心定理 / 方程 | Rust 内核实现 | 自动化数值验证 |
|---|---|---|---|
| **1. Helmholtz EOS** | $`\alpha^0+\alpha^r`$, Legendre $`p,u,h,s,c_v,c_p,w`$, Akasaka $`(J,K)`$ | [`crates/tk-coolprop/src/eos.rs`](../crates/tk-coolprop/src/eos.rs), [`solve.rs`](../crates/tk-coolprop/src/solve.rs) | [`verify_math.py`](../scripts/verify_math.py) Checks 1–2 |
| **2. 立方型 EOS 与闪蒸** | PR/SRK $`\Omega_a,\Omega_b`$, Cardano+牛顿, Michelsen TPD, LN2 RR | [`crates/tk-thermo/src/cubic.rs`](../crates/tk-thermo/src/cubic.rs), [`flash.rs`](../crates/tk-thermo/src/flash.rs), [`tk-chemicals/flash.rs`](../crates/tk-chemicals/src/flash.rs) | [`verify_math.py`](../scripts/verify_math.py) Checks 3–5 |
| **3. 活度系数 $`G^E`$** | Euler $`\ln\gamma_i`$, NRTL / Wilson / UNIQUAC / UNIFAC Gibbs–Duhem | [`crates/tk-thermo/src/activity.rs`](../crates/tk-thermo/src/activity.rs) | [`verify_math.py`](../scripts/verify_math.py) Check 6 |
| **4. 电解质统计力学** | Poisson–Boltzmann $`A^\gamma=3A^\phi`$, Pitzer $`f_1,f_2`$ 泰勒, 对数形态 $`\alpha_n`$ | [`crates/tk-pyeql/src/lib.rs`](../crates/tk-pyeql/src/lib.rs), [`water.rs`](../crates/tk-pyeql/src/water.rs) | [`verify_math.py`](../scripts/verify_math.py) Checks 7–10 |
| **5. 二元 CALPHAD** | Redlich–Kister Horner $`(S,S',S'')`$, 下凸包, $`\det\mathbf{J}>0`$ 公切线 | [`crates/tk-calphad/src/lib.rs`](../crates/tk-calphad/src/lib.rs) | [`verify_math.py`](../scripts/verify_math.py) Checks 11–12 |
| **6. ChemPy 对偶与 BDF** | $`\nabla^2\varphi(\lambda)\succ 0`$, Armijo 牛顿 $`10^{-15}`$, NDF/BDF 1–5 阶 | [`crates/tk-chempy/src/equilibrium.rs`](../crates/tk-chempy/src/equilibrium.rs), [`tk-core/src/ode.rs`](../crates/tk-core/src/ode.rs) | [`verify_math.py`](../scripts/verify_math.py) Checks 13–14 |
| **7. Cantera 反应器** | NASA-7, Troe 衰减, $`dh/dt=0`$, 链式求导 $`\bar{W}`$ 解析雅可比 | [`crates/tk-cantera/src/mech.rs`](../crates/tk-cantera/src/mech.rs), [`reactor.rs`](../crates/tk-cantera/src/reactor.rs) | [`verify_math.py`](../scripts/verify_math.py) Checks 15–17 |
| **8. 流体力学加固** | 无消去 Colebrook, $`W_{-1}(-e^{-y})`$ 临界管流, 1976 标准大气 | [`crates/tk-fluids/src/friction.rs`](../crates/tk-fluids/src/friction.rs), [`compressible.rs`](../crates/tk-fluids/src/compressible.rs), [`atmosphere.rs`](../crates/tk-fluids/src/atmosphere.rs) | [`verify_math.py`](../scripts/verify_math.py) Checks 18–20 |
| **9. 传热学与类比** | $`\varepsilon`$-NTU 排序, Triboix $`I_0(v)`$, $`\mathrm{Nu}_q=48/11`$, Gnielinski | [`crates/tk-ht/src/hx.rs`](../crates/tk-ht/src/hx.rs), [`conv.rs`](../crates/tk-ht/src/conv.rs), [`tk-core/src/special.rs`](../crates/tk-core/src/special.rs) | [`verify_math.py`](../scripts/verify_math.py) Checks 21–22 |
| **10. 物性与基准一致性** | Lee–Kesler & COSTALD 饱和方程, JSON 实测基准数值一致性 | [`crates/tk-chemicals/`](../crates/tk-chemicals/), [`bench/`](../bench/) | [`verify_math.py`](../scripts/verify_math.py) Checks 23–24 |
