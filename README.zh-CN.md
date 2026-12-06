<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="thermokin-rs logo">

<h1>thermokin-rs</h1>

<p><b>为 Python 热力学、化学动力学、流体力学、传热学与相平衡生态提供 Rust（PyO3 + Rayon）并行加速</b><br>
9 个核心上游库 · 11 个 Rust Crate · 556 项逐元素对拍测试 · 实测提速最高 3,394× · 10 章第一性原理数理推导</p>

<p>
  <a href="#覆盖范围9-大核心库"><img alt="移植 9 个上游库" src="https://img.shields.io/badge/%E4%B8%8A%E6%B8%B8%E5%BA%93-9%20%E4%B8%AA-0284c7?style=flat-square"></a>
  <a href="#架构与仓库目录"><img alt="11 个 Rust Crate" src="https://img.shields.io/badge/Rust%20Crates-11-ea580c?style=flat-square"></a>
  <a href="#实测性能全景"><img alt="最高加速 3394 倍" src="https://img.shields.io/badge/%E6%9C%80%E9%AB%98%E5%8A%A0%E9%80%9F-3%2C394%C3%97-c2410c?style=flat-square"></a>
  <a href="#验证精度556-项对拍测试"><img alt="556 项对拍测试" src="https://img.shields.io/badge/%E5%AF%B9%E6%8B%8D%E9%AA%8C%E8%AF%81-556%20%E9%A1%B9-15803d?style=flat-square"></a>
  <img alt="Python 3.10+ Rust 1.80+" src="https://img.shields.io/badge/Python-3.10%2B%20%C2%B7%20Rust%201.80%2B-2563eb?style=flat-square">
  <a href=".github/workflows/ci.yml"><img alt="CI 涵盖 Rust、数学与公式检查" src="https://img.shields.io/badge/CI-Rust%20%2B%20%E6%95%B0%E7%90%86%20%2B%20%E5%85%AC%E5%BC%8F%E6%A0%A1%E9%AA%8C-0d9488?style=flat-square"></a>
</p>

<p><a href="README.md">English</a> · <b>简体中文</b></p>

<p>
  <a href="#项目简介">项目简介</a> ·
  <a href="#快速安装与使用">快速开始</a> ·
  <a href="#实测性能全景">性能基准</a> ·
  <a href="#数学与物理原理精要">数理推导</a> ·
  <a href="#数值加固与上游缺陷核查">数值加固</a> ·
  <a href="#架构与仓库目录">架构与目录</a> ·
  <a href="#覆盖范围9-大核心库">覆盖范围 (9)</a> ·
  <a href="#测试校验与开源许可">测试与许可</a>
</p>

<img src="docs/assets/hero-preview.zh.svg" width="900" alt="thermokin-rs 总览：左侧为单核 Rust 与 4 核 Rayon 对数坐标实测加速倍数前十，右侧为 NumPy 广播接口与核心数理公式">

<sub>左图：来自 <code>bench/results_*.json</code> 的实测加速倍数前十（对数坐标，同时展示 Rust ×1 与 4 核 Rayon ×4）；右图：签名兼容的 NumPy 广播接口及经 <code>scripts/verify_math.py</code> 校验的第一性原理方程。</sub>

</div>

---

## 项目简介

**`thermokin-rs`** 是 [chem-rs](https://github.com/FelixJiashengFu/chem-rs)、[bio-rs](https://github.com/FelixJiashengFu/bio-rs) 与 [sno-rs](https://github.com/FelixJiashengFu/sno-rs) 在热力学、动力学与传递过程领域的姊妹工程。它将 **9 个核心开源 Python 科学计算库**（`chemicals`、`fluids`、`ht`、`thermo`、`ChemPy`、`pyEQL`、`Cantera`、`CoolProp`、`pycalphad`）中最耗时的计算内核移植到 Rust（`PyO3`），保留原库的函数名称与参数顺序，天然支持 NumPy 数组广播，并在释放 GIL 后借助 `rayon` 自动扩展到全部 CPU 核心。

<table>
  <tr>
    <td align="center" width="25%"><h3>3,394×</h3><sub>最高多核实测加速<br><code>pyEQL</code> Pitzer (3.3 s → 972 µs)</sub></td>
    <td align="center" width="25%"><h3>137 种流体</h3><sub>多参数 Helmholtz 状态方程<br>覆盖 CoolProp 全部纯质/准纯质</sub></td>
    <td align="center" width="25%"><h3>4 × 10⁻¹⁵</h3><sub>Colebrook 摩阻相对精度<br>对照 40 位 <code>mpmath</code>（无溢出）</sub></td>
    <td align="center" width="25%"><h3>556 项对拍</h3><sub>逐元素上游一致性测试<br>+ 24 项第一性原理数值核验</sub></td>
  </tr>
</table>

| 使用场景 | 入口路径 | 核心能力 |
|---|---|---|
| **高速运行宽松许可热力学/流体/传热/动力学** | `import thermokin_rs.<模块>`（`chemicals`, `fluids`, `ht`, `thermo`, `chempy`, `cantera`, `coolprop`, `calphad`） | 与上游签名完全兼容的标量/NumPy 广播内核，释放 GIL 全核并行 |
| **调用电解质活度系数内核（LGPL-3.0）** | [`python-pyeql/`](python-pyeql/)（`import thermokin_rs_pyeql`） | 独立分发的 LGPL wheel：IAPWS 水物性、Debye–Hückel、Davies 与 Pitzer 模型 |
| **研读 10 章数学与物理第一性原理全书** | [`docs/MATH_AND_PHYSICS.zh-CN.md`](docs/MATH_AND_PHYSICS.zh-CN.md) · [`scripts/verify_math.py`](scripts/verify_math.py) | 从 Helmholtz 勒让德变换到 Colebrook $`\ln W_0`$ 消去的完整证明 + 24 项验证 |
| **复现基准测试与 556 项对拍套件** | [`bench/run_benchmarks.py`](bench/run_benchmarks.py) · [`tests/`](tests/) | 单核/全核交替基准脚本 + 对照上游、`teqp`、`ThermoPack`、`mpmath` 的测试 |

三条核心工程原则：

1. **绝不用静默近似敷衍**：所有移植函数均在相同输入上与原库逐元素对拍（并引入 `teqp`、`ThermoPack`、`mpmath` 等独立参照）。未移植功能（如 Cantera 输运/PLOG、CoolProp 混合物、多混合亚晶格 CALPHAD）会明确抛出 `NotImplementedError` 或不提供接口。
2. **数值精度全面加固**：多项内核彻底消除了上游 Python 实现中的有效数字相消、非规格化数下溢和迭代过早收敛缺陷，在极端区间依然稳定保持 `~1e-15` 机器精度。
3. **严格的许可证边界隔离**：主 wheel 严格维持宽松许可（`MIT AND BSD-2-Clause AND BSD-3-Clause`），LGPL 许可的 `pyEQL` 独立置于 `tk-pyeql` 与 `thermokin-rs-pyeql` wheel，主包永不链接它。

---

## 快速安装与使用

编译环境需要 **Rust ≥ 1.80** 与 **Python ≥ 3.10**。

```bash
git clone https://github.com/FelixJiashengFu/thermokin-rs.git
cd thermokin-rs
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release                       # 编译安装主包 thermokin_rs._core
(cd python-pyeql && maturin develop --release)  # 可选：独立 LGPL 电解质包 thermokin_rs_pyeql
```

```python
import numpy as np
import cantera as ct
import thermokin_rs.fluids as rf
import thermokin_rs.coolprop as tkcp
import thermokin_rs.cantera as tkct

# 1. 并行计算 1,000,000 个雷诺数的无相消 Colebrook 摩阻系数 (251×)
Re = np.logspace(4, 8, 1_000_000)
fd = rf.Colebrook(Re, 1e-4)

# 2. 向量化 CoolProp PropsSI，直接读取本机安装的 CoolProp 流体定义 (T(p,h) 21×)
h = np.linspace(2e5, 3e6, 10_000)
T = tkcp.PropsSI("T", "P", 1e5, "H", h, "Water")

# 3. 把 Cantera 反应机理导出到 Rust，单次无 GIL 调用算完 500 个热力学状态
gas = ct.Solution("gri30.yaml")
mech = tkct.from_cantera(gas)
T_arr = np.linspace(1000, 2500, 500)
Y = np.tile(gas.Y, (500, 1))
wdot = mech.net_production_rates(T_arr, ct.one_atm, Y)   # 返回形状 (500, n_species)
```

* 输入标量返回 Python 浮点数；输入数组按标准 NumPy 规则广播。
* `thermokin_rs.coolprop` 在标量调用失败时抛出异常，数组调用中失败的格点返回 `NaN`。
* 可通过环境变量 `RAYON_NUM_THREADS` 限制并行线程数。

---

## 实测性能全景

<div align="center">
<img src="docs/assets/benchmarks-speedup.zh.svg" width="920" alt="thermokin-rs 全部 9 个库 15 项基准测试实测加速全景图（对比单核 Rust 与 4 核 Rayon）">
</div>

使用 `python bench/run_benchmarks.py` 实测（3 轮交替测试取最小值，x86-64 4 核 Linux 云虚拟机，Python 3.13.18，Release LTO 编译）。上游按官方文档方式调用；**Rust ×1** 固定单线程，**Rust ×N** 启用全部 4 核。原始日志见 [`bench/RESULTS.md`](bench/RESULTS.md)、[`results_1thread.json`](bench/results_1thread.json) 与 [`results_nthread.json`](bench/results_nthread.json)。

| 上游库 | 测试算例 | 规模 | 上游耗时 | Rust ×1 | Rust ×N | 单核提速 | 全核提速 |
|---|---|---|---:|---:|---:|---:|---:|
| **pyEQL 1.7.5** *(LGPL-3)* | Pitzer 活度系数 | 2,000 组溶液 | 3.3 s | 981 µs | 972 µs | **3,361×** | **3,394×** |
| **ChemPy 0.10.2** | 碳酸盐水溶液形态平衡（`EqSystem.root`） | 40 个滴定点 | 339 ms | 509 µs | 199 µs | **667×** | **1,703×** |
| | Fenton 自由基动力学（刚性 ODE 至 1000 s） | 8 组速率常数 | 1.04 s | 10.5 ms | 3.0 ms | **99×** | **348×** |
| **pycalphad 0.12.0** | Al–Zn 二元相平衡（`liquid`, `fcc`, `hcp`） | 12 T × 45 x 网格 | 353 ms | 862 µs | 407 µs | **410×** | **867×** |
| **fluids 1.3.1** | Colebrook Darcy 摩阻系数 ¹ | 100,000 状态 | 357 ms | 5.22 ms | 1.42 ms | **68×** | **251×** |
| **thermo 0.6.1** | Dortmund UNIFAC 活度系数 γ（三元） | 5,000 组组成 | 245 ms | 4.66 ms | 1.39 ms | **53×** | **176×** |
| | PR 状态方程闪蒸（8 组分天然气） | 200 `(T, P)` 状态 | 323 ms | 5.59 ms | 2.01 ms | **58×** | **161×** |
| **chemicals 1.5.2** | Lee–Kesler 饱和蒸气压 | 100,000 状态 | 101 ms | 1.78 ms | 592 µs | **57×** | **171×** |
| | COSTALD 饱和液体摩尔体积 | 100,000 状态 | 127 ms | 2.45 ms | 757 µs | **52×** | **167×** |
| **ht 1.2.0** | Gnielinski 管内湍流努塞尔数 | 100,000 状态 | 69.4 ms | 2.05 ms | 534 µs | **34×** | **130×** |
| **CoolProp 8.1.0** | 水 `T(p, h)` 三相闪蒸 ² | 5,000 状态 | 211 ms | 37.3 ms | 9.95 ms | **5.6×** | **21×** |
| | 水单相焓 `h(T, p)` ² | 5,000 状态 | 62.4 ms | 19.1 ms | 5.06 ms | **3.3×** | **12×** |
| | R134a 饱和蒸气压 `p(T)` ³ | 5,000 温度点 | 3.07 ms | 5.77 ms | 1.68 ms | 0.53× | **1.8×** |
| **Cantera 3.2.0** | H₂/O₂ 定压绝热点火（1 ms）² | 8 组初温 | 45.8 ms | 39.6 ms | 10.1 ms | **1.15×** | **4.5×** |
| | GRI-Mech 3.0 净反应生成速率 ² | 2,000 状态 | 22.1 ms | 21.2 ms | 6.37 ms | **1.04×** | **3.5×** |

<sub>1. `fluids` 自带 `numba` 版本（`numba 0.68.1`）单线程跑完此算例耗时 `2.82 ms`（`126×`），快于 Rust ×1（`5.22 ms`），慢于 Rust ×4（`1.42 ms`）。<br>
2. Cantera 与 CoolProp 核心已是 C++ 实现，单线程仅消除 Python 逐次调用开销，主要提速来自跨状态的多核并行。<br>
3. 对于 R134a 饱和压 `p(T)`，CoolProp C++ 的超辅助曲线直接评估分段 Chebyshev 多项式；`tk-coolprop` 则通过 Akasaka 牛顿法求解完整两相 Maxwell 平衡方程（单核为 `0.53×`，4 核反超至 `1.8×`）。</sub>

---

## 数学与物理原理精要

> **完整 10 章专题推导全书**：[**`docs/MATH_AND_PHYSICS.zh-CN.md`**](docs/MATH_AND_PHYSICS.zh-CN.md) 给出了涵盖全部 10 个科学领域的完整第一性原理推导与数值误差证明，并由 [`scripts/verify_math.py`](scripts/verify_math.py) 执行 **24 项自动数值复算**。

<div align="center">
<img src="docs/assets/thermo-physics-plots.zh.svg" width="920" alt="热力学验证图：Peng-Robinson Maxwell 等面积构造、二元 CALPHAD 凸包与公切线、Gibbs 对偶碳酸盐平衡收敛轨迹">
</div>

<div align="center">
<img src="docs/assets/transport-kinetics-plots.zh.svg" width="920" alt="数值加固与传热验证图：无消去 Colebrook 相对误差对比、Pitzer f1 泰勒消去与 NaCl 活度曲线、换热器 ε-NTU 热力学排序">
</div>

### 1. 多参数 Helmholtz 状态方程与 Akasaka 饱和求解（`tk-coolprop`）

全部 137 种流体均基于无量纲自由能 $`\alpha(\delta,\tau) = \alpha^0(\delta,\tau) + \alpha^r(\delta,\tau)`$（$`\delta=\rho/\rho_r`$, $`\tau=T_r/T`$），经勒让德变换与 Mayer 恒等式精确导出 $`p, u, h, s, c_v, c_p, w^2`$。两相平衡 $`p_L = p_V,\; g_L = g_V`$ 转化到 Akasaka 无量纲对 $`J = \delta(1+\delta\alpha_\delta^r)`$、$`K = \delta\alpha_\delta^r + \alpha^r + \ln\delta`$，利用精确导数恒等式 $`K_\delta = J_\delta / \delta`$ 给出简洁非奇异雅可比：

```math
\det\mathbf{J}_{\mathrm{sat}} = J_\delta(\delta_L)\,J_\delta(\delta_V)\left(\frac{1}{\delta_L} - \frac{1}{\delta_V}\right) \neq 0, \qquad
\text{低温初值: } \ln\delta_V = \ln\delta_L + \alpha_L^r + Z_L - 1.
```

### 2. 立方型 EOS、Michelsen TPD 稳定性与 LN2 闪蒸（`tk-thermo`, `tk-chemicals`）

PR（$`\sigma,\varepsilon = 1 \pm \sqrt{2}`$）与 SRK（$`1,0`$）共享统一三次压缩因子方程，由 Vieta/Cardano 公式配两步牛顿抛光求得约 1 ulp 精度根（`tk-core`）。稳定性检验通过非归一化驻点更新 $`\ln W_i = d_i - \ln\phi_i(\mathbf{w})`$ 与 Crowe–Nishio 外推极小化切平面距离 $`\mathrm{TPD}(\mathbf{w})`$，内层闪蒸则利用 Leibovici–Nichita (2008) 逻辑斯蒂变换 $`\beta(y) = \beta_{\min} + (\beta_{\max}-\beta_{\min})/(1+e^{-y})`$ 配合三阶 Halley 迭代（**161×**）。

### 3. 电解质屏蔽与免相消 Pitzer 泰勒展开（`tk-pyeql`, LGPL-3.0）

结合 IAPWS-IF97 液态水密度与 IAPWS R8-97 静态介电常数，线性化 Poisson–Boltzmann 方程导出 $`A^\gamma = 3A^\phi`$。针对上游 `pyEQL` 中 $`f_1(x) = 2[1 - (1+x)e^{-x}]/x^2`$ 在 $`x=10^{-6}`$ 处因 $`O(u/x^2)`$ 相消丢失精度至 `> 1e-8` 的问题，`tk-pyeql` 在 $`\lvert x\rvert < 1`$ 改用精确泰勒级数；多元酸 `alpha` 在以 10 为底的对数空间完成 log-sum-exp 归一化，根治高 pH 下的 `0/0 = NaN` 下溢（**3,394×**）：

```math
f_1(x) = 2\sum_{k=2}^{\infty} \frac{(-1)^k(k-1)}{k!}\,x^{k-2} \qquad (\lvert x\rvert < 1\text{ 时相对误差 } < 10^{-15}).
```

### 4. 二元 CALPHAD 下凸包与平方收敛公切线牛顿法（`tk-calphad`）

通过同步 Horner 递推在单遍计算中同步求得 Redlich–Kister 级数 $`S(u), S'(u), S''(u)`$（即 $`G_m, G_m', G_m''`$），以 Andrew 单调链构建下凸包后，再用 $`2\times 2`$ 牛顿法求解两相化学势相等（$`\mu_A^\alpha = \mu_A^\beta`$，$`\mu_B^\alpha = \mu_B^\beta`$），其雅可比行列式 $`\det\mathbf{J} = G_1''(x_1)G_2''(x_2)(x_2-x_1) > 0`$ 严格保证局部二阶收敛（**867×**）。

### 5. Gibbs 对偶凸优化、Cantera 反应机理与刚性 NDF/BDF（`tk-chempy`, `tk-cantera`, `tk-core`）

`tk-chempy` 将正浓度沿反应不变量正交基参数化为 $`\ln\mathbf{c} = -\boldsymbol{\mu}^0 + \mathbf{A}^\top\boldsymbol{\lambda}`$（$`\mathbf{A}`$ 张成 $`\ker(\boldsymbol{\nu})`$），把多平衡问题转化为全局强制、**严格凸的对偶势** $`\nabla^2\varphi(\boldsymbol{\lambda}) = \mathbf{A}\,\mathrm{diag}(\mathbf{c})\,\mathbf{A}^\top \succ \mathbf{0}`$，Armijo 牛顿收敛至 `~1e-15` 守恒残差（**1,703×**）。刚性动力学与 Cantera 绝热定压反应器（$`dh/dt = 0`$、Troe 衰减、含 $`\bar{W}`$ 秩-1 密度耦合解析雅可比）接入 Rust 1–5 阶 NDF/BDF 积分器（**348×**）。

### 6. 无消去 Colebrook、$`W_{-1}(-e^{-y})`$ 临界管流与 Triboix 错流积分（`tk-fluids`, `tk-ht`）

令 $`x_1 = 0.12396818633541755\,(\varepsilon/D)\mathrm{Re}`$、$`x_2 = \ln\mathrm{Re} - 0.7793974884556819`$，代入恒等式 $`W_0(e^{x_1+x_2}) + \ln W_0(e^{x_1+x_2}) = x_1 + x_2`$ **解析消去**大项 $`x_1`$，并由 4 阶 Fritsch–Shafer–Crowley 迭代求解 $`w + \ln w = L`$：

```math
f_D = \frac{(\ln 10 / 2)^2}{\bigl(x_2 - \ln W_0(e^{x_1+x_2})\bigr)^2}, \qquad
P_{\mathrm{cf}} = \frac{P_1}{\sqrt{-W_{-1}(-e^{-(1 + f_D L/D)})}},
```

彻底消除上游在 $`(\varepsilon/D)\mathrm{Re} > 2700`$ 的 `exp` 溢出（**251×**）以及长输气管 $`W_{-1}`$ 非规格化下溢；同时 `tk-ht` 实现基于修正贝塞尔 $`I_0(v)`$ 的 Triboix 精确错流积分与 Gnielinski 湍流对流（**130×**）。

---

## 数值加固与上游缺陷核查

在以 40–50 位 `mpmath`、`teqp`、`ThermoPack` 与守恒律对拍验证全部 9 个上游库时，发现并修复了以下 6 项原库数值漏洞：

| 上游库 | 实测发现的数值或算法缺陷 | `thermokin-rs` 解决方案 |
|---|---|---|
| **fluids 1.3.1** | `Colebrook` 在 $`300 \lesssim (\varepsilon/D)\mathrm{Re} \lesssim 2700`$ 丢失两位有效数字（误差 `3e-14`）且随后 `exp` 溢出；`P_isothermal_critical_flow` 与 `isothermal_gas` 的 `P2` 在长管道中因非规格化数下溢丢失多达 **6 位精度（`2e-6`）** | 解析消去大项 $`x_1`$ 的 `x₂ − ln W₀(e^{x₁+x₂})`（与 40 位 `mpmath` 吻合至 **`4e-15`**）；在对数空间用 `lambertw_m1_neg_exp(y)` 直接求解 $`w + \ln(-w) = y`$ |
| **pyEQL 1.7.5** | 闭式 Pitzer $`f_1(x)`$ 在 $`x=10^{-6}`$ 处因相消误差大于 `1e-8`；多元强酸高 pH 时 `alpha` 下溢成 `0/0 = NaN`；`adjust_temp_pitzer` 与所引用的 PHREEQC 公式不符 | 小参数 $`\lvert x\rvert < 1`$ 自动切换精确幂级数；`alpha` 改在以 10 为底的对数空间归一化；同时提供原版行为与标准 `adjust_temp_pitzer_phreeqc` |
| **ChemPy 0.10.2** | `EqSystem.root` 残余守恒误差停留在约 `1e-11` | 严格凸对偶牛顿求解器稳定收敛至 **`~1e-15`** |
| **CoolProp 8.1.0** | `PropyleneGlycol` 超辅助曲线在 `337 K` 以下偏离其自身 EOS（`300 K` 差 `0.3%`，`213.5 K` 差四个数量级）；极低压下其余流体的超辅助曲线也偏离 EOS `1e-7`–`1e-5` | 直接基于 Helmholtz 方程求解两相平衡；关闭 `ENABLE_SUPERANCILLARIES` 后与本库在全部 137 种流体上严格一致 |
| **thermo 0.6.1** | `FlashVL` 默认连续替代容差会在距真解气化率约 `1e-8` 处提前停止 | 将收敛判据收紧至 $`\sum(K_i^{\mathrm{new}}/K_i - 1)^2 < 10^{-26}`$（逸度残差 `1e-13`），并额外与 `ThermoPack` 对拍 |
| **teqp** *（独立参照）* | 内置氮气模型与 CoolProp 存在 `2e-6` 量级差异 | 已记录并在严格 `teqp` 交叉验证中排除氮气特例 |

---

## 架构与仓库目录

```mermaid
flowchart LR
    PY["Python / NumPy 输入<br/>标量与任意维数组"] --> UTIL["tk-pyutil (PyO3 + abi3-py310)<br/>NumPy 广播 + 释放 GIL"]
    UTIL -->|"宽松许可主包 (thermokin_rs)"| CORE["tk-core 公共数值核<br/>Cardano+牛顿 · Fritsch W · Brent · NDF/BDF · I₀ · LU"]
    CORE --> CRATES["8 个领域 Crate (MIT / BSD)<br/>tk-chemicals · tk-fluids · tk-ht · tk-thermo<br/>tk-chempy · tk-cantera · tk-coolprop · tk-calphad"]
    CRATES -->|"Rayon 跨全 CPU 核并行"| OUT["机器精度结果与数组 NaN 掩码"]
    PY -->|"独立 LGPL 分发包 (thermokin_rs_pyeql)"| PYEQL["tk-pyeql (LGPL-3.0-or-later)<br/>IAPWS 水物性 · Debye–Hückel · Pitzer · 形态分布"]
```

| 路径 | 职责与内容 |
|---|---|
| [`crates/tk-core`](crates/tk-core/) | 公共数值加固内核：`lambertw0_exp`、`lambertw_m1_neg_exp`、`bessel_i0`、Cardano+牛顿三次求根、Brent、LU、16 点 Gauss–Legendre、NDF/BDF 刚性积分 |
| [`crates/tk-pyutil`](crates/tk-pyutil/) | PyO3 标量与 NumPy 数组广播及 GIL 释放桥接层 |
| [`crates/tk-*`](crates/) | 9 个上游库各自对应的 Rust crate（`chemicals`、`fluids`、`ht`、`thermo`、`chempy`、`cantera`、`coolprop`、`calphad`、`pyeql`），各自保留原始许可证 |
| [`python/`](python/) · [`python-pyeql/`](python-pyeql/) | 宽松许可主 wheel `thermokin-rs`（`abi3-py310`）与独立 `LGPL-3.0-or-later` wheel `thermokin-rs-pyeql` |
| [`docs/`](docs/) · [`scripts/`](scripts/) | 10 章 [`MATH_AND_PHYSICS.zh-CN.md`](docs/MATH_AND_PHYSICS.zh-CN.md)（+ 英文版）、双语 SVG 生成器 [`gen_charts.py`](scripts/gen_charts.py)、24 项验证 [`verify_math.py`](scripts/verify_math.py)、MathJax 检查 [`check_math.mjs`](scripts/check_math.mjs) |
| [`tests/`](tests/) · [`bench/`](bench/) · [`licenses/`](licenses/) | 556 项对拍测试集、可复现单核/全核基准脚本与原始 JSON、[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 与完整许可文本 |

---

## 覆盖范围（9 大核心库）

| 原库（实测版本） | Crate | Python 模块 | 移植范围与计算内核 | Crate 许可证 |
|---|---|---|---|---|
| [chemicals](https://github.com/CalebBell/chemicals) 1.5.2 | `tk-chemicals` | `thermokin_rs.chemicals` | 65 个函数：蒸气压（Antoine、Wagner、Lee–Kesler、Ambrose–Walton 等）、汽化焓、热容（TRCCp、Poling、Lastovka–Shaw、Zabransky、Shomate）、液体体积（Rackett、COSTALD、Yen–Woods 等）、黏度、导热系数、表面张力、第二维里系数、LN2 Rachford–Rice 与 Wilson 闪蒸 | MIT |
| [fluids](https://github.com/CalebBell/fluids) 1.3.1 | `tk-fluids` | `thermokin_rs.fluids` | 18 个函数：摩擦系数（Colebrook、Clamond、Haaland、Swamee–Jain、Churchill、Serghides 与统一入口）、单相压降、曳力与终端速度、等温与经验输气管道方程、1976 标准大气 | MIT |
| [ht](https://github.com/CalebBell/ht) 1.2.0 | `tk-ht` | `thermokin_rs.ht` | 17 个函数：8 种换热器 ε-NTU 正反算、对数平均温差及其修正系数、管内湍流对流（Gnielinski、Dittus–Boelter、Sieder–Tate、Petukhov、Churchill–Zajic 等）、外掠圆柱/球/平板对流 | MIT |
| [thermo](https://github.com/CalebBell/thermo) 0.6.1 | `tk-thermo` | `thermokin_rs.thermo` | 含 $`k_{ij}`$ 的 PR 与 SRK 混合物、带 Michelsen 稳定性检验的 PT 闪蒸、NRTL、Wilson、UNIQUAC 与 UNIFAC（全部 6 个版本） | MIT |
| [ChemPy](https://github.com/bjodah/chempy) 0.10.2 | `tk-chempy` | `thermokin_rs.chempy` | 质量作用动力学与解析雅可比矩阵、移植自 SciPy 的刚性 NDF/BDF 积分器、对偶凸优化水溶液平衡形态 | BSD-2-Clause |
| [pyEQL](https://github.com/KingsburyLab/pyEQL) 1.7.5 | `tk-pyeql` | `thermokin_rs_pyeql` *（独立 wheel）* | IAPWS-IF97 水密度与 R8-97 介电常数、Debye 参数、Debye–Hückel、Güntelberg、Davies、Pitzer（$`\gamma_\pm, \phi, V_\phi`$）、平衡常数温度校正、对数空间形态分数 | LGPL-3.0-or-later |
| [Cantera](https://github.com/Cantera/cantera) 3.2.0 | `tk-cantera` | `thermokin_rs.cantera` | NASA-7 理想气体热力学；基元、三体、Lindemann 与 Troe 反应；带变分子量解析雅可比矩阵的绝热定压反应器 | BSD-3-Clause |
| [CoolProp](https://github.com/CoolProp/CoolProp) 8.1.0 | `tk-coolprop` | `thermokin_rs.coolprop` | 全部 137 种纯质与准纯质 Helmholtz 状态方程流体（直接读取 CoolProp 流体文件）；Akasaka 饱和计算；`T–P`、`T–ρ`、`T–Q`、`P–Q`、`P–H`、`P–S` 输入与向量化 `PropsSI` | MIT |
| [pycalphad](https://github.com/pycalphad/pycalphad) 0.12.0 | `tk-calphad` | `thermokin_rs.calphad` | 二元相平衡：单一混合亚晶格 Redlich–Kister 溶液与化学计量化合物；下凸包 + 牛顿公切线精修；并行 `T × x` 相图网格 | MIT |

---

## 验证精度（556 项对拍测试）

<details>
<summary>展开全部 9 个库对照上游、teqp、ThermoPack 与 40/50 位 mpmath 的一致性误差指标</summary>

| 库 | 对拍验证内容 | 一致程度 |
|---|---|---|
| **chemicals** | 全部移植函数，输入取自 `chemicals` 自带系数数据库 | 闭式公式相对误差 `1e-12`；固定 VF 的 Wilson 闪蒸 `1e-7`（Rust 残差 `< 1e-12`） |
| **fluids** | 全部移植函数；Colebrook 与临界流压力额外对照 40/50 位 `mpmath` 精确解 | 闭式 `1e-12`，迭代 `1e-9`；Colebrook 对照精确解 **`4e-15`** |
| **ht** | 全部移植函数及全部 8 种 ε-NTU 换热器 | 正算 `1e-12`；反算 NTU `1e-9`（未混合错流 `1e-7`） |
| **thermo** | PR/SRK 体积、$`\ln\phi`$、偏离函数；PT 闪蒸对照加严 `FlashVL` 与 `ThermoPack`；全部活度模型 | 状态方程至机器舍入；闪蒸 VF `1e-9`、组成 `1e-8`（对照 `ThermoPack` `1e-7`/`1e-6`） |
| **ChemPy** | 速率方程与雅可比对照 SymPy 生成代码；ODE 对照 LSODA 与 Radau；形态平衡对照 `EqSystem.root` | 右端项与雅可比至机器舍入；轨迹满足设定容差；对偶守恒残差 **`~1e-15`** |
| **pyEQL** | 全部移植函数；水密度与介电常数对照 `iapws` | `1e-12`（Pitzer γ `1e-10`；修复了 `f1(x)` 相消与 `alpha` 下溢） |
| **Cantera** | 热力学、平衡与速率常数、反应进度速率、净生成率；点火对照 `ReactorNet` (CVODES) | 热力学 `1e-12`、速率 `1e-11`；反应器温度差 `< 1 mK`、点火延迟相对误差 `1e-7` |
| **CoolProp** | 全部 137 种流体的 $`\alpha^0, \alpha^r`$ 及导数（含 `teqp` 交叉验证）；6 类闪蒸输入对照 `PropsSI` | $`\alpha^r`$ `2e-11`；饱和密度 `1e-10`；闪蒸状态 `1e-9` |
| **pycalphad** | 相吉布斯能对照 `calculate`；Al–Zn 与 Cu–Mg `T × x` 网格上的稳定相、成分、相分数与化学势对照 `equilibrium` | 稳定相集合完全一致；$`x`$ `1e-8`、相分数 `1e-7`、化学势 $`\mu`$ `1e-6 J/mol` |

</details>

<details>
<summary>展开有意保持原样、未作移植的科学计算库（原生 Rust / C++ / Fortran 核心）</summary>

| 库 | 未移植原因 |
|---|---|
| [FeOs](https://github.com/feos-org/feos)、[num-dual](https://github.com/itt-ustutt/num-dual) | 本身即采用原生 Rust 实现。 |
| [teqp](https://github.com/usnistgov/teqp) | 已是带自动微分的优化 C++ 引擎，在本项目中作为 CoolProp 移植的独立参照。 |
| [ThermoPack](https://github.com/thermotools/thermopack) | 已编译的 Fortran/C++ 库，在本项目中作为 PT 闪蒸的独立参照。 |
| [Reaktoro](https://github.com/reaktoro/reaktoro) | 核心为 C++（`LGPL-2.1`），Python 层本身仅是薄封装。 |
| [phreeqpython](https://github.com/Vitens/phreeqpython) | 仅是 C++ `IPhreeqc` 的薄封装。 |
| [Tellurium](https://github.com/sys-bio/tellurium) | 积分与模拟在 `libRoadRunner`（C++ + LLVM JIT）中完成，Python 仅做调度。 |

</details>

---

## 测试、校验与开源许可

```bash
# 1. Rust 工作区单元测试（全部纯 Rust 计算 crate）
cargo test --workspace --exclude thermokin-py --exclude thermokin-pyeql-py --exclude tk-pyutil

# 2. 第一性原理数学与物理推导数值验证（24 项自动核验）
python scripts/verify_math.py

# 3. 全部 Markdown 文档 MathJax 语法、表格竖线与版宽校验
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md docs/MATH_AND_PHYSICS.zh-CN.md

# 4. 对照上游与独立参考库的 556 项逐元素对拍测试
pip install pytest mpmath sympy chemicals fluids ht thermo chempy pyEQL iapws cantera CoolProp pycalphad teqp thermopack
cd tests && pytest -q
```

* **主包许可证**：`MIT AND BSD-2-Clause AND BSD-3-Clause` —— 公共 crate（`tk-core`、`tk-pyutil`）采用 `MIT OR Apache-2.0`（其中 `tk-core` 含移植自 SciPy 的 `BSD-3-Clause` BDF 积分器），其余各领域 crate 均完整保留原库许可与声明（详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 与 [`licenses/`](licenses/)）。
* **独立 Copyleft 适配包**：[`python-pyeql`](python-pyeql/)（`thermokin-rs-pyeql`）采用 `LGPL-3.0-or-later`，主包永不链接它。
* **贡献者与姊妹项目**：**Fe**（[@FelixJiashengFu](https://github.com/FelixJiashengFu)，项目所有者与范围制定者；代码借助 [Claude Code](https://claude.com/claude-code) 编写） · [chem-rs](https://github.com/FelixJiashengFu/chem-rs) · [bio-rs](https://github.com/FelixJiashengFu/bio-rs) · [sno-rs](https://github.com/FelixJiashengFu/sno-rs)。
