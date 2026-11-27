# thermokin-rs

**Rust acceleration for the Python thermodynamics, kinetics and reaction-engineering stack.**<br>
**为 Python 热力学、动力学与反应工程库提供 Rust 加速。**

[English](#english) · [中文](#中文)

---

## English

thermokin-rs ports the hot paths of nine open-source Python libraries to Rust,
exposed back to Python through PyO3. Each `thermokin_rs.<module>` keeps the
upstream library's function names and argument order, accepts NumPy arrays,
and spreads the work over all cores (rayon, with the GIL released).
Every port is tested element by element against the original library.

### Coverage

| Upstream (version tested) | Crate | Python module | What is ported | Crate licence |
|---|---|---|---|---|
| [chemicals](https://github.com/CalebBell/chemicals) 1.5.2 | `tk-chemicals` | `thermokin_rs.chemicals` | 65 functions: vapour pressure (Antoine, Wagner, Lee–Kesler, Ambrose–Walton, …), enthalpy of vaporization, heat capacity (TRCCp, Poling, Lastovka–Shaw, Zabransky, Shomate), liquid volume (Rackett, COSTALD, Yen–Woods, …), viscosity, thermal conductivity, surface tension, second virial coefficients, Rachford–Rice and Wilson flash | MIT |
| [fluids](https://github.com/CalebBell/fluids) 1.3.1 | `tk-fluids` | `thermokin_rs.fluids` | 18 functions: friction factors (Colebrook, Clamond, Haaland, Swamee–Jain, Churchill, Serghides, dispatcher), single-phase pressure drop, drag and terminal velocity, gas-pipeline equations, 1976 standard atmosphere | MIT |
| [ht](https://github.com/CalebBell/ht) 1.2.0 | `tk-ht` | `thermokin_rs.ht` | 17 functions: ε-NTU for 8 exchanger types, LMTD and its correction factor, internal turbulent convection (Gnielinski, Dittus–Boelter, Sieder–Tate, Petukhov, Churchill–Zajic, …), external convection (cylinders, spheres, plates) | MIT |
| [thermo](https://github.com/CalebBell/thermo) 0.6.1 | `tk-thermo` | `thermokin_rs.thermo` | PR and SRK mixtures with kᵢⱼ, a stability-tested PT flash, NRTL, Wilson, UNIQUAC and UNIFAC (6 versions) | MIT |
| [ChemPy](https://github.com/bjodah/chempy) 0.10.2 | `tk-chempy` | `thermokin_rs.chempy` | mass-action kinetics with an analytic Jacobian and a stiff BDF integrator (a port of SciPy's), aqueous equilibrium speciation | BSD-2-Clause |
| [pyEQL](https://github.com/KingsburyLab/pyEQL) 1.7.5 | `tk-pyeql` | `thermokin_rs_pyeql` (separate wheel) | IAPWS water density and permittivity, Debye parameters, Debye–Hückel, Güntelberg, Davies, Pitzer (γ, φ, apparent volume), temperature corrections of K, speciation fractions | LGPL-3.0-or-later |
| [Cantera](https://github.com/Cantera/cantera) 3.2.0 | `tk-cantera` | `thermokin_rs.cantera` | NASA-7 ideal-gas thermo; elementary, three-body, Lindemann and Troe reactions; adiabatic constant-pressure reactor with an analytic Jacobian | BSD-3-Clause |
| [CoolProp](https://github.com/CoolProp/CoolProp) 8.1.0 | `tk-coolprop` | `thermokin_rs.coolprop` | all 137 pure and pseudo-pure Helmholtz EOS fluids, read from CoolProp's own fluid files; saturation; T–P, T–ρ, T–Q, P–Q, P–H and P–S inputs; a vectorised `PropsSI` | MIT |
| [pycalphad](https://github.com/pycalphad/pycalphad) 0.12.0 | `tk-calphad` | `thermokin_rs.calphad` | binary phase equilibria: Redlich–Kister solutions with one mixing sublattice plus stoichiometric compounds; convex hull plus common-tangent refinement; whole T × x grids | MIT |

These are ports of the parts that dominate run time, not complete rewrites. Anything not listed (for example
Cantera transport and PLOG rates, CoolProp mixtures and transport properties, magnetic or multi-sublattice
CALPHAD models) is refused with `NotImplementedError` or simply absent, never silently approximated.

### Not ported, and why

| Library | Reason |
|---|---|
| [FeOs](https://github.com/feos-org/feos), [num-dual](https://github.com/itt-ustutt/num-dual) | Already written in Rust. |
| [teqp](https://github.com/usnistgov/teqp) | Optimised C++ with automatic differentiation; FeOs is its Rust counterpart. Used here as an independent reference for the CoolProp port. |
| [ThermoPack](https://github.com/thermotools/thermopack) | Compiled Fortran/C++. Used here as an independent reference for the PT flash. |
| [Reaktoro](https://github.com/reaktoro/reaktoro) | C++ core (LGPL-2.1, distributed through conda); the Python layer is a thin binding. |
| [phreeqpython](https://github.com/Vitens/phreeqpython) | A wrapper around IPhreeqc, which is C++. |
| [Tellurium](https://github.com/sys-bio/tellurium) | Simulation runs in libRoadRunner (C++ with an LLVM JIT); Python only orchestrates. |

### Validation

The test suite (`tests/`, 556 test cases) calls the installed upstream library on the same inputs and compares the results. Where an iterative upstream solver stops early, the comparison uses that solver's own tolerance and the Rust residual is checked separately.

| Library | What is compared | Agreement |
|---|---|---|
| chemicals | every ported function, on inputs drawn from chemicals' own coefficient databases | closed forms 1e-12 relative; Wilson flash at fixed VF 1e-7, where chemicals stops its Newton solve (Rust Rachford–Rice residual < 1e-12) |
| fluids | every ported function; Colebrook and the critical-flow pressure also against 40/50-digit mpmath solutions | closed forms 1e-12, iterative ones 1e-9; Colebrook 4e-15 against the exact solution |
| ht | every ported function, all 8 ε-NTU exchanger types | 1e-12; inverse NTU 1e-9 (1e-7 for crossflow, which ht solves numerically) |
| thermo | PR/SRK volumes, ln φ, departure functions; PT flash against `FlashVL` (tightened) and against ThermoPack; γ and Gᴱ of all activity models | EOS to rounding error; flash VF 1e-9 and compositions 1e-8 against thermo, 1e-7 and 1e-6 against ThermoPack |
| ChemPy | rate equations and Jacobian against ChemPy's SymPy-generated code; integration against pyodesys (LSODA) and SciPy Radau; speciation against `EqSystem.root` | RHS and Jacobian to rounding; trajectories within the requested tolerance |
| pyEQL | all ported functions; water properties against `iapws` | 1e-12 (Pitzer γ 1e-10, see the findings below) |
| Cantera | thermo, equilibrium and rate constants, rates of progress, net production rates on random states; ignition against `ReactorNet` (CVODES) | thermo 1e-12, rates 1e-11; reactor temperature within 1 mK, ignition time 1e-7 relative |
| CoolProp | α⁰, αʳ and derivatives for all 137 fluids, and against teqp; saturation against CoolProp's superancillaries; T–P, P–H, P–S, P–Q, T–Q states against `PropsSI` | αʳ 2e-11; saturation densities 1e-10; flash states 1e-9 |
| pycalphad | phase Gibbs energies against `calculate`; stable phases, compositions, amounts and chemical potentials against `equilibrium` on T × x grids (Al–Zn, Cu–Mg) | same phase sets; x 1e-8, phase amounts 1e-7, μ 1e-6 J/mol |

### Benchmarks

Same work, same inputs, upstream called the way its documentation shows (a Python loop unless the library has
its own array entry point). Rust ×1 pins rayon to one thread, Rust ×N uses all 4 cores of the test machine
(x86_64 cloud VM, Python 3.13). Each entry is the minimum over 3 interleaved rounds. Reproduce with
`python bench/run_benchmarks.py`; raw numbers are in [`bench/`](bench/RESULTS.md).

| Library | Case | Size | Upstream | Rust ×1 | Rust ×N | Speed-up ×1 | Speed-up ×N |
|---|---|---|---:|---:|---:|---:|---:|
| chemicals | Lee–Kesler vapour pressure | 100k states | 101 ms | 1.78 ms | 592 µs | 57× | 171× |
| chemicals | COSTALD liquid volume | 100k states | 127 ms | 2.45 ms | 757 µs | 52× | 167× |
| fluids | Colebrook friction factor ¹ | 100k states | 357 ms | 5.22 ms | 1.42 ms | 68× | 251× |
| ht | Gnielinski Nusselt number | 100k states | 69.4 ms | 2.05 ms | 534 µs | 34× | 130× |
| thermo | PR flash, 8-component natural gas | 200 (T, P) | 323 ms | 5.59 ms | 2.01 ms | 58× | 161× |
| thermo | Dortmund UNIFAC γ, 3 components | 5k compositions | 245 ms | 4.66 ms | 1.39 ms | 53× | 176× |
| ChemPy | carbonate speciation | 40 titration points | 339 ms | 509 µs | 199 µs | 667× | 1,703× |
| ChemPy | Fenton kinetics, stiff ODE to 1000 s | 8 parameter sets | 1.04 s | 10.5 ms | 3.0 ms | 99× | 348× |
| pyEQL | Pitzer activity coefficient | 2k solutions | 3.3 s | 981 µs | 972 µs | 3,361× | 3,394× |
| Cantera | GRI-Mech 3.0 net production rates ² | 2k states | 22.1 ms | 21.2 ms | 6.37 ms | 1.04× | 3.5× |
| Cantera | H₂/O₂ ignition, const-P reactor ² | 8 runs | 45.8 ms | 39.6 ms | 10.1 ms | 1.15× | 4.5× |
| CoolProp | water h(T, p) ² | 5k states | 62.4 ms | 19.1 ms | 5.06 ms | 3.3× | 12× |
| CoolProp | water T(p, h) flash ² | 5k states | 211 ms | 37.3 ms | 9.95 ms | 5.6× | 21× |
| CoolProp | R134a saturation p(T) ³ | 5k temperatures | 3.07 ms | 5.77 ms | 1.68 ms | 0.53× | 1.8× |
| pycalphad | Al–Zn equilibria | 12 T × 45 x | 353 ms | 862 µs | 407 µs | 410× | 867× |

1. fluids also ships a numba build, which does this case in 2.82 ms on one thread: faster than Rust ×1, slower than Rust ×N.
2. Cantera and CoolProp are already C++, so on one thread there is little left to gain beyond skipping Python's per-call overhead. The gain comes from evaluating whole arrays in parallel.
3. CoolProp returns its superancillary (a Chebyshev fit of the saturation curve) directly. thermokin-rs uses the fit only as a starting point and solves the EOS phase equilibrium to machine precision, which costs more on one thread.

### Findings in the upstream libraries

Comparing to rounding error turned up a few things worth knowing. Each one is checked, or documented next to the affected comparison, in `tests/`:

* **thermo**: `FlashVL`'s default successive-substitution tolerance stops about 1e-8 from the solution, in vapour fraction (`test_flash_default_tolerance_is_loose`).
* **pyEQL**: `adjust_temp_pitzer` does not match the PHREEQC expression it cites (both are provided here: `adjust_temp_pitzer` matches pyEQL, `adjust_temp_pitzer_phreeqc` follows PHREEQC). Its closed form of the Pitzer function f₁ loses digits for small α√I (error above 1e-8 at x = 1e-6). `alpha` underflows to 0/0 for strongly polyprotic acids at high pH.
* **ChemPy**: `EqSystem.root` leaves conservation-law residuals around 1e-11; the Rust solver reaches about 1e-15.
* **CoolProp 8.1.0**: the PropyleneGlycol superancillary departs from its own EOS below about 337 K (0.3 % in pressure at 300 K, four orders of magnitude at 213.5 K). With `ENABLE_SUPERANCILLARIES` off, CoolProp agrees with this port. At very low pressures, superancillary pressures of other fluids sit 1e-7 to 1e-5 (relative) away from the EOS.
* **teqp**: its bundled nitrogen model differs from CoolProp's at the 2e-6 level, so it is left out of the teqp cross-check.
* **fluids**: the closed form of `Colebrook` loses about two digits for eD·Re between roughly 300 and 2700 (error up to 3e-14); thermokin-rs solves the same equation in a form with no cancellation. In `P_isothermal_critical_flow`, and in `isothermal_gas` when solving for P2, the Lambert W argument becomes a subnormal float for long pipes, and the answer loses up to six digits (2e-6 relative in P2) before failing outright; thermokin-rs evaluates W₋₁(−e⁻ʸ) from y directly.

### Install

Needs Rust ≥ 1.80 and Python ≥ 3.10.

```bash
git clone https://github.com/FelixJiashengFu/thermokin-rs.git
cd thermokin-rs
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release                       # run from the repository root
(cd python-pyeql && maturin develop --release)  # optional: the LGPL pyEQL kernels
```

Run the tests (they need the upstream libraries as references):

```bash
pip install pytest mpmath sympy chemicals fluids ht thermo chempy pyEQL iapws cantera CoolProp pycalphad teqp thermopack
cd tests && pytest -q
```

### Usage

```python
import numpy as np
import thermokin_rs.fluids as rf
import thermokin_rs.coolprop as tkcp
import thermokin_rs.cantera as tkct
import cantera as ct

# Same signature as fluids.Colebrook, but takes arrays and uses every core
Re = np.logspace(4, 8, 1_000_000)
fd = rf.Colebrook(Re, 1e-4)

# Vectorised PropsSI, reading the EOS from the installed CoolProp
h = np.linspace(2e5, 3e6, 10_000)
T = tkcp.PropsSI("T", "P", 1e5, "H", h, "Water")

# Cantera mechanism to Rust, then many states in one call
gas = ct.Solution("gri30.yaml")
mech = tkct.from_cantera(gas)
T_arr = np.linspace(1000, 2500, 500)
Y = np.tile(gas.Y, (500, 1))
wdot = mech.net_production_rates(T_arr, ct.one_atm, Y)   # shape (500, n_species)
```

* Scalars in give scalars out; arrays broadcast like NumPy.
* The `coolprop` module raises on a failed scalar call and returns NaN for failed array elements.
* Set `RAYON_NUM_THREADS` to limit the thread count.

### Repository layout

```
crates/tk-core      shared numerics: root finding, cubic roots, LU, Lambert W, stiff BDF
crates/tk-pyutil    scalar/array broadcasting for the bindings
crates/tk-<lib>     one crate per upstream library (chemicals, fluids, ht, thermo, chempy,
                    cantera, coolprop, calphad, pyeql)
python/             the thermokin_rs wheel (PyO3 bindings and thin Python helpers)
python-pyeql/       the separate LGPL wheel thermokin_rs_pyeql
tests/              validation against the upstream libraries
bench/              benchmark script and results
```

### Licence

Each crate carries the licence of the library it was ported from (see the table above and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). The shared crates are MIT OR Apache-2.0; `tk-core` also
contains a port of SciPy's BDF integrator (BSD-3-Clause). The main wheel `thermokin-rs` is therefore
`MIT AND BSD-2-Clause AND BSD-3-Clause`. pyEQL is LGPL, so its port is kept in a separate crate and wheel
(`thermokin-rs-pyeql`, LGPL-3.0-or-later) that the main wheel never links.

### Contributors

* **Fe** ([@FelixJiashengFu](https://github.com/FelixJiashengFu)): project owner and maintainer; started the project and set its scope.
* Code written with [Claude Code](https://claude.com/claude-code).

---

## 中文

thermokin-rs 把九个开源 Python 库里最耗时的部分移植到 Rust，再通过 PyO3 提供给 Python 调用。每个
`thermokin_rs.<模块>` 都保留原库的函数名和参数顺序，可以直接传入 NumPy 数组，并在释放 GIL 后用 rayon
把计算分到所有 CPU 核上。每一个移植都在测试中与原库逐元素比对。

### 覆盖范围

| 原库（测试所用版本） | Crate | Python 模块 | 移植内容 | Crate 许可证 |
|---|---|---|---|---|
| [chemicals](https://github.com/CalebBell/chemicals) 1.5.2 | `tk-chemicals` | `thermokin_rs.chemicals` | 65 个函数：蒸气压（Antoine、Wagner、Lee–Kesler、Ambrose–Walton 等）、汽化焓、热容（TRCCp、Poling、Lastovka–Shaw、Zabransky、Shomate）、液体体积（Rackett、COSTALD、Yen–Woods 等）、黏度、导热系数、表面张力、第二维里系数、Rachford–Rice 与 Wilson 闪蒸 | MIT |
| [fluids](https://github.com/CalebBell/fluids) 1.3.1 | `tk-fluids` | `thermokin_rs.fluids` | 18 个函数：摩擦系数（Colebrook、Clamond、Haaland、Swamee–Jain、Churchill、Serghides 及统一入口）、单相压降、曳力与终端速度、输气管道方程、1976 标准大气 | MIT |
| [ht](https://github.com/CalebBell/ht) 1.2.0 | `tk-ht` | `thermokin_rs.ht` | 17 个函数：8 种换热器的 ε-NTU、对数平均温差及其修正系数、管内湍流对流（Gnielinski、Dittus–Boelter、Sieder–Tate、Petukhov、Churchill–Zajic 等）、外掠对流（圆柱、球、平板） | MIT |
| [thermo](https://github.com/CalebBell/thermo) 0.6.1 | `tk-thermo` | `thermokin_rs.thermo` | 含 kᵢⱼ 的 PR 与 SRK 混合物、带稳定性检验的 PT 闪蒸、NRTL、Wilson、UNIQUAC 和 UNIFAC（6 个版本） | MIT |
| [ChemPy](https://github.com/bjodah/chempy) 0.10.2 | `tk-chempy` | `thermokin_rs.chempy` | 质量作用动力学（解析雅可比矩阵 + 移植自 SciPy 的刚性 BDF 积分器）、水溶液平衡形态计算 | BSD-2-Clause |
| [pyEQL](https://github.com/KingsburyLab/pyEQL) 1.7.5 | `tk-pyeql` | `thermokin_rs_pyeql`（独立 wheel） | IAPWS 水的密度与介电常数、Debye 参数、Debye–Hückel、Güntelberg、Davies、Pitzer（γ、φ、表观摩尔体积）、平衡常数的温度校正、形态分数 | LGPL-3.0-or-later |
| [Cantera](https://github.com/Cantera/cantera) 3.2.0 | `tk-cantera` | `thermokin_rs.cantera` | NASA-7 理想气体热力学；基元、三体、Lindemann 与 Troe 反应；带解析雅可比矩阵的绝热定压反应器 | BSD-3-Clause |
| [CoolProp](https://github.com/CoolProp/CoolProp) 8.1.0 | `tk-coolprop` | `thermokin_rs.coolprop` | 全部 137 种纯质与准纯质 Helmholtz 状态方程流体（直接读取 CoolProp 自带的流体文件）；饱和计算；T–P、T–ρ、T–Q、P–Q、P–H、P–S 输入；向量化的 `PropsSI` | MIT |
| [pycalphad](https://github.com/pycalphad/pycalphad) 0.12.0 | `tk-calphad` | `thermokin_rs.calphad` | 二元相平衡：单一混合亚晶格的 Redlich–Kister 溶液与化学计量化合物；凸包 + 公切线精修；整张 T × x 网格 | MIT |

这里移植的是决定运行时间的部分，而不是完整重写。表中没有列出的功能（例如 Cantera 的输运性质和 PLOG
速率、CoolProp 的混合物与输运性质、带磁性项或多个混合亚晶格的 CALPHAD 模型）会抛出
`NotImplementedError` 或者根本不提供，绝不会悄悄地用近似代替。

### 没有移植的库及原因

| 库 | 原因 |
|---|---|
| [FeOs](https://github.com/feos-org/feos)、[num-dual](https://github.com/itt-ustutt/num-dual) | 本身就是用 Rust 写的。 |
| [teqp](https://github.com/usnistgov/teqp) | 已经是带自动微分的优化 C++ 代码，FeOs 就是它在 Rust 里的对应物。本项目把它当作 CoolProp 移植的独立参照。 |
| [ThermoPack](https://github.com/thermotools/thermopack) | 编译好的 Fortran/C++。本项目把它当作 PT 闪蒸的独立参照。 |
| [Reaktoro](https://github.com/reaktoro/reaktoro) | 核心是 C++（LGPL-2.1，通过 conda 发布），Python 只是一层薄绑定。 |
| [phreeqpython](https://github.com/Vitens/phreeqpython) | 只是 IPhreeqc（C++）的封装。 |
| [Tellurium](https://github.com/sys-bio/tellurium) | 模拟在 libRoadRunner（C++ + LLVM JIT）里完成，Python 只负责调度。 |

### 验证

测试集（`tests/`，共 556 个测试用例）用同样的输入调用已安装的原库，并比较结果。如果原库的迭代求解器提前停止，就按它自己的容差比较，并另外检查 Rust 结果的残差。

| 库 | 比较内容 | 一致程度 |
|---|---|---|
| chemicals | 每个移植的函数，输入取自 chemicals 自带的系数数据库 | 解析式相对误差 1e-12；给定汽化分率的 Wilson 闪蒸为 1e-7（chemicals 的 Newton 求解在此停止，Rust 的 Rachford–Rice 残差 < 1e-12） |
| fluids | 每个移植的函数；Colebrook 和临界流压力另与 40/50 位精度的 mpmath 解比较 | 解析式 1e-12，迭代式 1e-9；Colebrook 与精确解相差 4e-15 |
| ht | 每个移植的函数，包括全部 8 种 ε-NTU 换热器 | 1e-12；反求 NTU 为 1e-9（交叉流为 1e-7，ht 用数值方法求解） |
| thermo | PR/SRK 的体积、ln φ、偏离函数；PT 闪蒸与（收紧容差后的）`FlashVL` 及 ThermoPack 比较；所有活度模型的 γ 和 Gᴱ | 状态方程到舍入误差；与 thermo 比较，汽化分率 1e-9、组成 1e-8；与 ThermoPack 比较，分别为 1e-7 和 1e-6 |
| ChemPy | 速率方程和雅可比矩阵与 ChemPy 用 SymPy 生成的代码比较；积分与 pyodesys（LSODA）及 SciPy Radau 比较；形态计算与 `EqSystem.root` 比较 | 右端项和雅可比到舍入误差；轨迹在所设容差之内 |
| pyEQL | 所有移植的函数；水的物性与 `iapws` 比较 | 1e-12（Pitzer γ 为 1e-10，见下文“发现”） |
| Cantera | 随机状态下的热力学、平衡常数、速率常数、反应进度速率、净生成速率；着火过程与 `ReactorNet`（CVODES）比较 | 热力学 1e-12，速率 1e-11；反应器温度差 < 1 mK，着火时间相对误差 1e-7 |
| CoolProp | 全部 137 种流体的 α⁰、αʳ 及其导数，并与 teqp 交叉比较；饱和性质与 CoolProp 的 superancillary 比较；T–P、P–H、P–S、P–Q、T–Q 状态与 `PropsSI` 比较 | αʳ 2e-11；饱和密度 1e-10；闪蒸状态 1e-9 |
| pycalphad | 各相 Gibbs 能与 `calculate` 比较；在 T × x 网格（Al–Zn、Cu–Mg）上，稳定相、组成、相分数和化学势与 `equilibrium` 比较 | 稳定相完全一致；x 1e-8，相分数 1e-7，μ 1e-6 J/mol |

### 性能测试

同样的计算、同样的输入；原库按其文档的写法调用（除非原库自带数组接口，否则就是 Python 循环）。
“Rust ×1”把 rayon 固定为单线程，“Rust ×N”使用测试机的全部 4 个核（x86_64 云虚拟机，Python 3.13）。
每个数值取 3 轮交替测量中的最小值。用 `python bench/run_benchmarks.py` 可以复现，原始数据见
[`bench/`](bench/RESULTS.md)。

| 库 | 测试内容 | 规模 | 原库 | Rust ×1 | Rust ×N | 加速比 ×1 | 加速比 ×N |
|---|---|---|---:|---:|---:|---:|---:|
| chemicals | Lee–Kesler 蒸气压 | 10 万个状态 | 101 ms | 1.78 ms | 592 µs | 57× | 171× |
| chemicals | COSTALD 液体体积 | 10 万个状态 | 127 ms | 2.45 ms | 757 µs | 52× | 167× |
| fluids | Colebrook 摩擦系数 ¹ | 10 万个状态 | 357 ms | 5.22 ms | 1.42 ms | 68× | 251× |
| ht | Gnielinski 努塞尔数 | 10 万个状态 | 69.4 ms | 2.05 ms | 534 µs | 34× | 130× |
| thermo | PR 闪蒸，8 组分天然气 | 200 个 (T, P) | 323 ms | 5.59 ms | 2.01 ms | 58× | 161× |
| thermo | Dortmund UNIFAC γ，3 组分 | 5000 个组成 | 245 ms | 4.66 ms | 1.39 ms | 53× | 176× |
| ChemPy | 碳酸盐形态计算 | 40 个滴定点 | 339 ms | 509 µs | 199 µs | 667× | 1,703× |
| ChemPy | Fenton 动力学，刚性 ODE 积分到 1000 s | 8 组参数 | 1.04 s | 10.5 ms | 3.0 ms | 99× | 348× |
| pyEQL | Pitzer 活度系数 | 2000 个溶液 | 3.3 s | 981 µs | 972 µs | 3,361× | 3,394× |
| Cantera | GRI-Mech 3.0 净生成速率 ² | 2000 个状态 | 22.1 ms | 21.2 ms | 6.37 ms | 1.04× | 3.5× |
| Cantera | H₂/O₂ 着火，定压反应器 ² | 8 次运行 | 45.8 ms | 39.6 ms | 10.1 ms | 1.15× | 4.5× |
| CoolProp | 水 h(T, p) ² | 5000 个状态 | 62.4 ms | 19.1 ms | 5.06 ms | 3.3× | 12× |
| CoolProp | 水 T(p, h) 闪蒸 ² | 5000 个状态 | 211 ms | 37.3 ms | 9.95 ms | 5.6× | 21× |
| CoolProp | R134a 饱和压力 p(T) ³ | 5000 个温度 | 3.07 ms | 5.77 ms | 1.68 ms | 0.53× | 1.8× |
| pycalphad | Al–Zn 相平衡 | 12 个 T × 45 个 x | 353 ms | 862 µs | 407 µs | 410× | 867× |

1. fluids 还提供 numba 版本，单线程完成这个测试用 2.82 ms：比 Rust ×1 快，比 Rust ×N 慢。
2. Cantera 和 CoolProp 本身就是 C++，单线程下能省的基本只有 Python 每次调用的开销；提速主要来自整批数组的并行计算。
3. CoolProp 直接返回它的 superancillary（饱和曲线的 Chebyshev 拟合）。thermokin-rs 只把拟合值当作初值，再把状态方程的相平衡解到机器精度，所以单线程更慢。

### 在原库中的发现

以舍入误差为标准做比较时，发现了下面几处值得注意的地方。每一条都在 `tests/` 里有对应的测试，或在受影响的比较旁边有注释说明：

* **thermo**：`FlashVL` 默认的逐次替代容差会在离真解约 1e-8（汽化分率）处停下（`test_flash_default_tolerance_is_loose`）。
* **pyEQL**：`adjust_temp_pitzer` 与它所引用的 PHREEQC 公式不一致（本项目两者都提供：`adjust_temp_pitzer` 与 pyEQL 一致，`adjust_temp_pitzer_phreeqc` 按 PHREEQC）。它对 Pitzer 函数 f₁ 用的闭式在 α√I 很小时有效数字损失（x = 1e-6 时误差超过 1e-8）。`alpha` 在高 pH 下对多元强质子酸会下溢成 0/0。
* **ChemPy**：`EqSystem.root` 的守恒方程残差在 1e-11 左右，Rust 求解器能到约 1e-15。
* **CoolProp 8.1.0**：PropyleneGlycol 的 superancillary 在约 337 K 以下偏离它自己的状态方程（300 K 时压力差 0.3 %，213.5 K 时差四个数量级）。关掉 `ENABLE_SUPERANCILLARIES` 后，CoolProp 与本项目一致。在极低压力下，其他流体的 superancillary 压力与状态方程也有 1e-7 到 1e-5 的相对偏差。
* **teqp**：自带的氮气模型与 CoolProp 的在 2e-6 量级上不同，所以没有放进 teqp 交叉比较。
* **fluids**：`Colebrook` 的闭式在 eD·Re 约 300 到 2700 之间会损失约两位有效数字（误差最大 3e-14），thermokin-rs 用一个没有相消的等价形式求解同一个方程。`P_isothermal_critical_flow` 以及 `isothermal_gas` 反求 P2 时，长管道下 Lambert W 的自变量会变成次正规浮点数，结果最多损失六位有效数字（P2 相对误差 2e-6），再往后直接报错；thermokin-rs 直接由 y 计算 W₋₁(−e⁻ʸ)。

### 安装

需要 Rust ≥ 1.80、Python ≥ 3.10。

```bash
git clone https://github.com/FelixJiashengFu/thermokin-rs.git
cd thermokin-rs
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release                       # 必须在仓库根目录运行
(cd python-pyeql && maturin develop --release)  # 可选：LGPL 的 pyEQL 部分
```

运行测试（测试要用原库作参照）：

```bash
pip install pytest mpmath sympy chemicals fluids ht thermo chempy pyEQL iapws cantera CoolProp pycalphad teqp thermopack
cd tests && pytest -q
```

### 用法

```python
import numpy as np
import thermokin_rs.fluids as rf
import thermokin_rs.coolprop as tkcp
import thermokin_rs.cantera as tkct
import cantera as ct

# 与 fluids.Colebrook 签名相同，但接受数组并使用所有核
Re = np.logspace(4, 8, 1_000_000)
fd = rf.Colebrook(Re, 1e-4)

# 向量化的 PropsSI，状态方程从已安装的 CoolProp 读取
h = np.linspace(2e5, 3e6, 10_000)
T = tkcp.PropsSI("T", "P", 1e5, "H", h, "Water")

# 把 Cantera 机理转成 Rust，然后一次调用算很多状态
gas = ct.Solution("gri30.yaml")
mech = tkct.from_cantera(gas)
T_arr = np.linspace(1000, 2500, 500)
Y = np.tile(gas.Y, (500, 1))
wdot = mech.net_production_rates(T_arr, ct.one_atm, Y)   # 形状 (500, 组分数)
```

* 输入标量就返回标量；输入数组时按 NumPy 规则广播。
* `coolprop` 模块在标量调用失败时抛出异常，数组中失败的元素返回 NaN。
* 用环境变量 `RAYON_NUM_THREADS` 限制线程数。

### 目录结构

```
crates/tk-core      共用数值工具：求根、三次方程、LU 分解、Lambert W、刚性 BDF
crates/tk-pyutil    绑定层的标量/数组广播
crates/tk-<库名>    每个原库对应一个 crate（chemicals、fluids、ht、thermo、chempy、
                    cantera、coolprop、calphad、pyeql）
python/             thermokin_rs wheel（PyO3 绑定和少量 Python 辅助代码）
python-pyeql/       独立的 LGPL wheel：thermokin_rs_pyeql
tests/              与原库比对的验证测试
bench/              性能测试脚本与结果
```

### 许可证

每个 crate 沿用它所移植的原库的许可证（见上方表格和 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。
共用 crate 采用 MIT OR Apache-2.0；其中 `tk-core` 还包含移植自 SciPy 的 BDF 积分器（BSD-3-Clause）。因此主
wheel `thermokin-rs` 的许可证是 `MIT AND BSD-2-Clause AND BSD-3-Clause`。pyEQL 采用 LGPL，所以它的移植放在
独立的 crate 和 wheel（`thermokin-rs-pyeql`，LGPL-3.0-or-later）里，主 wheel 从不链接它。

### 贡献者

* **Fe**（[@FelixJiashengFu](https://github.com/FelixJiashengFu)）：项目所有者和维护者，发起本项目并确定了范围。
* 代码借助 [Claude Code](https://claude.com/claude-code) 编写。
