<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="thermokin-rs logo">

<h1>thermokin-rs</h1>

<p><b>Rust (PyO3 + Rayon) acceleration for the Python thermodynamics, kinetics, fluid mechanics, heat transfer &amp; phase-equilibria stack</b><br>
9 upstream libraries · 11 Rust crates · 556 parity tests · Up to 3,394× speedup · First-principles mathematical &amp; physical derivations</p>

<p>
  <a href="#coverage-9-libraries"><img alt="upstream 9 libraries" src="https://img.shields.io/badge/upstream-9%20libraries-0284c7?style=flat-square"></a>
  <a href="#architecture--repository-layout"><img alt="rust crates 11" src="https://img.shields.io/badge/rust%20crates-11-ea580c?style=flat-square"></a>
  <a href="#benchmarks-at-a-glance"><img alt="speedup up to 3394x" src="https://img.shields.io/badge/speedup-up%20to%203%2C394%C3%97-c2410c?style=flat-square"></a>
  <a href="#validation--parity-556-tests"><img alt="parity 556 tests" src="https://img.shields.io/badge/parity-556%20tests-15803d?style=flat-square"></a>
  <img alt="python 3.10+ rust 1.80+" src="https://img.shields.io/badge/python-3.10%2B%20%C2%B7%20rust%201.80%2B-2563eb?style=flat-square">
  <a href=".github/workflows/ci.yml"><img alt="CI rust math lint" src="https://img.shields.io/badge/CI-rust%20%2B%20math%20%2B%20lint-0d9488?style=flat-square"></a>
</p>

<p><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

<p>
  <a href="#what-this-is">What This Is</a> ·
  <a href="#quick-start--usage">Quick Start</a> ·
  <a href="#benchmarks-at-a-glance">Benchmarks</a> ·
  <a href="#mathematical--physical-foundations">Math &amp; Physics</a> ·
  <a href="#numerical-hardening--upstream-audit">Numerical Hardening</a> ·
  <a href="#architecture--repository-layout">Architecture</a> ·
  <a href="#coverage-9-libraries">Coverage (9)</a> ·
  <a href="#testing-verification--license">Testing &amp; License</a>
</p>

<img src="docs/assets/hero-preview.svg" width="900" alt="thermokin-rs overview: top 10 measured Rust ×1 and Rayon ×4 speed-ups on log10 scale, NumPy-broadcast Python API, and first-principles math and physics equations">

<sub>Left: top 10 measured speed-ups (log₁₀ scale, both 1-thread Rust and 4-core Rayon) from <code>bench/results_*.json</code>. Right: signature-compatible NumPy array entry points and core physical derivations verified in <code>scripts/verify_math.py</code>.</sub>

</div>

---

## What This Is

**`thermokin-rs`** is the thermodynamics, kinetics, transport, and phase-equilibria companion of [chem-rs](https://github.com/FelixJiashengFu/chem-rs), [bio-rs](https://github.com/FelixJiashengFu/bio-rs), and [sno-rs](https://github.com/FelixJiashengFu/sno-rs). It ports the compute-bound kernels of **nine open-source Python libraries** (`chemicals`, `fluids`, `ht`, `thermo`, `ChemPy`, `pyEQL`, `Cantera`, `CoolProp`, `pycalphad`) to Rust via `PyO3`, keeping upstream function names and argument order, accepting NumPy arrays with full broadcasting, and releasing the GIL to scale across all CPU cores with `rayon`.

<table>
  <tr>
    <td align="center" width="25%"><h3>3,394×</h3><sub>Peak Multi-Core Speed-up<br><code>pyEQL</code> Pitzer (3.3 s → 972 µs)</sub></td>
    <td align="center" width="25%"><h3>137 Fluids</h3><sub>Multi-Parameter Helmholtz EOS<br>All CoolProp pure &amp; pseudo-pure</sub></td>
    <td align="center" width="25%"><h3>4 × 10⁻¹⁵</h3><sub>Colebrook Relative Accuracy<br>vs 40-digit <code>mpmath</code> (no overflow)</sub></td>
    <td align="center" width="25%"><h3>556 Tests</h3><sub>Element-by-Element Parity<br>+ 24 First-Principles Math Checks</sub></td>
  </tr>
</table>

| What you want to do | Entry point | What it gives you |
|---|---|---|
| **Run fast permissive thermo, kinetics &amp; transport** | `import thermokin_rs.<mod>` (`chemicals`, `fluids`, `ht`, `thermo`, `chempy`, `cantera`, `coolprop`, `calphad`) | Scalar/NumPy-broadcast Rust kernels scaling across all cores via `rayon` |
| **Use electrolyte activity models (LGPL-3.0)** | [`python-pyeql/`](python-pyeql/) (`import thermokin_rs_pyeql`) | Separate wheel for IAPWS water, Debye–Hückel, Davies &amp; Pitzer kernels |
| **Read the 10-chapter math &amp; physics monograph** | [`docs/MATH_AND_PHYSICS.md`](docs/MATH_AND_PHYSICS.md) · [`scripts/verify_math.py`](scripts/verify_math.py) | Step-by-step derivations from Helmholtz potentials to Colebrook $`\ln W_0`$ + 24 checks |
| **Reproduce benchmarks &amp; upstream parity tests** | [`bench/run_benchmarks.py`](bench/run_benchmarks.py) · [`tests/`](tests/) | Interleaved 1-thread &amp; N-thread timings + 556 parity tests vs upstream, `teqp`, `ThermoPack` |

Three strict engineering guarantees:

1. **Zero silent approximations**: Every ported function is validated element-by-element against the installed upstream library (and independent C++/Fortran references `teqp` and `ThermoPack`). Unported features (e.g. Cantera PLOG/transport, CoolProp mixtures, multi-sublattice/magnetic CALPHAD) raise `NotImplementedError` or remain absent—never silently approximated.
2. **Numerical hardening beyond upstream**: Several ports cure upstream floating-point cancellation, subnormal underflow, and loose iteration tolerances—achieving machine precision (`~1e-15`) where upstream loses digits or fails outright.
3. **Clean license isolation**: Each crate retains its upstream permissive licence (`MIT`, `BSD-2-Clause`, `BSD-3-Clause`). LGPL `pyEQL` lives solely in the isolated `tk-pyeql` crate and `thermokin-rs-pyeql` wheel, never linked by `thermokin-rs`.

---

## Quick Start & Usage

Requires **Rust ≥ 1.80** and **Python ≥ 3.10**.

```bash
git clone https://github.com/FelixJiashengFu/thermokin-rs.git
cd thermokin-rs
python -m venv .venv && source .venv/bin/activate
pip install maturin numpy
maturin develop --release                       # build main wheel thermokin_rs._core
(cd python-pyeql && maturin develop --release)  # optional LGPL wheel thermokin_rs_pyeql
```

```python
import numpy as np
import cantera as ct
import thermokin_rs.fluids as rf
import thermokin_rs.coolprop as tkcp
import thermokin_rs.cantera as tkct

# 1. Cancellation-free Colebrook across 1,000,000 Reynolds numbers in parallel (251×)
Re = np.logspace(4, 8, 1_000_000)
fd = rf.Colebrook(Re, 1e-4)

# 2. Vectorised CoolProp PropsSI reading the installed EOS definitions (21× on T(p,h))
h = np.linspace(2e5, 3e6, 10_000)
T = tkcp.PropsSI("T", "P", 1e5, "H", h, "Water")

# 3. Export a Cantera mechanism to Rust and evaluate 500 states in one GIL-free call
gas = ct.Solution("gri30.yaml")
mech = tkct.from_cantera(gas)
T_arr = np.linspace(1000, 2500, 500)
Y = np.tile(gas.Y, (500, 1))
wdot = mech.net_production_rates(T_arr, ct.one_atm, Y)   # shape (500, n_species)
```

* Scalars in return Python floats; NumPy arrays broadcast following standard NumPy rules.
* `thermokin_rs.coolprop` raises on a failed scalar call and returns `NaN` for failed array elements.
* Set `RAYON_NUM_THREADS=1` (or any integer) to cap the Rayon thread pool.

---

## Benchmarks at a Glance

<div align="center">
<img src="docs/assets/benchmarks-speedup.svg" width="920" alt="Full 15-benchmark panorama across all 9 libraries in thermokin-rs comparing 1-thread Rust and 4-core Rayon">
</div>

Measured with `python bench/run_benchmarks.py` (minimum of 3 interleaved rounds, x86-64 4-core Linux cloud VM, Python 3.13.18, `--release` LTO build). Upstream is called as documented; **Rust ×1** pins Rayon to 1 thread and **Rust ×N** uses all 4 cores. Raw outputs: [`bench/RESULTS.md`](bench/RESULTS.md), [`results_1thread.json`](bench/results_1thread.json), [`results_nthread.json`](bench/results_nthread.json).

| Library | Case | Size | Upstream | Rust ×1 | Rust ×N | Speed-up ×1 | Speed-up ×N |
|---|---|---|---:|---:|---:|---:|---:|
| **pyEQL 1.7.5** *(LGPL-3)* | Pitzer activity coefficient | 2k solutions | 3.3 s | 981 µs | 972 µs | **3,361×** | **3,394×** |
| **ChemPy 0.10.2** | Carbonate speciation (`EqSystem.root`) | 40 titration points | 339 ms | 509 µs | 199 µs | **667×** | **1,703×** |
| | Fenton kinetics, stiff ODE to `t = 1000 s` | 8 parameter sets | 1.04 s | 10.5 ms | 3.0 ms | **99×** | **348×** |
| **pycalphad 0.12.0** | Al–Zn equilibria (`liquid`, `fcc`, `hcp`) | 12 T × 45 x grid | 353 ms | 862 µs | 407 µs | **410×** | **867×** |
| **fluids 1.3.1** | Colebrook friction factor ¹ | 100k states | 357 ms | 5.22 ms | 1.42 ms | **68×** | **251×** |
| **thermo 0.6.1** | Dortmund UNIFAC γ, 3 components | 5k compositions | 245 ms | 4.66 ms | 1.39 ms | **53×** | **176×** |
| | PR flash, 8-component natural gas | 200 `(T, P)` states | 323 ms | 5.59 ms | 2.01 ms | **58×** | **161×** |
| **chemicals 1.5.2** | Lee–Kesler vapour pressure | 100k states | 101 ms | 1.78 ms | 592 µs | **57×** | **171×** |
| | COSTALD liquid volume | 100k states | 127 ms | 2.45 ms | 757 µs | **52×** | **167×** |
| **ht 1.2.0** | Gnielinski Nusselt number | 100k states | 69.4 ms | 2.05 ms | 534 µs | **34×** | **130×** |
| **CoolProp 8.1.0** | Water `T(p, h)` flash (L/V/2-phase) ² | 5k states | 211 ms | 37.3 ms | 9.95 ms | **5.6×** | **21×** |
| | Water `h(T, p)`, single phase ² | 5k states | 62.4 ms | 19.1 ms | 5.06 ms | **3.3×** | **12×** |
| | R134a saturation `p(T)` ³ | 5k temperatures | 3.07 ms | 5.77 ms | 1.68 ms | 0.53× | **1.8×** |
| **Cantera 3.2.0** | H₂/O₂ ignition, const-P reactor to `1 ms` ² | 8 runs | 45.8 ms | 39.6 ms | 10.1 ms | **1.15×** | **4.5×** |
| | GRI-Mech 3.0 net production rates ² | 2k states | 22.1 ms | 21.2 ms | 6.37 ms | **1.04×** | **3.5×** |

<sub>1. `fluids` also ships a `numba` build (`numba 0.68.1`), which finishes Colebrook in `2.82 ms` on 1 thread (`126×`) — faster than Rust ×1 (`5.22 ms`), slower than Rust ×4 (`1.42 ms`).<br>
2. Cantera and CoolProp already execute inside C++ engines, so single-thread speedup mainly removes per-call Python overhead; multi-core speedup comes from parallelizing across states.<br>
3. For R134a `p(T)`, CoolProp's C++ superancillary evaluates a fast piecewise Chebyshev polynomial; `tk-coolprop` solves full two-phase Maxwell coexistence directly via Akasaka's Newton scheme (slower on 1 thread at `0.53×`, ahead at `1.8×` on 4 cores).</sub>

---

## Mathematical & Physical Foundations

> **Full 10-Chapter Monograph**: [**`docs/MATH_AND_PHYSICS.md`**](docs/MATH_AND_PHYSICS.md) provides complete first-principles derivations across all 10 domains—from Helmholtz Legendre potentials and Michelsen TPD to cancellation-free Colebrook and Triboix crossflow quadrature—backed by **24 automated checks** in [`scripts/verify_math.py`](scripts/verify_math.py).

<div align="center">
<img src="docs/assets/thermo-physics-plots.svg" width="920" alt="Computed validation plots: Peng-Robinson Maxwell equal-area isotherms, binary CALPHAD convex hull and common tangent, and Gibbs dual carbonate speciation convergence">
</div>

<div align="center">
<img src="docs/assets/transport-kinetics-plots.svg" width="920" alt="Computed validation plots: cancellation-free Colebrook relative error vs naive overflow, Pitzer f1(x) Taylor fix and NaCl activity curves, and heat exchanger epsilon-NTU ordering">
</div>

### 1. Multi-Parameter Helmholtz EOS & Akasaka Maxwell Coexistence (`tk-coolprop`)

All 137 fluids formulate dimensionless Helmholtz energy $`\alpha(\delta,\tau) = \alpha^0(\delta,\tau) + \alpha^r(\delta,\tau)`$ ($`\delta=\rho/\rho_r`$, $`\tau=T_r/T`$). Single-phase $`p, u, h, s, c_v, c_p, w^2`$ follow analytically via Legendre transforms and the Mayer identity. Vapor–liquid coexistence ($`p_L = p_V,\; g_L = g_V`$) maps cleanly to Akasaka's reduced pair $`J = \delta(1+\delta\alpha_\delta^r)`$ and $`K = \delta\alpha_\delta^r + \alpha^r + \ln\delta`$ with analytic derivative relation $`K_\delta = J_\delta / \delta`$:

```math
\det\mathbf{J}_{\mathrm{sat}} = J_\delta(\delta_L)\,J_\delta(\delta_V)\left(\frac{1}{\delta_L} - \frac{1}{\delta_V}\right) \neq 0, \qquad
\text{low-}T\text{ guess: } \ln\delta_V = \ln\delta_L + \alpha_L^r + Z_L - 1.
```

### 2. Cubic EOS, Michelsen TPD Stability & LN2 Rachford–Rice (`tk-thermo`, `tk-chemicals`)

Both PR ($`\sigma,\varepsilon = 1 \pm \sqrt{2}`$) and SRK ($`1,0`$) share one compressibility cubic solved via depressed Cardano/trigonometric roots + 2 Newton polishes (`tk-core`). Stability testing minimizes the Michelsen Tangent Plane Distance $`\mathrm{TPD}(\mathbf{w}) = \sum_i w_i(\ln w_i + \ln\phi_i(\mathbf{w}) - d_i)`$ via unnormalized stationary update $`\ln W_i = d_i - \ln\phi_i(\mathbf{w})`$ and Crowe–Nishio extrapolation, while inner flashes apply the Leibovici–Nichita (2008) logistic mapping $`\beta(y) = \beta_{\min} + (\beta_{\max}-\beta_{\min})/(1+e^{-y})`$ with safeguarded 3rd-order Halley iteration (**161×**).

### 3. Electrolyte Screening & Cancellation-Free Pitzer Taylor Expansion (`tk-pyeql`, LGPL-3.0)

Using IAPWS-IF97 density and IAPWS R8-97 static permittivity, linearized Poisson–Boltzmann charging yields $`A^\gamma = 3A^\phi`$. To cure catastrophic $`O(u/x^2)`$ cancellation in Pitzer's $`f_1(x) = 2[1 - (1+x)e^{-x}]/x^2`$ (which exceeds `1e-8` error at $`x=10^{-6}`$ upstream), `tk-pyeql` evaluates the exact power series for $`\lvert x\rvert < 1`$, while polyprotic speciation `alpha` computes in base-10 log space to eliminate `0/0` NaN underflow (**3,394×**):

```math
f_1(x) = 2\sum_{k=2}^{\infty} \frac{(-1)^k(k-1)}{k!}\,x^{k-2} \qquad (\text{error } < 10^{-15}\text{ for all } \lvert x\rvert < 1).
```

### 4. Binary CALPHAD Convex Hull & Quadratic Common-Tangent Newton (`tk-calphad`)

Evaluating Redlich–Kister series $`S(u) = \sum_k L_k(T)(1-2y)^k`$ together with $`S', S''`$ in one Horner pass yields $`G_m, G_m', G_m''`$. Andrew's monotone-chain lower convex hull isolates candidate tie-lines, and $`2\times 2`$ Newton solves equal chemical potentials $`\mu_A^\alpha = \mu_A^\beta`$ and $`\mu_B^\alpha = \mu_B^\beta`$ with strictly positive Jacobian determinant $`\det\mathbf{J} = G_1''(x_1)G_2''(x_2)(x_2-x_1) > 0`$ (**867×**).

### 5. Gibbs Dual Speciation, Cantera Reactors & Stiff NDF/BDF (`tk-chempy`, `tk-cantera`, `tk-core`)

`tk-chempy` parameterizes positive equilibrium concentrations on the reaction-invariant orthogonal complement $`\ln\mathbf{c} = -\boldsymbol{\mu}^0 + \mathbf{A}^\top\boldsymbol{\lambda}`$ ($`\mathbf{A}`$ spanning $`\ker(\boldsymbol{\nu})`$), yielding a globally coercive, **strictly convex dual potential** $`\nabla^2\varphi(\boldsymbol{\lambda}) = \mathbf{A}\,\mathrm{diag}(\mathbf{c})\,\mathbf{A}^\top \succ \mathbf{0}`$ solved to `~1e-15` conservation residual (**1,703×**). Stiff kinetics and adiabatic Cantera constant-pressure reactors (`dh/dt = 0`, Troe falloff, rank-1 mean-molar-mass $`\bar{W}`$ analytic Jacobian) integrate via Rust NDF/BDF orders 1–5 (**348×**).

### 6. Cancellation-Free Colebrook, $`W_{-1}(-e^{-y})`$ Pipe Flow & Triboix $`I_0(v)`$ (`tk-fluids`, `tk-ht`)

Writing $`x_1 = 0.12396818633541755\,(\varepsilon/D)\mathrm{Re}`$ and $`x_2 = \ln\mathrm{Re} - 0.7793974884556819`$, substituting $`W_0(e^{x_1+x_2}) + \ln W_0(e^{x_1+x_2}) = x_1 + x_2`$ cancels $`x_1`$ **algebraically** and solves $`w + \ln w = L`$ via 4th-order Fritsch–Shafer–Crowley iteration:

```math
f_D = \frac{(\ln 10 / 2)^2}{\bigl(x_2 - \ln W_0(e^{x_1+x_2})\bigr)^2}, \qquad
P_{\mathrm{cf}} = \frac{P_1}{\sqrt{-W_{-1}(-e^{-(1 + f_D L/D)})}},
```

eliminating upstream's Colebrook overflow (`eD·Re > 2700`, **251×**) and subnormal $`W_{-1}`$ accuracy loss (`isothermal_gas`, `P_isothermal_critical_flow`). Meanwhile `tk-ht` verifies the strict exchanger ordering $`\varepsilon_{\mathrm{boiler}} \ge \varepsilon_{\mathrm{counter}} \ge \varepsilon_{\mathrm{cross}}(I_0) \ge \varepsilon_{\mathrm{S\&T}} \ge \varepsilon_{\mathrm{parallel}}`$ and Gnielinski convection (**130×**).

---

## Numerical Hardening & Upstream Audit

Systematic cross-checking against 40–50 digit `mpmath`, `teqp`, `ThermoPack`, and exact conservation laws uncovered six concrete numerical edge-case defects in the upstream Python libraries:

| Upstream Library | Documented Numerical / Algorithmic Issue | `thermokin-rs` Resolution |
|---|---|---|
| **fluids 1.3.1** | `Colebrook` loses ~2 digits for $`300 \lesssim (\varepsilon/D)\mathrm{Re} \lesssim 2700`$ (`3e-14`) and overflows `exp`; `P_isothermal_critical_flow` & `isothermal_gas` $`P_2`$ lose up to **6 digits (`2e-6`)** to subnormal $`-e^y`$ underflow | Cancellation-free $`x_2 - \ln W_0(e^{x_1+x_2})`$ (`4e-15` vs 40-digit `mpmath`); log-space `lambertw_m1_neg_exp(y)` solving $`w + \ln(-w) = y`$ directly |
| **pyEQL 1.7.5** | Closed-form Pitzer $`f_1(x)`$ loses accuracy (`> 1e-8` at $`x=10^{-6}`$); `alpha` underflows to `0/0 = NaN` for polyprotic acids at high pH; `adjust_temp_pitzer` diverges from the PHREEQC formula it cites | Power-series expansion for $`\lvert x\rvert < 1`$; base-10 log-sum-exp speciation; provides both upstream-faithful `adjust_temp_pitzer` and `adjust_temp_pitzer_phreeqc` |
| **ChemPy 0.10.2** | `EqSystem.root` leaves conservation-law residuals around `1e-11` | Globally strictly convex dual Newton solver converges to **`~1e-15`** |
| **CoolProp 8.1.0** | `PropyleneGlycol` superancillary departs from its own EOS below `337 K` (`0.3%` at `300 K`, 4 orders of magnitude at `213.5 K`); low-P superancillaries sit `1e-7`–`1e-5` from EOS | Direct Akasaka two-phase EOS solver matches CoolProp with `ENABLE_SUPERANCILLARIES` disabled across all 137 fluids |
| **thermo 0.6.1** | `FlashVL` default successive-substitution tolerance stops ~`1e-8` from exact vapor fraction | Tightened $`\sum(K_i^{\mathrm{new}}/K_i - 1)^2 < 10^{-26}`$ (`1e-13` fugacity residual) + `ThermoPack` cross-check |
| **teqp** *(ref.)* | Bundled nitrogen EOS differs from CoolProp's by `2e-6` | Documented and excluded from the strict `teqp` differential check |

---

## Architecture & Repository Layout

```mermaid
flowchart LR
    PY["Python / NumPy Inputs<br/>Scalars &amp; Arbitrary ND-Arrays"] --> UTIL["tk-pyutil (PyO3 + abi3-py310)<br/>NumPy Broadcast + GIL Release"]
    UTIL -->|"Permissive Wheel (thermokin_rs)"| CORE["tk-core Shared Numerics<br/>Cardano+Newton · Fritsch W · Brent · NDF/BDF · I₀ · LU"]
    CORE --> CRATES["8 Domain Crates (MIT / BSD)<br/>tk-chemicals · tk-fluids · tk-ht · tk-thermo<br/>tk-chempy · tk-cantera · tk-coolprop · tk-calphad"]
    CRATES -->|"Rayon Parallel Across All Cores"| OUT["Bit-Accurate Results &amp; NaN Masking"]
    PY -->|"Isolated LGPL Wheel (thermokin_rs_pyeql)"| PYEQL["tk-pyeql (LGPL-3.0-or-later)<br/>IAPWS Water · Debye–Hückel · Pitzer · Speciation"]
```

| Path | Role &amp; Contents |
|---|---|
| [`crates/tk-core`](crates/tk-core/) | Shared hardened numerics: `lambertw0_exp`, `lambertw_m1_neg_exp`, `bessel_i0`, Cardano+Newton cubic, Brent, LU, 16-pt Gauss–Legendre, NDF/BDF stiff ODE |
| [`crates/tk-pyutil`](crates/tk-pyutil/) | PyO3 scalar/NumPy array broadcasting helpers releasing the Python GIL |
| [`crates/tk-*`](crates/) | 9 domain crates (`chemicals`, `fluids`, `ht`, `thermo`, `chempy`, `cantera`, `coolprop`, `calphad`, `pyeql`), each retaining its upstream licence |
| [`python/`](python/) · [`python-pyeql/`](python-pyeql/) | Main permissive `thermokin-rs` wheel (`abi3-py310`) and isolated `LGPL-3.0-or-later` `thermokin-rs-pyeql` wheel |
| [`docs/`](docs/) · [`scripts/`](scripts/) | 10-chapter [`MATH_AND_PHYSICS.md`](docs/MATH_AND_PHYSICS.md) (+ `.zh-CN.md`), deterministic SVG generator [`gen_charts.py`](scripts/gen_charts.py), 24 checks [`verify_math.py`](scripts/verify_math.py), MathJax linter [`check_math.mjs`](scripts/check_math.mjs) |
| [`tests/`](tests/) · [`bench/`](bench/) · [`licenses/`](licenses/) | 556 upstream/reference parity tests, reproducible 1T/NT benchmark runner &amp; JSON logs, [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |

---

## Coverage (9 Libraries)

| Upstream (version tested) | Crate | Python module | Ported kernels | Crate licence |
|---|---|---|---|---|
| [chemicals](https://github.com/CalebBell/chemicals) 1.5.2 | `tk-chemicals` | `thermokin_rs.chemicals` | 65 functions: vapour pressure (Antoine, Wagner, Lee–Kesler, Ambrose–Walton, …), `Hvap`, heat capacity (`TRCCp`, Poling, Lastovka–Shaw, Zabransky, Shomate), liquid volume (Rackett, COSTALD, Yen–Woods, …), viscosity, thermal conductivity, surface tension, second virial coefficients, Rachford–Rice LN2 &amp; Wilson flash | MIT |
| [fluids](https://github.com/CalebBell/fluids) 1.3.1 | `tk-fluids` | `thermokin_rs.fluids` | 18 functions: friction factors (Colebrook, Clamond, Haaland, Swamee–Jain, Churchill, Serghides, dispatcher), single-phase pressure drop, drag &amp; terminal velocity, isothermal/empirical gas pipelines, 1976 Standard Atmosphere | MIT |
| [ht](https://github.com/CalebBell/ht) 1.2.0 | `tk-ht` | `thermokin_rs.ht` | 17 functions: ε-NTU for 8 exchanger types, LMTD &amp; correction factor, internal turbulent convection (Gnielinski, Dittus–Boelter, Sieder–Tate, Petukhov, Churchill–Zajic, …), external convection (cylinders, spheres, plates) | MIT |
| [thermo](https://github.com/CalebBell/thermo) 0.6.1 | `tk-thermo` | `thermokin_rs.thermo` | PR &amp; SRK mixtures with $`k_{ij}`$, stability-tested PT flash (Michelsen TPD + Crowe–Nishio), NRTL, Wilson, UNIQUAC &amp; UNIFAC (6 versions) | MIT |
| [ChemPy](https://github.com/bjodah/chempy) 0.10.2 | `tk-chempy` | `thermokin_rs.chempy` | Mass-action kinetics with analytic Jacobian, stiff NDF/BDF integrator (SciPy port), aqueous dual-convex equilibrium speciation | BSD-2-Clause |
| [pyEQL](https://github.com/KingsburyLab/pyEQL) 1.7.5 | `tk-pyeql` | `thermokin_rs_pyeql` *(separate wheel)* | IAPWS-IF97 water density &amp; R8-97 permittivity, Debye parameters, Debye–Hückel, Güntelberg, Davies, Pitzer ($`\gamma_\pm, \phi, V_\phi`$), temperature corrections of $`K`$, log-space speciation fractions | LGPL-3.0-or-later |
| [Cantera](https://github.com/Cantera/cantera) 3.2.0 | `tk-cantera` | `thermokin_rs.cantera` | NASA-7 ideal-gas thermo; elementary, three-body, Lindemann &amp; Troe reactions; adiabatic constant-pressure reactor with analytic composition Jacobian | BSD-3-Clause |
| [CoolProp](https://github.com/CoolProp/CoolProp) 8.1.0 | `tk-coolprop` | `thermokin_rs.coolprop` | All 137 pure &amp; pseudo-pure Helmholtz EOS fluids read from CoolProp fluid files; Akasaka saturation; `T–P`, `T–ρ`, `T–Q`, `P–Q`, `P–H` &amp; `P–S` inputs; vectorised `PropsSI` | MIT |
| [pycalphad](https://github.com/pycalphad/pycalphad) 0.12.0 | `tk-calphad` | `thermokin_rs.calphad` | Binary phase equilibria: Redlich–Kister solutions with one mixing sublattice + stoichiometric compounds; lower convex hull + Newton common-tangent refinement; parallel `T × x` grids | MIT |

---

## Validation & Parity (556 Tests)

<details>
<summary>Expand element-by-element agreement across all 9 libraries + teqp, ThermoPack, and 40/50-digit mpmath</summary>

| Library | What is compared | Verified agreement |
|---|---|---|
| **chemicals** | Every ported function on inputs from `chemicals`'s own databases | Closed forms `1e-12` rel.; Wilson flash at fixed VF `1e-7` (Rust RR residual `< 1e-12`) |
| **fluids** | Every ported function; Colebrook &amp; critical-flow pressure vs 40/50-digit `mpmath` | Closed forms `1e-12`, iterative `1e-9`; Colebrook **`4e-15`** vs exact solution |
| **ht** | Every ported function across all 8 ε-NTU exchanger types | Forward `1e-12`; inverse NTU `1e-9` (`1e-7` crossflow) |
| **thermo** | PR/SRK $`V, \ln\phi, H^{\mathrm{dep}}, S^{\mathrm{dep}}, G^{\mathrm{dep}}`$; PT flash vs `FlashVL` &amp; `ThermoPack`; all γ/$`G^E`$ models | EOS to machine rounding; flash VF `1e-9` &amp; compositions `1e-8` vs `thermo`, `1e-7`/`1e-6` vs `ThermoPack` |
| **ChemPy** | Rate equations &amp; Jacobian vs SymPy-generated code; ODE vs `pyodesys` (LSODA) &amp; SciPy Radau; speciation vs `EqSystem.root` | RHS &amp; Jacobian to rounding; trajectories within ODE tol; dual residual **`~1e-15`** |
| **pyEQL** | All ported functions; water density &amp; dielectric vs `iapws` | `1e-12` (`1e-10` for Pitzer γ; cures `f1(x)` cancellation &amp; `alpha` underflow) |
| **Cantera** | Thermo, $`K_c`$, $`k_f, k_r`$, rates of progress, net production rates; ignition vs `ReactorNet` (CVODES) | Thermo `1e-12`, rates `1e-11`; reactor $`T`$ within `1 mK`, ignition delay `1e-7` rel. |
| **CoolProp** | $`\alpha^0, \alpha^r`$ &amp; derivatives for all 137 fluids &amp; vs `teqp`; saturation vs superancillaries; 6 flash pairs vs `PropsSI` | $`\alpha^r`$ `2e-11`; saturation densities `1e-10`; flash states `1e-9` |
| **pycalphad** | Phase Gibbs energies vs `calculate`; stable phases, compositions, phase amounts &amp; μ vs `equilibrium` on Al–Zn &amp; Cu–Mg | Identical phase sets; $`x`$ `1e-8`, phase amounts `1e-7`, $`\mu`$ `1e-6 J/mol` |

</details>

<details>
<summary>Expand libraries intentionally left unported (already Rust, C++, Fortran, or thin native wrappers)</summary>

| Library | Reason left untouched |
|---|---|
| [FeOs](https://github.com/feos-org/feos), [num-dual](https://github.com/itt-ustutt/num-dual) | Already written in native Rust. |
| [teqp](https://github.com/usnistgov/teqp) | Already optimized C++ with automatic differentiation; used here as an independent reference for CoolProp. |
| [ThermoPack](https://github.com/thermotools/thermopack) | Compiled Fortran/C++; used here as an independent reference for the PT flash. |
| [Reaktoro](https://github.com/reaktoro/reaktoro) | C++ core (`LGPL-2.1`); the Python API is already a thin binding. |
| [phreeqpython](https://github.com/Vitens/phreeqpython) | Thin Python wrapper around C++ `IPhreeqc`. |
| [Tellurium](https://github.com/sys-bio/tellurium) | Simulation runs inside `libRoadRunner` (C++ with an LLVM JIT); Python only orchestrates. |

</details>

---

## Testing, Verification & License

```bash
# 1. Rust workspace unit tests (all pure-Rust crates)
cargo test --workspace --exclude thermokin-py --exclude thermokin-pyeql-py --exclude tk-pyutil

# 2. Mathematical & physical verification (24 automated numerical checks)
python scripts/verify_math.py

# 3. MathJax syntax, table-pipe & display-width check across all Markdown docs
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md docs/MATH_AND_PHYSICS.zh-CN.md

# 4. Upstream 556-case element-by-element Python parity test suite
pip install pytest mpmath sympy chemicals fluids ht thermo chempy pyEQL iapws cantera CoolProp pycalphad teqp thermopack
cd tests && pytest -q
```

* **Main Wheel Licence**: `MIT AND BSD-2-Clause AND BSD-3-Clause` — shared crates (`tk-core`, `tk-pyutil`) are `MIT OR Apache-2.0` (`tk-core` also includes SciPy's `BSD-3-Clause` BDF port), and each domain crate retains its upstream licence ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`licenses/`](licenses/)).
* **Separate Copyleft Wheel**: [`python-pyeql`](python-pyeql/) (`thermokin-rs-pyeql`) is `LGPL-3.0-or-later`, never linked by the main wheel.
* **Contributors &amp; Sister Projects**: **Fe** ([@FelixJiashengFu](https://github.com/FelixJiashengFu), project owner &amp; scope; code written with [Claude Code](https://claude.com/claude-code)) · [chem-rs](https://github.com/FelixJiashengFu/chem-rs) · [bio-rs](https://github.com/FelixJiashengFu/bio-rs) · [sno-rs](https://github.com/FelixJiashengFu/sno-rs).
