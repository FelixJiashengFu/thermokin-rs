# Mathematical and Physical Foundations of `thermokin-rs`

**English** · [简体中文](MATH_AND_PHYSICS.zh-CN.md) · [← Back to README](../README.md)

Every module in `thermokin-rs` translates physical laws and numerical methods from thermodynamics, phase equilibria, chemical kinetics, electrochemistry, fluid mechanics, and heat transfer into GIL-free, Rayon-parallel Rust kernels without altering mathematical meaning—and frequently eliminates catastrophic cancellation, underflow, or loose convergence found in the upstream Python implementations.

All equations and numerical hardening claims below match the exact implementations in [`crates/tk-*`](../crates/) and are independently verified by **24 automated numerical checks** in [`scripts/verify_math.py`](../scripts/verify_math.py), with every TeX expression checked by MathJax via [`scripts/check_math.mjs`](../scripts/check_math.mjs).

---

## Contents

1. [Multi-Parameter Helmholtz Free Energy EOS & Maxwell–Akasaka Saturation (`tk-coolprop`)](#1-multi-parameter-helmholtz-free-energy-eos--maxwellakasaka-saturation-tk-coolprop)
2. [Cubic Equations of State, Michelsen TPD Stability & Rachford–Rice Flash (`tk-thermo`, `tk-chemicals`, `tk-core`)](#2-cubic-equations-of-state-michelsen-tpd-stability--rachfordrice-flash-tk-thermo-tk-chemicals-tk-core)
3. [Excess Gibbs Energy & Group-Contribution Activity Models (`tk-thermo`)](#3-excess-gibbs-energy--group-contribution-activity-models-tk-thermo)
4. [Electrolyte Statistical Mechanics: Debye–Hückel, Davies & Pitzer Theory (`tk-pyeql`)](#4-electrolyte-statistical-mechanics-debyehückel-davies--pitzer-theory-tk-pyeql)
5. [Binary CALPHAD Phase Equilibria: Redlich–Kister, Convex Hull & Common Tangents (`tk-calphad`)](#5-binary-calphad-phase-equilibria-redlichkister-convex-hull--common-tangents-tk-calphad)
6. [Chemical Equilibrium Dual Convex Optimization & Stiff Mass-Action Kinetics (`tk-chempy`, `tk-core`)](#6-chemical-equilibrium-dual-convex-optimization--stiff-mass-action-kinetics-tk-chempy-tk-core)
7. [Combustion Kinetics, Lindemann–Troe Falloff & Adiabatic Isobaric Reactors (`tk-cantera`)](#7-combustion-kinetics-lindemanntroe-falloff--adiabatic-isobaric-reactors-tk-cantera)
8. [Fluid Mechanics: Cancellation-Free Colebrook, Lambert W₋₁(−e⁻ʸ) Pipe Flow & 1976 Atmosphere (`tk-fluids`, `tk-core`)](#8-fluid-mechanics-cancellation-free-colebrook-lambert-w₋₁e⁻ʸ-pipe-flow--1976-atmosphere-tk-fluids-tk-core)
9. [Heat Transfer Physics: ε-NTU Thermodynamics, Crossflow I₀(v) Integral & Boundary-Layer Analogies (`tk-ht`, `tk-core`)](#9-heat-transfer-physics-ε-ntu-thermodynamics-crossflow-i₀v-integral--boundary-layer-analogies-tk-ht-tk-core)
10. [Thermophysical Correlations, Core Numerical Analysis & Theory ↔ Code ↔ Verification Map (`tk-chemicals`, `tk-core`)](#10-thermophysical-correlations-core-numerical-analysis--theory--code--verification-map-tk-chemicals-tk-core)

---

## 1. Multi-Parameter Helmholtz Free Energy EOS & Maxwell–Akasaka Saturation (`tk-coolprop`)

### 1.1 Dimensionless Helmholtz Potential & Thermodynamic Derivatives

All 137 pure and pseudo-pure fluids in [`crates/tk-coolprop/src/eos.rs`](../crates/tk-coolprop/src/eos.rs) formulate the molar Helmholtz free energy $`a(T, \rho)`$ in reduced density $`\delta = \rho / \rho_r`$ and inverse reduced temperature $`\tau = T_r / T`$:

```math
\alpha(\delta, \tau) \;:=\; \frac{a(T, \rho)}{R T} \;=\; \alpha^{0}(\delta, \tau) + \alpha^{r}(\delta, \tau),
```

where $`\alpha^0`$ is the ideal-gas contribution (Planck–Einstein vibrational modes, Aly–Lee $`c_p^0`$, power and logarithmic terms) and $`\alpha^r`$ is the residual departure sum over polynomial, exponential, Gaussian bell-shaped (`Eta/Beta/Gamma`), double-exponential (`Lemmon2005`), ammonia `GaoB`, and IAPWS-95 non-analytic critical terms. Every exponential term $`a_k = \exp(L_k(\delta, \tau))`$ accumulates first and second partials via the exact logarithmic chain rule (`acc` in `eos.rs`):

```math
\frac{\partial a_k}{\partial \delta} = a_k L_\delta, \qquad
\frac{\partial^2 a_k}{\partial \delta^2} = a_k \bigl(L_{\delta\delta} + L_\delta^2\bigr), \qquad
\frac{\partial^2 a_k}{\partial \delta\partial \tau} = a_k \bigl(L_{\delta\tau} + L_\delta L_\tau\bigr).
```

Using the fundamental differential $`da = -s\,dT + \frac{p}{\rho^2}\,d\rho`$ together with $`p = \rho^2 (\partial a/\partial \rho)_T`$ and Legendre transforms ($`u = a + T s`$, $`h = u + p/\rho`$, $`g = a + p/\rho`$), every single-phase property in `Fluid::props_Trho` follows analytically from $`\alpha`$ and its partials ($`\alpha_\delta^r, \alpha_{\delta\delta}^r, \alpha_\tau, \alpha_{\tau\tau}, \alpha_{\delta\tau}^r`$):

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

### 1.2 Mayer Identity & Isentropic Speed of Sound

By the thermodynamic identity $`c_p - c_v = \frac{T}{\rho^2} \frac{(\partial p/\partial T)_\rho^2}{(\partial p/\partial \rho)_T}`$, the non-dimensionalized partials

```math
N(\delta,\tau) := \frac{1}{\rho R}\left(\frac{\partial p}{\partial T}\right)_\rho = 1 + \delta\alpha_\delta^r - \delta\tau\alpha_{\delta\tau}^r, \qquad
D(\delta,\tau) := \frac{1}{R T}\left(\frac{\partial p}{\partial \rho}\right)_T = 1 + 2\delta\alpha_\delta^r + \delta^2\alpha_{\delta\delta}^r,
```

yield both the isobaric heat capacity $`c_p = c_v + R N^2 / D`$ and the exact isentropic speed of sound $`w`$ via the adiabatic compressibility identity $`(\partial p/\partial \rho)_s = \frac{c_p}{c_v}(\partial p/\partial \rho)_T`$:

```math
w^2 = \left(\frac{\partial p}{\partial \rho_{\mathrm{mass}}}\right)_s = \frac{R T}{M}\left(D - \frac{N^2}{\tau^2(\alpha_{\tau\tau}^0 + \alpha_{\tau\tau}^r)}\right).
```

### 1.3 Maxwell Coexistence & Akasaka (2008) Analytic Newton System

Along an isotherm $`T < T_c`$, pure-fluid vapor–liquid equilibrium requires mechanical equilibrium $`p_L = p_V`$ and chemical equilibrium $`g_L = g_V`$. Since ideal-gas temperature terms depend only on $`\tau`$ and cancel identically between phases while $`\alpha^0(\delta,\tau)`$ contributes $`\ln\delta`$, defining Akasaka's reduced functions (`Fluid::jk` in [`crates/tk-coolprop/src/solve.rs`](../crates/tk-coolprop/src/solve.rs)):

```math
J(\delta, \tau) := \frac{p}{\rho_r R T} = \delta(1 + \delta\alpha_\delta^r), \qquad
K(\delta, \tau) := \frac{g^r(\delta,\tau)}{RT} + \ln\delta = \delta\alpha_\delta^r + \alpha^r + \ln\delta,
```

turns Maxwell's equal-area condition into the exact $`2\times 2`$ nonlinear system

```math
F_1(\delta_L, \delta_V) = J(\delta_L, \tau) - J(\delta_V, \tau) = 0, \qquad
F_2(\delta_L, \delta_V) = K(\delta_L, \tau) - K(\delta_V, \tau) = 0,
```

with exact analytic partials $`J_\delta = 1 + 2\delta\alpha_\delta^r + \delta^2\alpha_{\delta\delta}^r`$ and $`K_\delta = 2\alpha_\delta^r + \delta\alpha_{\delta\delta}^r + 1/\delta = J_\delta / \delta`$. Because $`K_\delta = J_\delta / \delta`$, the Jacobian matrix determinant simplifies cleanly to

```math
\det\begin{pmatrix} J_\delta(\delta_L) & -J_\delta(\delta_V) \\ J_\delta(\delta_L)/\delta_L & -J_\delta(\delta_V)/\delta_V \end{pmatrix}
= J_\delta(\delta_L)\,J_\delta(\delta_V)\left(\frac{1}{\delta_L} - \frac{1}{\delta_V}\right) \neq 0
\qquad (\delta_L > \delta_V).
```

When ancillary curves are absent at cryogenic temperatures, `tk-coolprop` solves $`p(\rho_L) \approx 0`$ for the saturated liquid and initializes the vapor from the low-pressure ideal-gas fugacity limit $`K(\delta_V)\approx \ln\delta_V = \ln\delta_L + \alpha_L^r + Z_L - 1`$. Notably, direct EOS evaluation uncovered a discrepancy in **CoolProp 8.1.0's PropyleneGlycol superancillary**, which departs from its underlying Helmholtz EOS by `0.3%` at `300 K` and four orders of magnitude at `213.5 K`; disabling `ENABLE_SUPERANCILLARIES` restores full agreement with `tk-coolprop`.

---

## 2. Cubic Equations of State, Michelsen TPD Stability & Rachford–Rice Flash (`tk-thermo`, `tk-chemicals`, `tk-core`)

### 2.1 Unified PR / SRK Cubic, Critical Constraints & Depressed Cardano Polish

[`crates/tk-thermo/src/cubic.rs`](../crates/tk-thermo/src/cubic.rs) unifies **Peng–Robinson (PR, 1976)** and **Soave–Redlich–Kwong (SRK, 1972)** under one two-parameter template with van der Waals one-fluid mixing rules $`a\alpha = \sum_{i,j} z_i z_j (1 - k_{ij})\sqrt{a\alpha_i\,a\alpha_j}`$ and $`b = \sum_i z_i b_i`$:

```math
P = \frac{RT}{V - b} - \frac{a\alpha(T)}{(V + \sigma b)(V + \varepsilon b)}, \qquad
(\sigma, \varepsilon) = \begin{cases} (1+\sqrt{2},\; 1-\sqrt{2}), & \text{PR}, \\ (1,\; 0), & \text{SRK}. \end{cases}
```

Enforcing the thermodynamic critical inflection conditions $`\left(\frac{\partial P}{\partial V}\right)_{T_c} = \left(\frac{\partial^2 P}{\partial V^2}\right)_{T_c} = 0`$ uniquely determines the universal pure-component parameters $`\Omega_a, \Omega_b`$ ($`b_i = \Omega_b R T_{c,i}/P_{c,i}`$, $`a_i = \Omega_a (R T_{c,i})^2 / P_{c,i}`$). Introducing $`A = \frac{a\alpha P}{(RT)^2}`$, $`B = \frac{b P}{RT}`$, $`s = \sigma + \varepsilon`$, and $`p = \sigma\varepsilon`$ casts the compressibility factor $`Z = PV/(RT)`$ into the exact monic cubic implemented in `CubicMix::z_roots`:

```math
Z^3 + (sB - B - 1)Z^2 + (pB^2 - sB^2 - sB + A)Z - (pB^3 + pB^2 + AB) = 0.
```

[`crates/tk-core/src/cubic.rs`](../crates/tk-core/src/cubic.rs) extracts all real roots analytically via Vieta's trigonometric depressed form (3 real roots when discriminant $`\Delta \le 0`$) or hyperbolic Cardano form (1 real root) and executes **two Newton polishing steps** per root, resolving $`Z > B`$ to $`\sim 1\,\text{ulp}`$.

### 2.2 Mixture Fugacity Coefficients & Phase Identification Parameter (PIP)

Differentiating the residual Helmholtz energy $`A^{\mathrm{res}}(T,V,\mathbf{n}) = -\int_\infty^V \bigl(P - \frac{nRT}{V'}\bigr)\,dV'`$ with respect to mole number $`n_i`$ via $`RT\ln\phi_i = (\partial A^{\mathrm{res}}/\partial n_i)_{T,V} - RT\ln Z`$ yields the exact mixture fugacity coefficients and molar Gibbs departure implemented in `CubicMix::lnphis_at_Z` and `g_dep_RT`:

```math
\ln\phi_i = \frac{b_i}{b}(Z - 1) - \ln(Z - B) - \frac{A}{B(\sigma - \varepsilon)}\ln\!\left(\frac{Z + \sigma B}{Z + \varepsilon B}\right)\!\left(\frac{2\sum_j z_j(a\alpha)_{ij}}{a\alpha} - \frac{b_i}{b}\right),
```

with exact Euler summation consistency $`\sum_i z_i \ln\phi_i = G^{\mathrm{dep}}/(RT)`$. When only one compressibility root exists (supercritical or near-spinodal), `tk-thermo` classifies liquid-like vs. gas-like states using the Venkatarathnam–Oellrich **Phase Identification Parameter**:

```math
\Pi := V\left[\frac{(\partial^2 P/\partial T\partial V)}{(\partial P/\partial T)_V} - \frac{(\partial^2 P/\partial V^2)_T}{(\partial P/\partial V)_T}\right], \qquad \Pi_{\mathrm{ig}} \equiv 1, \quad \Pi > 1 \implies \text{Liquid}.
```

### 2.3 Michelsen Tangent Plane Distance (TPD) Stability Theorem

Given feed $`\mathbf{z}`$ with chemical potential offset $`d_i := \ln z_i + \ln\phi_i(\mathbf{z})`$, the Second Law requires that a single phase at $`(T, P, \mathbf{z})`$ is globally stable if and only if the molar Gibbs hyperplane lies strictly below the Gibbs surface at every trial composition $`\mathbf{w}`$:

```math
\mathrm{TPD}(\mathbf{w}) \;=\; \sum_{i=1}^{N} w_i\Bigl(\ln w_i + \ln\phi_i(\mathbf{w}) - d_i\Bigr) \;\ge\; 0 \qquad \forall\,\mathbf{w} \in \Delta^{N-1}.
```

Stationarity of the unconstrained Lagrange function with respect to unnormalized mole numbers $`W_i \ge 0`$ ($`w_i = W_i / \sum_j W_j`$) gives $`\ln W_i + \ln\phi_i(\mathbf{w}) - d_i = 0`$, i.e., `stationary_point` fixed-point iteration in [`crates/tk-thermo/src/flash.rs`](../crates/tk-thermo/src/flash.rs):

```math
\ln W_i^{(k+1)} = d_i - \ln\phi_i\bigl(\mathbf{w}^{(k)}\bigr), \qquad
t_m^* = \min \Bigl(1 - \sum_{i=1}^{N} W_i^*\Bigr) < 0 \;\iff\; \text{Phase Split!}
```

Every 6th step applies **Crowe–Nishio dominant-eigenvalue extrapolation** on consecutive $`\ln\mathbf{W}`$ increments, while outer vapor–liquid successive substitution converges until $`\sum_i (K_i^{\mathrm{new}}/K_i - 1)^2 < 10^{-26}`$ (much tighter than `thermo`'s default `1e-13`).

### 2.4 Rachford–Rice Monotonicity & Leibovici–Nichita (LN2) Transformation

Given phase partition ratios $`K_i = y_i/x_i`$, material balance defines the Rachford–Rice equation on vapor fraction $`\beta = V/F`$:

```math
f(\beta) \;=\; \sum_{i=1}^{N} \frac{z_i (K_i - 1)}{1 + \beta(K_i - 1)} \;=\; 0, \qquad
f'(\beta) \;=\; -\sum_{i=1}^{N} \frac{z_i (K_i - 1)^2}{\bigl[1 + \beta(K_i - 1)\bigr]^2} \;<\; 0.
```

Because $`f(\beta)`$ has simple poles at $`\beta_i^{\mathrm{pole}} = -(K_i - 1)^{-1}`$ and is strictly decreasing on the positive-composition Whitson–Michelsen interval $`(\beta_{\min}, \beta_{\max})`$, roots lying $`\sim 10^{-15}`$ from an endpoint suffer severe floating-point sensitivity. [`crates/tk-chemicals/src/flash.rs`](../crates/tk-chemicals/src/flash.rs) maps $`(\beta_{\min}, \beta_{\max}) \leftrightarrow \mathbb{R}`$ smoothly via the **Leibovici–Nichita (2008) LN2 logistic transform**:

```math
\beta(y) = \beta_{\min} + \frac{\beta_{\max} - \beta_{\min}}{1 + e^{-y}}, \qquad
y \in (-\infty, +\infty),
```

and solves the resulting transformed equation using **bisection-safeguarded third-order Halley iteration** without ever evaluating $`f`$ at the poles.

---

## 3. Excess Gibbs Energy & Group-Contribution Activity Models (`tk-thermo`)

By Euler's homogeneous function theorem, the activity coefficients $`\gamma_i`$ derive from the molar excess Gibbs energy $`g^E(\mathbf{x}) = G^E/(n RT)`$ via $`\ln\gamma_i = \partial(n g^E)/\partial n_i`$, guaranteeing the **Gibbs–Duhem identity** $`\sum_{i=1}^N x_i\,d\ln\gamma_i = 0`$ at constant $`T, P`$. [`crates/tk-thermo/src/activity.rs`](../crates/tk-thermo/src/activity.rs) implements precomputed temperature caches `TDep` across four non-ideal liquid models:

1. **NRTL (Renon–Prausnitz)**: With temperature-dependent $`\tau_{ij}(T)`$, non-randomness $`\alpha_{ij} = c_{ij} + d_{ij}T`$, $`G_{ij} = \exp(-\alpha_{ij}\tau_{ij})`$, and local sums $`S_j = \sum_k x_k G_{kj}`$, $`C_j = \sum_k x_k G_{kj}\tau_{kj}`$:

```math
\frac{G^E}{RT} = \sum_{i=1}^N x_i \frac{C_i}{S_i}, \qquad
\ln\gamma_i = \frac{C_i}{S_i} + \sum_{j=1}^N \frac{x_j G_{ij}}{S_j}\left(\tau_{ij} - \frac{C_j}{S_j}\right).
```

2. **Wilson**: Using local volume ratios $`\Lambda_{ij}(T)`$ and $`S_i = \sum_j x_j \Lambda_{ij}`$:

```math
\frac{G^E}{RT} = -\sum_{i=1}^N x_i \ln S_i, \qquad
\ln\gamma_i = 1 - \ln S_i - \sum_{j=1}^N \frac{x_j \Lambda_{ji}}{S_j}.
```

3. **UNIQUAC & UNIFAC / Dortmund UNIFAC (6 Versions)**: Combining Staverman–Guggenheim combinatorial terms (segment fraction $`\phi_i = r_i x_i / \sum_j r_j x_j`$, surface fraction $`\theta_i = q_i x_i / \sum_j q_j x_j`$, $`l_i = 5(r_i - q_i) - (r_i - 1)`$) with local group-interaction residuals ($`\psi_{mn} = \exp(-a_{mn}/T - b_{mn} - c_{mn} T)`$ for versions 0–3 and the Lyngby / NIST-KT expansion around $`T_0 = 298.15\,\text{K}`$ for versions 4–5).

---

## 4. Electrolyte Statistical Mechanics: Debye–Hückel, Davies & Pitzer Theory (`tk-pyeql`)

> *License isolation*: `tk-pyeql` is `LGPL-3.0-or-later` and lives exclusively in the separate [`python-pyeql`](../python-pyeql/) wheel; the permissive `thermokin-rs` wheel never links it.

### 4.1 Linearized Poisson–Boltzmann Screening & IAPWS Water Dielectric Model

Around a central ion of charge $`z_i e`$ in dielectric continuum $`\varepsilon(T, \rho)\varepsilon_0`$, expanding the Boltzmann ion density $`n_j e^{-z_j e\psi/(k_B T)} \approx n_j(1 - z_j e\psi / k_B T)`$ under electroneutrality yields the **linearized Poisson–Boltzmann equation**:

```math
\nabla^2 \psi(r) = \kappa^2 \psi(r), \qquad
\kappa^2 = \frac{2 e^2 N_A \rho_w}{\varepsilon_0 \varepsilon k_B T}\,I = B(T)^2 I, \qquad
I = \frac{1}{2}\sum_i m_i z_i^2.
```

Computing the reversible electrostatic charging work $`w_e = \int_0^{z_i e} \psi_{\mathrm{cloud}}(q)\,dq`$ recovers the **Debye–Hückel limiting slopes** implemented in [`crates/tk-pyeql/src/lib.rs`](../crates/tk-pyeql/src/lib.rs) using **IAPWS-IF97 Region 1** water density and the **IAPWS R8-97** static dielectric constant ([`crates/tk-pyeql/src/water.rs`](../crates/tk-pyeql/src/water.rs)):

```math
A^\gamma(T) = \frac{e^3 (2\pi N_A \rho_w)^{1/2}}{(4\pi \varepsilon_0 \varepsilon k_B T)^{3/2}}, \qquad
A^\phi(T) = \frac{A^\gamma(T)}{3}, \qquad
\ln\gamma_i^{\mathrm{DH}} = -A^\gamma z_i^2 \sqrt{I}.
```

Successive short-range refinements in `tk-pyeql` incorporate finite ion size (Güntelberg $`\frac{\sqrt{I}}{1+\sqrt{I}}`$), empirical hydration repulsion (Davies $`-0.2\,I`$), and the full **Pitzer ion-interaction virial expansion**:

```math
\ln\gamma_\pm = -\lvert z_c z_a\rvert A^\phi\left[\frac{\sqrt{I}}{1 + b\sqrt{I}} + \frac{2}{b}\ln(1 + b\sqrt{I})\right]
+ m\frac{2\nu_c\nu_a}{\nu_c+\nu_a}\bigl(B_{MX} + B_{MX}^\phi\bigr)
+ m^2\frac{3(\nu_c\nu_a)^{3/2}}{\nu_c+\nu_a} C^\phi.
```

### 4.2 Cancellation-Free Taylor Series for Pitzer $`f_1(x)`$ and $`f_2(x)`$

In Pitzer's second virial coefficients $`B_{MX}(I) = \beta^{(0)} + \beta^{(1)} f_1(\alpha_1\sqrt{I}) + \beta^{(2)} f_1(\alpha_2\sqrt{I})`$, the screening integrals are

```math
f_1(x) = \frac{2\bigl[1 - (1 + x)e^{-x}\bigr]}{x^2}, \qquad
f_2(x) = \frac{x}{2}f_1'(x) = -\frac{2\bigl[1 - (1 + x + x^2/2)e^{-x}\bigr]}{x^2}.
```

As $`x = \alpha\sqrt{I} \to 0`$, the numerator behaves as $`O(x^2)`$ while dividing by $`x^2`$, amplifying rounding error $`u = 2^{-53}`$ by $`O(u/x^2)`$ (exceeding **`1e-8`** at $`x = 10^{-6}`$ upstream in `pyEQL`!). For $`\lvert x\rvert < 1`$, `tk-pyeql` expands $`e^{-x} = \sum_{k=0}^\infty \frac{(-x)^k}{k!}`$, cancelling the $`k=0, 1`$ terms **algebraically before computation**:

```math
\begin{aligned}
f_1(x) &= 2\sum_{k=2}^{\infty} \frac{(-1)^k (k - 1)}{k!}\,x^{k-2} = 1 - \frac{2}{3}x + \frac{1}{4}x^2 - \cdots, \\
f_2(x) &= 2\sum_{k=3}^{\infty} \frac{(-1)^k \bigl(1 - k + \frac{k(k-1)}{2}\bigr)}{k!}\,x^{k-2},
\end{aligned}
```

maintaining full `float64` precision ($`< 10^{-15}`$ relative error) down to arbitrarily dilute ionic strength.

### 4.3 Log-Space Polyprotic Speciation & PHREEQC Audit

For a polyprotic acid with sorted constants $`\mathrm{p}K_{a,1} \le \dots \le \mathrm{p}K_{a,N}`$, evaluating $`10^{-j\,\mathrm{pH} - \sum_{i=1}^{N-j}\mathrm{p}K_{a,i}}`$ directly in `pyEQL` underflows to `0.0 / 0.0 = NaN` at high pH. `tk-pyeql::alpha` instead forms base-10 log terms $`\ell_j = -\sum_{i=1}^j \mathrm{p}K_{a,i} - (N - j)\,\mathrm{pH}`$ and normalizes via log-sum-exp ($`\ell_{\max} = \max_j \ell_j`$), eliminating `NaN` across all pH values. Additionally, `tk-pyeql` exposes both upstream's `adjust_temp_pitzer` (which has a `+1/T_ref` sign and repeated `c2` bug) and the true 6-term `adjust_temp_pitzer_phreeqc` formula.

---

## 5. Binary CALPHAD Phase Equilibria: Redlich–Kister, Convex Hull & Common Tangents (`tk-calphad`)

### 5.1 Compound Energy Formalism & Redlich–Kister Horner Recurrence

In [`crates/tk-calphad/src/lib.rs`](../crates/tk-calphad/src/lib.rs), a binary A–B solution phase with mixing sublattice stoichiometry $`a`$ and fixed single-species sublattices $`(n_A, n_B)`$ ($`n_0 = n_A + n_B`$) maps site fraction $`y \in [0, 1]`$ linearly to atom fraction $`x = (ay + n_B)/(a + n_0)`$. Its molar Gibbs energy per mole of formula unit combines endmembers, ideal mixing entropy, and **Redlich–Kister excess polynomials**:

```math
\begin{aligned}
G_f(y, T) &= (1 - y)G_A(T) + y G_B(T) + RT\,a\bigl[y\ln y + (1 - y)\ln(1 - y)\bigr] \\
&\quad + y(1 - y)\sum_{k=0}^{m} L_k(T)(1 - 2y)^k,
\end{aligned}
```

with $`u := 1 - 2y`$. To obtain $`G_m = G_f/(a + n_0)`$ and its exact derivatives $`dG_m/dx = G_f'/a`$ and $`d^2 G_m/dx^2 = (a + n_0) G_f'' / a^2`$ simultaneously in a single pass, `PhaseT::gf` evaluates $`S(u) = \sum_k L_k u^k`$, $`S'(u)`$, and $`S''(u)`$ via **simultaneous Horner's method**:

```math
S_2 \leftarrow S_2 u + 2 S_1, \qquad S_1 \leftarrow S_1 u + S, \qquad S \leftarrow S u + L_k,
```

giving $`E_1 = u S - 2y(1-y) S_1`$ and $`E_2 = -2(S + 2u S_1 - 2y(1-y) S_2)`$, with intrinsic spinodal stability $`d^2 G_m / dx^2 > 0`$.

### 5.2 Lower Convex Hull & Quadratic Common-Tangent Newton Refinement

At fixed temperature $`T`$, the Second Law minimizes total Gibbs energy over all mixtures of phases $`\sum_p f_p G_m^{(p)}(x_p)`$ subject to $`\sum_p f_p x_p = x`$, which is mathematically the **lower convex envelope** of the union of phase curves $`\bigcup_p \{(x, G_m^{(p)}(x))\}`$. `Model::diagram` computes Andrew's monotone chain hull over sampled phases + stoichiometric compounds ($`a = 0`$), then refines every two-phase hull edge via exact $`2\times 2`$ common-tangent Newton iteration solving equal chemical potentials $`\mu_A^\alpha = \mu_A^\beta`$ and $`\mu_B^\alpha = \mu_B^\beta`$:

```math
F_1(x_1, x_2) = G_1'(x_1) - G_2'(x_2) = 0, \qquad
F_2(x_1, x_2) = G_1(x_1) + G_1'(x_1)(x_2 - x_1) - G_2(x_2) = 0,
```

whose Jacobian matrix and determinant at a two-phase tie-line ($`x_1 < x_2`$, $`G_1'' > 0`$, $`G_2'' > 0`$) are:

```math
\begin{aligned}
\mathbf{J}(x_1, x_2) &= \begin{pmatrix} G_1''(x_1) & -G_2''(x_2) \\ G_1''(x_1)(x_2 - x_1) & G_1'(x_1) - G_2'(x_2) \end{pmatrix}, \\
\det\mathbf{J} &= G_1''(x_1) G_2''(x_2)(x_2 - x_1) > 0 \qquad (\text{at } F_1=0),
\end{aligned}
```

guaranteeing quadratic local convergence (**867×** speed-up vs `pycalphad` on Al–Zn), with Lever-rule phase amounts $`f_\alpha = (x_2 - x)/(x_2 - x_1)`$.

---

## 6. Chemical Equilibrium Dual Convex Optimization & Stiff Mass-Action Kinetics (`tk-chempy`, `tk-core`)

### 6.1 Global Gibbs Dual Convexity Theorem (`EqSystem`)

Solving simultaneous aqueous equilibria $`\prod_{i=1}^N c_i^{\nu_{ji}} = K_j`$ ($`j = 1, \dots, M`$) subject to linear conservation laws $`\mathbf{A}\mathbf{c} = \mathbf{A}\mathbf{c}_0`$ ($`\mathbf{A} \in \mathbb{R}^{r\times N}`$ spanning $`\ker(\boldsymbol{\nu})`$) in primal coordinates suffers extreme scaling jumps across 30+ orders of magnitude in concentrations. [`crates/tk-chempy/src/equilibrium.rs`](../crates/tk-chempy/src/equilibrium.rs) reformulates the problem into its **unconstrained strictly convex Lagrangian dual**:

1. Pick the least-norm particular vector $`\boldsymbol{\mu}^0`$ satisfying $`\boldsymbol{\nu}\boldsymbol{\mu}^0 = -\ln\mathbf{K}`$, and construct an orthonormal basis $`\mathbf{A}`$ of $`\ker(\boldsymbol{\nu})`$ (supplemented with charge/element invariants via re-orthogonalized modified Gram–Schmidt).
2. Parameterize every strictly positive equilibrium concentration vector identically by $`\ln\mathbf{c}(\boldsymbol{\lambda}) = -\boldsymbol{\mu}^0 + \mathbf{A}^\top\boldsymbol{\lambda}`$, so $`\boldsymbol{\nu}\ln\mathbf{c} = -\boldsymbol{\nu}\boldsymbol{\mu}^0 + \underbrace{\boldsymbol{\nu}\mathbf{A}^\top}_{\mathbf{0}}\boldsymbol{\lambda} = \ln\mathbf{K}`$ holds **exact to machine precision at every iterate**.
3. Define the **strictly convex dual Gibbs potential** $`\varphi(\boldsymbol{\lambda})`$ whose gradient equals the conservation residual and whose Hessian is strictly positive definite whenever all reachable species have $`c_i > 0`$:

```math
\begin{aligned}
\varphi(\boldsymbol{\lambda}) &:= \sum_{i=1}^{N} \exp\bigl(-\mu_i^0 + (\mathbf{A}^\top\boldsymbol{\lambda})_i\bigr) - \boldsymbol{\lambda}^\top \mathbf{A}\mathbf{c}_0, \\
\nabla\varphi &= \mathbf{A}\bigl(\mathbf{c}(\boldsymbol{\lambda}) - \mathbf{c}_0\bigr), \qquad
\nabla^2\varphi = \mathbf{A}\,\mathrm{diag}(\mathbf{c})\,\mathbf{A}^\top \succ \mathbf{0}.
\end{aligned}
```

Pruning unreachable species first ensures coercivity ($`\varphi(\boldsymbol{\lambda}) \to +\infty`$ as $`\lVert\boldsymbol{\lambda}\rVert \to \infty`$), so **Armijo-damped Newton iteration converges globally** to residual **$`\sim 10^{-15}`$** (vs ChemPy's `1e-11`, achieving a **1,703×** speed-up on carbonate titration).

### 6.2 Mass-Action Kinetics & Variable-Order Stiff NDF/BDF Integrator

For irreversible/reversible mass-action networks $`\dot{\mathbf{c}} = (\mathbf{P} - \mathbf{R})^\top \mathbf{r}(\mathbf{c})`$ with $`r_j(\mathbf{c}) = k_j \prod_i c_i^{\alpha_{ji}}`$, [`crates/tk-chempy/src/kinetics.rs`](../crates/tk-chempy/src/kinetics.rs) computes the exact analytic Jacobian $`J_{ik} = \sum_j (\nu_{jk}^{\mathrm{net}})\,r_j\,\alpha_{ji}/c_i`$ in $`O(\text{nnz})`$ operations without symbolic SymPy overhead, feeding a faithful Rust port of SciPy's **variable-order (1–5) quasi-constant-step NDF/BDF stiff integrator** ([`crates/tk-core/src/ode.rs`](../crates/tk-core/src/ode.rs), **348×** speed-up on Fenton radical chemistry):

```math
\sum_{m=1}^{k} \gamma_m \nabla^m \mathbf{y}_{n+1} - \kappa_k \gamma_k \bigl(\mathbf{y}_{n+1} - \mathbf{y}_{n+1}^{(0)}\bigr) = h\,\mathbf{f}(t_{n+1}, \mathbf{y}_{n+1}),
```

where $`\kappa = (-0.1850,\; -1/9,\; -0.0823,\; -0.0415,\; 0)`$ are the Shampine–Reichelt NDF stability stabilizers.

---

## 7. Combustion Kinetics, Lindemann–Troe Falloff & Adiabatic Isobaric Reactors (`tk-cantera`)

### 7.1 NASA-7 Polynomials, Troe Falloff & Microscopic Reversibility

In [`crates/tk-cantera/src/mech.rs`](../crates/tk-cantera/src/mech.rs), species thermodynamics follow piecewise 7-coefficient NASA polynomials:

```math
\frac{c_p^\circ}{R} = \sum_{j=0}^{4} a_j T^j, \qquad
\frac{h^\circ}{RT} = \sum_{j=0}^{4} \frac{a_j}{j+1} T^j + \frac{a_5}{T}, \qquad
\frac{s^\circ}{R} = a_0\ln T + \sum_{j=1}^{4} \frac{a_j}{j} T^j + a_6.
```

Unimolecular dissociation $`A + M \rightleftharpoons A^* + M`$, $`A^* \to \text{Products}`$ under the Quasi-Steady-State Approximation (QSSA) gives the **Lindemann–Hinshelwood** falloff rate $`k(T, [M]) = k_\infty \frac{P_r}{1 + P_r}`$ ($`P_r = k_0 [M] / k_\infty`$). **Troe's unimolecular broadening factor** multiplies this by $`F(T, P_r)`$ matching Cantera 3.2.0 (`Falloff::f`):

```math
\log_{10} F(T, P_r) = \frac{\log_{10} F_{\mathrm{cent}}(T)}{1 + \left(\frac{\log_{10} P_r + c}{N - 0.14(\log_{10} P_r + c)}\right)^2}, \qquad
F_{\mathrm{cent}} = (1 - a)e^{-T/T_3} + a\,e^{-T/T_1} + e^{-T_2/T},
```

with $`c = -0.4 - 0.67\log_{10} F_{\mathrm{cent}}`$ and $`N = 0.75 - 1.27\log_{10} F_{\mathrm{cent}}`$. Reverse rates enforce detailed balance $`k_r = k_f / K_c(T)`$ via $`K_c = \exp(-\Delta G^\circ/(RT))(p_{\mathrm{ref}}/RT)^{\Delta\nu}`$.

### 7.2 Adiabatic Constant-Pressure Reactor Laws & Exact Chain-Rule Jacobian

For a closed ideal-gas mixture at constant pressure $`P`$, mass conservation ($`\sum_k Y_k = 1`$) and First-Law energy conservation ($`dh = \sum_k (h_k dY_k + Y_k c_{p,k} dT) = 0`$) yield the reactor ODEs in [`crates/tk-cantera/src/reactor.rs`](../crates/tk-cantera/src/reactor.rs):

```math
\frac{dY_k}{dt} = \frac{\dot{\omega}_k W_k}{\rho}, \qquad
\frac{dT}{dt} = -\frac{\sum_{k=1}^{N} h_k(T)\,\dot{\omega}_k}{\rho\,c_p}, \qquad
\rho = \frac{P \bar{W}}{R T}, \quad \bar{W} = \left(\sum_{i=1}^N \frac{Y_i}{W_i}\right)^{-1}.
```

Because species molar concentrations depend implicitly on **all** mass fractions via $`C_k = \frac{\rho Y_k}{W_k}`$ and $`\frac{\partial \ln \bar{W}}{\partial Y_i} = -\frac{\bar{W}}{W_i}`$, differentiating $`C_j`$ with respect to $`Y_i`$ introduces a rank-1 mean-molar-mass coupling term:

```math
\frac{\partial C_j}{\partial Y_i} = \frac{\rho}{W_i}\delta_{ij} - \frac{\bar{W}}{W_i}C_j
\quad\Longrightarrow\quad
\frac{\partial \dot{Y}_k}{\partial Y_i} = \frac{W_k}{\rho}\left(\frac{\rho}{W_i}\frac{\partial\dot{\omega}_k}{\partial C_i} - \frac{\bar{W}}{W_i}\Bigl[\sum_j \frac{\partial\dot{\omega}_k}{\partial C_j} C_j - \dot{\omega}_k\Bigr]\right),
```

matching lines 53–66 of `reactor.rs` identically!

---

## 8. Fluid Mechanics: Cancellation-Free Colebrook, Lambert W₋₁(−e⁻ʸ) Pipe Flow & 1976 Atmosphere (`tk-fluids`, `tk-core`)

### 8.1 Cancellation-Free Colebrook–White via $`\ln W_0(e^L)`$

The implicit Colebrook–White turbulent Darcy friction equation is:

```math
\frac{1}{\sqrt{f_D}} = -2\log_{10}\!\left(\frac{\varepsilon/D}{3.7} + \frac{2.51}{\mathrm{Re}\sqrt{f_D}}\right).
```

Setting $`y := \frac{\ln 10}{2\sqrt{f_D}}`$ and defining the two natural dimensionless combinations from [`crates/tk-fluids/src/friction.rs`](../crates/tk-fluids/src/friction.rs):

```math
\begin{aligned}
x_1 &= \frac{\ln 10}{2 \cdot 3.7 \cdot 2.51}\,\frac{\varepsilon}{D}\mathrm{Re} \approx 0.12396818633541755\,\frac{\varepsilon}{D}\mathrm{Re}, \\
x_2 &= \ln\mathrm{Re} - \ln\!\left(\frac{5.02}{\ln 10}\right) \approx \ln\mathrm{Re} - 0.7793974884556819,
\end{aligned}
```

transforms Colebrook into $`(x_1 + y)\,e^{x_1 + y} = e^{x_1 + x_2}`$, whose exact principal-branch solution is $`x_1 + y = W_0(e^{x_1 + x_2})`$. Upstream `fluids` evaluates $`y = W_0(e^{x_1 + x_2}) - x_1`$, which **subtracts two terms both growing as $`O((\varepsilon/D)\mathrm{Re})`$** (losing digits past $`(\varepsilon/D)\mathrm{Re} > 300`$) and **overflows `f64`** (`exp(709.8)`) past $`(\varepsilon/D)\mathrm{Re} \approx 2700`$!

Using the defining Lambert $`W`$ identity $`W_0(e^L) + \ln W_0(e^L) = L = x_1 + x_2`$, `tk-fluids` eliminates $`x_1`$ **analytically**:

```math
y = W_0(e^{x_1+x_2}) - x_1 = x_2 - \ln W_0(e^{x_1+x_2}), \qquad
f_D = \frac{(\ln 10 / 2)^2}{\bigl(x_2 - \ln W_0(e^{x_1+x_2})\bigr)^2},
```

where `lambertw0_exp(L)` in [`crates/tk-core/src/special.rs`](../crates/tk-core/src/special.rs) solves $`w + \ln w = L`$ directly via **Fritsch–Shafer–Crowley 4th-order iteration** without ever exponentiating $`e^L`$, maintaining **`4e-15`** accuracy against 40-digit `mpmath` across all Reynolds numbers (**251×** speed-up!).

### 8.2 Isothermal Compressible Gas Pipelines & Subnormal-Free $`W_{-1}(-e^{-y})`$

Integrating the 1D steady isothermal momentum balance $`v\,dv + \frac{dP}{\rho} + f_D\frac{v^2}{2D}dx = 0`$ with ideal gas density $`\rho = \rho_1 P/P_1`$ and constant mass flux $`G = \dot{m}/A`$ yields

```math
\frac{P_1^2 - P_2^2}{P_1/\rho_1} - 2 G^2 \ln\frac{P_1}{P_2} = G^2 f_D\frac{L}{D}.
```

Maximizing $`\dot{m}(P_2)`$ ($`d\dot{m}/dP_2 = 0`$) gives the sonic/choking limit $`P_{\mathrm{cf}}`$ satisfying $`\frac{P_1^2}{P_{\mathrm{cf}}^2} = 1 + f_D\frac{L}{D} + 2\ln\frac{P_1}{P_{\mathrm{cf}}}`$. Setting $`w = -P_1^2/P_{\mathrm{cf}}^2 \le -1`$ gives $`w + \ln(-w) = -(1 + f_D L / D) =: y`$, so $`w = W_{-1}(-e^y)`$ and **identically** ([`crates/tk-fluids/src/compressible.rs`](../crates/tk-fluids/src/compressible.rs)):

```math
P_{\mathrm{cf}} = \frac{P_1}{\sqrt{-W_{-1}(-e^{-(1 + f_D L/D)})}}.
```

For long pipelines ($`f_D L/D \gtrsim 700`$), $`-e^y`$ underflows into `f64` subnormals or exact `0.0`, costing upstream `fluids` up to **6 significant digits (`2e-6`)** before failing completely. `tk-core::lambertw_m1_neg_exp(y)` solves $`w + \ln(-w) = y`$ directly in log space via Halley iteration, achieving exact precision for arbitrary pipe lengths.

### 8.3 1976 U.S. Standard Atmosphere

Converting geometric altitude $`Z`$ to geopotential altitude $`H = \frac{R_0 Z}{R_0 + Z}`$ ($`R_0 = 6{,}356{,}766\,\text{m}`$) and integrating hydrostatic equilibrium $`dP/dH = -\frac{P M_0 g_0}{R^* T(H)}`$ across the 8 piecewise linear temperature layers yields exponential (isothermal) and power-law (constant lapse rate $`L_i`$) barometric profiles paired with Sutherland dynamic viscosity ([`crates/tk-fluids/src/atmosphere.rs`](../crates/tk-fluids/src/atmosphere.rs)).

---

## 9. Heat Transfer Physics: ε-NTU Thermodynamics, Crossflow I₀(v) Integral & Boundary-Layer Analogies (`tk-ht`, `tk-core`)

### 9.1 Differential Exchanger Energy Balances & Thermodynamic Ordering

Defining heat capacity ratio $`C_r = C_{\min}/C_{\max} \in [0, 1]`$ and number of transfer units $`\mathrm{NTU} = UA / C_{\min}`$, integrating local differential enthalpy exchange $`d\dot{Q} = U\,(T_h - T_c)\,dA`$ gives exact closed-form $`\varepsilon(\mathrm{NTU}, C_r)`$ and analytical inverses across all 8 geometries in [`crates/tk-ht/src/hx.rs`](../crates/tk-ht/src/hx.rs) obeying the strict physical hierarchy:

```math
\varepsilon_{\mathrm{boiler}} \;\ge\; \varepsilon_{\mathrm{counterflow}} \;\ge\; \varepsilon_{\mathrm{crossflow}} \;\ge\; \varepsilon_{\mathrm{shell\text{-}tube}} \;\ge\; \varepsilon_{\mathrm{parallel}}.
```

For the **unmixed–unmixed crossflow** PDE $`\partial\theta_1/\partial\xi = \theta_2 - \theta_1`$, $`\partial\theta_2/\partial\eta = C_r(\theta_1 - \theta_2)`$, Laplace-transform Riemann integration yields Triboix's (2009) exact representation implemented in `crossflow_unmixed` via 16-point composite Gauss–Legendre quadrature ([`crates/tk-core/src/quad.rs`](../crates/tk-core/src/quad.rs)) and modified Bessel $`I_0(v)`$ ([`crates/tk-core/src/special.rs`](../crates/tk-core/src/special.rs)):

```math
\begin{aligned}
\varepsilon_{\mathrm{cross}}(\mathrm{NTU}, C_r) = \frac{1}{C_r} - \frac{e^{-C_r\,\mathrm{NTU}}}{2(C_r\,\mathrm{NTU})^2}\int_{0}^{2\,\mathrm{NTU}\sqrt{C_r}} \!\Bigl(&1 + \mathrm{NTU} - \frac{v^2}{4 C_r\,\mathrm{NTU}}\Bigr) \\
&\times e^{-v^2/(4 C_r\,\mathrm{NTU})}\,v\,I_0(v)\,dv.
\end{aligned}
```

### 9.2 Laminar Constant-Flux Analytical Limit & Turbulent Wall Analogies

In fully developed laminar Poiseuille pipe flow with parabolic velocity $`u(r) = 2\bar{u}(1 - r^2/R^2)`$ and uniform wall heat flux $`q_w''`$, integrating the radially coupled energy balance $`\frac{1}{r}\frac{\partial}{\partial r}\!\left(r\frac{\partial T}{\partial r}\right) = \frac{u(r)}{\alpha}\frac{\partial T_m}{\partial x}`$ yields $`T(r) - T_m = \frac{q_w'' R}{k}\bigl(\frac{r^2}{R^2} - \frac{r^4}{4 R^4} - \frac{7}{24}\bigr)`$, whose bulk mixing-cup integral gives the exact analytical Nusselt number:

```math
\mathrm{Nu}_q = \frac{2R\,h}{k} = \frac{2R\,q_w''}{k\,(T_w - T_m)} = \left[\frac{11}{48}\right]^{-1} = \frac{48}{11} \approx 4.363636\dots
```

For turbulent pipe convection (`crates/tk-ht/src/conv.rs`), `tk-ht` provides Dittus–Boelter, Colburn, Sieder–Tate, **Gnielinski (1976)** (**130×** speed-up), Petukhov–Kirillov–Popov, liquid-metal Martinelli ($`\mathrm{Pr} < 0.03`$), and Churchill–Zajic eddy-diffusivity analogies.

---

## 10. Thermophysical Correlations, Core Numerical Analysis & Theory ↔ Code ↔ Verification Map (`tk-chemicals`, `tk-core`)

[`crates/tk-chemicals/`](../crates/tk-chemicals/) ports 65 thermophysical correlations including Lee–Kesler corresponding-states vapor pressure (**171×**), Wagner critical scaling ($`\tau = 1 - T/T_c`$ with renormalization-group exponents $`1, 1.5, 2.5, 5`$), COSTALD saturated/compressed liquid volume (**167×**), Pitzer–Curl & Tsonopoulos second virial coefficients, and Watson/Pitzer enthalpy of vaporization, while [`crates/tk-core/`](../crates/tk-core/) supplies the shared IEEE-754 hardened numerical kernels (`lambertw0_exp`, `lambertw_m1_neg_exp`, `bessel_i0`, `real_roots`, `brent`, `newton_bracketed`, `solve_bdf`, 16-point Gauss–Legendre, LU with partial pivoting).

| Chapter | Core Theorem / Equation | Rust Implementation | Automated Verification |
|---|---|---|---|
| **1. Helmholtz EOS** | $`\alpha^0+\alpha^r`$, Legendre $`p,u,h,s,c_v,c_p,w`$, Akasaka $`(J,K)`$ | [`crates/tk-coolprop/src/eos.rs`](../crates/tk-coolprop/src/eos.rs), [`solve.rs`](../crates/tk-coolprop/src/solve.rs) | Checks 1–2 in [`verify_math.py`](../scripts/verify_math.py) |
| **2. Cubic & Flash** | PR/SRK $`\Omega_a,\Omega_b`$, Cardano+Newton, Michelsen TPD, LN2 RR | [`crates/tk-thermo/src/cubic.rs`](../crates/tk-thermo/src/cubic.rs), [`flash.rs`](../crates/tk-thermo/src/flash.rs), [`tk-chemicals/flash.rs`](../crates/tk-chemicals/src/flash.rs) | Checks 3–5 in [`verify_math.py`](../scripts/verify_math.py) |
| **3. Activity $`G^E`$** | Euler $`\ln\gamma_i`$, Gibbs–Duhem for NRTL, Wilson, UNIQUAC, UNIFAC | [`crates/tk-thermo/src/activity.rs`](../crates/tk-thermo/src/activity.rs) | Check 6 in [`verify_math.py`](../scripts/verify_math.py) |
| **4. Electrolytes** | Poisson–Boltzmann $`A^\gamma=3A^\phi`$, Pitzer $`f_1,f_2`$ Taylor, log-space $`\alpha_n`$ | [`crates/tk-pyeql/src/lib.rs`](../crates/tk-pyeql/src/lib.rs), [`water.rs`](../crates/tk-pyeql/src/water.rs) | Checks 7–10 in [`verify_math.py`](../scripts/verify_math.py) |
| **5. Binary CALPHAD** | Redlich–Kister Horner $`(S,S',S'')`$, lower hull, $`\det\mathbf{J}>0`$ tangent | [`crates/tk-calphad/src/lib.rs`](../crates/tk-calphad/src/lib.rs) | Checks 11–12 in [`verify_math.py`](../scripts/verify_math.py) |
| **6. ChemPy Dual/BDF** | $`\nabla^2\varphi(\lambda)\succ 0`$, Armijo-Newton $`10^{-15}`$, NDF/BDF order 1–5 | [`crates/tk-chempy/src/equilibrium.rs`](../crates/tk-chempy/src/equilibrium.rs), [`tk-core/src/ode.rs`](../crates/tk-core/src/ode.rs) | Checks 13–14 in [`verify_math.py`](../scripts/verify_math.py) |
| **7. Cantera Reactor** | NASA-7, Troe falloff, $`dh/dt=0`$, chain-rule $`\bar{W}`$ Jacobian | [`crates/tk-cantera/src/mech.rs`](../crates/tk-cantera/src/mech.rs), [`reactor.rs`](../crates/tk-cantera/src/reactor.rs) | Checks 15–17 in [`verify_math.py`](../scripts/verify_math.py) |
| **8. Fluid Mechanics** | Cancellation-free Colebrook, $`W_{-1}(-e^{-y})`$ pipe flow, 1976 Atm | [`crates/tk-fluids/src/friction.rs`](../crates/tk-fluids/src/friction.rs), [`compressible.rs`](../crates/tk-fluids/src/compressible.rs), [`atmosphere.rs`](../crates/tk-fluids/src/atmosphere.rs) | Checks 18–20 in [`verify_math.py`](../scripts/verify_math.py) |
| **9. Heat Transfer** | $`\varepsilon`$-NTU ordering, Triboix $`I_0(v)`$, $`\mathrm{Nu}_q=48/11`$, Gnielinski | [`crates/tk-ht/src/hx.rs`](../crates/tk-ht/src/hx.rs), [`conv.rs`](../crates/tk-ht/src/conv.rs), [`tk-core/src/special.rs`](../crates/tk-core/src/special.rs) | Checks 21–22 in [`verify_math.py`](../scripts/verify_math.py) |
| **10. Properties & Parity** | Lee–Kesler & COSTALD saturation, JSON benchmark consistency | [`crates/tk-chemicals/`](../crates/tk-chemicals/), [`bench/`](../bench/) | Checks 23–24 in [`verify_math.py`](../scripts/verify_math.py) |
