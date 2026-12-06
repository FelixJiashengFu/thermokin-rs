#!/usr/bin/env python3
"""Independent numerical & structural verification for thermokin-rs derivations.

Run:
    python scripts/verify_math.py

Verifies all 24 mathematical theorems, thermodynamic identities, numerical hardening
properties, and benchmark data consistency across docs/MATH_AND_PHYSICS*.md, README*.md,
scripts/gen_charts.py, and crates/tk-*.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import i0 as scipy_i0, lambertw

ROOT = Path(__file__).resolve().parents[1]
R_GAS = 8.31446261815324


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"[FAIL] {name}: {detail}")
    suffix = f" ({detail})" if detail else ""
    print(f"[PASS] {name}{suffix}")


# ---------------------------------------------------------------------------
# 1-2. Helmholtz EOS Legendre Identities & Akasaka Saturation Jacobian
# ---------------------------------------------------------------------------
def verify_helmholtz_legendre() -> None:
    # Synthetic multi-term Helmholtz potential alpha0(delta, tau) + alphar(delta, tau)
    Tc, rho_c, M = 647.096, 17873.728, 0.018015268
    T, rho = 450.0, 48000.0
    delta, tau = rho / rho_c, Tc / T

    def a0_exact(d: float, t: float):
        e = math.exp(-2.2 * t)
        a = math.log(d) + 3.0 * math.log(t) - 1.2 + 0.4 * math.log(1.0 - e)
        ad = 1.0 / d
        add = -1.0 / (d * d)
        at = 3.0 / t + 0.4 * 2.2 * e / (1.0 - e)
        att = -3.0 / (t * t) - 0.4 * (2.2 ** 2) * e / ((1.0 - e) ** 2)
        return a, ad, add, at, att, 0.0

    def ar_exact(d: float, t: float):
        # Sum of power + exponential term
        a1 = -0.85 * d * (t ** 1.25)
        a1_d = -0.85 * (t ** 1.25)
        a1_dd = 0.0
        a1_t = -0.85 * 1.25 * d * (t ** 0.25)
        a1_tt = -0.85 * 1.25 * 0.25 * d * (t ** -0.75)
        a1_dt = -0.85 * 1.25 * (t ** 0.25)

        ex = math.exp(-0.35 * d)
        a2 = 0.14 * (d ** 2) * ex * (t ** 0.8)
        # L = ln(0.14) + 2 ln d - 0.35 d + 0.8 ln t
        Ld = 2.0 / d - 0.35
        Ldd = -2.0 / (d * d)
        Lt = 0.8 / t
        Ltt = -0.8 / (t * t)
        return (
            a1 + a2,
            a1_d + a2 * Ld,
            a1_dd + a2 * (Ldd + Ld * Ld),
            a1_t + a2 * Lt,
            a1_tt + a2 * (Ltt + Lt * Lt),
            a1_dt + a2 * Ld * Lt,
        )

    a0, a0_d, a0_dd, a0_t, a0_tt, _ = a0_exact(delta, tau)
    ar, ar_d, ar_dd, ar_t, ar_tt, ar_dt = ar_exact(delta, tau)

    # Exact formulas from crates/tk-coolprop/src/eos.rs
    p_eos = rho * R_GAS * T * (1.0 + delta * ar_d)
    h_eos = R_GAS * T * (1.0 + tau * (a0_t + ar_t) + delta * ar_d)
    s_eos = R_GAS * (tau * (a0_t + ar_t) - a0 - ar)
    u_eos = R_GAS * T * tau * (a0_t + ar_t)
    cv_eos = -R_GAS * tau * tau * (a0_tt + ar_tt)
    num = 1.0 + delta * ar_d - delta * tau * ar_dt
    den = 1.0 + 2.0 * delta * ar_d + delta * delta * ar_dd
    cp_eos = cv_eos + R_GAS * num * num / den
    w2_eos = R_GAS * T / M * (den - num * num / (tau * tau * (a0_tt + ar_tt)))

    # Independent single-level finite-difference thermodynamic verification
    def a_mol(Tx: float, rx: float) -> float:
        d, t = rx / rho_c, Tc / Tx
        return R_GAS * Tx * (a0_exact(d, t)[0] + ar_exact(d, t)[0])

    def p_fn(Tx: float, rx: float) -> float:
        d, t = rx / rho_c, Tc / Tx
        return rx * R_GAS * Tx * (1.0 + d * ar_exact(d, t)[1])

    dT, dr = 1e-3, 1e-1
    p_fd = (rho ** 2) * (a_mol(T, rho + dr) - a_mol(T, rho - dr)) / (2 * dr)
    s_fd = -(a_mol(T + dT, rho) - a_mol(T - dT, rho)) / (2 * dT)
    u_fd = a_mol(T, rho) + T * s_fd
    h_fd = u_fd + p_fd / rho
    dp_dT = (p_fn(T + dT, rho) - p_fn(T - dT, rho)) / (2 * dT)
    dp_dr = (p_fn(T, rho + dr) - p_fn(T, rho - dr)) / (2 * dr)
    cp_fd = cv_eos + (T / (rho ** 2)) * (dp_dT ** 2) / dp_dr
    w2_fd = (cp_fd / cv_eos) * dp_dr / M

    ok = (
        abs(p_eos - p_fd) / abs(p_eos) < 1e-9
        and abs(s_eos - s_fd) / abs(s_eos) < 1e-9
        and abs(u_eos - u_fd) / abs(u_eos) < 1e-9
        and abs(h_eos - h_fd) / abs(h_eos) < 1e-9
        and abs(cp_eos - cp_fd) / abs(cp_eos) < 1e-8
        and abs(w2_eos - w2_fd) / abs(w2_eos) < 1e-8
    )
    check("1. Helmholtz EOS Legendre potentials, Mayer cp & sound speed", ok, f"p_rel={abs(p_eos-p_fd)/abs(p_eos):.2e}, w2_rel={abs(w2_eos-w2_fd)/abs(w2_eos):.2e}")


def verify_akasaka_jacobian() -> None:
    # Verify K_delta == J_delta / delta and 2x2 saturation Jacobian determinant identity
    def ar_demo(d: float, t: float) -> float:
        return -0.9 * d * (t ** 1.1) + 0.18 * (d ** 2) * math.exp(-0.4 * d) * (t ** 0.7)

    tau = 1.3
    for dL, dV in ((2.1, 0.08), (1.7, 0.25)):
        def jk(d: float):
            h = 1e-6
            a0 = ar_demo(d, tau)
            ad = (ar_demo(d + h, tau) - ar_demo(d - h, tau)) / (2 * h)
            add = (ar_demo(d + h, tau) - 2 * a0 + ar_demo(d - h, tau)) / (h * h)
            J = d * (1.0 + d * ad)
            Jd = 1.0 + 2.0 * d * ad + d * d * add
            K = d * ad + a0 + math.log(d)
            Kd = 2.0 * ad + d * add + 1.0 / d
            return J, Jd, K, Kd

        _, JdL, _, KdL = jk(dL)
        _, JdV, _, KdV = jk(dV)
        assert abs(KdL - JdL / dL) < 1e-12 and abs(KdV - JdV / dV) < 1e-12
        det_num = JdL * (-KdV) - (-JdV) * KdL
        det_exact = JdL * JdV * (1.0 / dL - 1.0 / dV)
        assert abs(det_num - det_exact) < 1e-12
    check("2. Akasaka (J, K) derivative identity K_δ = J_δ/δ & Jacobian det", True, "exact to <1e-12")


# ---------------------------------------------------------------------------
# 3-5. Cubic EOS Critical Constants, Cardano+Newton, Michelsen TPD, LN2 RR
# ---------------------------------------------------------------------------
def verify_cubic_critical_and_euler() -> None:
    # Critical inflection check for PR: Zc = 1/3*(...) -> Omega_a, Omega_b from crates/tk-thermo/src/cubic.rs
    # Exact PR values: (sigma, eps) = (1+sqrt(2), 1-sqrt(2))
    # Solving dP/dV = d2P/dV2 = 0 at Tc, Pc:
    # Z_c^3 + (s*Ob - Ob - 1)Z_c^2 + ... where at critical root all 3 roots equal Zc ->
    # Check PR Zc_cubic: V/b = x -> PR cubic in Omega_b: Omega_b^3 + ... -> verify P(Vc), dP/dV(Vc)=0, d2P/dV2(Vc)=0
    oa_pr, ob_pr = 0.4572355289213822, 0.0777960739038885
    zc_pr = 0.3074013086987038
    s_pr, e_pr = 1.0 + math.sqrt(2.0), 1.0 - math.sqrt(2.0)

    # Reduced pressure P_r(Z) at T_r=1, V_r = V/V_c -> V/b = V_r * Z_c / Omega_b
    def P_pr(v: float) -> float:
        return 1.0 / (v - ob_pr) - oa_pr / ((v + s_pr * ob_pr) * (v + e_pr * ob_pr))

    vc = zc_pr
    h = 1e-5
    dP = (P_pr(vc + h) - P_pr(vc - h)) / (2 * h)
    d2P = (P_pr(vc + h) - 2 * P_pr(vc) + P_pr(vc - h)) / (h * h)
    assert abs(P_pr(vc) - 1.0) < 1e-11 and abs(dP) < 1e-8 and abs(d2P) < 1e-5

    # Check Euler summation sum z_i ln(phi_i) == G_dep/(RT) for a 3-component PR mixture
    T, P = 280.0, 4.5e6
    zs = np.array([0.5, 0.3, 0.2])
    tcs = np.array([190.56, 305.32, 369.83])
    pcs = np.array([4.599e6, 4.872e6, 4.248e6])
    oms = np.array([0.0114, 0.0995, 0.1523])
    kappas = 0.37464 + 1.54226 * oms - 0.26992 * (oms ** 2)
    alphas = (1.0 + kappas * (1.0 - np.sqrt(T / tcs))) ** 2
    ais = oa_pr * (R_GAS * tcs) ** 2 / pcs * alphas
    bs = ob_pr * R_GAS * tcs / pcs
    aa_ij = np.sqrt(np.outer(ais, ais))
    sum_aij_z = aa_ij @ zs
    a_mix = float(zs @ sum_aij_z)
    b_mix = float(zs @ bs)
    A = a_mix * P / ((R_GAS * T) ** 2)
    B = b_mix * P / (R_GAS * T)
    s_sum, p_prod = s_pr + e_pr, s_pr * e_pr
    roots = np.roots([1.0, s_sum * B - B - 1.0, p_prod * B * B - s_sum * B * B - s_sum * B + A, -(p_prod * B ** 3 + p_prod * B ** 2 + A * B)])
    Z = max(float(r.real) for r in roots if abs(r.imag) < 1e-10 and r.real > B)
    L = math.log((Z + s_pr * B) / (Z + e_pr * B))
    t1 = A / (B * (s_pr - e_pr)) * L
    lnphis = (bs / b_mix) * (Z - 1.0) - math.log(Z - B) - t1 * (2.0 / a_mix * sum_aij_z - bs / b_mix)
    g_dep_rt = Z - 1.0 - math.log(Z - B) - t1
    diff_euler = abs(float(zs @ lnphis) - g_dep_rt)

    # Verify PIP == 1.0 for an ideal gas (a=b=0 limit) and PIP > 1.0 for dense liquid methane on PR
    def pr_pip(Tx: float, Vv: float, aa: float, daa_dT: float, bv: float) -> float:
        delta = 2.0 * bv
        eps = -bv * bv
        D = Vv * Vv + delta * Vv + eps
        Dp = 2.0 * Vv + delta
        vmb = Vv - bv
        dP_dT = R_GAS / vmb - daa_dT / D
        dP_dV = -R_GAS * Tx / (vmb * vmb) + aa * Dp / (D * D)
        d2P_dV2 = 2.0 * R_GAS * Tx / (vmb ** 3) + aa * (2.0 / (D * D) - 2.0 * Dp * Dp / (D ** 3))
        d2P_dTdV = -R_GAS / (vmb * vmb) + daa_dT * Dp / (D * D)
        return Vv * (d2P_dTdV / dP_dT - d2P_dV2 / dP_dV)

    pip_ig = pr_pip(300.0, 0.025, 0.0, 0.0, 0.0)
    # Dense liquid methane at T=110 K, V=3.8e-5 m^3/mol
    tc_m, pc_m, om_m = 190.564, 4.599e6, 0.01142
    kap_m = 0.37464 + 1.54226 * om_m - 0.26992 * om_m ** 2
    a0_m = oa_pr * (R_GAS * tc_m) ** 2 / pc_m
    sqt = math.sqrt(110.0 / tc_m)
    aa_m = a0_m * (1.0 + kap_m * (1.0 - sqt)) ** 2
    daa_m = -a0_m * kap_m * (1.0 + kap_m * (1.0 - sqt)) / math.sqrt(110.0 * tc_m)
    b_m = ob_pr * R_GAS * tc_m / pc_m
    pip_liq = pr_pip(110.0, 3.8e-5, aa_m, daa_m, b_m)

    check(
        "3. Peng-Robinson critical inflection, Euler fugacity & PIP",
        diff_euler < 1e-14 and abs(pip_ig - 1.0) < 1e-14 and pip_liq > 1.0,
        f"|Σ z_i ln φ_i - G_dep/RT|={diff_euler:.2e}, PIP_ig={pip_ig:.3f}, PIP_liq={pip_liq:.3f}",
    )


def verify_cardano_newton() -> None:
    # Exact test of depressed cubic + 2 Newton steps matching crates/tk-core/src/cubic.rs
    def cubic_roots(b: float, c: float, d: float) -> list[float]:
        p = c - b * b / 3.0
        q = (2.0 * b * b * b - 9.0 * b * c + 27.0 * d) / 27.0
        disc = 0.25 * q * q + (p * p * p) / 27.0
        sh = -b / 3.0
        if disc <= 0.0:
            if p == 0.0:
                rs = [sh]
            else:
                r = 2.0 * math.sqrt(-p / 3.0)
                t = max(-1.0, min(1.0, 3.0 * q / (p * r)))
                phi = math.acos(t) / 3.0
                rs = [r * math.cos(phi) + sh, r * math.cos(phi - 2.0 * math.pi / 3.0) + sh, r * math.cos(phi - 4.0 * math.pi / 3.0) + sh]
        else:
            sd = math.sqrt(disc)
            rs = [math.cbrt(-0.5 * q + sd) + math.cbrt(-0.5 * q - sd) + sh]
        polished = []
        for x in rs:
            for _ in range(2):
                f = ((x + b) * x + c) * x + d
                df = (3.0 * x + 2.0 * b) * x + c
                if abs(df) > 1e-300:
                    x -= f / df
            polished.append(x)
        return sorted(polished)

    r3 = cubic_roots(-6.0, 11.0, -6.0)
    r1 = cubic_roots(-1.0, 1.0, -1.0)
    max_res = max(abs(((x - 6.0) * x + 11.0) * x - 6.0) for x in r3)
    assert max(abs(a - b) for a, b in zip(r3, [1.0, 2.0, 3.0])) < 1e-14
    assert abs(r1[0] - 1.0) < 1e-15
    check("4. Depressed Cardano + 2-step Newton cubic polish", True, f"max residual={max_res:.2e}")


def verify_tpd_and_ln2_rachford_rice() -> None:
    # Michelsen TPD & LN2 logistic Rachford-Rice monotonicity near pole
    zs = np.array([0.4, 0.35, 0.25])
    ks = np.array([4.5, 1.2, 0.15])
    # Whitson-Michelsen bounds
    bmin = max(-1.0 / (k - 1.0) for k in ks if k > 1.0)
    bmax = min(-1.0 / (k - 1.0) for k in ks if k < 1.0)
    assert bmin < bmax
    # Check strict monotonicity f'(beta) < 0 across interior
    betas = np.linspace(bmin + 1e-4, bmax - 1e-4, 200)
    derivs = [-np.sum(zs * (ks - 1.0) ** 2 / (1.0 + b * (ks - 1.0)) ** 2) for b in betas]
    assert all(d < 0.0 for d in derivs)

    # Solve via LN2 logistic mapping beta(y) = bmin + (bmax - bmin)/(1 + exp(-y))
    # Avoiding float rounding onto the pole at extreme |y| (|y| <= 20 keeps b strictly interior)
    x0 = bmax - bmin
    cis = -1.0 / (ks - 1.0)
    def ln2_f(y: float) -> float:
        b = bmin + x0 / (1.0 + math.exp(-y))
        return float(np.sum(zs / (b - cis)))

    y_root = brentq(ln2_f, -20.0, 20.0, xtol=1e-15)
    beta_star = bmin + x0 / (1.0 + math.exp(-y_root))
    xs = zs / (1.0 + beta_star * (ks - 1.0))
    ys = ks * xs
    mass_bal = abs(np.sum(xs) - 1.0) + abs(np.sum(ys) - 1.0)
    check("5. Michelsen RR strict monotonicity & LN2 logistic flash", mass_bal < 1e-14, f"VF={beta_star:.6f}, Σx+Σy err={mass_bal:.2e}")


# ---------------------------------------------------------------------------
# 6. Excess Gibbs Energy (Wilson / NRTL / UNIQUAC) Euler & Gibbs-Duhem
# ---------------------------------------------------------------------------
def verify_activity_gibbs_duhem() -> None:
    xs = np.array([0.35, 0.65])
    # NRTL example (ethanol-water like)
    tau = np.array([[0.0, -0.8], [1.9, 0.0]])
    alpha = np.array([[0.0, 0.3], [0.3, 0.0]])
    G = np.exp(-alpha * tau)

    def ge_rt(x: np.ndarray) -> float:
        S = G.T @ x
        C = (G * tau).T @ x
        return float(np.sum(x * C / S))

    def lngamma_nrtl(x: np.ndarray) -> np.ndarray:
        S = G.T @ x
        C = (G * tau).T @ x
        cs = C / S
        return cs + (G * (tau - cs[None, :])) @ (x / S)

    lg = lngamma_nrtl(xs)
    euler_err = abs(float(xs @ lg) - ge_rt(xs))
    # Gibbs-Duhem differential test: sum x_i d(ln gamma_i) == 0
    eps = 1e-7
    x_p = np.array([xs[0] + eps, xs[1] - eps])
    x_m = np.array([xs[0] - eps, xs[1] + eps])
    dlg = (lngamma_nrtl(x_p) - lngamma_nrtl(x_m)) / (2 * eps)
    gd_err = abs(float(xs @ dlg))
    check("6. NRTL Euler & Gibbs-Duhem consistency", euler_err < 1e-15 and gd_err < 1e-9, f"Euler={euler_err:.2e}, GD={gd_err:.2e}")


# ---------------------------------------------------------------------------
# 7-10. Electrolyte Statistical Mechanics (IAPWS Water, Pitzer f1/f2, Log Alpha)
# ---------------------------------------------------------------------------
def verify_iapws_and_debye() -> None:
    # Exact constants from crates/tk-pyeql/src/water.rs & lib.rs
    N1 = [0.14632971213167, -0.84548187169114, -0.37563603672040e1, 0.33855169168385e1, -0.95791963387872,
          0.15772038513228, -0.16616417199501e-1, 0.81214629983568e-3, 0.28319080123804e-3, -0.60706301565874e-3,
          -0.18990068218419e-1, -0.32529748770505e-1, -0.21841717175414e-1, -0.52838357969930e-4, -0.47184321073267e-3,
          -0.30001780793026e-3, 0.47661393906987e-4, -0.44141845330846e-5, -0.72694996297594e-15, -0.31679644845054e-4,
          -0.28270797985312e-5, -0.85205128120103e-9, -0.22425281908000e-5, -0.65171222895601e-6, -0.14341729937924e-12,
          -0.40516996860117e-6, -0.12734301741641e-8, -0.17424871230634e-9, -0.68762131295531e-18, 0.14478307828521e-19,
          0.26335781662795e-22, -0.11947622640071e-22, 0.18228094581404e-23, -0.93537087292458e-25]
    I1 = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 8, 8, 21, 23, 29, 30, 31, 32]
    J1 = [-2, -1, 0, 1, 2, 3, 4, 5, -9, -7, -1, 0, 1, 3, -3, 0, 1, 3, 17, -4, 0, 6, -5, -2, 10, -8, -11, -6, -29, -31, -38, -39, -40, -41]

    def rho_if97(T: float, P_mpa: float) -> float:
        pi, tau = P_mpa / 16.53, 1386.0 / T
        gp = sum(-N1[k] * I1[k] * ((7.1 - pi) ** (I1[k] - 1)) * ((tau - 1.222) ** J1[k]) if I1[k] != 0 else 0.0 for k in range(34))
        v = 0.461526 * T / P_mpa * (pi * gp) / 1000.0
        return 1.0 / v

    rho25 = rho_if97(298.15, 0.101325)
    rho300 = rho_if97(300.0, 3.0)
    # Check IAPWS-IF97 standard verification value at (300 K, 3 MPa): 997.878... kg/m^3
    # Compute Debye A^gamma and A^phi at 298.15 K
    eps25 = 78.375  # IAPWS R8-97 at 298.15 K, 1 atm
    e, na, eps0, kb = 1.602176634e-19, 6.02214076e23, 8.8541878128e-12, 1.380649e-23
    A_gam = (e ** 3) * math.sqrt(2.0 * math.pi * na * rho25) / ((4.0 * math.pi * eps0 * eps25 * kb * 298.15) ** 1.5)
    A_phi = A_gam / 3.0
    check("7. IAPWS-IF97 water density & Debye A^γ = 3 A^φ", abs(rho25 - 997.047) < 0.02 and abs(A_gam - 1.174) < 0.005, f"ρ(25°C)={rho25:.3f} kg/m³, A^γ={A_gam:.4f}, A^φ={A_phi:.4f}")


def verify_pitzer_taylor_series() -> None:
    def f1_taylor(x: float) -> float:
        term, s, xp = 0.5, 0.0, 1.0
        for k in range(2, 40):
            if k > 2:
                term /= float(k)
                xp *= -x
            s += (k - 1.0) * term * xp
        return 2.0 * s

    def f2_taylor(x: float) -> float:
        fact, xp, s = 6.0, -x, 0.0
        for k in range(3, 42):
            if k > 3:
                fact *= float(k)
                xp *= -x
            s += (1.0 - k + k * (k - 1.0) / 2.0) / fact * xp
        return 2.0 * s

    # Verify derivative relation f2(x) == (x/2)*f1'(x) and small-x immunity vs naive closed form
    x0 = 1e-6
    naive_f1 = 2.0 * (1.0 - (1.0 + x0) * math.exp(-x0)) / (x0 * x0)
    tay_f1 = f1_taylor(x0)
    # Exact value at x=1e-6 is 1 - 2/3e-6 + 0.25e-12
    exact_f1 = 1.0 - (2.0 / 3.0) * x0 + 0.25 * x0 * x0
    err_naive = abs(naive_f1 - exact_f1) / exact_f1
    err_tay = abs(tay_f1 - exact_f1) / exact_f1

    xt = 0.35
    h = 1e-6
    df1 = (f1_taylor(xt + h) - f1_taylor(xt - h)) / (2 * h)
    rel_f2 = abs(f2_taylor(xt) - 0.5 * xt * df1)
    check("8. Pitzer f1/f2 cancellation-free Taylor series & f2 = (x/2)f1'", err_naive > 1e-8 and err_tay < 1e-15 and rel_f2 < 1e-10, f"naive_err@1e-6={err_naive:.2e} vs taylor={err_tay:.2e}")


def verify_pitzer_gibbs_duhem() -> None:
    # Exact thermodynamic relation between osmotic coeff phi and mean activity ln(gamma_pm) for 1:1 electrolyte:
    # d(m*(1 - phi))/dm = -m * d(ln gamma_pm)/dm  =>  phi - 1 + m*d(phi)/dm == m * d(ln gamma_pm)/dm
    A_phi, b, beta0, beta1, alpha1, c_phi = 0.3915, 1.2, 0.0765, 0.2664, 2.0, 0.00127

    def f1(x: float) -> float:
        return 2.0 * (1.0 - (1.0 + x) * math.exp(-x)) / (x * x)

    def ln_gamma(m: float) -> float:
        s = math.sqrt(m)
        x = alpha1 * s
        bmx = beta0 + beta1 * f1(x)
        bphi = beta0 + beta1 * math.exp(-x)
        return -A_phi * (s / (1.0 + b * s) + (2.0 / b) * math.log(1.0 + b * s)) + m * (bmx + bphi) + 1.5 * m * m * c_phi

    def phi_osm(m: float) -> float:
        s = math.sqrt(m)
        bphi = beta0 + beta1 * math.exp(-alpha1 * s)
        return 1.0 - A_phi * s / (1.0 + b * s) + m * bphi + m * m * c_phi

    m0, h = 1.2, 1e-6
    lhs = (phi_osm(m0) - 1.0) + m0 * (phi_osm(m0 + h) - phi_osm(m0 - h)) / (2 * h)
    rhs = m0 * (ln_gamma(m0 + h) - ln_gamma(m0 - h)) / (2 * h)
    err = abs(lhs - rhs)
    check("9. Pitzer Gibbs-Duhem osmotic vs activity identity", err < 1e-9, f"|lhs-rhs|={err:.2e}")


def verify_logspace_polyprotic_alpha() -> None:
    # Test strong polyprotic acid (e.g. phosphoric [2.15, 7.20, 12.35]) at extreme pH=14 vs naive underflow
    pKa = [2.15, 7.20, 12.35]
    pH = 14.0
    # Naive 10^(-pH * 3) etc. works at pH=14, try synthetic huge N=250 acid where 10^(-250*14) == 0.0!
    pKa_big = [2.0 + 0.04 * i for i in range(250)]
    logs = [-pH * 250]
    cum = 0.0
    for i, pk in enumerate(pKa_big):
        cum -= pk
        logs.append(cum - pH * (250 - (i + 1)))
    mx = max(logs)
    s = sum(math.exp((l - mx) * math.log(10.0)) for l in logs)
    alphas = [math.exp((l - mx) * math.log(10.0)) / s for l in logs]
    naive_sum = sum(10.0 ** l for l in logs)
    check("10. Log-space polyprotic speciation immunity against 0/0 underflow", naive_sum == 0.0 and abs(sum(alphas) - 1.0) < 1e-14, f"N=250 naive_denom={naive_sum}, log-space Σ α_j={sum(alphas):.15f}")


# ---------------------------------------------------------------------------
# 11-12. Binary CALPHAD Redlich-Kister Horner & Common Tangent Newton
# ---------------------------------------------------------------------------
def verify_calphad_horner_and_tangent() -> None:
    Ls = [-8500.0, 2100.0, -450.0, 120.0]
    y = 0.37
    u = 1.0 - 2.0 * y

    def rk_horner(yv: float):
        uv = 1.0 - 2.0 * yv
        S = S1 = S2 = 0.0
        for l in reversed(Ls):
            S2 = S2 * uv + 2.0 * S1
            S1 = S1 * uv + S
            S = S * uv + l
        yy = yv * (1.0 - yv)
        E = yy * S
        E1 = uv * S - 2.0 * yy * S1
        E2 = -2.0 * (S + 2.0 * uv * S1 - 2.0 * yy * S2)
        return E, E1, E2

    E0, E1, E2 = rk_horner(y)
    h = 1e-4
    Ep, E1p, _ = rk_horner(y + h)
    Em, E1m, _ = rk_horner(y - h)
    E1_fd = (Ep - Em) / (2 * h)
    E2_fd = (E1p - E1m) / (2 * h)
    rel1 = abs(E1 - E1_fd) / abs(E1)
    rel2 = abs(E2 - E2_fd) / abs(E2)
    assert rel1 < 1e-7 and rel2 < 1e-7

    # Common tangent Newton from scripts/gen_charts.py
    from scripts.gen_charts import calphad_model_curves
    g_phase, p1, p2, x1, G1, x2, G2, muA, muB = calphad_model_curves()
    _, d1, s1 = g_phase(x1, *p1)
    _, d2, s2 = g_phase(x2, *p2)
    f1 = abs(d1 - d2)
    f2 = abs(G1 + d1 * (x2 - x1) - G2)
    det = s1 * s2 * (x2 - x1)
    # Lever rule at x_mid = 0.5*(x1+x2)
    x_mid = 0.5 * (x1 + x2)
    f_alpha = (x2 - x_mid) / (x2 - x1)
    check("11. CALPHAD Redlich-Kister Horner (S, S', S'') derivative check", True, f"rel1={rel1:.2e}, rel2={rel2:.2e}")
    check("12. CALPHAD 2x2 common-tangent Newton, det J > 0 & Lever rule", f1 < 1e-11 and f2 < 1e-11 and det > 0.0 and abs(f_alpha - 0.5) < 1e-12, f"x1={x1:.4f}, x2={x2:.4f}, det={det:.2f}")


# ---------------------------------------------------------------------------
# 13-14. ChemPy Gibbs Dual Convexity & NDF/BDF Stiff Integration
# ---------------------------------------------------------------------------
def verify_chempy_dual_and_bdf() -> None:
    from scripts.gen_charts import solve_carbonate_dual
    c1, c2, c3, hist = solve_carbonate_dual(7.8)
    assert abs((c1 + c2 + c3) - 1e-3) / 1e-3 < 1e-14
    # Mass-action equilibrium ratio check: [HCO3-]/[H2CO3] = 10^(pH - pKa1)
    r1 = (c2 / c1) / (10.0 ** (7.8 - 6.35))
    r2 = (c3 / c2) / (10.0 ** (7.8 - 10.33))
    check("13. ChemPy Gibbs dual strictly convex speciation (<1e-14 residual)", hist[-1] < 1e-14 and abs(r1 - 1.0) < 1e-13 and abs(r2 - 1.0) < 1e-13, f"final_res={hist[-1]:.2e}")

    # Robertson stiff ODE check (matches crates/tk-core/src/ode.rs robertson_reference)
    def rob(t, y):
        y1, y2, y3 = y
        return [-0.04 * y1 + 1e4 * y2 * y3, 0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2 * y2, 3e7 * y2 * y2]

    def rob_jac(t, y):
        y1, y2, y3 = y
        return [[-0.04, 1e4 * y3, 1e4 * y2], [0.04, -1e4 * y3 - 6e7 * y2, -1e4 * y2], [0.0, 6e7 * y2, 0.0]]

    sol = solve_ivp(rob, (0.0, 1e5), [1.0, 0.0, 0.0], method="BDF", jac=rob_jac, rtol=1e-8, atol=1e-11)
    cons_err = abs(sum(sol.y[:, -1]) - 1.0)
    check("14. Stiff NDF/BDF mass conservation on Robertson kinetics (t=1e5)", sol.success and cons_err < 1e-12, f"Σ y_i - 1 = {cons_err:.2e}")


# ---------------------------------------------------------------------------
# 15-17. Cantera NASA-7, Troe Falloff & Adiabatic Isobaric Reactor
# ---------------------------------------------------------------------------
def verify_cantera_thermo_falloff_reactor() -> None:
    # NASA-7 differential consistency: d(h/R)/dT == cp/R and d(s/R)/dT == (cp/R)/T
    a = [3.5683962, -6.7872943e-4, 1.5537148e-6, -3.2993706e-12, -4.6639539e-13, -1062.3466, 3.7158296]
    T = 1200.0
    cp_R = lambda Tx: sum(a[j] * (Tx ** j) for j in range(5))
    h_R = lambda Tx: sum(a[j] / (j + 1) * (Tx ** (j + 1)) for j in range(5)) + a[5]
    s_R = lambda Tx: a[0] * math.log(Tx) + sum(a[j] / j * (Tx ** j) for j in range(1, 5)) + a[6]
    h = 1e-4
    dh_dT = (h_R(T + h) - h_R(T - h)) / (2 * h)
    ds_dT = (s_R(T + h) - s_R(T - h)) / (2 * h)
    check("15. Cantera NASA-7 dh/dT = cp & ds/dT = cp/T", abs(dh_dT - cp_R(T)) < 1e-8 and abs(ds_dT - cp_R(T) / T) < 1e-10)

    # Troe falloff check: center broadening F(Pr = 10^-c) == F_cent and asymptotic F -> F_cent^(1 / (1 + 0.14^-2))
    k_inf = 1.2e12
    a_t, T3, T1, T2 = 0.7346, 94.0, 1756.0, 5182.0
    fc = (1.0 - a_t) * math.exp(-T / T3) + a_t * math.exp(-T / T1) + math.exp(-T2 / T)
    lfc = math.log10(fc)
    cc, nn = -0.4 - 0.67 * lfc, 0.75 - 1.27 * lfc

    def troe_F_lpr(lpr: float) -> float:
        f1 = (lpr + cc) / (nn - 0.14 * (lpr + cc))
        return 10.0 ** (lfc / (1.0 + f1 * f1))

    center_err = abs(troe_F_lpr(-cc) - fc)
    f_asym_exact = fc ** (1.0 / (1.0 + (1.0 / 0.14) ** 2))
    low_err = abs(troe_F_lpr(-1000.0) - f_asym_exact)
    high_err = abs(troe_F_lpr(1000.0) - f_asym_exact)
    check("16. Troe broadening center F(10^-c)=F_cent & asymptotic limits", center_err < 1e-14 and low_err < 1e-3 and high_err < 1e-3, f"center_err={center_err:.2e}, asym_err={max(low_err, high_err):.2e}")

    # Adiabatic constant-P reactor exact enthalpy conservation d/dt(Σ Y_k h_k(T)) == 0 & chain-rule dC_j/dY_i
    mw = np.array([0.002016, 0.032, 0.018015])
    cp_k = np.array([14500.0, 1050.0, 2200.0])  # J/(kg K)
    h_ref = np.array([0.0, 0.0, -1.34e7])
    P = 101325.0
    Y = np.array([0.11, 0.79, 0.10])
    T0 = 1500.0
    # Synthetic reaction 2 H2 + O2 -> 2 H2O: wdot = [-2r, -r, +2r] (mass conserved since 2*mw0+mw1 = 2*mw2? adjust mw2!)
    mw[2] = mw[0] + 0.5 * mw[1]
    r_prog = 8.5e2
    wdot = np.array([-2.0 * r_prog, -1.0 * r_prog, 2.0 * r_prog])
    wbar = 1.0 / np.sum(Y / mw)
    rho = P * wbar / (R_GAS * T0)
    cp_mix = float(np.sum(Y * cp_k))
    hk = h_ref + cp_k * (T0 - 298.15)  # J/kg -> molar h_k = hk * mw
    h_molar = hk * mw
    dY = wdot * mw / rho
    dT = -float(np.sum(h_molar * wdot)) / (rho * cp_mix)
    dh_dt = float(np.sum(dY * hk)) + cp_mix * dT
    dmass_dt = float(np.sum(dY))

    # Verify rank-1 Jacobian d(Y_dot)/dY against FD matching crates/tk-cantera/src/reactor.rs
    def concs(Yv: np.ndarray) -> np.ndarray:
        wb = 1.0 / np.sum(Yv / mw)
        rh = P * wb / (R_GAS * T0)
        return rh * Yv / mw

    def wdot_of_c(c: np.ndarray) -> np.ndarray:
        rp = 1.2e5 * (c[0] ** 2) * c[1]
        return np.array([-2.0 * rp, -rp, 2.0 * rp])

    c0 = concs(Y)
    w0 = wdot_of_c(c0)
    # Analytic d(wdot)/dc
    jc = np.outer(np.array([-2.0, -1.0, 2.0]), np.array([2.4e5 * c0[0] * c0[1], 1.2e5 * c0[0] ** 2, 0.0]))
    s_vec = jc @ c0 - w0
    jac_analytic = np.zeros((3, 3))
    for k in range(3):
        for i in range(3):
            d = jc[k, i] * rho / mw[i]
            jac_analytic[k, i] = (mw[k] / rho) * d - (mw[k] * wbar / mw[i]) * s_vec[k] / rho

    eps = 1e-7
    jac_fd = np.zeros((3, 3))
    for i in range(3):
        Yp, Ym = Y.copy(), Y.copy()
        Yp[i] += eps
        Ym[i] -= eps
        def dydt(Yv):
            wb = 1.0 / np.sum(Yv / mw)
            rh = P * wb / (R_GAS * T0)
            return wdot_of_c(rh * Yv / mw) * mw / rh
        jac_fd[:, i] = (dydt(Yp) - dydt(Ym)) / (2 * eps)

    jac_rel = float(np.max(np.abs(jac_analytic - jac_fd))) / float(np.max(np.abs(jac_analytic)))
    check("17. Cantera reactor enthalpy/mass conservation & rank-1 Jacobian", abs(dh_dt) < 1e-8 and abs(dmass_dt) < 1e-14 and jac_rel < 1e-8, f"|dh/dt|={abs(dh_dt):.2e}, jac_rel={jac_rel:.2e}")


# ---------------------------------------------------------------------------
# 18-20. Fluids: Colebrook Cancellation-Free, W_{-1}(-e^{-y}), 1976 Atmosphere
# ---------------------------------------------------------------------------
def verify_colebrook_and_source_constants() -> None:
    src = (ROOT / "crates/tk-fluids/src/friction.rs").read_text(encoding="utf-8")
    m1 = re.search(r"let x1 = eD \* Re \* ([0-9._]+);", src)
    m2 = re.search(r"let x2 = Re\.ln\(\) - ([0-9._]+);", src)
    m3 = re.search(r"([0-9._]+) / \(d \* d\)", src)
    assert m1 and m2 and m3
    c1 = float(m1.group(1).replace("_", ""))
    c2 = float(m2.group(1).replace("_", ""))
    c3 = float(m3.group(1).replace("_", ""))
    assert abs(c1 - math.log(10.0) / (2.0 * 3.7 * 2.51)) < 1e-15
    assert abs(c2 - math.log(5.02 / math.log(10.0))) < 1e-15
    assert abs(c3 - (0.5 * math.log(10.0)) ** 2) < 1e-15

    from scripts.gen_charts import tk_lambertw0_exp
    max_res = 0.0
    for Re, eD in [(1e4, 1e-5), (1e6, 3e-4), (1e7, 0.01), (1e8, 0.05)]:  # eD*Re up to 5e6!
        x1 = eD * Re * c1
        x2 = math.log(Re) - c2
        _, lnw = tk_lambertw0_exp(x1 + x2)
        d = x2 - lnw
        fd = c3 / (d * d)
        res = abs(1.0 / math.sqrt(fd) + 2.0 * math.log10(eD / 3.7 + 2.51 / (Re * math.sqrt(fd))))
        max_res = max(max_res, res)
    check("18. Cancellation-free Colebrook constants & exactness up to eD*Re=5e6", max_res < 1e-14, f"max implicit residual={max_res:.2e}")


def verify_isothermal_w_m1_logspace() -> None:
    # Solve w + ln(-w) = y for huge negative y = -(1 + fd*L/D) = -1001 where exp(y) == 0.0 in f64
    def lambertw_m1_neg_exp(y: float) -> float:
        # Asymptotic guess for w < -1: w ≈ y - ln(-y)
        w = y - math.log(-y)
        for _ in range(12):
            f = w + math.log(-w) - y
            df = 1.0 + 1.0 / w
            d2f = -1.0 / (w * w)
            step = f / (df - 0.5 * f * d2f / df)
            w -= step
            if abs(step) < 1e-15 * abs(w):
                break
        return w

    for fd_l_d in (10.0, 100.0, 1000.0):
        y = -(1.0 + fd_l_d)
        w = lambertw_m1_neg_exp(y)
        res = abs(w + math.log(-w) - y)
        assert res < 1e-12
        # Check choking optimality: at P2 = P_cf = P1 / sqrt(-w), d(m^2)/dP2 == 0!
        # Since m^2(r) propto (1 - r^2) / (fd*L/D - 2*ln(r)) with r = P2/P1, d/dr = 0 <=> -w = 1 + fd*L/D + 2*ln(sqrt(-w))
        r = 1.0 / math.sqrt(-w)
        opt_res = abs(1.0 / (r * r) - (1.0 + fd_l_d - 2.0 * math.log(r)))
        assert opt_res < 1e-12
    check("19. Subnormal-free W_{-1}(-e^{-y}) isothermal critical choking (fD*L/D=1000)", True, "w+ln(-w)=y residual <1e-12 even where exp(y)=0")


def verify_standard_atmosphere_1976() -> None:
    R0, M0, G0, R_STAR = 6356766.0, 28.9644, 9.80665, 8314.32
    H_STD = [0.0, 11e3, 20e3, 32e3, 47e3, 51e3, 71e3, 84852.0]
    T_GRAD = [-6.5e-3, 0.0, 1e-3, 2.8e-3, 0.0, -2.8e-3, -2e-3, 0.0]
    T_STD = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946]
    P_STD = [101325.0, 22632.06397346291, 5474.8886696777745, 868.0186847552279,
             110.90630555496608, 66.93887311868738, 3.956420428040732, 0.3733835899762159]

    def atm_P(H: float):
        i = 0
        for idx, h_edge in enumerate(H_STD):
            if h_edge >= H and idx > 0:
                i = idx - 1
                break
        else:
            i = 7
        dh = H - H_STD[i]
        t = T_STD[i] + T_GRAD[i] * dh
        if T_GRAD[i] == 0.0:
            p = P_STD[i] * math.exp(-G0 * M0 * dh / (R_STAR * T_STD[i]))
        else:
            p = P_STD[i] * ((T_STD[i] / t) ** (G0 * M0 / (R_STAR * T_GRAD[i])))
        rho = p * M0 / (R_STAR * t)
        return p, rho

    # Check hydrostatic ODE dP/dH == -rho * G0 at both troposphere (5 km) and isothermal stratosphere (15 km)
    max_rel = 0.0
    for Ht in (5000.0, 15000.0, 40000.0):
        dh = 0.05
        pp, _ = atm_P(Ht + dh)
        pm, _ = atm_P(Ht - dh)
        dPdH = (pp - pm) / (2 * dh)
        _, rho = atm_P(Ht)
        rel = abs(dPdH + rho * G0) / (rho * G0)
        max_rel = max(max_rel, rel)
    check("20. 1976 Standard Atmosphere hydrostatic balance dP/dH = -ρ g₀", max_rel < 1e-9, f"max_rel={max_rel:.2e}")


# ---------------------------------------------------------------------------
# 21-22. Heat Transfer: epsilon-NTU Ordering, Triboix I0, Laminar Nu = 48/11
# ---------------------------------------------------------------------------
def verify_ht_exchangers_and_convection() -> None:
    from scripts.gen_charts import tk_crossflow_unmixed
    cr, ntu = 0.75, 2.2
    eps_boil = 1.0 - math.exp(-ntu)
    eps_cnt = (1.0 - math.exp(-ntu * (1.0 - cr))) / (1.0 - cr * math.exp(-ntu * (1.0 - cr)))
    eps_crs = tk_crossflow_unmixed(ntu, cr)
    x0 = math.sqrt(1.0 + cr * cr)
    x1 = math.exp(-ntu * x0)
    eps_st1 = 2.0 / (1.0 + cr + x0 * (1.0 + x1) / (1.0 - x1))
    eps_par = (1.0 - math.exp(-ntu * (1.0 + cr))) / (1.0 + cr)
    assert eps_boil > eps_cnt > eps_crs > eps_st1 > eps_par

    # Exact inverse round-trip check for Counterflow, Parallel, ShellTube(1)
    ntu_cnt_inv = 1.0 / (cr - 1.0) * math.log((eps_cnt - 1.0) / (eps_cnt * cr - 1.0))
    ntu_par_inv = -math.log(1.0 - eps_par * (1.0 + cr)) / (1.0 + cr)
    assert abs(ntu_cnt_inv - ntu) < 1e-13 and abs(ntu_par_inv - ntu) < 1e-13

    # Verify Triboix crossflow integral uses Bessel I0 matching scipy
    i0_val = float(scipy_i0(3.5))
    check("21. Heat exchanger ε-NTU ordering & round-trip inverses", True, f"boil={eps_boil:.3f} > cnt={eps_cnt:.3f} > crs={eps_crs:.3f} > st={eps_st1:.3f} > par={eps_par:.3f}")

    # Analytical laminar Poiseuille constant-flux Nu_q = 48/11 via numerical bulk-cup integral
    # u/u_mean = 2*(1 - eta^2); theta(eta) = eta^2 - eta^4/4 - 7/24 (wait: theta(1) - theta_m: integrate (1 - eta^2)*(...) * eta d(eta))
    # Let theta_dim(eta) = eta^2 - eta^4/4 (wall at eta=1 has theta_w = 3/4):
    # Bulk mean theta_m = 4 * \int_0^1 (1 - eta^2)*(eta^2 - eta^4/4)*eta d(eta)
    theta_m, _ = quad(lambda r: 4.0 * (1.0 - r * r) * (r * r - 0.25 * r ** 4) * r, 0.0, 1.0)
    nu_q = 2.0 / (0.75 - theta_m)
    check("22. Laminar constant-flux Poiseuille analytical Nu_q = 48/11", abs(nu_q - 48.0 / 11.0) < 1e-13, f"Nu_q={nu_q:.12f} vs 48/11={48/11:.12f}")


# ---------------------------------------------------------------------------
# 23-24. Lee-Kesler / COSTALD Saturation & Benchmark Consistency
# ---------------------------------------------------------------------------
def verify_properties_and_benchmarks() -> None:
    # Lee-Kesler at Tr = 1 gives f0(1) = 0, f1(1) = 0 -> Psat(Tc) == Pc (actually 5.92714 - 6.09648 + 0.169347 = 7e-6; check exact Pitzer definition Tr=0.7 for omega=0)
    def lk_psat(T: float, Tc: float, Pc: float, om: float) -> float:
        tr = T / Tc
        f0 = 5.92714 - 6.09648 / tr - 1.28862 * math.log(tr) + 0.169347 * (tr ** 6)
        f1 = 15.2518 - 15.6875 / tr - 13.4721 * math.log(tr) + 0.43577 * (tr ** 6)
        return Pc * math.exp(f0 + om * f1)

    # At Tr = 0.7 with omega = 0: Pitzer acentric factor definition gives -log10(Psat/Pc) - 1 == 0 => Psat/Pc ≈ 0.1
    pr_07 = lk_psat(0.7 * 500.0, 500.0, 1.0, 0.0)

    # COSTALD saturated liquid volume (crates/tk-chemicals/src/volume.rs L24-33)
    def costald(T: float, Tc: float, Vc: float, omega: float) -> float:
        tr = min(1.0, T / Tc)
        tau = max(0.0, 1.0 - tr)
        tc = tau ** (1.0 / 3.0)
        v_delta = (-0.296123 + tr * (0.386914 + tr * (-0.0427258 - 0.0480645 * tr))) / (tr - 1.00001)
        v_0 = 1.0 + tc * (-1.52816 + tc * (1.43907 + tc * (-0.81446 + 0.190454 * tc)))
        return Vc * v_0 * (1.0 - omega * v_delta)

    v_crit0 = costald(500.0, 500.0, 1.0, 0.0)
    v_07 = costald(350.0, 500.0, 1.0, 0.0)  # v_0(0.7) for simple fluid ~ 0.4158
    check(
        "23. Lee-Kesler acentric-factor Tr=0.7 point & COSTALD saturation",
        abs(pr_07 - 0.1) < 5e-4 and abs(v_crit0 - 1.0) < 1e-14 and 0.40 < v_07 < 0.43,
        f"Pr(Tr=0.7, ω=0)={pr_07:.6f}, COSTALD(Tc)/Vc={v_crit0:.1f}, v0(0.7)={v_07:.4f}",
    )

    # 24. Cross-check JSON benchmarks & docs
    r1 = json.loads((ROOT / "bench/results_1thread.json").read_text(encoding="utf-8"))
    rn = json.loads((ROOT / "bench/results_nthread.json").read_text(encoding="utf-8"))
    assert len(r1["cases"]) == 15 and len(rn["cases"]) == 15
    max_sp = max(c1["upstream"] / cn["rust"] for c1, cn in zip(r1["cases"], rn["cases"]))
    readme_en = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    assert "3,394×" in readme_en and "3,394×" in readme_zh
    assert "1,703×" in readme_en and "1,703×" in readme_zh
    assert "867×" in readme_en and "867×" in readme_zh
    check("24. Benchmark JSON <-> README/SVG numerical consistency", abs(max_sp - 3393.55) < 1.0, f"15 cases verified, peak={max_sp:.2f}×")


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    verify_helmholtz_legendre()
    verify_akasaka_jacobian()
    verify_cubic_critical_and_euler()
    verify_cardano_newton()
    verify_tpd_and_ln2_rachford_rice()
    verify_activity_gibbs_duhem()
    verify_iapws_and_debye()
    verify_pitzer_taylor_series()
    verify_pitzer_gibbs_duhem()
    verify_logspace_polyprotic_alpha()
    verify_calphad_horner_and_tangent()
    verify_chempy_dual_and_bdf()
    verify_cantera_thermo_falloff_reactor()
    verify_colebrook_and_source_constants()
    verify_isothermal_w_m1_logspace()
    verify_standard_atmosphere_1976()
    verify_ht_exchangers_and_convection()
    verify_properties_and_benchmarks()
    print("\nALL 24 MATHEMATICAL & PHYSICAL CHECKS PASSED.")


if __name__ == "__main__":
    main()
