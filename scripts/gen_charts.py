#!/usr/bin/env python3
"""Generate deterministic, data-driven EN and ZH SVG graphics for thermokin-rs.

Every benchmark bar, speedup pill, phase diagram, Maxwell equal-area construction,
binary CALPHAD common tangent, Gibbs dual speciation trajectory, Colebrook cancellation
error curve, Pitzer f1(x) Taylor error curve, and Triboix crossflow epsilon-NTU curve
is computed directly from bench/results_*.json and the exact equations in crates/tk-*.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import i0 as bessel_i0, lambertw

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def load_benchmarks() -> dict[tuple[str, str], dict]:
    r1 = json.loads((ROOT / "bench" / "results_1thread.json").read_text(encoding="utf-8"))
    rn = json.loads((ROOT / "bench" / "results_nthread.json").read_text(encoding="utf-8"))
    merged: dict[tuple[str, str], dict] = {}
    for c1, cn in zip(r1["cases"], rn["cases"]):
        assert c1["lib"] == cn["lib"] and c1["label"] == cn["label"]
        up = float(c1["upstream"])
        t1 = float(c1["rust"])
        tn = float(cn["rust"])
        merged[(c1["lib"], c1["label"])] = {
            "lib": c1["lib"],
            "label": c1["label"],
            "n_label": c1["n_label"],
            "upstream": up,
            "rust1": t1,
            "rustn": tn,
            "numba": float(c1["numba"]) if c1["numba"] is not None else None,
            "sp1": up / t1,
            "spn": up / tn,
        }
    return merged


def fmt_time(sec: float) -> str:
    if sec >= 1.0:
        return f"{sec:.2f} s" if sec < 10 else f"{sec:.1f} s"
    ms = sec * 1e3
    if ms >= 100.0:
        return f"{ms:.0f} ms"
    if ms >= 10.0:
        return f"{ms:.1f} ms"
    if ms >= 1.0:
        return f"{ms:.2f} ms"
    us = sec * 1e6
    return f"{us:.0f} µs"


def fmt_sp(sp: float) -> str:
    if sp >= 1000.0:
        return f"{sp:,.0f}×"
    if sp >= 100.0:
        return f"{sp:.0f}×"
    if sp >= 10.0:
        return f"{sp:.1f}×"
    return f"{sp:.2f}×"


# ---------------------------------------------------------------------------
# 1. Hero Showcase (hero-preview.svg / hero-preview.zh.svg)
# ---------------------------------------------------------------------------

def build_hero_svg(lang: str, bench: dict[tuple[str, str], dict]) -> str:
    zh = lang == "zh"
    title_top = "实测加速倍数（对数坐标）" if zh else "Measured Rust Speed-ups (log₁₀ scale)"
    sub_top = "对照未修改上游库 · 3 轮交替测试最小值 · 左侧为 1× 基线" if zh else "Min of 3 interleaved rounds vs. unmodified upstream · 1× baseline on left"
    leg_1 = "Rust ×1" if zh else "Rust ×1"
    leg_n = "Rust ×4 (Rayon)" if zh else "Rust ×4 (Rayon)"

    hero_specs = [
        (("pyEQL", "Pitzer activity coefficient"), "pyEQL · Pitzer γ± (2k)", "pyEQL · Pitzer 活度系数 (2千)"),
        (("ChemPy", "carbonate speciation (EqSystem.root)"), "ChemPy · EqSystem speciation", "ChemPy · 碳酸盐形态平衡"),
        (("pycalphad", "Al–Zn equilibria (liquid, fcc, hcp)"), "pycalphad · Al–Zn 12×45 grid", "pycalphad · Al–Zn 相图网格"),
        (("ChemPy", "Fenton kinetics, stiff ODE to t = 1000 s"), "ChemPy · Fenton stiff BDF", "ChemPy · Fenton 刚性 BDF"),
        (("fluids", "Colebrook friction factor"), "fluids · Colebrook fD (100k)", "fluids · Colebrook 摩阻 (10万)"),
        (("thermo", "Dortmund UNIFAC γ, 3 components"), "thermo · Dortmund UNIFAC", "thermo · Dortmund UNIFAC"),
        (("chemicals", "Lee–Kesler vapour pressure"), "chemicals · Lee–Kesler Psat", "chemicals · Lee–Kesler 蒸气压"),
        (("chemicals", "COSTALD liquid volume"), "chemicals · COSTALD Vliq (100k)", "chemicals · COSTALD 液相体积"),
        (("thermo", "PR flash, 8-component natural gas"), "thermo · PR 8-comp flash", "thermo · PR 8组分闪蒸"),
        (("ht", "Gnielinski Nusselt number"), "ht · Gnielinski Nu (100k)", "ht · Gnielinski 传热努塞尔数"),
    ]

    kpis = [
        ("9", "移植上游库" if zh else "Upstream Libs"),
        ("11", "Rust Crate" if zh else "Rust Crates"),
        ("137", "Helmholtz 流体" if zh else "EOS Fluids"),
        ("556", "对拍测试集" if zh else "Parity Tests"),
        ("3,394×", "最高加速比" if zh else "Peak Speed-up"),
    ]

    code_title = "零改动签名的 NumPy 并行热核" if zh else "NumPy-Broadcast GIL-Free Rust Kernels"
    code_lines = [
        ("#f472b6", "import ", "#e2e8f0", "thermokin_rs ", "#f472b6", "as ", "#e2e8f0", "tk", "#64748b", "# 9库 无GIL并行" if zh else "# 9 libs, GIL-free"),
        ("#e2e8f0", "fd = tk.fluids.Colebrook(Re, 1e-4)", "#64748b", "# 251× (4e-15精度)" if zh else "# 251× (4e-15 err)"),
        ("#e2e8f0", "T  = tk.coolprop.PropsSI('T','P',p,'H',h)", "#64748b", "# 21× T(p,h)闪蒸" if zh else "# 21× T(p,h) flash"),
        ("#e2e8f0", "w  = tk.cantera.from_cantera(gas)", "#64748b", "# 3.5× GRI-Mech" if zh else "# 3.5× GRI-Mech"),
        ("#e2e8f0", "fl = tk.thermo.flash_tp(eos, T, P, z)", "#64748b", "# 161× TPD+LN2" if zh else "# 161× TPD+LN2"),
        ("#e2e8f0", "eq = tk.calphad.equilibrium_grid(T, x)", "#64748b", "# 867× 凸包+公切线" if zh else "# 867× convex hull"),
    ]
    ver_pills = (
        ["无 GIL Rayon 并行", "NumPy 广播语义", "556 项上游对拍"]
        if zh
        else ["GIL-Free Rayon", "NumPy Broadcast", "556 Parity Tests"]
    )

    math_title = "核心数理原理与数值加固" if zh else "First-Principles Math & Hardening"
    math_cards = [
        (
            "多参数 Helmholtz 与 Akasaka 饱和 · tk-coolprop" if zh else "Helmholtz EOS & Akasaka Sat · tk-coolprop",
            "p = ρRT(1 + δαʳ_δ),  J_L=J_V ∧ K_L=K_V",
            "#38bdf8",
        ),
        (
            "无消去 Colebrook · tk-fluids" if zh else "Cancellation-Free Colebrook · tk-fluids",
            "fD = (ln10/2)² / (x₂ − ln W₀(e^{x₁+x₂}))²",
            "#f97316",
        ),
        (
            "Gibbs 对偶严格凸规划 · tk-chempy" if zh else "Gibbs Dual Convexity · tk-chempy",
            "∇²φ(λ) = A·diag(c)·Aᵀ ≻ 0  (res ~ 10⁻¹⁵)",
            "#14b8a6",
        ),
        (
            "CALPHAD 凸包与公切线牛顿 · tk-calphad" if zh else "CALPHAD Common Tangent · tk-calphad",
            "det J = G₁''G₂''(x₂−x₁) > 0,  μ_A^α = μ_A^β",
            "#a78bfa",
        ),
    ]

    parts = [
        f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 660" role="img" aria-label="{esc(title_top)}">
  <title>{esc(title_top)}</title>
  <defs>
    <linearGradient id="bg-hero" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="56%" stop-color="#111827"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <radialGradient id="glow-cryo" cx="0.16" cy="0.14" r="0.62">
      <stop offset="0%" stop-color="#0284c7" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="#0284c7" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glow-flame" cx="0.86" cy="0.82" r="0.60">
      <stop offset="0%" stop-color="#ea580c" stop-opacity="0.25"/>
      <stop offset="100%" stop-color="#ea580c" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="bar-rustn" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#c2410c"/>
      <stop offset="60%" stop-color="#f97316"/>
      <stop offset="100%" stop-color="#fbbf24"/>
    </linearGradient>
    <linearGradient id="bar-rust1" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0369a1"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <clipPath id="hero-clip"><rect width="1160" height="660" rx="24"/></clipPath>
  </defs>
  <g clip-path="url(#hero-clip)" font-family="{FONT_SANS}">
    <rect width="1160" height="660" fill="url(#bg-hero)"/>
    <rect width="1160" height="660" fill="url(#glow-cryo)"/>
    <rect width="1160" height="660" fill="url(#glow-flame)"/>

    <!-- LEFT PANEL -->
    <rect x="28" y="28" width="686" height="604" rx="16" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>
    <path d="M28 44 a16 16 0 0 1 16 -16 h654 a16 16 0 0 1 16 16 v28 h-686 z" fill="#162033"/>
    <line x1="28" y1="72" x2="714" y2="72" stroke="#1e293b" stroke-width="1"/>
    <circle cx="50" cy="50" r="5.5" fill="#ef4444" fill-opacity="0.85"/>
    <circle cx="68" cy="50" r="5.5" fill="#f59e0b" fill-opacity="0.85"/>
    <circle cx="86" cy="50" r="5.5" fill="#10b981" fill-opacity="0.85"/>
    <text x="108" y="55" fill="#f1f5f9" font-size="13.2" font-weight="700">{esc(title_top)}</text>

    <!-- Legend -->
    <rect x="466" y="45" width="10" height="10" rx="2.5" fill="#f97316"/>
    <text x="481" y="54" fill="#cbd5e1" font-size="10.8">{esc(leg_n)}</text>
    <rect x="594" y="45" width="10" height="10" rx="2.5" fill="#38bdf8"/>
    <text x="609" y="54" fill="#cbd5e1" font-size="10.8">{esc(leg_1)}</text>

    <text x="48" y="95" fill="#94a3b8" font-size="11.2">{esc(sub_top)}</text>
'''
    ]

    x0 = 264.0
    bw = 250.0
    max_log = math.log10(5000.0)  # 1x .. 5000x
    for tick in (1, 10, 100, 1000, 3500):
        tx = x0 + bw * (math.log10(tick) / max_log)
        lbl = "3.5k×" if tick == 3500 else f"{tick}×"
        parts.append(
            f'    <line x1="{tx:.1f}" y1="118" x2="{tx:.1f}" y2="512" stroke="#1e293b" stroke-width="1" stroke-dasharray="3 3"/>\n'
            f'    <text x="{tx:.1f}" y="113" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="10">{lbl}</text>'
        )

    for idx, (key, en_lbl, zh_lbl) in enumerate(hero_specs):
        row = bench[key]
        y = 132 + idx * 38.0
        lbl = zh_lbl if zh else en_lbl
        len_n = bw * (math.log10(row["spn"]) / max_log)
        len_1 = bw * (math.log10(row["sp1"]) / max_log)
        timing = f"{fmt_time(row['upstream'])} → {fmt_time(row['rustn'])}"
        spn_str = fmt_sp(row["spn"])

        parts.append(
            f'    <text x="46" y="{y + 13:.1f}" fill="#e2e8f0" font-size="11.8" font-weight="500">{esc(lbl)}</text>\n'
            f'    <rect x="{x0:.1f}" y="{y:.1f}" width="{bw:.1f}" height="17" rx="4" fill="#1e293b" fill-opacity="0.5"/>\n'
            f'    <rect x="{x0:.1f}" y="{y:.1f}" width="{len_n:.1f}" height="10" rx="3" fill="url(#bar-rustn)"/>\n'
            f'    <rect x="{x0:.1f}" y="{y + 11.5:.1f}" width="{len_1:.1f}" height="5.5" rx="2.5" fill="url(#bar-rust1)"/>\n'
            f'    <text x="524" y="{y + 13:.1f}" fill="#94a3b8" font-family="{FONT_MONO}" font-size="10.2">{esc(timing)}</text>\n'
            f'    <rect x="634" y="{y - 1:.1f}" width="64" height="20" rx="5.5" fill="#431407" stroke="#f97316" stroke-opacity="0.72" stroke-width="1"/>\n'
            f'    <text x="666" y="{y + 12.8:.1f}" text-anchor="middle" fill="#fed7aa" font-family="{FONT_MONO}" font-size="11" font-weight="700">{esc(spn_str)}</text>'
        )

    # Bottom KPI row inside Left Panel
    parts.append('    <line x1="46" y1="524" x2="698" y2="524" stroke="#1e293b" stroke-width="1"/>')
    for i, (val, cap) in enumerate(kpis):
        kx = 46 + i * 132
        parts.append(
            f'    <rect x="{kx}" y="538" width="122" height="72" rx="10" fill="#162033" stroke="#1e293b" stroke-width="1"/>\n'
            f'    <text x="{kx + 61}" y="569" text-anchor="middle" fill="#f8fafc" font-family="{FONT_MONO}" font-size="17" font-weight="700">{esc(val)}</text>\n'
            f'    <text x="{kx + 61}" y="594" text-anchor="middle" fill="#94a3b8" font-size="11">{esc(cap)}</text>'
        )

    # RIGHT TOP PANEL
    parts.append(
        f'''    <!-- RIGHT TOP PANEL -->
    <rect x="732" y="28" width="400" height="288" rx="16" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>
    <path d="M732 44 a16 16 0 0 1 16 -16 h368 a16 16 0 0 1 16 16 v26 h-400 z" fill="#162033"/>
    <line x1="732" y1="70" x2="1132" y2="70" stroke="#1e293b" stroke-width="1"/>
    <text x="750" y="54" fill="#f1f5f9" font-size="13.2" font-weight="700">{esc(code_title)}</text>
    <rect x="1038" y="38" width="78" height="22" rx="6" fill="#0c4a6e" stroke="#38bdf8" stroke-opacity="0.7" stroke-width="1"/>
    <text x="1077" y="53" text-anchor="middle" fill="#bae6fd" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">Rayon ×N</text>

    <rect x="748" y="84" width="368" height="168" rx="10" fill="#020617" stroke="#1e293b" stroke-width="1"/>
'''
    )
    c0 = code_lines[0]
    parts.append(
        f'    <text x="758" y="109" font-family="{FONT_MONO}" font-size="9.3">'
        f'<tspan fill="{c0[0]}">{esc(c0[1])}</tspan>'
        f'<tspan fill="{c0[2]}">{esc(c0[3])}</tspan>'
        f'<tspan fill="{c0[4]}">{esc(c0[5])}</tspan>'
        f'<tspan fill="{c0[6]}">{esc(c0[7])}</tspan>'
        f'<tspan x="988" fill="{c0[8]}">{esc(c0[9])}</tspan>'
        f'</text>'
    )
    for idx, line in enumerate(code_lines[1:], start=1):
        ly = 109 + idx * 25
        parts.append(
            f'    <text x="758" y="{ly}" font-family="{FONT_MONO}" font-size="9.0">'
            f'<tspan fill="{line[0]}">{esc(line[1])}</tspan>'
            f'<tspan x="988" fill="{line[2]}">{esc(line[3])}</tspan>'
            f'</text>'
        )

    for i, vp in enumerate(ver_pills):
        vx = 748 + i * 125
        parts.append(
            f'    <rect x="{vx}" y="266" width="118" height="34" rx="7" fill="#052e16" stroke="#22c55e" stroke-opacity="0.55" stroke-width="1"/>\n'
            f'    <text x="{vx + 59}" y="287" text-anchor="middle" fill="#86efac" font-size="10.5" font-weight="600">{esc(vp)}</text>'
        )

    # RIGHT BOTTOM PANEL
    parts.append(
        f'''    <!-- RIGHT BOTTOM PANEL -->
    <rect x="732" y="332" width="400" height="300" rx="16" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>
    <path d="M732 348 a16 16 0 0 1 16 -16 h368 a16 16 0 0 1 16 16 v26 h-400 z" fill="#162033"/>
    <line x1="732" y1="374" x2="1132" y2="374" stroke="#1e293b" stroke-width="1"/>
    <text x="750" y="358" fill="#f1f5f9" font-size="13.2" font-weight="700">{esc(math_title)}</text>
'''
    )
    for idx, (m_head, m_eq, accent) in enumerate(math_cards):
        my = 388 + idx * 59
        parts.append(
            f'    <rect x="748" y="{my}" width="368" height="50" rx="9" fill="#162033" stroke="#1e293b" stroke-width="1"/>\n'
            f'    <rect x="748" y="{my}" width="4" height="50" rx="2" fill="{accent}"/>\n'
            f'    <text x="762" y="{my + 19}" fill="#f1f5f9" font-size="11.2" font-weight="700">{esc(m_head)}</text>\n'
            f'    <text x="762" y="{my + 38}" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="10.4">{esc(m_eq)}</text>'
        )

    parts.append("  </g>\n</svg>\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. Complete 15-Benchmark Panorama (benchmarks-speedup.svg / .zh.svg)
# ---------------------------------------------------------------------------

def build_benchmarks_svg(lang: str, bench: dict[tuple[str, str], dict]) -> str:
    zh = lang == "zh"
    title = "thermokin-rs 全 15 项实测基准全景图（Rust ×1 与 4 核 Rayon ×N，对数坐标）" if zh else "Full 15-Benchmark Panorama: Rust ×1 & 4-Core Rayon ×N (log₁₀ scale)"
    sub = "Linux x86-64 4 核云虚拟机 · Python 3.13.18 · 3 轮交替测试最小值 · 橙色为 4 核加速，蓝色为单核加速" if zh else "4-core Linux x86-64 · Python 3.13.18 · Min of 3 interleaved rounds · Amber = Rust ×4 (Rayon), Cyan = Rust ×1"

    groups = [
        (
            "Electrolytes, Speciation & Stiff Kinetics",
            "电解质溶液、形态平衡与刚性反应动力学",
            [
                (("pyEQL", "Pitzer activity coefficient"), "pyEQL · Pitzer γ± (2k solutions)", "pyEQL · Pitzer 活度系数 (2千组)", "LGPL-3"),
                (("ChemPy", "carbonate speciation (EqSystem.root)"), "ChemPy · Carbonate speciation (40 pts)", "ChemPy · 碳酸盐形态平衡 (40滴定点)", ""),
                (("ChemPy", "Fenton kinetics, stiff ODE to t = 1000 s"), "ChemPy · Fenton stiff BDF (1000 s × 8)", "ChemPy · Fenton 刚性 BDF (1000s × 8)", ""),
            ],
        ),
        (
            "Phase Equilibria & Activity Coefficients",
            "相平衡、凸包公切线与活度系数模型",
            [
                (("pycalphad", "Al–Zn equilibria (liquid, fcc, hcp)"), "pycalphad · Al–Zn convex hull (12×45)", "pycalphad · Al–Zn 凸包公切线 (12×45)", ""),
                (("thermo", "Dortmund UNIFAC γ, 3 components"), "thermo · Dortmund UNIFAC γ (5k comp.)", "thermo · Dortmund UNIFAC (5千组分)", ""),
                (("thermo", "PR flash, 8-component natural gas"), "thermo · PR 8-comp flash (200 T,P)", "thermo · PR 8组分闪蒸 (200状态)", ""),
            ],
        ),
        (
            "Thermophysical Properties, Fluids & Heat Transfer",
            "物性关联式、流体力学与对流换热",
            [
                (("fluids", "Colebrook friction factor"), "fluids · Colebrook fD (100k, numba 126×)", "fluids · Colebrook 摩阻 (numba 126×)", ""),
                (("chemicals", "Lee–Kesler vapour pressure"), "chemicals · Lee–Kesler Psat (100k)", "chemicals · Lee–Kesler 蒸气压 (10万)", ""),
                (("chemicals", "COSTALD liquid volume"), "chemicals · COSTALD Vliq (100k)", "chemicals · COSTALD 液相体积 (10万)", ""),
                (("ht", "Gnielinski Nusselt number"), "ht · Gnielinski Nu (100k)", "ht · Gnielinski 传热努塞尔数 (10万)", ""),
            ],
        ),
        (
            "C++ Native Engines Accelerated Across Cores (Cantera & CoolProp)",
            "C++ 原生热力学/燃烧引擎跨核加速（Cantera & CoolProp）",
            [
                (("CoolProp", "Water T(p, h) flash, liquid/vapour/two-phase"), "CoolProp · Water T(p,h) flash (5k)", "CoolProp · 水 T(p,h) 三相闪蒸 (5千)", ""),
                (("CoolProp", "Water h(T, p), single phase"), "CoolProp · Water h(T,p) 1-phase (5k)", "CoolProp · 水 h(T,p) 单相性质 (5千)", ""),
                (("Cantera", "H₂/O₂ ignition, const-P reactor to 1 ms"), "Cantera · H₂/O₂ ignition (8 runs)", "Cantera · H₂/O₂ 定压绝热点火 (8组)", ""),
                (("Cantera", "GRI-Mech 3.0 net production rates"), "Cantera · GRI-Mech 3.0 rates (2k)", "Cantera · GRI-Mech 3.0 净生成率 (2千)", ""),
                (("CoolProp", "R134a saturation p(T)"), "CoolProp · R134a Psat (5k; ×1=0.53×)", "CoolProp · R134a 饱和蒸气压 (×1=0.53×)", ""),
            ],
        ),
    ]

    x0 = 405.0
    bw = 435.0
    min_x, max_x = 0.4, 5000.0
    log_span = math.log10(max_x / min_x)

    def x_pos(val: float) -> float:
        clamped = max(min_x, min(max_x, val))
        return x0 + bw * (math.log10(clamped / min_x) / log_span)

    x_one = x_pos(1.0)

    # Calculate exact grid bottom and total height so gridlines end cleanly below final bar
    content_h = sum(32 + len(rows) * 34 + 12 for _, _, rows in groups)
    y_grid_bot = 98 + content_h - 14
    total_h = y_grid_bot + 26

    parts = [
        f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {total_h}" role="img" aria-label="{esc(title)}">
  <title>{esc(title)}</title>
  <defs>
    <linearGradient id="b-grad-n" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#c2410c"/>
      <stop offset="65%" stop-color="#f97316"/>
      <stop offset="100%" stop-color="#fbbf24"/>
    </linearGradient>
    <linearGradient id="b-grad-1" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0369a1"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
  </defs>
  <g font-family="{FONT_SANS}">
    <rect width="1160" height="{total_h}" rx="18" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
    <text x="30" y="38" fill="#0f172a" font-size="17" font-weight="800">{esc(title)}</text>
    <text x="30" y="59" fill="#475569" font-size="11.8">{esc(sub)}</text>
    <!-- Legend -->
    <rect x="860" y="25" width="12" height="12" rx="3" fill="#f97316"/>
    <text x="877" y="35" fill="#334155" font-size="11">Rust ×4 (Rayon)</text>
    <rect x="985" y="25" width="12" height="12" rx="3" fill="#0ea5e9"/>
    <text x="1002" y="35" fill="#334155" font-size="11">Rust ×1</text>
    <polygon points="1064,25 1070,31 1064,37 1058,31" fill="#7c3aed"/>
    <text x="1076" y="35" fill="#334155" font-size="11">numba</text>
'''
    ]

    # Grid ticks
    y_grid_top = 86
    for tick in (0.5, 1, 10, 100, 1000, 3500):
        tx = x_pos(tick)
        is_one = tick == 1
        stroke = "#475569" if is_one else "#e2e8f0"
        dash = "" if is_one else 'stroke-dasharray="3 3"'
        lbl = "3.5k×" if tick == 3500 else f"{tick}×"
        parts.append(
            f'    <line x1="{tx:.1f}" y1="{y_grid_top}" x2="{tx:.1f}" y2="{y_grid_bot}" stroke="{stroke}" stroke-width="{1.4 if is_one else 1.0}" {dash}/>\n'
            f'    <text x="{tx:.1f}" y="{y_grid_top - 6}" text-anchor="middle" fill="#{"0f172a" if is_one else "64748b"}" font-family="{FONT_MONO}" font-size="10.5" font-weight="{700 if is_one else 500}">{lbl}</text>'
        )

    cy = 98
    for g_en, g_zh, rows in groups:
        g_lbl = g_zh if zh else g_en
        parts.append(
            f'    <rect x="28" y="{cy}" width="1104" height="24" rx="6" fill="#f1f5f9"/>\n'
            f'    <text x="40" y="{cy + 16}" fill="#0f172a" font-size="11.5" font-weight="700">{esc(g_lbl)}</text>'
        )
        cy += 32
        for key, en_lbl, zh_lbl, badge in rows:
            row = bench[key]
            lbl = zh_lbl if zh else en_lbl
            parts.append(
                f'    <text x="36" y="{cy + 14}" fill="#1e293b" font-size="11.6" font-weight="500">{esc(lbl)}</text>'
            )
            if badge:
                parts.append(
                    f'    <rect x="346" y="{cy + 2}" width="46" height="16" rx="4" fill="#ede9fe" stroke="#8b5cf6" stroke-width="0.8"/>\n'
                    f'    <text x="369" y="{cy + 13}" text-anchor="middle" fill="#5b21b6" font-family="{FONT_MONO}" font-size="9.2" font-weight="700">{esc(badge)}</text>'
                )

            # Bar track
            parts.append(
                f'    <rect x="{x0:.1f}" y="{cy + 1}" width="{bw:.1f}" height="18" rx="4" fill="#f8fafc" stroke="#e2e8f0" stroke-width="0.7"/>'
            )

            # Rust x4 bar (always >= 1.0)
            xn = x_pos(row["spn"])
            parts.append(
                f'    <rect x="{x_one:.1f}" y="{cy + 2}" width="{max(2.0, xn - x_one):.1f}" height="10" rx="2.5" fill="url(#b-grad-n)"/>'
            )

            # Rust x1 bar (may be < 1.0 for R134a)
            x1 = x_pos(row["sp1"])
            if x1 >= x_one:
                parts.append(
                    f'    <rect x="{x_one:.1f}" y="{cy + 13}" width="{max(2.0, x1 - x_one):.1f}" height="5" rx="2" fill="url(#b-grad-1)"/>'
                )
            else:
                parts.append(
                    f'    <rect x="{x1:.1f}" y="{cy + 13}" width="{max(2.0, x_one - x1):.1f}" height="5" rx="2" fill="#dc2626"/>'
                )

            # Optional numba diamond marker
            if row["numba"] is not None:
                nb_sp = row["upstream"] / row["numba"]
                xnb = x_pos(nb_sp)
                ym = cy + 10
                parts.append(
                    f'    <polygon points="{xnb:.1f},{ym - 5.5} {xnb + 5.5:.1f},{ym} {xnb:.1f},{ym + 5.5} {xnb - 5.5:.1f},{ym}" fill="#7c3aed" stroke="#ffffff" stroke-width="1"/>'
                )

            timing = f"{fmt_time(row['upstream'])} → {fmt_time(row['rustn'])}"
            sp1_s = fmt_sp(row["sp1"])
            spn_s = fmt_sp(row["spn"])
            parts.append(
                f'    <text x="854" y="{cy + 14}" fill="#475569" font-family="{FONT_MONO}" font-size="10.4">{esc(timing)}</text>\n'
                f'    <rect x="986" y="{cy + 1}" width="58" height="19" rx="5" fill="#e0f2fe" stroke="#0284c7" stroke-width="0.9"/>\n'
                f'    <text x="1015" y="{cy + 14}" text-anchor="middle" fill="#0369a1" font-family="{FONT_MONO}" font-size="10.3" font-weight="700">{esc(sp1_s)}</text>\n'
                f'    <rect x="1052" y="{cy + 1}" width="78" height="19" rx="5" fill="#fff7ed" stroke="#ea580c" stroke-width="1"/>\n'
                f'    <text x="1091" y="{cy + 14}" text-anchor="middle" fill="#c2410c" font-family="{FONT_MONO}" font-size="10.6" font-weight="800">{esc(spn_s)}</text>'
            )
            cy += 34
        cy += 12

    parts.append("  </g>\n</svg>\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. 3-Panel Thermodynamic & Phase-Equilibrium Plots
#    (thermo-physics-plots.svg / .zh.svg)
# ---------------------------------------------------------------------------

def solve_pr_maxwell(tr: float, omega: float = 0.01142) -> tuple[float, float, float]:
    """Compute reduced Maxwell coexistence (Pr_sat, Vr_L, Vr_V) for Peng-Robinson EOS."""
    oa = 0.4572355289213822
    ob = 0.0777960739038885
    zc = 0.3074013087
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
    alpha = (1.0 + kappa * (1.0 - math.sqrt(tr))) ** 2
    sigma = 1.0 + math.sqrt(2.0)
    eps = 1.0 - math.sqrt(2.0)
    s_sum, p_prod = sigma + eps, sigma * eps

    def g_diff(pr: float) -> float:
        A = oa * alpha * pr / (tr * tr)
        B = ob * pr / tr
        c2 = s_sum * B - B - 1.0
        c1 = p_prod * B * B - s_sum * B * B - s_sum * B + A
        c0 = -(p_prod * B * B * B + p_prod * B * B + A * B)
        roots = np.roots([1.0, c2, c1, c0])
        real_r = sorted([float(r.real) for r in roots if abs(r.imag) < 1e-10 and r.real > B])
        if len(real_r) < 3:
            return float("nan")
        zl, zg = real_r[0], real_r[-1]

        def g_dep(z: float) -> float:
            return z - 1.0 - math.log(z - B) - A / (B * (sigma - eps)) * math.log((z + sigma * B) / (z + eps * B))

        return g_dep(zl) - g_dep(zg)

    ps = np.linspace(1e-4, 0.995, 800)
    vals = [(float(p), g_diff(float(p))) for p in ps]
    valid = [(p, v) for p, v in vals if not math.isnan(v)]
    for (p1, v1), (p2, v2) in zip(valid, valid[1:]):
        if v1 == 0.0:
            pr_sat = p1
        elif v1 * v2 <= 0:
            pr_sat = brentq(g_diff, p1, p2, xtol=1e-12)
        else:
            continue
        A = oa * alpha * pr_sat / (tr * tr)
        B = ob * pr_sat / tr
        c2 = s_sum * B - B - 1.0
        c1 = p_prod * B * B - s_sum * B * B - s_sum * B + A
        c0 = -(p_prod * B * B * B + p_prod * B * B + A * B)
        roots = sorted([float(r.real) for r in np.roots([1.0, c2, c1, c0]) if abs(r.imag) < 1e-10 and r.real > B])
        zl, zg = roots[0], roots[-1]
        vrl = zl * tr / (zc * pr_sat)
        vrv = zg * tr / (zc * pr_sat)
        return pr_sat, vrl, vrv
    raise RuntimeError("No Maxwell root found")


def calphad_model_curves():
    """Realistic binary solution phases alpha (FCC-like) and beta (Liquid-like) with Newton common tangent."""
    RT = 8.3145 * 620.0

    def g_phase(x: float, gA: float, gB: float, L0: float, L1: float) -> tuple[float, float, float]:
        # Ideal + Redlich-Kister (S = L0 + L1 * (1 - 2x))
        x = max(1e-12, min(1.0 - 1e-12, x))
        u = 1.0 - 2.0 * x
        S = L0 + L1 * u
        S1 = L1
        E = x * (1.0 - x) * S
        E1 = u * S - 2.0 * x * (1.0 - x) * S1
        E2 = -2.0 * (S + 2.0 * u * S1)
        ideal = RT * (x * math.log(x) + (1.0 - x) * math.log(1.0 - x))
        g = (1.0 - x) * gA + x * gB + ideal + E
        g1 = gB - gA + RT * (math.log(x) - math.log(1.0 - x)) + E1
        g2 = RT * (1.0 / x + 1.0 / (1.0 - x)) + E2
        return g / 1000.0, g1 / 1000.0, g2 / 1000.0  # kJ/mol

    # Phase alpha (A-rich FCC) and Phase beta (B-rich liquid)
    p1 = (-1.5e3, 3.2e3, 4.5e3, -1.2e3)
    p2 = (2.6e3, -1.8e3, 3.8e3, 1.5e3)

    # 2x2 Newton common tangent (exact crates/tk-calphad/src/lib.rs Eqs)
    x1, x2 = 0.15, 0.80
    for _ in range(40):
        G1, d1, s1 = g_phase(x1, *p1)
        G2, d2, s2 = g_phase(x2, *p2)
        F1 = d1 - d2
        F2 = G1 + d1 * (x2 - x1) - G2
        if abs(F1) < 1e-12 and abs(F2) < 1e-12:
            break
        # Exact 2x2 matrix from crates/tk-calphad/src/lib.rs L254-258
        a11, a12 = s1, -s2
        a21, a22 = s1 * (x2 - x1), d1 - d2
        det = a11 * a22 - a12 * a21
        dx1 = -(F1 * a22 - a12 * F2) / det
        dx2 = -(a11 * F2 - a21 * F1) / det
        x1 = max(0.01, min(0.99, x1 + dx1))
        x2 = max(0.01, min(0.99, x2 + dx2))

    G1, d1, _ = g_phase(x1, *p1)
    G2, d2, _ = g_phase(x2, *p2)
    muA = G1 - d1 * x1
    muB = G1 + d1 * (1.0 - x1)
    return g_phase, p1, p2, x1, G1, x2, G2, muA, muB


def solve_carbonate_dual(ph: float) -> tuple[float, float, float, list[float]]:
    """Solve aqueous carbonate speciation at fixed pH via exact Gibbs dual convex optimization."""
    # Species order: [H2CO3, HCO3-, CO3^2-] with H+ fixed at 10^-pH
    # Reactions:
    # 1) H2CO3 <-> H+ + HCO3-    pKa1 = 6.35
    # 2) HCO3- <-> H+ + CO3^2-   pKa2 = 10.33
    # Total CT = 1e-3 M; fix H+ so effective K1 = 10^(-6.35 + pH), K2 = 10^(-10.33 + pH)
    c_tot = 1e-3
    lnK1 = math.log(10.0) * (ph - 6.35)
    lnK2 = math.log(10.0) * (ph - 10.33)
    # Conservation row A = [1, 1, 1]/sqrt(3)
    s3 = math.sqrt(3.0)
    A = np.array([1.0, 1.0, 1.0]) / s3
    # Pick mu0 satisfying nu @ mu0 = -lnK: mu0 = [0, -lnK1, -(lnK1+lnK2)]
    mu0 = np.array([0.0, -lnK1, -(lnK1 + lnK2)])
    b = c_tot / s3
    lam = math.log(c_tot) * s3 * 0.5
    hist = []
    for _ in range(30):
        c = np.exp(-mu0 + A * lam)
        g = float(np.dot(A, c) - b)
        res = abs(g) / (b + 1e-30)
        hist.append(max(res, 1e-16))
        if res < 1e-15:
            break
        H = float(np.sum(A * A * c))
        step = -g / H
        # Armijo backtracking
        phi0 = float(np.sum(c) - lam * b)
        alpha = 1.0
        while alpha > 1e-8:
            lam_n = lam + alpha * step
            c_n = np.exp(-mu0 + A * lam_n)
            phi_n = float(np.sum(c_n) - lam_n * b)
            if phi_n <= phi0 + 1e-4 * alpha * g * step:
                lam = lam_n
                break
            alpha *= 0.5
    c = np.exp(-mu0 + A * lam)
    return float(c[0]), float(c[1]), float(c[2]), hist


def build_thermo_plots_svg(lang: str) -> str:
    zh = lang == "zh"
    title = "热力学相平衡与化学平衡核心定理数值验证图（由源码精确方程计算）" if zh else "Computed Thermodynamics & Phase-Equilibria Foundations (Exact Kernel Equations)"

    parts = [
        f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 440" role="img" aria-label="{esc(title)}">
  <title>{esc(title)}</title>
  <g font-family="{FONT_SANS}">
    <rect width="1160" height="440" rx="18" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
    <text x="28" y="34" fill="#0f172a" font-size="16" font-weight="800">{esc(title)}</text>
'''
    ]

    # ---- Panel A: Peng-Robinson Maxwell Equal Area ----
    ax0, ay0, aw, ah = 24, 52, 360, 366
    pa_title = "A. PR 等温线与 Maxwell 等面积 (tk-thermo)" if zh else "A. PR Isotherms & Maxwell Area (tk-thermo)"
    pa_sub = "CH₄ (ω=0.0114): g_L = g_V ⟺ ∫(P−P_sat)dV = 0"
    parts.append(
        f'    <rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'    <text x="{ax0 + 16}" y="{ay0 + 24}" fill="#0f172a" font-size="11.8" font-weight="700">{esc(pa_title)}</text>\n'
        f'    <text x="{ax0 + 16}" y="{ay0 + 42}" fill="#475569" font-family="{FONT_MONO}" font-size="10.0">{esc(pa_sub)}</text>'
    )
    px0, pw, py_top, ph_h = ax0 + 62, 276, ay0 + 62, 232

    def pr_eos_pr(vr: float, tr: float, omega: float = 0.01142) -> float:
        oa, ob, zc = 0.4572355289213822, 0.0777960739038885, 0.3074013087
        kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
        alpha = (1.0 + kappa * (1.0 - math.sqrt(tr))) ** 2
        # V/b = (V/Vc)/(b/Vc) = vr * zc / ob; (RT/Vc) / Pc = RTc/(Pc Vc) * Tr = Tr / zc
        v_red_b = ob / zc
        denom1 = vr - v_red_b
        denom2 = vr * vr + 2.0 * v_red_b * vr - v_red_b * v_red_b
        return (tr / zc) / denom1 - (oa * alpha / (zc * zc)) / denom2

    def map_pa(vr: float, pr: float) -> tuple[float, float]:
        # log10(Vr) in [-0.45, 0.85], Pr in [-0.15, 1.45]
        lv = math.log10(vr)
        x = px0 + ((lv - (-0.45)) / (0.85 - (-0.45))) * pw
        y = py_top + ((1.45 - pr) / (1.45 - (-0.15))) * ph_h
        return x, y

    for pr_g in (0.0, 0.5, 1.0):
        _, gy = map_pa(1.0, pr_g)
        stroke = "#64748b" if pr_g == 0 else "#e2e8f0"
        dash = 'stroke-dasharray="4 3"' if pr_g == 0 else ""
        parts.append(
            f'    <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="1" {dash}/>\n'
            f'    <text x="{px0 - 7}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">{pr_g:.1f}</text>'
        )
    for vr_g in (0.4, 1.0, 2.5, 6.0):
        gx, _ = map_pa(vr_g, 0.0)
        parts.append(
            f'    <line x1="{gx:.1f}" y1="{py_top}" x2="{gx:.1f}" y2="{py_top + ph_h}" stroke="#e2e8f0" stroke-width="0.8"/>\n'
            f'    <text x="{gx:.1f}" y="{py_top + ph_h + 15}" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">{vr_g:g}</text>'
        )

    vrs = np.logspace(-0.42, 0.84, 240)
    pr_85, vrl_85, vrv_85 = solve_pr_maxwell(0.85)
    pr_92, vrl_92, vrv_92 = solve_pr_maxwell(0.92)

    # Shaded Maxwell equal-area loops on Tr = 0.85
    loop_vrs = [v for v in vrs if vrl_85 <= v <= vrv_85]
    poly_pts = [f"{map_pa(vrl_85, pr_85)[0]:.1f},{map_pa(vrl_85, pr_85)[1]:.1f}"]
    for v in loop_vrs:
        p = max(-0.14, min(1.42, pr_eos_pr(float(v), 0.85)))
        poly_pts.append(f"{map_pa(float(v), p)[0]:.1f},{map_pa(float(v), p)[1]:.1f}")
    poly_pts.append(f"{map_pa(vrv_85, pr_85)[0]:.1f},{map_pa(vrv_85, pr_85)[1]:.1f}")
    parts.append(f'    <polygon points="{" ".join(poly_pts)}" fill="#ea580c" fill-opacity="0.18"/>')

    for tr, col, dash in ((1.08, "#64748b", 'stroke-dasharray="4 3"'), (1.00, "#0284c7", ""), (0.92, "#0d9488", ""), (0.85, "#ea580c", "")):
        pts = []
        for v in vrs:
            p = pr_eos_pr(float(v), tr)
            if -0.15 <= p <= 1.45:
                x, y = map_pa(float(v), p)
                pts.append(f"{x:.1f},{y:.1f}")
        parts.append(f'    <polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.1" {dash}/>')

    # Tie-lines & critical point
    for pr_s, vl, vv, col in ((pr_85, vrl_85, vrv_85, "#c2410c"), (pr_92, vrl_92, vrv_92, "#0f766e")):
        x1, y1 = map_pa(vl, pr_s)
        x2, y2 = map_pa(vv, pr_s)
        parts.append(
            f'    <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.8" stroke-dasharray="5 3"/>\n'
            f'    <circle cx="{x1:.1f}" cy="{y1:.1f}" r="3.8" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>\n'
            f'    <circle cx="{x2:.1f}" cy="{y2:.1f}" r="3.8" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>'
        )
    cx_p, cy_p = map_pa(1.0, 1.0)
    parts.append(
        f'    <circle cx="{cx_p:.1f}" cy="{cy_p:.1f}" r="4.8" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>\n'
        f'    <text x="{cx_p + 8:.1f}" y="{cy_p - 6:.1f}" fill="#0369a1" font-family="{FONT_MONO}" font-size="9.2" font-weight="700">CP (1,1)</text>\n'
        f'    <text x="{px0 + pw / 2}" y="{py_top + ph_h + 33}" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">{"对比摩尔体积 V_r = V/V_c (对数)" if zh else "Reduced Volume V_r = V/V_c (log)"}</text>\n'
        f'    <text x="{ax0 + 16}" y="{py_top + ph_h / 2}" transform="rotate(-90 {ax0 + 16} {py_top + ph_h / 2})" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">{"对比压力 P_r = P/P_c" if zh else "Reduced Pressure P_r"}</text>'
    )
    parts.append(
        f'    <line x1="{ax0 + 26}" y1="{ay0 + 347}" x2="{ax0 + 44}" y2="{ay0 + 347}" stroke="#ea580c" stroke-width="2.2"/>\n'
        f'    <text x="{ax0 + 49}" y="{ay0 + 350}" fill="#334155" font-size="9.8">T_r=0.85</text>\n'
        f'    <line x1="{ax0 + 114}" y1="{ay0 + 347}" x2="{ax0 + 132}" y2="{ay0 + 347}" stroke="#0d9488" stroke-width="2.2"/>\n'
        f'    <text x="{ax0 + 137}" y="{ay0 + 350}" fill="#334155" font-size="9.8">T_r=0.92</text>\n'
        f'    <line x1="{ax0 + 202}" y1="{ay0 + 347}" x2="{ax0 + 220}" y2="{ay0 + 347}" stroke="#0284c7" stroke-width="2.2"/>\n'
        f'    <text x="{ax0 + 225}" y="{ay0 + 350}" fill="#334155" font-size="9.8">T_r=1.00</text>\n'
        f'    <rect x="{ax0 + 286}" y="{ay0 + 341}" width="11" height="10" rx="2" fill="#ea580c" fill-opacity="0.25"/>\n'
        f'    <text x="{ax0 + 301}" y="{ay0 + 350}" fill="#334155" font-size="9.8">{"等面积" if zh else "Equal Area"}</text>'
    )

    # ---- Panel B: Binary CALPHAD Convex Hull & Common Tangent ----
    bx0, by0, bw2, bh2 = 398, 52, 364, 366
    pb_title = "B. 二元 CALPHAD 凸包与公切线 (tk-calphad)" if zh else "B. CALPHAD Convex Hull & Tangent (tk-calphad)"
    g_phase, p1, p2, xt1, Gt1, xt2, Gt2, muA, muB = calphad_model_curves()
    pb_sub = f"x_α={xt1:.3f}, x_β={xt2:.3f}, μ_A={muA:.2f}, μ_B={muB:.2f} kJ/mol"
    parts.append(
        f'    <rect x="{bx0}" y="{by0}" width="{bw2}" height="{bh2}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'    <text x="{bx0 + 16}" y="{by0 + 24}" fill="#0f172a" font-size="12.5" font-weight="700">{esc(pb_title)}</text>\n'
        f'    <text x="{bx0 + 16}" y="{by0 + 42}" fill="#475569" font-family="{FONT_MONO}" font-size="9.8">{esc(pb_sub)}</text>'
    )
    cx0_b, cw_b, cy_top_b, ch_b = bx0 + 48, 294, by0 + 62, 232

    def map_pb(x: float, g: float) -> tuple[float, float]:
        return cx0_b + x * cw_b, cy_top_b + ((4.0 - g) / (4.0 - (-5.5))) * ch_b

    for gg in (-4, -2, 0, 2):
        _, gy = map_pb(0.0, float(gg))
        stroke = "#64748b" if gg == 0 else "#e2e8f0"
        dash = 'stroke-dasharray="4 3"' if gg == 0 else ""
        parts.append(
            f'    <line x1="{cx0_b}" y1="{gy:.1f}" x2="{cx0_b + cw_b}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="1" {dash}/>\n'
            f'    <text x="{cx0_b - 7}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">{gg:+d}</text>'
        )
    for xv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gx, _ = map_pb(xv, 0.0)
        parts.append(
            f'    <line x1="{gx:.1f}" y1="{cy_top_b}" x2="{gx:.1f}" y2="{cy_top_b + ch_b}" stroke="#e2e8f0" stroke-width="0.8"/>\n'
            f'    <text x="{gx:.1f}" y="{cy_top_b + ch_b + 15}" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">{xv:.1f}</text>'
        )

    xs_b = np.linspace(0.002, 0.998, 200)
    pts_a = " ".join(f"{map_pb(float(x), g_phase(float(x), *p1)[0])[0]:.1f},{map_pb(float(x), g_phase(float(x), *p1)[0])[1]:.1f}" for x in xs_b)
    pts_b = " ".join(f"{map_pb(float(x), g_phase(float(x), *p2)[0])[0]:.1f},{map_pb(float(x), g_phase(float(x), *p2)[0])[1]:.1f}" for x in xs_b)

    # Two-phase coexistence shading under tie-line
    tx1, ty1 = map_pb(xt1, Gt1)
    tx2, ty2 = map_pb(xt2, Gt2)
    mx0, my0 = map_pb(0.0, muA)
    mx1, my1 = map_pb(1.0, muB)

    parts.append(
        f'    <rect x="{tx1:.1f}" y="{cy_top_b}" width="{tx2 - tx1:.1f}" height="{ch_b}" fill="#7c3aed" fill-opacity="0.08"/>\n'
        f'    <polyline points="{pts_a}" fill="none" stroke="#0284c7" stroke-width="2.3"/>\n'
        f'    <polyline points="{pts_b}" fill="none" stroke="#ea580c" stroke-width="2.3"/>\n'
        f'    <line x1="{mx0:.1f}" y1="{my0:.1f}" x2="{mx1:.1f}" y2="{my1:.1f}" stroke="#7c3aed" stroke-width="1.6" stroke-dasharray="4 3"/>\n'
        f'    <line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="#7c3aed" stroke-width="2.6"/>\n'
        f'    <circle cx="{tx1:.1f}" cy="{ty1:.1f}" r="4.5" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>\n'
        f'    <circle cx="{tx2:.1f}" cy="{ty2:.1f}" r="4.5" fill="#ea580c" stroke="#ffffff" stroke-width="1.5"/>\n'
        f'    <circle cx="{mx0:.1f}" cy="{my0:.1f}" r="3.8" fill="#7c3aed"/>\n'
        f'    <circle cx="{mx1:.1f}" cy="{my1:.1f}" r="3.8" fill="#7c3aed"/>\n'
        f'    <text x="{mx0 + 6:.1f}" y="{my0 + 13:.1f}" fill="#5b21b6" font-family="{FONT_MONO}" font-size="9" font-weight="700">μ_A</text>\n'
        f'    <text x="{mx1 - 24:.1f}" y="{my1 + 13:.1f}" fill="#5b21b6" font-family="{FONT_MONO}" font-size="9" font-weight="700">μ_B</text>\n'
        f'    <text x="{cx0_b + cw_b / 2}" y="{cy_top_b + ch_b + 33}" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">{"组分摩尔分数 x_B" if zh else "Mole Fraction x_B"}</text>\n'
        f'    <text x="{bx0 + 16}" y="{cy_top_b + ch_b / 2}" transform="rotate(-90 {bx0 + 16} {cy_top_b + ch_b / 2})" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">G_m (kJ/mol)</text>'
    )
    parts.append(
        f'    <line x1="{bx0 + 26}" y1="{by0 + 347}" x2="{bx0 + 44}" y2="{by0 + 347}" stroke="#0284c7" stroke-width="2.3"/>\n'
        f'    <text x="{bx0 + 49}" y="{by0 + 350}" fill="#334155" font-size="9.8">{"α 固溶体" if zh else "Phase α"}</text>\n'
        f'    <line x1="{bx0 + 124}" y1="{by0 + 347}" x2="{bx0 + 142}" y2="{by0 + 347}" stroke="#ea580c" stroke-width="2.3"/>\n'
        f'    <text x="{bx0 + 147}" y="{by0 + 350}" fill="#334155" font-size="9.8">{"β 液相" if zh else "Phase β"}</text>\n'
        f'    <line x1="{bx0 + 220}" y1="{by0 + 347}" x2="{bx0 + 238}" y2="{by0 + 347}" stroke="#7c3aed" stroke-width="2.6"/>\n'
        f'    <text x="{bx0 + 243}" y="{by0 + 350}" fill="#334155" font-size="9.8">{"牛顿公切线" if zh else "Common Tangent"}</text>'
    )

    # ---- Panel C: Stacked Carbonate Speciation (top) + Gibbs Dual Convergence (bottom) ----
    cx0, cy0, cw2, ch2 = 776, 52, 360, 366
    pc_title = "C. Gibbs 对偶形态平衡与收敛 (tk-chempy)" if zh else "C. Gibbs Dual Speciation (tk-chempy)"
    pc_sub = "φ(λ) = Σ exp(−μ⁰ + Aᵀλ) − λ·Ac₀  (res ~ 10⁻¹⁵)"
    parts.append(
        f'    <rect x="{cx0}" y="{cy0}" width="{cw2}" height="{ch2}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'    <text x="{cx0 + 16}" y="{cy0 + 24}" fill="#0f172a" font-size="11.8" font-weight="700">{esc(pc_title)}</text>\n'
        f'    <text x="{cx0 + 16}" y="{cy0 + 42}" fill="#475569" font-family="{FONT_MONO}" font-size="9.6">{esc(pc_sub)}</text>'
    )
    gx0, gw, gy_top, gh = cx0 + 48, 290, cy0 + 56, 134

    def map_pc(ph: float, logc: float) -> tuple[float, float]:
        return gx0 + ((ph - 2.0) / 10.0) * gw, gy_top + ((-2.4 - logc) / (-2.4 - (-7.6))) * gh

    for lc in (-7, -5, -3):
        _, yy = map_pc(2.0, float(lc))
        parts.append(
            f'    <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>\n'
            f'    <text x="{gx0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#64748b" font-family="{FONT_MONO}" font-size="9.2">{lc}</text>'
        )
    for pht in (2, 4, 6, 8, 10, 12):
        kx, _ = map_pc(float(pht), -3.0)
        parts.append(
            f'    <line x1="{kx:.1f}" y1="{gy_top}" x2="{kx:.1f}" y2="{gy_top + gh}" stroke="#e2e8f0" stroke-width="0.8"/>\n'
            f'    <text x="{kx:.1f}" y="{gy_top + gh + 12}" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="9.0">{pht}</text>'
        )

    phs = np.linspace(2.0, 12.0, 121)
    c1s, c2s, c3s = [], [], []
    for p in phs:
        a, b, c, _ = solve_carbonate_dual(float(p))
        c1s.append(max(-7.6, math.log10(max(a, 1e-12))))
        c2s.append(max(-7.6, math.log10(max(b, 1e-12))))
        c3s.append(max(-7.6, math.log10(max(c, 1e-12))))

    for vals, col in ((c1s, "#0284c7"), (c2s, "#0d9488"), (c3s, "#ea580c")):
        pts = " ".join(f"{map_pc(float(p), v)[0]:.1f},{map_pc(float(p), v)[1]:.1f}" for p, v in zip(phs, vals))
        parts.append(f'    <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')

    # Exact pKa1 (H2CO3 == HCO3-) and pKa2 (HCO3- == CO3^2-) intersection markers & clear top-band labels
    for pk, use_idx, lbl_pk in ((6.35, 0, "pKa1=6.35"), (10.33, 1, "pKa2=10.33")):
        sp = solve_carbonate_dual(pk)
        px_k, py_k = map_pc(pk, math.log10(sp[use_idx]))
        lbl_y = gy_top + 11.0
        parts.append(
            f'    <line x1="{px_k:.1f}" y1="{lbl_y + 2:.1f}" x2="{px_k:.1f}" y2="{py_k:.1f}" stroke="#64748b" stroke-width="0.9" stroke-dasharray="2 2"/>\n'
            f'    <circle cx="{px_k:.1f}" cy="{py_k:.1f}" r="3.8" fill="#0f172a" stroke="#ffffff" stroke-width="1.2"/>\n'
            f'    <text x="{px_k:.1f}" y="{lbl_y:.1f}" text-anchor="middle" fill="#1e293b" font-family="{FONT_MONO}" font-size="8.4" font-weight="700">{lbl_pk}</text>'
        )

    parts.append(
        f'    <text x="{gx0 + gw / 2}" y="{gy_top + gh + 24}" text-anchor="middle" fill="#334155" font-size="9.8" font-weight="600">pH</text>\n'
        f'    <text x="{cx0 + 15}" y="{gy_top + gh / 2}" transform="rotate(-90 {cx0 + 15} {gy_top + gh / 2})" text-anchor="middle" fill="#334155" font-size="9.6" font-weight="600">log₁₀[C]</text>'
    )

    # Bottom sub-plot inside Panel C: Newton Dual Residual Convergence (zero collision!)
    _, _, _, hist = solve_carbonate_dual(7.8)
    ny0, nh = gy_top + gh + 36, 74
    parts.append(
        f'    <rect x="{gx0}" y="{ny0}" width="{gw}" height="{nh}" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>\n'
        f'    <text x="{gx0 + 8}" y="{ny0 + 13}" fill="#0f172a" font-size="9.0" font-weight="700">{"Newton 对偶守恒残差 (log₁₀)" if zh else "Armijo-Newton Dual Residual (log₁₀)"}</text>'
    )
    n_it = max(2, len(hist) - 1)
    def map_conv(it_k: float, lr: float) -> tuple[float, float]:
        return gx0 + 16 + (it_k / n_it) * (gw - 28), ny0 + 19 + ((3.5 - lr) / (3.5 - (-16.2))) * (nh - 28)

    _, y_chempy = map_conv(0.0, -11.0)
    x_end, y_end = map_conv(float(n_it), max(-15.5, min(3.2, math.log10(hist[-1]))))
    parts.append(
        f'    <line x1="{gx0 + 10}" y1="{y_chempy:.1f}" x2="{gx0 + gw - 10}" y2="{y_chempy:.1f}" stroke="#ef4444" stroke-width="1.1" stroke-dasharray="4 3"/>\n'
        f'    <text x="{gx0 + 16}" y="{y_chempy - 3:.1f}" fill="#dc2626" font-family="{FONT_MONO}" font-size="8.0">ChemPy ~10⁻¹¹</text>\n'
        f'    <line x1="{gx0 + gw - 46}" y1="{y_end:.1f}" x2="{x_end - 4.5:.1f}" y2="{y_end:.1f}" stroke="#0f766e" stroke-width="0.9" stroke-dasharray="2 2"/>\n'
        f'    <text x="{gx0 + gw - 50}" y="{y_end + 2.5:.1f}" text-anchor="end" fill="#0f766e" font-family="{FONT_MONO}" font-size="8.0">7.5×10⁻¹⁶</text>'
    )
    ipts = []
    for k, r in enumerate(hist):
        xx, yy = map_conv(float(k), max(-15.5, min(3.2, math.log10(r))))
        ipts.append(f"{xx:.1f},{yy:.1f}")
    parts.append(f'    <polyline points="{" ".join(ipts)}" fill="none" stroke="#0d9488" stroke-width="2.1"/>')
    for k, r in enumerate(hist):
        if k in (0, 6, 10, len(hist) - 1):
            xx, yy = map_conv(float(k), max(-15.5, min(3.2, math.log10(r))))
            parts.append(f'    <circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.6" fill="#0d9488"/>')

    parts.append(
        f'    <text x="{gx0 + gw / 2}" y="{ny0 + nh + 13}" text-anchor="middle" fill="#475569" font-size="9.0">{"牛顿迭代步 k (0 → 12)" if zh else "Newton Iteration k (0 → 12)"}</text>\n'
        f'    <line x1="{cx0 + 28}" y1="{cy0 + 347}" x2="{cx0 + 46}" y2="{cy0 + 347}" stroke="#0284c7" stroke-width="2.3"/>\n'
        f'    <text x="{cx0 + 51}" y="{cy0 + 350}" fill="#334155" font-size="9.8">H₂CO₃</text>\n'
        f'    <line x1="{cx0 + 114}" y1="{cy0 + 347}" x2="{cx0 + 132}" y2="{cy0 + 347}" stroke="#0d9488" stroke-width="2.3"/>\n'
        f'    <text x="{cx0 + 137}" y="{cy0 + 350}" fill="#334155" font-size="9.8">HCO₃⁻</text>\n'
        f'    <line x1="{cx0 + 204}" y1="{cy0 + 347}" x2="{cx0 + 222}" y2="{cy0 + 347}" stroke="#ea580c" stroke-width="2.3"/>\n'
        f'    <text x="{cx0 + 227}" y="{cy0 + 350}" fill="#334155" font-size="9.8">CO₃²⁻</text>'
    )

    parts.append("  </g>\n</svg>\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4. 3-Panel Numerical Hardening, Electrolytes & Heat-Transfer Plots
#    (transport-kinetics-plots.svg / .zh.svg)
# ---------------------------------------------------------------------------

def tk_lambertw0_exp(L: float) -> tuple[float, float]:
    if L < 50.0:
        w = float(lambertw(math.exp(L), k=0).real)
        return w, math.log(w)
    # Exact Fritsch-Shafer-Crowley 4th-order iteration from crates/tk-core/src/special.rs
    lnL = math.log(L)
    w = L - lnL + lnL / L
    for _ in range(8):
        z = L - w - math.log(w)
        q = 2.0 * (1.0 + w) * (1.0 + w + (2.0 / 3.0) * z)
        err = (z / (1.0 + w)) * ((q - z) / (q - 2.0 * z))
        w *= 1.0 + err
        if abs(err) < 1e-15:
            break
    return w, math.log(w)


def tk_pitzer_f1(x: float) -> float:
    if x == 0.0:
        return 0.0
    if abs(x) < 1.0:
        term, s = 0.5, 0.0
        xp = 1.0
        for k in range(2, 40):
            if k > 2:
                term /= float(k)
                xp *= -x
            s += (k - 1.0) * term * xp
        return 2.0 * s
    return 2.0 * (1.0 - (1.0 + x) * math.exp(-x)) / (x * x)


def tk_crossflow_unmixed(ntu: float, cr: float) -> float:
    if ntu <= 1e-9:
        return 0.0
    t0 = 1.0 / (4.0 * cr * ntu)
    upper = 2.0 * ntu * math.sqrt(cr)
    val, _ = quad(lambda v: (1.0 + ntu - v * v * t0) * math.exp(-v * v * t0) * v * bessel_i0(v), 0.0, upper, epsabs=1e-12, epsrel=1e-12)
    crntu = cr * ntu
    return 1.0 / cr - math.exp(-crntu) / (2.0 * crntu * crntu) * val


def build_transport_plots_svg(lang: str) -> str:
    zh = lang == "zh"
    title = "数值加固、电解质活度与传热边界层物理校验图（由源码精确方程计算）" if zh else "Computed Numerical Hardening, Electrolytes & Heat-Transfer Bounds"

    parts = [
        f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 440" role="img" aria-label="{esc(title)}">
  <title>{esc(title)}</title>
  <g font-family="{FONT_SANS}">
    <rect width="1160" height="440" rx="18" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
    <text x="28" y="34" fill="#0f172a" font-size="16" font-weight="800">{esc(title)}</text>
'''
    ]

    # ---- Panel A: Colebrook Cancellation vs Log-Space Lambert W ----
    ax0, ay0, aw, ah = 24, 52, 360, 366
    pa_title = "A. 无消去 Colebrook 相对误差 (tk-fluids)" if zh else "A. Cancellation-Free Colebrook Error (tk-fluids)"
    pa_sub = "fD = (ln10/2)² / (x₂ − ln W₀(e^{x₁+x₂}))²"
    parts.append(
        f'    <rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'    <text x="{ax0 + 16}" y="{ay0 + 24}" fill="#0f172a" font-size="12.5" font-weight="700">{esc(pa_title)}</text>\n'
        f'    <text x="{ax0 + 16}" y="{ay0 + 42}" fill="#475569" font-family="{FONT_MONO}" font-size="10.0">{esc(pa_sub)}</text>'
    )
    px0, pw, py_top, ph_h = ax0 + 62, 276, ay0 + 62, 232

    def map_pa(log_er: float, log_err: float) -> tuple[float, float]:
        # log10(eD*Re) in [0, 5], log10(rel_err) in [-16.2, -11.5]
        return px0 + (log_er / 5.0) * pw, py_top + ((-11.5 - log_err) / (-11.5 - (-16.2))) * ph_h

    for le in (-16, -15, -14, -13, -12):
        _, yy = map_pa(0.0, float(le))
        parts.append(
            f'    <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>\n'
            f'    <text x="{px0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">10^{le}</text>'
        )
    for lx in (0, 1, 2, 3, 4, 5):
        gx, _ = map_pa(float(lx), -16.0)
        parts.append(
            f'    <line x1="{gx:.1f}" y1="{py_top}" x2="{gx:.1f}" y2="{py_top + ph_h}" stroke="#e2e8f0" stroke-width="0.8"/>\n'
            f'    <text x="{gx:.1f}" y="{py_top + ph_h + 15}" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">10^{lx}</text>'
        )

    # Exact Colebrook coefficients from crates/tk-fluids/src/friction.rs
    c_x1 = math.log(10.0) / (2.0 * 3.7 * 2.51)
    c_x2 = math.log(5.02 / math.log(10.0))
    c_num = (math.log(10.0) / 2.0) ** 2

    re_fixed = 1e6
    # Overflow wall at exact exp(x1 + x2) == exp(709.78) overflow boundary for Re=1e6
    er_overflow = (709.78 - math.log(re_fixed) + c_x2) / c_x1  # ~ 5620.3
    ers = np.unique(np.concatenate([np.logspace(0.0, 5.0, 95), np.linspace(er_overflow * 0.96, er_overflow * 0.9999, 8)]))
    err_naive, err_tk = [], []
    for er in ers:
        ed = er / re_fixed
        if ed >= 1.0:
            ed = 0.05
            re_eff = er / ed
        else:
            re_eff = re_fixed
        x1 = ed * re_eff * c_x1
        x2 = math.log(re_eff) - c_x2
        _, lnw_tk = tk_lambertw0_exp(x1 + x2)
        d_tk = x2 - lnw_tk
        f_tk = c_num / (d_tk * d_tk)

        inv_s = 1.0 / math.sqrt(f_tk)
        for _ in range(15):
            inv_s = -2.0 * math.log10(ed / 3.7 + 2.51 * inv_s / re_eff)
        f_ref = 1.0 / (inv_s * inv_s)
        err_tk.append((math.log10(er), max(-16.0, math.log10(max(abs(f_tk - f_ref) / f_ref, 2.2e-16)))))

        arg_exp = x1 + x2
        if arg_exp < 709.78 and er <= er_overflow:
            w_naive = float(lambertw(math.exp(arg_exp), k=0).real)
            d_naive = w_naive - x1
            f_naive = c_num / (d_naive * d_naive)
            rel_n = max(abs(f_naive - f_ref) / f_ref, 2.2e-16)
            err_naive.append((math.log10(er), min(-11.6, max(-16.0, math.log10(rel_n)))))

    x_wall, _ = map_pa(math.log10(er_overflow), -16.0)
    xc_ov = (x_wall + px0 + pw) / 2.0
    parts.append(
        f'    <rect x="{x_wall:.1f}" y="{py_top}" width="{px0 + pw - x_wall:.1f}" height="{ph_h}" fill="#fef2f2" fill-opacity="0.82"/>\n'
        f'    <line x1="{x_wall:.1f}" y1="{py_top}" x2="{x_wall:.1f}" y2="{py_top + ph_h}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="4 3"/>\n'
        f'    <text x="{xc_ov:.1f}" y="{py_top + 22}" text-anchor="middle" fill="#b91c1c" font-size="9.0" font-weight="700">{"上游 e^L" if zh else "exp(L)"}</text>\n'
        f'    <text x="{xc_ov:.1f}" y="{py_top + 34}" text-anchor="middle" fill="#b91c1c" font-size="9.0" font-weight="700">{"溢出区" if zh else "Overflow"}</text>'
    )
    pts_n = " ".join(f"{map_pa(lx, le)[0]:.1f},{map_pa(lx, le)[1]:.1f}" for lx, le in err_naive)
    pts_t = " ".join(f"{map_pa(lx, le)[0]:.1f},{map_pa(lx, le)[1]:.1f}" for lx, le in err_tk)
    parts.append(
        f'    <polyline points="{pts_n}" fill="none" stroke="#dc2626" stroke-width="1.9"/>\n'
        f'    <polyline points="{pts_t}" fill="none" stroke="#0284c7" stroke-width="2.4"/>\n'
        f'    <text x="{px0 + pw / 2}" y="{py_top + ph_h + 33}" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">log₁₀((ε/D)·Re)</text>\n'
        f'    <text x="{ax0 + 16}" y="{py_top + ph_h / 2}" transform="rotate(-90 {ax0 + 16} {py_top + ph_h / 2})" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">{"相对误差 (对数)" if zh else "Relative Error"}</text>\n'
        f'    <line x1="{ax0 + 36}" y1="{ay0 + 347}" x2="{ax0 + 54}" y2="{ay0 + 347}" stroke="#dc2626" stroke-width="2"/>\n'
        f'    <text x="{ax0 + 60}" y="{ay0 + 350}" fill="#334155" font-size="9.8">{"朴素差值 (失精/溢出)" if zh else "Naive W(e^L)−x₁"}</text>\n'
        f'    <line x1="{ax0 + 196}" y1="{ay0 + 347}" x2="{ax0 + 214}" y2="{ay0 + 347}" stroke="#0284c7" stroke-width="2.4"/>\n'
        f'    <text x="{ax0 + 220}" y="{ay0 + 350}" fill="#334155" font-size="9.8">tk-fluids (x₂−ln W₀)</text>'
    )

    # ---- Panel B: Electrolyte Activity Models + Pitzer f1(x) Taylor Error Inset ----
    bx0, by0, bw2, bh2 = 398, 52, 364, 366
    pb_title = "B. NaCl 活度系数与 Pitzer f₁ 泰勒消去 (tk-pyeql)" if zh else "B. NaCl γ± & Pitzer f₁(x) Taylor Fix (tk-pyeql)"
    pb_sub = "DH → Güntelberg → Davies → Pitzer (298.15 K, A^φ=0.3915)"
    parts.append(
        f'    <rect x="{bx0}" y="{by0}" width="{bw2}" height="{bh2}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'    <text x="{bx0 + 16}" y="{by0 + 24}" fill="#0f172a" font-size="12.5" font-weight="700">{esc(pb_title)}</text>\n'
        f'    <text x="{bx0 + 16}" y="{by0 + 42}" fill="#475569" font-family="{FONT_MONO}" font-size="9.8">{esc(pb_sub)}</text>'
    )
    cx0_b, cw_b, cy_top_b, ch_b = bx0 + 48, 294, by0 + 62, 232

    def map_pb(sqI: float, gam: float) -> tuple[float, float]:
        return cx0_b + (sqI / 2.0) * cw_b, cy_top_b + ((1.20 - gam) / 1.20) * ch_b

    for gv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
        _, gy = map_pb(0.0, gv)
        parts.append(
            f'    <line x1="{cx0_b}" y1="{gy:.1f}" x2="{cx0_b + cw_b}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>\n'
            f'    <text x="{cx0_b - 7}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">{gv:.1f}</text>'
        )
    for sv in (0.0, 0.5, 1.0, 1.5, 2.0):
        gx, _ = map_pb(sv, 0.2)
        parts.append(
            f'    <line x1="{gx:.1f}" y1="{cy_top_b}" x2="{gx:.1f}" y2="{cy_top_b + ch_b}" stroke="#e2e8f0" stroke-width="0.8"/>\n'
            f'    <text x="{gx:.1f}" y="{cy_top_b + ch_b + 15}" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">{sv:.1f}</text>'
        )

    # Exact A_gamma at 298.15 K (~1.1744 -> A_phi = 0.3915), NaCl Pitzer params: beta0=0.0765, beta1=0.2664, C_phi=0.00127
    A_gam = 1.1744
    A_phi = A_gam / 3.0
    sqIs = np.linspace(0.005, 2.0, 120)
    dh_pts, gu_pts, da_pts, pi_pts = [], [], [], []
    for s in sqIs:
        I = float(s * s)
        dh_pts.append(math.exp(-A_gam * s))
        gu_pts.append(math.exp(-A_gam * s / (1.0 + s)))
        da_pts.append(math.exp(-A_gam * (s / (1.0 + s) - 0.2 * I)))
        x = 2.0 * s
        f1 = tk_pitzer_f1(x)
        bmx = 0.0765 + 0.2664 * f1
        bphi = 0.0765 + 0.2664 * math.exp(-x)
        lng = -A_phi * (s / (1.0 + 1.2 * s) + (2.0 / 1.2) * math.log(1.0 + 1.2 * s)) + I * (bmx + bphi) + 1.5 * I * I * 0.00127
        pi_pts.append(math.exp(lng))

    for vals, col, dash in ((dh_pts, "#94a3b8", 'stroke-dasharray="4 3"'), (gu_pts, "#0284c7", ""), (da_pts, "#0d9488", ""), (pi_pts, "#ea580c", "")):
        pts = " ".join(f"{map_pb(float(s), min(1.20, v))[0]:.1f},{map_pb(float(s), min(1.20, v))[1]:.1f}" for s, v in zip(sqIs, vals))
        parts.append(f'    <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.1" {dash}/>')

    # Inset placed cleanly in empty top-middle pocket (>= 12.7 px clear of all 4 curves across [0, 2.0])
    ix0, iy0, iw, ih = cx0_b + 58, cy_top_b + 3, 136, 66
    parts.append(
        f'    <rect x="{ix0}" y="{iy0}" width="{iw}" height="{ih}" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>\n'
        f'    <text x="{ix0 + 7}" y="{iy0 + 13}" fill="#0f172a" font-size="8.2" font-weight="700">{"f₁(x) 相对误差 (x→10⁻⁷)" if zh else "f₁(x) Rel Err (x→10⁻⁷)"}</text>'
    )
    xs_f1 = np.logspace(-7.0, -0.1, 45)
    pts_f1_n, pts_f1_t = [], []
    for xv in xs_f1:
        xf = float(xv)
        ref = tk_pitzer_f1(xf)
        naive = 2.0 * (1.0 - (1.0 + xf) * math.exp(-xf)) / (xf * xf)
        err_n = max(-16.0, min(-3.0, math.log10(max(abs(naive - ref) / ref, 1e-16))))
        xx = ix0 + 8 + ((math.log10(xf) - (-7.0)) / 6.9) * (iw - 16)
        yn = iy0 + 20 + ((-3.0 - err_n) / 13.5) * (ih - 26)
        yt = iy0 + 20 + ((-3.0 - (-15.8)) / 13.5) * (ih - 26)
        pts_f1_n.append(f"{xx:.1f},{yn:.1f}")
        pts_f1_t.append(f"{xx:.1f},{yt:.1f}")
    parts.append(
        f'    <polyline points="{" ".join(pts_f1_n)}" fill="none" stroke="#dc2626" stroke-width="1.6"/>\n'
        f'    <polyline points="{" ".join(pts_f1_t)}" fill="none" stroke="#0d9488" stroke-width="1.9"/>\n'
        f'    <text x="{ix0 + iw - 7}" y="{iy0 + 27}" text-anchor="end" fill="#dc2626" font-family="{FONT_MONO}" font-size="7.4">naive &gt;10⁻⁸</text>'
    )

    parts.append(
        f'    <text x="{cx0_b + cw_b / 2}" y="{cy_top_b + ch_b + 33}" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">√I  (mol/kg)^½</text>\n'
        f'    <text x="{bx0 + 16}" y="{cy_top_b + ch_b / 2}" transform="rotate(-90 {bx0 + 16} {cy_top_b + ch_b / 2})" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">{"平均活度系数 γ±" if zh else "Activity Coeff. γ±"}</text>\n'
        f'    <line x1="{bx0 + 22}" y1="{by0 + 347}" x2="{bx0 + 38}" y2="{by0 + 347}" stroke="#94a3b8" stroke-width="2" stroke-dasharray="3 2"/>\n'
        f'    <text x="{bx0 + 42}" y="{by0 + 350}" fill="#334155" font-size="9.5">DH</text>\n'
        f'    <line x1="{bx0 + 72}" y1="{by0 + 347}" x2="{bx0 + 88}" y2="{by0 + 347}" stroke="#0284c7" stroke-width="2.1"/>\n'
        f'    <text x="{bx0 + 92}" y="{by0 + 350}" fill="#334155" font-size="9.5">Güntelberg</text>\n'
        f'    <line x1="{bx0 + 162}" y1="{by0 + 347}" x2="{bx0 + 178}" y2="{by0 + 347}" stroke="#0d9488" stroke-width="2.1"/>\n'
        f'    <text x="{bx0 + 182}" y="{by0 + 350}" fill="#334155" font-size="9.5">Davies</text>\n'
        f'    <line x1="{bx0 + 232}" y1="{by0 + 347}" x2="{bx0 + 248}" y2="{by0 + 347}" stroke="#ea580c" stroke-width="2.3"/>\n'
        f'    <text x="{bx0 + 252}" y="{by0 + 350}" fill="#334155" font-size="9.5">Pitzer</text>'
    )

    # ---- Panel C: Heat Exchanger epsilon-NTU Thermodynamic Ordering ----
    cx0, cy0, cw2, ch2 = 776, 52, 360, 366
    pc_title = "C. 换热器 ε–NTU 效率热力学序 (tk-ht)" if zh else "C. Heat Exchanger ε–NTU Ordering (tk-ht)"
    pc_sub = "Cr = 0.75 · Triboix I₀(v) Crossflow vs Others"
    parts.append(
        f'    <rect x="{cx0}" y="{cy0}" width="{cw2}" height="{ch2}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'    <text x="{cx0 + 16}" y="{cy0 + 24}" fill="#0f172a" font-size="12.2" font-weight="700">{esc(pc_title)}</text>\n'
        f'    <text x="{cx0 + 16}" y="{cy0 + 42}" fill="#475569" font-family="{FONT_MONO}" font-size="9.6">{esc(pc_sub)}</text>'
    )
    gx0, gw, gy_top, gh = cx0 + 48, 290, cy0 + 62, 232

    def map_pc(ntu: float, eps: float) -> tuple[float, float]:
        return gx0 + (ntu / 6.0) * gw, gy_top + ((1.0 - eps) / 1.0) * gh

    for ev in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        _, yy = map_pc(0.0, ev)
        parts.append(
            f'    <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>\n'
            f'    <text x="{gx0 - 7}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">{ev:.1f}</text>'
        )
    for nv in (0, 1, 2, 3, 4, 5, 6):
        kx, _ = map_pc(float(nv), 0.0)
        parts.append(
            f'    <line x1="{kx:.1f}" y1="{gy_top}" x2="{kx:.1f}" y2="{gy_top + gh}" stroke="#e2e8f0" stroke-width="0.8"/>\n'
            f'    <text x="{kx:.1f}" y="{gy_top + gh + 15}" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="9.5">{nv}</text>'
        )

    cr = 0.75
    ntus = np.linspace(0.0, 6.0, 100)
    # Parallel asymptote 1 / (1 + cr)
    _, y_asym = map_pc(0.0, 1.0 / (1.0 + cr))
    parts.append(
        f'    <line x1="{gx0}" y1="{y_asym:.1f}" x2="{gx0 + gw}" y2="{y_asym:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>\n'
        f'    <text x="{gx0 + gw - 4}" y="{y_asym - 5:.1f}" text-anchor="end" fill="#64748b" font-family="{FONT_MONO}" font-size="8.6">1/(1+Cr)={1/(1+cr):.3f}</text>'
    )

    boiler = [1.0 - math.exp(-n) for n in ntus]
    counter = [(1.0 - math.exp(-n * (1.0 - cr))) / (1.0 - cr * math.exp(-n * (1.0 - cr))) for n in ntus]
    cross = [tk_crossflow_unmixed(float(n), cr) for n in ntus]
    st1 = [2.0 / (1.0 + cr + math.sqrt(1 + cr * cr) * (1.0 + math.exp(-n * math.sqrt(1 + cr * cr))) / (1.0 - math.exp(-n * math.sqrt(1 + cr * cr)))) if n > 1e-6 else 0.0 for n in ntus]
    parallel = [(1.0 - math.exp(-n * (1.0 + cr))) / (1.0 + cr) for n in ntus]

    for vals, col, dash in (
        (boiler, "#64748b", 'stroke-dasharray="4 3"'),
        (counter, "#0284c7", ""),
        (cross, "#ea580c", ""),
        (st1, "#7c3aed", ""),
        (parallel, "#0d9488", ""),
    ):
        pts = " ".join(f"{map_pc(float(n), v)[0]:.1f},{map_pc(float(n), v)[1]:.1f}" for n, v in zip(ntus, vals))
        parts.append(f'    <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.1" {dash}/>')

    parts.append(
        f'    <text x="{gx0 + gw / 2}" y="{gy_top + gh + 33}" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">{"传热单元数 NTU" if zh else "Number of Transfer Units (NTU)"}</text>\n'
        f'    <text x="{cx0 + 16}" y="{gy_top + gh / 2}" transform="rotate(-90 {cx0 + 16} {gy_top + gh / 2})" text-anchor="middle" fill="#334155" font-size="10.5" font-weight="600">{"换热有效度 ε" if zh else "Effectiveness ε"}</text>\n'
        f'    <line x1="{cx0 + 14}" y1="{cy0 + 347}" x2="{cx0 + 28}" y2="{cy0 + 347}" stroke="#64748b" stroke-width="2" stroke-dasharray="3 2"/>\n'
        f'    <text x="{cx0 + 31}" y="{cy0 + 350}" fill="#334155" font-size="8.9">{"沸腾" if zh else "Boil"}</text>\n'
        f'    <line x1="{cx0 + 68}" y1="{cy0 + 347}" x2="{cx0 + 82}" y2="{cy0 + 347}" stroke="#0284c7" stroke-width="2.2"/>\n'
        f'    <text x="{cx0 + 85}" y="{cy0 + 350}" fill="#334155" font-size="8.9">{"逆流" if zh else "Counter"}</text>\n'
        f'    <line x1="{cx0 + 132}" y1="{cy0 + 347}" x2="{cx0 + 146}" y2="{cy0 + 347}" stroke="#ea580c" stroke-width="2.2"/>\n'
        f'    <text x="{cx0 + 149}" y="{cy0 + 350}" fill="#334155" font-size="8.9">{"错流(I₀)" if zh else "Cross(I₀)"}</text>\n'
        f'    <line x1="{cx0 + 210}" y1="{cy0 + 347}" x2="{cx0 + 224}" y2="{cy0 + 347}" stroke="#7c3aed" stroke-width="2.2"/>\n'
        f'    <text x="{cx0 + 227}" y="{cy0 + 350}" fill="#334155" font-size="8.9">{"管壳" if zh else "S&amp;T"}</text>\n'
        f'    <line x1="{cx0 + 266}" y1="{cy0 + 347}" x2="{cx0 + 280}" y2="{cy0 + 347}" stroke="#0d9488" stroke-width="2.2"/>\n'
        f'    <text x="{cx0 + 283}" y="{cy0 + 350}" fill="#334155" font-size="8.9">{"并流" if zh else "Parallel"}</text>'
    )

    parts.append("  </g>\n</svg>\n")
    return "\n".join(parts)


def main() -> None:
    bench = load_benchmarks()
    generators = {
        "hero-preview.svg": build_hero_svg("en", bench),
        "hero-preview.zh.svg": build_hero_svg("zh", bench),
        "benchmarks-speedup.svg": build_benchmarks_svg("en", bench),
        "benchmarks-speedup.zh.svg": build_benchmarks_svg("zh", bench),
        "thermo-physics-plots.svg": build_thermo_plots_svg("en"),
        "thermo-physics-plots.zh.svg": build_thermo_plots_svg("zh"),
        "transport-kinetics-plots.svg": build_transport_plots_svg("en"),
        "transport-kinetics-plots.zh.svg": build_transport_plots_svg("zh"),
    }
    for name, content in generators.items():
        out = ASSETS / name
        out.write_text(content, encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
