# Benchmark results

Machine: x86_64, 4 logical cores, Python 3.13.18, Linux.
Upstream versions: chemicals 1.5.2, fluids 1.3.1, ht 1.2.0, thermo 0.6.1, chempy 0.10.2, pyEQL 1.7.5, cantera 3.2.0, CoolProp 8.1.0, pycalphad 0.12.0, numba 0.68.1.

Each row is the same work done both ways. *Upstream* is the original library called the way its docs show (a Python loop over states unless the library has its own array entry point). *Rust ×1* pins rayon to one thread, *Rust ×N* uses every core. Speed-ups are against the upstream time. Each entry is the minimum over 3 interleaved rounds.

| Library | Case | Size | Upstream | numba | Rust ×1 | Rust ×N | Speed-up ×1 | Speed-up ×N |
|---|---|---|---:|---:|---:|---:|---:|---:|
| chemicals | Lee–Kesler vapour pressure | 100k states | 101 ms | — | 1.78 ms | 592 µs | 56.6× | 171× |
| chemicals | COSTALD liquid volume | 100k states | 127 ms | — | 2.45 ms | 757 µs | 51.6× | 167× |
| fluids | Colebrook friction factor | 100k states | 357 ms | 2.82 ms | 5.22 ms | 1.42 ms | 68.3× | 251× |
| ht | Gnielinski Nusselt number | 100k states | 69.4 ms | — | 2.05 ms | 534 µs | 33.9× | 130× |
| thermo | PR flash, 8-component natural gas | 200 (T, P) states | 323 ms | — | 5.59 ms | 2.01 ms | 57.8× | 161× |
| thermo | Dortmund UNIFAC γ, 3 components | 5k compositions | 245 ms | — | 4.66 ms | 1.39 ms | 52.6× | 176× |
| ChemPy | carbonate speciation (EqSystem.root) | 40 titration points | 339 ms | — | 509 µs | 199 µs | 667× | 1,703× |
| ChemPy | Fenton kinetics, stiff ODE to t = 1000 s | 8 rate-constant sets | 1.04 s | — | 10.5 ms | 3 ms | 99× | 348× |
| pyEQL | Pitzer activity coefficient | 2k solutions | 3.3 s | — | 981 µs | 972 µs | 3,361× | 3,394× |
| Cantera | GRI-Mech 3.0 net production rates | 2k (T, P, Y) states | 22.1 ms | — | 21.2 ms | 6.37 ms | 1.04× | 3.47× |
| Cantera | H₂/O₂ ignition, const-P reactor to 1 ms | 8 initial temperatures | 45.8 ms | — | 39.6 ms | 10.1 ms | 1.15× | 4.51× |
| CoolProp | Water h(T, p), single phase | 5k states | 62.4 ms | — | 19.1 ms | 5.06 ms | 3.26× | 12.3× |
| CoolProp | Water T(p, h) flash, liquid/vapour/two-phase | 5k states | 211 ms | — | 37.3 ms | 9.95 ms | 5.64× | 21.2× |
| CoolProp | R134a saturation p(T) | 5k temperatures | 3.07 ms | — | 5.77 ms | 1.68 ms | 0.533× | 1.82× |
| pycalphad | Al–Zn equilibria (liquid, fcc, hcp) | 12 T × 45 x grid | 353 ms | — | 862 µs | 407 µs | 410× | 867× |
