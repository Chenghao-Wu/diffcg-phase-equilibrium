# TIP4P/Ice basal-plane direct coexistence

| T (K) | seed | ns | n_ice start → end | dn/dt (/ns) | dU/dt (kJ/mol/ns) | ⟨P_zz⟩ (bar) | verdict |
|---|---|---|---|---|---|---|---|
| 260 | 1 | 50.0 | 2203 → 4072 | +40.3 | -196.3 | 6 | grows (complete) |
| 265 | 1 | 50.0 | 2310 → 4093 | +37.2 | -190.7 | -0 | grows (complete) |
| 265 | 2 | 50.0 | 2199 → 3836 | +35.1 | -180.9 | -2 | grows (complete) |
| 270 | 1 | 50.0 | 2225 → 2758 | +9.2 | -49.1 | 2 | grows |
| 270 | 2 | 50.0 | 2053 → 2417 | +10.6 | -56.4 | 2 | grows |
| 271 | 1 | 100.0 | 2289 → 2036 | -0.5 | +2.9 | 2 | melts |
| 271 | 2 | 100.0 | 2255 → 2388 | +1.3 | -6.9 | 3 | grows |
| 272 | 1 | 100.0 | 2110 → 1405 | -7.0 | +37.6 | 2 | melts |
| 272 | 2 | 100.0 | 2121 → 817 | -12.4 | +67.1 | -1 | melts |
| 273 | 1 | 100.0 | 2062 → 163 | -21.9 | +119.3 | 1 | melts |
| 273 | 2 | 100.0 | 2115 → 167 | -22.3 | +121.5 | 0 | melts |
| 274 | 1 | 100.0 | 2104 → 165 | -22.4 | +123.1 | 0 | melts |
| 274 | 2 | 100.0 | 2098 → 163 | -25.3 | +138.3 | -1 | melts |
| 275 | 1 | 50.0 | 2073 → 157 | -50.9 | +280.7 | -0 | melts |
| 275 | 2 | 50.0 | 2087 → 157 | -47.3 | +259.9 | 1 | melts |
| 280 | 1 | 50.0 | 1759 → 145 | -20.5 | +115.7 | -0 | melts |

T* bracket: highest growing T = 271.0 K, lowest melting T = 271.0 K  (INCONSISTENT: a growing T above a melting T; extend runs / add seeds)

**Conclusion (2026-10-07): T* = 271.0 ± 0.5 K.** 271 K is the coexistence temperature (one seed grows, one melts; mean-rate zero crossing 271.02 K); the INCONSISTENT flag above is that expected split. See ../README.md.
