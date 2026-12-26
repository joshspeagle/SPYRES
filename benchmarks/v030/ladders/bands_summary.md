# G2 (#2217) Decision 3 Resolution Bands & Cost-Error Tables

> **Policy:** No `"not resolved"` row may be used as a tier-1 judge until another observable is selected.

> **Scope:** `"resolved"` compares MESA with itself and says nothing about the spyres engine.

Rules: `decision3_limit = max(2 * |Base - lim|, sc_span)` (or `2 * |Base - lim|` when `sc_span` is `n/a`), `cap = max(5 * |Base - lim|, decision3_limit)`, `status = "not resolved"` if `u_extrap > 0.5 * |Base - lim|` or `sc_span > 0.5 * |Base - lim|`, else `"resolved"`.

## `star/16M_predictive_mix` (10/15 resolved)

- Joint ladder Base(1) -> F(0.5) -> F2(0.25) with 9-mesh scatter.
- he_core_mass_at_end: F and F2 agree to ~2.7e-14 (quantized cell boundary); status reflects sc_span > 0.5*|Base-lim|.

| Metric | `Base` | `lim` | method | `default_err` (`%`) | `u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |
| :-- | --: | --: | :-- | --: | --: | --: | --: | --: | :-- |
| `mass_conv_core_at_xc_0p5` | 5.299585 | 5.266087 | `joint_p1` | +3.350e-02 (+0.636%) | 8.389e-03 | 3.210e-03 | **6.700e-02** | 1.675e-01 | `resolved` |
| `mass_conv_core_at_xc_0p2` | 3.892606 | 3.830612 | `joint_p1` | +6.199e-02 (+1.618%) | 1.541e-02 | 3.313e-03 | **1.240e-01** | 3.100e-01 | `resolved` |
| `mass_conv_core_at_xc_0p05` | 3.222177 | 3.159046 | `joint_p1` | +6.313e-02 (+1.998%) | 1.335e-02 | 3.465e-03 | **1.263e-01** | 3.157e-01 | `resolved` |
| `age_at_end` | 9897047 | 9882420 | `joint_p1` | +1.463e+04 (+0.148%) | 9.189e+02 | 7.115e+03 | **2.925e+04** | 7.313e+04 | `resolved` |
| `he_core_mass_at_end` | 3.4276 | 3.414424 | `joint_p1` | +1.318e-02 (+0.386%) | 2.665e-14 | 3.953e-02 | **3.953e-02** | 6.588e-02 | `not resolved` |
| `log_L_at_end` | 4.7195 | 4.716457 | `joint_p1` | +3.043e-03 (+0.065%) | 5.326e-04 | 5.365e-04 | **6.085e-03** | 1.521e-02 | `resolved` |
| `log_Teff_at_end` | 4.440266 | 4.441018 | `joint_p1` | -7.519e-04 (-0.017%) | 1.632e-04 | 9.004e-05 | **1.504e-03** | 3.760e-03 | `resolved` |
| `age_at_xc_0p5` | 4426962 | 4421364 | `joint_p1` | +5.599e+03 (+0.127%) | 4.653e+02 | 6.865e+03 | **1.120e+04** | 2.799e+04 | `not resolved` |
| `conv_mx1_top_at_xc_0p2` | 0.2432152 | 0.2395487 | `joint_p1` | +3.667e-03 (+1.531%) | 7.339e-04 | 1.524e-03 | **7.333e-03** | 1.833e-02 | `resolved` |
| `mean_log_L_6e6_9e6` | 4.576287 | 4.575055 | `joint_p1` | +1.232e-03 (+0.027%) | 3.019e-04 | 8.771e-05 | **2.463e-03** | 6.158e-03 | `resolved` |
| `mean_log_Teff_6e6_9e6` | 4.443394 | 4.443382 | `fallback_F2` | +1.215e-05 (+0.000%) | 9.245e-05 | 9.558e-05 | **9.558e-05** | 9.558e-05 | `not resolved` |
| `mean_log_R_6e6_9e6` | 0.924008 | 0.9235675 | `fallback_F2` | +4.405e-04 (+0.048%) | 2.120e-04 | 1.473e-04 | **8.811e-04** | 2.203e-03 | `resolved` |
| `mean_center_h1_6e6_9e6` | 0.2760033 | 0.2751366 | `joint_p1` | +8.667e-04 (+0.315%) | 2.947e-05 | 6.280e-04 | **1.733e-03** | 4.333e-03 | `not resolved` |
| `mean_mass_conv_core_6e6_9e6` | 4.230965 | 4.172254 | `joint_p1` | +5.871e-02 (+1.407%) | 1.346e-02 | 5.780e-03 | **1.174e-01** | 2.936e-01 | `resolved` |
| `mean_age_xc_0p60_0p50` | 3481980 | 3477231 | `joint_p1` | +4.749e+03 (+0.137%) | 6.753e+02 | 7.385e+03 | **9.497e+03** | 2.374e+04 | `not resolved` |

### `16M_predictive_mix` Cost-Error Front

| Arm | `steps` | `retries` | `num_zones_end` | `wall_s` | `peak_rss_gb` | `|mass_conv_core_at_xc_0p05-lim|` | `|mean_mass_conv_core_6e6_9e6-lim|` | `|age_at_end-lim|` |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| `C4` | 119 | 24 | 584 | 50.87 | 4.57 | 3.320e-01 | 2.444e-01 | 9.663e+04 |
| `C2` | 183 | 15 | 1168 | 92.37 | 3.92 | 1.461e-01 | 1.280e-01 | 6.380e+04 |
| `T_minus` | 181 | 13 | 2285 | 144.28 | 4.14 | 1.498e-01 | 1.233e-01 | 2.573e+04 |
| `M_minus` | 381 | 4 | 1039 | 106.22 | 3.70 | 6.812e-02 | 6.708e-02 | 3.247e+04 |
| `Base` | 377 | 3 | 2107 | 260.27 | 3.59 | 6.313e-02 | 5.871e-02 | 1.463e+04 |
| `M_plus` | 377 | 3 | 4666 | 582.85 | 4.07 | 7.755e-02 | 7.735e-02 | 1.782e+04 |
| `T_plus` | 754 | 0 | 2080 | 279.12 | 3.09 | 2.998e-02 | 3.254e-02 | 1.179e+04 |
| `F` | 754 | 0 | 4193 | 789.30 | 3.14 | 2.670e-02 | 2.693e-02 | 1.838e+03 |
| `T_plus2` | 1531 | 0 | 1998 | 940.88 | 3.04 | 1.507e-02 | 1.305e-02 | 9.590e+03 |
| `F2` | 1524 | 0 | 4105 | 1303.74 | 3.13 | 1.335e-02 | 1.346e-02 | 9.189e+02 |

## `star/1.5M_with_diffusion` (3/20 resolved)

- 10-rung ladder (Base..T_plus3 + F) with 9-mesh scatter; non-extrapolated bracketing (`T_plus3+d_mesh` / `fallback_F`) replaces `time_p1+d_mesh` because successive time-ladder differences do NOT fall by a constant factor.
- 1.5M F2 was not run due to hosted time limit: F took 7930.56 s (132.2 min).
- Fixed-Xc surface abundances replace retired late-MS end-point surface diagnostics (c12 sc_span=1.03 dex, o16 sc_span=0.75 dex).

| Metric | `Base` | `T_plus3` | `lim` | method | `default_err` (`%`) | `u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |
| :-- | --: | --: | --: | :-- | --: | --: | --: | --: | --: | :-- |
| `age_at_end` | 2.115705e+09 | 2.12291e+09 | 2.119715e+09 | `T_plus3+d_mesh` | -4.010e+06 (-0.189%) | 3.838e+06 | 3.780e+06 | **8.020e+06** | 2.005e+07 | `not resolved` |
| `log_surface_c12_at_xc_0p5` | -15.1522 | -15.07632 | -15.06202 | `T_plus3+d_mesh` | -9.019e-02 (-0.599%) | 3.873e-02 | 6.734e-03 | **1.804e-01** | 4.509e-01 | `resolved` |
| `log_surface_c12_at_xc_0p3` | -15.1353 | -15.06331 | -15.03973 | `T_plus3+d_mesh` | -9.558e-02 (-0.635%) | 3.870e-02 | 1.366e-02 | **1.912e-01** | 4.779e-01 | `resolved` |
| `log_surface_c12_at_xc_0p1` | -9.734142 | -9.47357 | -9.62991 | `fallback_F` | -1.042e-01 (-1.082%) | 3.616e-01 | 1.365e-01 | **2.085e-01** | 5.212e-01 | `not resolved` |
| `log_surface_o16_at_xc_0p5` | -15.18976 | -15.11717 | -15.15895 | `fallback_F` | -3.081e-02 (-0.203%) | 4.178e-02 | 1.657e-02 | **6.162e-02** | 1.541e-01 | `not resolved` |
| `log_surface_o16_at_xc_0p3` | -15.17315 | -15.09664 | -15.05924 | `T_plus3+d_mesh` | -1.139e-01 (-0.756%) | 6.201e-02 | 1.992e-02 | **2.278e-01** | 5.695e-01 | `not resolved` |
| `log_surface_o16_at_xc_0p1` | -7.504568 | -7.278727 | -7.390197 | `fallback_F` | -1.144e-01 (-1.548%) | 3.688e-01 | 1.364e-01 | **2.287e-01** | 5.719e-01 | `not resolved` |
| `log_L_at_end` | 0.8504658 | 0.8500761 | 0.8511192 | `fallback_F` | -6.533e-04 (-0.077%) | 1.043e-03 | 4.852e-03 | **4.852e-03** | 4.852e-03 | `not resolved` |
| `log_Teff_at_end` | 3.794548 | 3.793799 | 3.794596 | `T_plus3+d_mesh` | -4.810e-05 (-0.001%) | 8.257e-04 | 1.376e-03 | **1.376e-03** | 1.376e-03 | `not resolved` |
| `age_at_xc_0p3` | 1.483433e+09 | 1.491916e+09 | 1.489005e+09 | `T_plus3+d_mesh` | -5.573e+06 (-0.374%) | 3.537e+06 | 2.230e+06 | **1.115e+07** | 2.786e+07 | `not resolved` |
| `age_at_xc_0p1` | 1.958226e+09 | 1.966441e+09 | 1.962764e+09 | `T_plus3+d_mesh` | -4.538e+06 (-0.231%) | 4.241e+06 | 2.427e+06 | **9.077e+06** | 2.269e+07 | `not resolved` |
| `he_core_mass_at_end` | 0.1072999 | 0.1071659 | 0.1058265 | `fallback_F` | +1.473e-03 (+1.392%) | 1.733e-03 | 2.535e-03 | **2.947e-03** | 7.367e-03 | `not resolved` |
| `mass_conv_core_at_xc_0p3` | 0.1299535 | 0.130173 | 0.1302082 | `fallback_F` | -2.547e-04 (-0.196%) | 3.477e-04 | 8.228e-04 | **8.228e-04** | 1.274e-03 | `not resolved` |
| `age_at_xc_0p5` | 8.171315e+08 | 8.225001e+08 | 8.204389e+08 | `T_plus3+d_mesh` | -3.307e+06 (-0.403%) | 3.287e+06 | 2.200e+06 | **6.615e+06** | 1.654e+07 | `not resolved` |
| `mean_log_L_1p2e9_1p95e9` | 0.7889971 | 0.789102 | 0.788966 | `fallback_F` | +3.115e-05 (+0.004%) | 1.360e-04 | 1.240e-04 | **1.240e-04** | 1.557e-04 | `not resolved` |
| `mean_log_Teff_1p2e9_1p95e9` | 3.811498 | 3.811676 | 3.811616 | `T_plus3+d_mesh` | -1.178e-04 (-0.003%) | 7.094e-05 | 6.712e-05 | **2.355e-04** | 5.888e-04 | `not resolved` |
| `mean_log_R_1p2e9_1p95e9` | 0.294155 | 0.2938514 | 0.2939266 | `T_plus3+d_mesh` | +2.283e-04 (+0.078%) | 9.580e-05 | 7.224e-05 | **4.566e-04** | 1.142e-03 | `resolved` |
| `mean_center_h1_1p2e9_1p95e9` | 0.2604236 | 0.2635911 | 0.2623746 | `T_plus3+d_mesh` | -1.951e-03 (-0.744%) | 1.437e-03 | 8.769e-04 | **3.902e-03** | 9.755e-03 | `not resolved` |
| `mean_mass_conv_core_1p2e9_1p95e9` | 0.1249895 | 0.125123 | 0.1250674 | `fallback_F` | -7.792e-05 (-0.062%) | 1.088e-04 | 2.242e-04 | **2.242e-04** | 3.896e-04 | `not resolved` |
| `mean_age_xc_0p60_0p50` | 6.196994e+08 | 6.234685e+08 | 6.214712e+08 | `T_plus3+d_mesh` | -1.772e+06 (-0.285%) | 2.804e+06 | 1.804e+06 | **3.544e+06** | 8.859e+06 | `not resolved` |

### Retired End-Point Diagnostics (Not Usable)

| Metric | `Base` | `T_plus3` | `lim` | method | `default_err` (`%`) | `u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |
| :-- | --: | --: | --: | :-- | --: | --: | --: | --: | --: | :-- |
| `log_surface_c12_at_end` | -6.880194 | -6.144207 | -6.983602 | `fallback_F` | +1.034e-01 (+1.481%) | 8.394e-01 | 1.030e+00 | **1.030e+00** | 1.030e+00 | `not resolved` |
| `log_surface_o16_at_end` | -4.953845 | -4.847939 | -5.553295 | `T_plus3+d_mesh` | +5.995e-01 (+10.794%) | 8.058e-01 | 7.510e-01 | **1.199e+00** | 2.997e+00 | `not resolved` |

### `1.5M` Three Successive Time-Ladder Differences

- Successive differences do NOT fall by a constant factor across early-MS vs late-MS (`r1 = 1.12-1.50` -> `r2 = 4.81-5.70` on late-MS clocks and `mean_center_h1`, `r1 = 1.74-1.80` -> `r2 = 1.10-1.27` on early-MS, sign reversal at `Xc = 0.1` for surface `c12`/`o16`), so neither `p = 1` nor `p = 2` Richardson extrapolation is applied.

| Observable | `d1=Base-T+` | `d2=T+-T+2` | `d3=T+2-T+3` | `r1=d1/d2` | `r2=d2/d3` | `p1` | `p2` | `mono` |
| :-- | --: | --: | --: | --: | --: | --: | --: | :-- |
| `age_at_end` | -3.471e+06 | -3.092e+06 | -6.427e+05 | 1.122 | 4.810 | 0.17 | 2.27 | True |
| `age_at_xc_0p5` | -2.630e+06 | -1.513e+06 | -1.226e+06 | 1.738 | 1.234 | 0.80 | 0.30 | True |
| `age_at_xc_0p3` | -4.544e+06 | -3.314e+06 | -6.258e+05 | 1.371 | 5.296 | 0.46 | 2.40 | True |
| `age_at_xc_0p1` | -4.438e+06 | -3.213e+06 | -5.641e+05 | 1.381 | 5.696 | 0.47 | 2.51 | True |
| `mean_center_h1_1p2e9_1p95e9` | -1.766e-03 | -1.181e-03 | -2.205e-04 | 1.495 | 5.356 | 0.58 | 2.42 | True |
| `he_core_mass_at_end` | +1.867e-03 | -1.332e-15 | -1.733e-03 | -1401744776629.938 | 0.000 | 40.35 | -40.24 | False |
| `log_L_at_end` | +7.265e-04 | -3.753e-05 | -2.992e-04 | -19.358 | 0.125 | 4.27 | -3.00 | False |
| `log_Teff_at_end` | +5.950e-04 | +1.246e-04 | +2.903e-05 | 4.775 | 4.292 | 2.26 | 2.10 | True |
| `mean_log_L_1p2e9_1p95e9` | -5.936e-05 | -4.385e-05 | -1.668e-06 | 1.354 | 26.290 | 0.44 | 4.72 | True |
| `mean_log_Teff_1p2e9_1p95e9` | -1.053e-04 | -6.200e-05 | -1.072e-05 | 1.698 | 5.785 | 0.76 | 2.53 | True |
| `log_surface_c12_at_xc_0p5` | -1.557e-02 | -3.589e-02 | -2.442e-02 | 0.434 | 1.470 | -1.20 | 0.56 | True |
| `log_surface_c12_at_xc_0p3` | -2.773e-02 | -2.915e-02 | -1.511e-02 | 0.951 | 1.929 | -0.07 | 0.95 | True |
| `log_surface_c12_at_xc_0p1` | -5.497e-02 | -3.616e-01 | +1.560e-01 | 0.152 | -2.318 | -2.72 | 1.21 | False |
| `log_surface_o16_at_xc_0p5` | -2.233e-03 | -3.631e-02 | -3.405e-02 | 0.062 | 1.066 | -4.02 | 0.09 | True |
| `log_surface_o16_at_xc_0p3` | -1.718e-02 | -3.472e-02 | -2.461e-02 | 0.495 | 1.411 | -1.02 | 0.50 | True |
| `log_surface_o16_at_xc_0p1` | -4.459e-02 | -3.688e-01 | +1.876e-01 | 0.121 | -1.966 | -3.05 | 0.98 | False |

### `1.5M` Fixed-Age `center_h1` & `mass_conv_core` (all 10 rungs reach > 2.0 Gyr)

- Convective-core mass `Mc` exhibits discrete cell-boundary plateaus across `T_plus`/`T_plus2`/`T_plus3` (`0.122355` at `0.5 Gyr`, `0.130173` at `Xc = 0.3`, `0.101571` at `2.0 Gyr`), driving non-monotone late-MS differences.

| Rung | `0.5 Gyr` (`Xc / Mc`) | `1.0 Gyr` (`Xc / Mc`) | `1.5 Gyr` (`Xc / Mc`) | `2.0 Gyr` (`Xc / Mc`) |
| :-- | --: | --: | --: | --: |
| `C4` | 0.583460 / 0.123266 | 0.453413 / 0.134311 | 0.296278 / 0.128153 | 0.084591 / 0.105316 |
| `C2` | 0.581186 / 0.123195 | 0.450876 / 0.133181 | 0.294630 / 0.128312 | 0.079549 / 0.102961 |
| `T_minus` | 0.579326 / 0.121466 | 0.448582 / 0.131156 | 0.291522 / 0.129627 | 0.074806 / 0.101947 |
| `M_minus` | 0.581556 / 0.123195 | 0.452330 / 0.133739 | 0.296106 / 0.129275 | 0.082279 / 0.102036 |
| `Base` | 0.579867 / 0.121910 | 0.450480 / 0.132787 | 0.294068 / 0.129783 | 0.078223 / 0.101768 |
| `M_plus` | 0.579377 / 0.121616 | 0.450024 / 0.132394 | 0.293643 / 0.129929 | 0.077128 / 0.101787 |
| `T_plus` | 0.580214 / 0.122355 | 0.451394 / 0.133165 | 0.295732 / 0.130123 | 0.080534 / 0.101571 |
| `T_plus2` | 0.580407 / 0.122355 | 0.451911 / 0.133311 | 0.296824 / 0.129408 | 0.082259 / 0.101571 |
| `T_plus3` | 0.580583 / 0.122629 | 0.452318 / 0.133451 | 0.297151 / 0.130173 | 0.082565 / 0.101571 |
| `F` | 0.579607 / 0.121385 | 0.450742 / 0.132545 | 0.294643 / 0.129680 | 0.078556 / 0.101693 |

### `1.5M` Per-Rung End Age & `dt_limit` Counts

| Rung | `age_at_end` (yr) | `steps` | `retries` | `nz_end` | `wall_s` | `rss_gb` | `dt_limit` (`max_inc / dX_X / lg_XH`) | `% at max` |
| :-- | --: | --: | --: | --: | --: | --: | :-- | --: |
| `C4` | 2.1323813172e+09 | 112 | 1 | 453 | 76.91 | 3.44 | `104 / 5 / 2` | 92.9% |
| `C2` | 2.1209297520e+09 | 218 | 0 | 885 | 226.31 | 3.50 | `208 / 7 / 3` | 95.4% |
| `T_minus` | 2.1109891360e+09 | 217 | 0 | 1774 | 1042.84 | 3.50 | `207 / 7 / 3` | 95.4% |
| `M_minus` | 2.1247031920e+09 | 432 | 0 | 885 | 252.91 | 3.50 | `416 / 9 / 7` | 96.3% |
| `Base` | 2.1157051016e+09 | 430 | 0 | 1767 | 623.86 | 3.50 | `415 / 9 / 6` | 96.5% |
| `M_plus` | 2.1143379852e+09 | 430 | 0 | 3453 | 2361.11 | 3.60 | `414 / 9 / 7` | 96.3% |
| `T_plus` | 2.1191756511e+09 | 863 | 0 | 1764 | 1069.23 | 3.46 | `832 / 16 / 15` | 96.4% |
| `T_plus2` | 2.1222674901e+09 | 1739 | 0 | 1743 | 1153.36 | 3.44 | `1675 / 31 / 33` | 96.3% |
| `T_plus3` | 2.1229102173e+09 | 3503 | 0 | 1757 | 1534.40 | 3.36 | `3382 / 52 / 69` | 96.5% |
| `F` | 2.1159805235e+09 | 870 | 2 | 3444 | 7930.56 | 3.51 | `838 / 16 / 16` | 96.3% |

### `1.5M` Step-Limiter & Overlay-Scaling Context

- Scaled controls (time rungs): time_delta_coeff = c, varcontrol_target = 1e-3 * c, max_timestep_factor = 1 + 0.2 * c, max_years_for_timestep = 5e6 * c
- Unscaled limiters: dX/X, lg_XH_cntr limiters

| Arm | `max increase dt limit` | `dX/X dt limit` | `lg_XH_cntr dt limit` | `dt_max (yr)` | `% at max` |
| :-- | --: | --: | --: | --: | --: |
| `T_minus` | 207 | 7 | 3 | 1.00e+07 | 94.5% |
| `Base` | 415 | 9 | 6 | 5.00e+06 | 95.8% |
| `T_plus` | 832 | 16 | 15 | 2.50e+06 | 95.6% |
| `T_plus2` | 1675 | 31 | 33 | 1.25e+06 | 95.0% |
| `T_plus3` | 3382 | 52 | 69 | 6.25e+05 | 96.5% |
| `F` | 838 | 16 | 16 | 2.50e+06 | 93.7% |

- Next step: T_plus3 (c=0.125, hosted run 51879858570, 3503 steps, 0 retries, 1534.40 s) completed; successive differences do NOT fall by a constant factor, so neither p=1 nor p=2 Richardson extrapolation is applied.

### `1.5M_with_diffusion` Cost-Error Front

| Arm | `steps` | `retries` | `num_zones_end` | `wall_s` | `peak_rss_gb` | `|age_at_end-lim|` | `|log_surface_c12_at_xc_0p3-lim|` | `|mean_log_L_1p2e9_1p95e9-lim|` |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| `C4` | 112 | 1 | 453 | 76.91 | 3.44 | 1.267e+07 | 5.237e-01 | 9.787e-05 |
| `C2` | 218 | 0 | 885 | 226.31 | 3.50 | 1.215e+06 | 1.532e-01 | 4.248e-05 |
| `T_minus` | 217 | 0 | 1774 | 1042.84 | 3.50 | 8.726e+06 | 9.823e-02 | 7.358e-05 |
| `M_minus` | 432 | 0 | 885 | 252.91 | 3.50 | 4.988e+06 | 1.523e-01 | 1.469e-05 |
| `Base` | 430 | 0 | 1767 | 623.86 | 3.50 | 4.010e+06 | 9.558e-02 | 3.115e-05 |
| `M_plus` | 430 | 0 | 3453 | 2361.11 | 3.60 | 5.377e+06 | 6.046e-02 | 9.913e-05 |
| `T_plus` | 863 | 0 | 1764 | 1069.23 | 3.46 | 5.394e+05 | 6.785e-02 | 9.051e-05 |
| `T_plus2` | 1739 | 0 | 1743 | 1153.36 | 3.44 | 2.552e+06 | 3.870e-02 | 1.344e-04 |
| `T_plus3` | 3503 | 0 | 1757 | 1534.40 | 3.36 | 3.195e+06 | 2.358e-02 | 1.360e-04 |
| `F` | 870 | 2 | 3444 | 7930.56 | 3.51 | 3.735e+06 | 4.427e-02 | 0.000e+00 |

## `star/1.3M_ms_high_Z` (10/22 resolved)

- 9-rung ladder; sc_span = n/a at c=1.
- Note: benchmarks/v030/ladder_1.3M_ms_high_Z_c0p25.toml exists separately for c=0.25.

| Metric | `Base` | `lim` | method | `default_err` (`%`) | `u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |
| :-- | --: | --: | :-- | --: | --: | --: | --: | --: | :-- |
| `age_at_end` | 4.636013e+09 | 4.646914e+09 | `time_p1+d_mesh` | -1.090e+07 (-0.235%) | 4.209e+06 | n/a | **2.180e+07** | 5.450e+07 | `resolved` |
| `age_at_log_L_0p58_gb` | 4.559351e+09 | 4.567967e+09 | `time_p1+d_mesh` | -8.616e+06 (-0.189%) | 3.503e+06 | n/a | **1.723e+07** | 4.308e+07 | `resolved` |
| `age_at_tams` | 3.61071e+09 | 3.615696e+09 | `fallback_F` | -4.986e+06 (-0.138%) | 6.317e+06 | n/a | **9.972e+06** | 2.493e+07 | `not resolved` |
| `age_at_xc_0p1` | 3.236362e+09 | 3.247906e+09 | `fallback_F` | -1.154e+07 (-0.355%) | 8.460e+06 | n/a | **2.309e+07** | 5.772e+07 | `not resolved` |
| `age_at_xc_0p3` | 2.294772e+09 | 2.329595e+09 | `time_p1+d_mesh` | -3.482e+07 (-1.495%) | 9.303e+06 | n/a | **6.965e+07** | 1.741e+08 | `resolved` |
| `age_at_xc_0p5` | 9.99239e+08 | 1.011059e+09 | `time_p1+d_mesh` | -1.182e+07 (-1.169%) | 3.807e+06 | n/a | **2.364e+07** | 5.910e+07 | `resolved` |
| `age_at_xc_1e-3` | 3.594882e+09 | 3.600503e+09 | `fallback_F` | -5.621e+06 (-0.156%) | 6.974e+06 | n/a | **1.124e+07** | 2.811e+07 | `not resolved` |
| `he_core_mass_at_end` | 0.1670648 | 0.166723 | `fallback_F` | +3.418e-04 (+0.205%) | 2.638e-04 | n/a | **6.836e-04** | 1.709e-03 | `not resolved` |
| `he_core_mass_at_tams` | 0.09112542 | 0.090015 | `time_p1+d_mesh` | +1.110e-03 (+1.234%) | 7.529e-04 | n/a | **2.221e-03** | 5.552e-03 | `not resolved` |
| `log_L_at_end` | 0.7004728 | 0.7004625 | `fallback_F` | +1.033e-05 (+0.001%) | 1.862e-03 | n/a | **2.067e-05** | 5.167e-05 | `not resolved` |
| `log_L_at_tams` | 0.5906242 | 0.5892744 | `time_p1+d_mesh` | +1.350e-03 (+0.229%) | 4.389e-04 | n/a | **2.700e-03** | 6.749e-03 | `resolved` |
| `log_L_at_xc_0p5` | 0.3842196 | 0.3847353 | `time_p1+d_mesh` | -5.157e-04 (-0.134%) | 8.205e-05 | n/a | **1.031e-03** | 2.579e-03 | `resolved` |
| `log_R_at_end` | 0.4981652 | 0.497812 | `fallback_F` | +3.532e-04 (+0.071%) | 1.041e-03 | n/a | **7.065e-04** | 1.766e-03 | `not resolved` |
| `log_Teff_at_end` | 3.687362 | 3.687536 | `fallback_F` | -1.740e-04 (-0.005%) | 2.036e-04 | n/a | **3.481e-04** | 8.702e-04 | `not resolved` |
| `log_Teff_at_tams` | 3.783422 | 3.783631 | `fallback_F` | -2.094e-04 (-0.006%) | 1.000e-04 | n/a | **4.188e-04** | 1.047e-03 | `resolved` |
| `log_Teff_at_xc_0p5` | 3.794131 | 3.794251 | `fallback_F` | -1.205e-04 (-0.003%) | 1.253e-04 | n/a | **2.410e-04** | 6.026e-04 | `not resolved` |
| `log_cntr_T_at_tams` | 7.312341 | 7.313966 | `time_p1+d_mesh` | -1.626e-03 (-0.022%) | 6.513e-04 | n/a | **3.251e-03** | 8.129e-03 | `resolved` |
| `mean_center_h1_2p5e9_4p2e9` | 0.09087049 | 0.09261871 | `fallback_F` | -1.748e-03 (-1.888%) | 1.340e-03 | n/a | **3.496e-03** | 8.741e-03 | `not resolved` |
| `mean_log_L_2p5e9_4p2e9` | 0.5067534 | 0.5051503 | `time_p1+d_mesh` | +1.603e-03 (+0.317%) | 7.061e-04 | n/a | **3.206e-03** | 8.016e-03 | `resolved` |
| `mean_log_R_2p5e9_4p2e9` | 0.2241251 | 0.2227245 | `time_p1+d_mesh` | +1.401e-03 (+0.629%) | 5.135e-04 | n/a | **2.801e-03** | 7.003e-03 | `resolved` |
| `mean_log_Teff_2p5e9_4p2e9` | 3.775952 | 3.776252 | `time_p1+d_mesh` | -2.995e-04 (-0.008%) | 1.548e-04 | n/a | **5.990e-04** | 1.498e-03 | `not resolved` |
| `mean_mass_conv_core_2p5e9_4p2e9` | 0.05697055 | 0.05709869 | `fallback_F` | -1.281e-04 (-0.224%) | 3.402e-04 | n/a | **2.563e-04** | 6.407e-04 | `not resolved` |

### `1.3M_ms_high_Z` Cost-Error Front

| Arm | `steps` | `retries` | `num_zones_end` | `wall_s` | `peak_rss_gb` | `|age_at_log_L_0p58_gb-lim|` | `|age_at_xc_0p3-lim|` | `|mean_log_L_2p5e9_4p2e9-lim|` |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| `C4` | 90 | 36 | 335 | 97.78 | 4.44 | 3.684e+07 | 1.361e+08 | 7.672e-03 |
| `C2` | 107 | 16 | 637 | 108.08 | 4.53 | 3.451e+07 | 1.048e+08 | 4.944e-03 |
| `T_minus` | 108 | 14 | 1219 | 159.24 | 4.53 | 2.870e+07 | 8.620e+07 | 3.130e-03 |
| `M_minus` | 223 | 0 | 628 | 87.90 | 4.31 | 4.067e+06 | 2.440e+07 | 6.331e-04 |
| `Base` | 219 | 0 | 1223 | 98.52 | 4.36 | 8.616e+06 | 3.482e+07 | 1.603e-03 |
| `M_plus` | 219 | 0 | 2394 | 251.17 | 4.25 | 9.938e+06 | 2.694e+07 | 2.057e-03 |
| `T_plus` | 473 | 0 | 1213 | 245.65 | 3.92 | 4.672e+06 | 1.717e+07 | 9.647e-04 |
| `F` | 471 | 0 | 2386 | 353.82 | 3.76 | 5.450e+06 | 1.573e+07 | 1.114e-03 |
| `T_plus2` | 980 | 0 | 1218 | 446.83 | 3.09 | 1.947e+06 | 9.303e+06 | 4.078e-04 |

## `star/timing` (13/16 resolved)

- 9-rung ladder; sc_span = n/a.

| Metric | `Base` | `lim` | method | `default_err` (`%`) | `u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |
| :-- | --: | --: | :-- | --: | --: | --: | --: | --: | :-- |
| `age_at_end` | 8.650948e+08 | 8.413996e+08 | `time_p1+d_mesh` | +2.370e+07 (+2.816%) | 8.153e+06 | n/a | **4.739e+07** | 1.185e+08 | `resolved` |
| `age_at_xc_0p5` | 8.418955e+08 | 8.422729e+08 | `time_p1+d_mesh` | -3.774e+05 (-0.045%) | 8.408e+06 | n/a | **7.549e+05** | 1.887e+06 | `not resolved` |
| `log_L_at_end` | 0.7467385 | 0.7450203 | `time_p1+d_mesh` | +1.718e-03 (+0.231%) | 6.527e-04 | n/a | **3.436e-03** | 8.591e-03 | `resolved` |
| `log_L_at_xc_0p5` | 0.7467385 | 0.7450203 | `time_p1+d_mesh` | +1.718e-03 (+0.231%) | 6.527e-04 | n/a | **3.436e-03** | 8.591e-03 | `resolved` |
| `log_R_at_end` | 0.2165355 | 0.2142864 | `time_p1+d_mesh` | +2.249e-03 (+1.050%) | 6.853e-04 | n/a | **4.498e-03** | 1.125e-02 | `resolved` |
| `log_R_at_xc_0p5` | 0.2165355 | 0.2142864 | `time_p1+d_mesh` | +2.249e-03 (+1.050%) | 6.853e-04 | n/a | **4.498e-03** | 1.125e-02 | `resolved` |
| `log_Teff_at_end` | 3.839743 | 3.840438 | `time_p1+d_mesh` | -6.950e-04 (-0.018%) | 1.795e-04 | n/a | **1.390e-03** | 3.475e-03 | `resolved` |
| `log_Teff_at_xc_0p5` | 3.839743 | 3.840438 | `time_p1+d_mesh` | -6.950e-04 (-0.018%) | 1.795e-04 | n/a | **1.390e-03** | 3.475e-03 | `resolved` |
| `log_center_Rho_at_xc_0p5` | 1.976521 | 1.9745 | `time_p1+d_mesh` | +2.022e-03 (+0.102%) | 8.048e-04 | n/a | **4.043e-03** | 1.011e-02 | `resolved` |
| `log_center_T_at_xc_0p5` | 7.296035 | 7.295056 | `time_p1+d_mesh` | +9.792e-04 (+0.013%) | 2.818e-04 | n/a | **1.958e-03** | 4.896e-03 | `resolved` |
| `mass_conv_core_at_xc_0p5` | 0.1325828 | 0.1323789 | `fallback_F` | +2.039e-04 (+0.154%) | 2.259e-04 | n/a | **4.078e-04** | 1.019e-03 | `not resolved` |
| `mean_center_h1_5e8_8e8` | 0.5485665 | 0.5507458 | `time_p1+d_mesh` | -2.179e-03 (-0.396%) | 6.671e-04 | n/a | **4.359e-03** | 1.090e-02 | `resolved` |
| `mean_log_L_5e8_8e8` | 0.7325158 | 0.7325479 | `fallback_F` | -3.216e-05 (-0.004%) | 3.891e-05 | n/a | **6.432e-05** | 1.608e-04 | `not resolved` |
| `mean_log_R_5e8_8e8` | 0.2004952 | 0.2001491 | `time_p1+d_mesh` | +3.461e-04 (+0.173%) | 1.229e-04 | n/a | **6.921e-04** | 1.730e-03 | `resolved` |
| `mean_log_Teff_5e8_8e8` | 3.844208 | 3.844397 | `time_p1+d_mesh` | -1.887e-04 (-0.005%) | 7.884e-05 | n/a | **3.775e-04** | 9.436e-04 | `resolved` |
| `mean_mass_conv_core_5e8_8e8` | 0.1293 | 0.1286148 | `time_p1+d_mesh` | +6.852e-04 (+0.533%) | 4.384e-05 | n/a | **1.370e-03** | 3.426e-03 | `resolved` |

### `timing` Cost-Error Front

| Arm | `steps` | `retries` | `num_zones_end` | `wall_s` | `peak_rss_gb` | `|age_at_xc_0p5-lim|` | `|mass_conv_core_at_xc_0p5-lim|` | `|mean_log_L_5e8_8e8-lim|` |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| `C4` | 17 | 0 | 226 | 13.14 | 2.77 | 3.353e+07 | 4.011e-03 | 1.143e-03 |
| `C2` | 28 | 0 | 432 | 11.69 | 2.37 | 9.461e+06 | 9.777e-04 | 2.358e-04 |
| `T_minus` | 28 | 0 | 858 | 15.42 | 2.30 | 1.439e+07 | 5.745e-04 | 4.466e-05 |
| `M_minus` | 50 | 0 | 456 | 19.87 | 2.30 | 3.451e+06 | 9.623e-04 | 2.830e-04 |
| `Base` | 50 | 0 | 863 | 19.79 | 2.30 | 3.774e+05 | 2.039e-04 | 3.216e-05 |
| `M_plus` | 50 | 0 | 1684 | 23.54 | 2.30 | 7.356e+06 | 1.077e-03 | 4.414e-06 |
| `T_plus` | 94 | 0 | 862 | 32.01 | 2.30 | 3.311e+06 | 3.660e-04 | 5.423e-05 |
| `F` | 93 | 0 | 1703 | 47.11 | 2.33 | 3.398e+06 | 0.000e+00 | 0.000e+00 |
| `T_plus2` | 173 | 0 | 888 | 58.36 | 2.30 | 5.010e+06 | 2.259e-04 | 3.891e-05 |

## `binary/evolve_both_stars` (2/11 resolved; `u = |d3_T| + |d_mesh| <= floor`)

- 5-rung hosted ladder (Base, T_plus, T_plus2, T_plus3, F; run 51890090851); all arms terminate on `accretor_overflow_terminate` with 0 retries.
- `Base` matches stored `mesa-histories-v4` `binary_history.data` to `max_abs_diff = 0.0` across `259/259` matched models x `31` shared columns (`last_model_match=True`).
- Only `star_1_mass_at_end` and `star_2_mass_at_end` satisfy `u = |d3_T| + |d_mesh| <= floor` (`0.95x` floor).
- Root cause of the `~2.2 Myr` clock shift and `T_plus3` sign reversal (`age_at_rlof_onset`, `age_at_end`, `period_days_at_age_40myr`): discrete ZAMS `qconv_core <= 0.01` magnetic-braking turn-on shifts from `10.593 -> 7.954 -> 7.076 -> 7.009 Myr` (`F = 7.140 Myr`), whereas post-MB orbital decay converges monotonically (`42.532 -> 43.445 -> 43.781 -> 43.920 Myr`) and mass-transfer duration `end - rlof` is `2.3612 Myr` (`~220 yr` between `T_plus2` and `T_plus3`).
- `period_days_at_rlof_onset`, `period_days_at_end`, `J_orb_at_end`, and `donor_log_R_at_end` barely move in time (`|Base - T_plus3|/floor <= 1.26x`) and are mesh-dominated (`|d_mesh|/floor = 1.15-7.2x`).

### `evolve_both_stars` 5-Rung Summary

| Arm | `steps` | `retries` | `wall_s` | `peak_rss_gb` | `rl1` x | `rl1` non-dec (`min_diff`) | `donor_0p98` x |
| :-- | --: | --: | --: | --: | --: | :-- | --: |
| `Base` | 1295 | 0 | 796.23 | 2.94 | 1 | False (-1.372e-05) | 1 |
| `T_plus` | 2608 | 0 | 1060.77 | 3.01 | 1 | False (-6.070e-06) | 1 |
| `T_plus2` | 5229 | 0 | 2106.23 | 2.97 | 1 | False (-2.997e-06) | 1 |
| `T_plus3` | 10497 | 0 | 4682.64 | 3.15 | 1 | False (-1.712e-06) | 1 |
| `F` | 2608 | 0 | 2510.50 | 3.03 | 1 | False (-6.598e-06) | 1 |

### `evolve_both_stars` 11 Pinned Observables

| Observable | Tier | `floor` | `Base` | `T_plus` | `T_plus2` | `T_plus3` | `F` | `d1_T` | `d2_T` | `d3_T` | `r1` | `r2` | `d_mesh` | `u` (`u/fl`) | `|B-T3|/fl` | `|F-T3|/fl` | Status |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |
| `age_at_rlof_onset` | T1 | 5.0e+03 | 53125549 | 51399583 | 50857444 | 50928826 | 50740283 | +1.726e+06 | +5.421e+05 | -7.138e+04 | 3.184 | -7.595 | -6.593e+05 | 7.307e+05 (146.14x) | 439.34x | 37.71x | `not resolved` |
| `period_days_at_rlof_onset` | T1 | 3.0e-05 | 0.28976097 | 0.28973125 | 0.28972261 | 0.28972313 | 0.28953073 | +2.972e-05 | +8.642e-06 | -5.157e-07 | 3.439 | -16.757 | -2.005e-04 | 2.010e-04 (6.70x) | 1.26x | 6.41x | `not resolved` |
| `lg_mtransfer_rate_at_donor_0p98` | T1 | 1.0e-04 | -7.763572 | -7.7562737 | -7.7573859 | -7.7555516 | -7.7708775 | -7.298e-03 | +1.112e-03 | -1.834e-03 | -6.562 | -0.606 | -1.460e-02 | 1.644e-02 (164.38x) | 80.20x | 153.26x | `not resolved` |
| `age_at_end` | T1 | 5.0e+03 | 55490786 | 53762034 | 53218878 | 53290039 | 53103276 | +1.729e+06 | +5.432e+05 | -7.116e+04 | 3.183 | -7.633 | -6.588e+05 | 7.299e+05 (145.98x) | 440.15x | 37.35x | `not resolved` |
| `star_1_mass_at_end` | T1 | 1.0e-04 | 0.96544123 | 0.96547633 | 0.96549023 | 0.96549855 | 0.96538991 | -3.510e-05 | -1.391e-05 | -8.311e-06 | 2.524 | 1.673 | -8.642e-05 | 9.473e-05 (0.95x) | 0.57x | 1.09x | `resolved` |
| `period_days_at_end` | T1 | 3.0e-05 | 0.26040703 | 0.26038931 | 0.26038411 | 0.26038496 | 0.26017241 | +1.773e-05 | +5.199e-06 | -8.534e-07 | 3.409 | -6.092 | -2.169e-04 | 2.178e-04 (7.26x) | 0.74x | 7.09x | `not resolved` |
| `period_days_at_age_40myr` | T2 | 4.0e-05 | 0.38290175 | 0.37356478 | 0.37052096 | 0.37094696 | 0.36962987 | +9.337e-03 | +3.044e-03 | -4.260e-04 | 3.068 | -7.145 | -3.935e-03 | 4.361e-03 (109.02x) | 298.87x | 32.93x | `not resolved` |
| `star_2_mass_at_end` | T2 | 1.0e-04 | 0.83455877 | 0.83452367 | 0.83450977 | 0.83450145 | 0.83461009 | +3.510e-05 | +1.391e-05 | +8.311e-06 | 2.524 | 1.673 | +8.642e-05 | 9.473e-05 (0.95x) | 0.57x | 1.09x | `resolved` |
| `J_orb_at_end` | T2 | 1.0e-04 | 51.719534 | 51.719522 | 51.719518 | 51.719518 | 51.719408 | +1.233e-05 | +3.872e-06 | +1.124e-07 | 3.185 | 34.462 | -1.145e-04 | 1.147e-04 (1.15x) | 0.16x | 1.11x | `not resolved` |
| `max_lg_mtransfer_rate` | T2 | 1.0e-04 | -7.6514624 | -7.6510993 | -7.6505993 | -7.6483016 | -7.66162 | -3.631e-04 | -5.000e-04 | -2.298e-03 | 0.726 | 0.218 | -1.052e-02 | 1.282e-02 (128.18x) | 31.61x | 133.18x | `not resolved` |
| `donor_log_R_at_end` | T2 | 1.0e-04 | -0.087424923 | -0.087437301 | -0.087440116 | -0.087437197 | -0.087700006 | +1.238e-05 | +2.815e-06 | -2.919e-06 | 4.398 | -0.964 | -2.627e-04 | 2.656e-04 (2.66x) | 0.12x | 2.63x | `not resolved` |

### `evolve_both_stars` Magnetic-Braking Turn-On Root Cause

| Arm | `m_mb_on` | `age_prev` (Myr) | `age_mb_on` (Myr) | `post_mb_decay` (Myr) | `age_rlof` (Myr) | `age_end` (Myr) | `end - rlof` (Myr) |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| `Base` | 17 | 8.7442 | 10.593 | 42.532 | 53.1255 | 55.4908 | 2.3652 |
| `T_plus` | 23 | 7.1403 | 7.954 | 43.445 | 51.3996 | 53.7620 | 2.3625 |
| `T_plus2` | 31 | 6.6439 | 7.076 | 43.781 | 50.8574 | 53.2189 | 2.3614 |
| `T_plus3` | 41 | 6.7403 | 7.009 | 43.920 | 50.9288 | 53.2900 | 2.3612 |
| `F` | 22 | 6.4002 | 7.140 | 43.600 | 50.7403 | 53.1033 | 2.3630 |

## Conservation Gates (`log_rel_run_E_err_at_end`, separate)

- `16M_predictive_mix`: `Base=-9.6184`, `F=-8.9743`, `F2=-8.5249`, `T_plus2=-8.4425`, `sc_span=2.127e-01`
- `1.5M_with_diffusion`: `Base=-9.5994`, `F=-8.9968`, `T_plus3=-8.6881`, `T_plus2=-8.9926`, `sc_span=5.496e-02`

## Provenance (Relative Artifacts & GitHub Run IDs)

| Dataset | Run ID(s) | Artifact | SHA-256 |
| :-- | :-- | :-- | :-- |
| `16M_predictive_mix_10rung` | `51843479096+51859898856+51872768619` | `16M_predictive_mix/scores_10rung.json` | `c239d46e3661fa64714b7eb2b1786bce490b85b3572fe324b26a1053bad8ea2d` |
| `16M_predictive_mix_9mesh_scatter` | `51867107051` | `16M_predictive_mix/scores_9mesh_scatter.json` | `82be3e39c960f0323b7cb1dbec699eed9a4e51446b50e135641ddaad3fcbf8ad` |
| `1.5M_with_diffusion_10rung` | `51843482421+51859907416+51879858570` | `1.5M_with_diffusion/scores_10rung.json` | `09c0d795fdd6af4d5b1ef1f735f6f56eed601d4f9e49b542b91d5998e1f71811` |
| `1.5M_with_diffusion_tplus3_diagnostics` | `51879858570` | `1.5M_with_diffusion/tplus3_diagnostics.json` | `39fe145be88f07066524c97746c9ab7ee691221fa5755c57c2e69a4faea15dd6` |
| `1.5M_with_diffusion_9mesh_scatter_fixed_xc` | `51872776712` | `1.5M_with_diffusion/scores_9mesh_scatter_fixed_xc.json` | `65b5cb554a81f6e972863a6cb5884b128b4151a75ed48419f47d8478d1d486e9` |
| `1.3M_ms_high_Z_9rung` | `51870540330` | `1.3M_ms_high_Z/scores_9rung.json` | `c840a2609e5bd08cf6ffb1bfee08ce7f90ae6a5e7bf5aba100c7469ad6ddf8c1` |
| `timing_9rung` | `51869354870` | `timing/scores_9rung.json` | `8b376fa579afce9183bd45b585698bb4b77e5123dbcdef8631a6beec4d7e690b` |
| `binary_evolve_both_stars_5rung` | `51890090851` | `binary/evolve_both_stars/scores_5rung.json` | `4650243f62c0dbb72ed3f5e320b43b68b634d28e9fbb874d45cd835b1cff2f6d` |
