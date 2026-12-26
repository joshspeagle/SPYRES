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

## `star/1.5M_with_diffusion` (0/20 resolved)

- 9-rung ladder (Base..T_plus2 + F) with 9-mesh scatter.
- 1.5M F2 was not run due to hosted time limit: F took 7930.56 s (132.2 min).
- Fixed-Xc surface abundances replace retired late-MS end-point surface diagnostics (c12 sc_span=1.03 dex, o16 sc_span=0.75 dex).

| Metric | `Base` | `lim` | method | `default_err` (`%`) | `u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |
| :-- | --: | --: | :-- | --: | --: | --: | --: | --: | :-- |
| `age_at_end` | 2.115705e+09 | 2.122164e+09 | `time_p1+d_mesh` | -6.459e+06 (-0.304%) | 6.287e+06 | 3.780e+06 | **1.292e+07** | 3.230e+07 | `not resolved` |
| `log_surface_c12_at_xc_0p5` | -15.1522 | -15.12233 | `fallback_F` | -2.988e-02 (-0.198%) | 3.589e-02 | 6.734e-03 | **5.976e-02** | 1.494e-01 | `not resolved` |
| `log_surface_c12_at_xc_0p3` | -15.1353 | -15.08399 | `fallback_F` | -5.131e-02 (-0.340%) | 2.915e-02 | 1.366e-02 | **1.026e-01** | 2.566e-01 | `not resolved` |
| `log_surface_c12_at_xc_0p1` | -9.734142 | -9.62991 | `fallback_F` | -1.042e-01 (-1.082%) | 3.616e-01 | 1.365e-01 | **2.085e-01** | 5.212e-01 | `not resolved` |
| `log_surface_o16_at_xc_0p5` | -15.18976 | -15.15895 | `fallback_F` | -3.081e-02 (-0.203%) | 3.631e-02 | 1.657e-02 | **6.162e-02** | 1.541e-01 | `not resolved` |
| `log_surface_o16_at_xc_0p3` | -15.17315 | -15.11857 | `fallback_F` | -5.458e-02 (-0.361%) | 3.472e-02 | 1.992e-02 | **1.092e-01** | 2.729e-01 | `not resolved` |
| `log_surface_o16_at_xc_0p1` | -7.504568 | -7.390197 | `fallback_F` | -1.144e-01 (-1.548%) | 3.688e-01 | 1.364e-01 | **2.287e-01** | 5.719e-01 | `not resolved` |
| `log_L_at_end` | 0.8504658 | 0.8511192 | `fallback_F` | -6.533e-04 (-0.077%) | 1.342e-03 | 4.852e-03 | **4.852e-03** | 4.852e-03 | `not resolved` |
| `log_Teff_at_end` | 3.794548 | 3.794501 | `time_p1+d_mesh` | +4.746e-05 (+0.001%) | 9.213e-04 | 1.376e-03 | **1.376e-03** | 1.376e-03 | `not resolved` |
| `age_at_xc_0p3` | 1.483433e+09 | 1.491694e+09 | `time_p1+d_mesh` | -8.261e+06 (-0.554%) | 6.226e+06 | 2.230e+06 | **1.652e+07** | 4.131e+07 | `not resolved` |
| `age_at_xc_0p1` | 1.958226e+09 | 1.965413e+09 | `time_p1+d_mesh` | -7.188e+06 (-0.366%) | 6.891e+06 | 2.427e+06 | **1.438e+07** | 3.594e+07 | `not resolved` |
| `he_core_mass_at_end` | 0.1072999 | 0.1058265 | `fallback_F` | +1.473e-03 (+1.392%) | 3.941e-04 | 2.535e-03 | **2.947e-03** | 7.367e-03 | `not resolved` |
| `mass_conv_core_at_xc_0p3` | 0.1299535 | 0.1302082 | `fallback_F` | -2.547e-04 (-0.196%) | 3.477e-04 | 8.228e-04 | **8.228e-04** | 1.274e-03 | `not resolved` |
| `age_at_xc_0p5` | 8.171315e+08 | 8.207259e+08 | `time_p1+d_mesh` | -3.594e+06 (-0.438%) | 3.574e+06 | 2.200e+06 | **7.189e+06** | 1.797e+07 | `not resolved` |
| `mean_log_L_1p2e9_1p95e9` | 0.7889971 | 0.788966 | `fallback_F` | +3.115e-05 (+0.004%) | 1.344e-04 | 1.240e-04 | **1.240e-04** | 1.557e-04 | `not resolved` |
| `mean_log_Teff_1p2e9_1p95e9` | 3.811498 | 3.811667 | `time_p1+d_mesh` | -1.690e-04 (-0.004%) | 1.222e-04 | 6.712e-05 | **3.381e-04** | 8.452e-04 | `not resolved` |
| `mean_log_R_1p2e9_1p95e9` | 0.294155 | 0.2938452 | `time_p1+d_mesh` | +3.098e-04 (+0.105%) | 1.773e-04 | 7.224e-05 | **6.196e-04** | 1.549e-03 | `not resolved` |
| `mean_center_h1_1p2e9_1p95e9` | 0.2604236 | 0.2633351 | `time_p1+d_mesh` | -2.911e-03 (-1.106%) | 2.398e-03 | 8.769e-04 | **5.823e-03** | 1.456e-02 | `not resolved` |
| `mean_mass_conv_core_1p2e9_1p95e9` | 0.1249895 | 0.1252846 | `time_p1+d_mesh` | -2.951e-04 (-0.236%) | 1.644e-04 | 2.242e-04 | **5.902e-04** | 1.475e-03 | `not resolved` |
| `mean_age_xc_0p60_0p50` | 6.196994e+08 | 6.218336e+08 | `time_p1+d_mesh` | -2.134e+06 (-0.343%) | 3.166e+06 | 1.804e+06 | **4.268e+06** | 1.067e+07 | `not resolved` |

### Retired End-Point Diagnostics (Not Usable)

| Metric | `Base` | `lim` | method | `default_err` (`%`) | `u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |
| :-- | --: | --: | :-- | --: | --: | --: | --: | --: | :-- |
| `log_surface_c12_at_end` | -6.880194 | -6.983602 | `fallback_F` | +1.034e-01 (+1.481%) | 4.148e-01 | 1.030e+00 | **1.030e+00** | 1.030e+00 | `not resolved` |
| `log_surface_o16_at_end` | -4.953845 | -5.152892 | `fallback_F` | +1.990e-01 (+3.863%) | 4.054e-01 | 7.510e-01 | **7.510e-01** | 9.952e-01 | `not resolved` |

### `1.5M` Step-Limiter & Overlay-Scaling Context

- Scaled controls (time rungs): time_delta_coeff = c, varcontrol_target = 1e-3 * c, max_timestep_factor = 1 + 0.2 * c, max_years_for_timestep = 5e6 * c
- Unscaled limiters: dX/X, lg_XH_cntr limiters

| Arm | `max increase dt limit` | `dX/X dt limit` | `lg_XH_cntr dt limit` | `dt_max (yr)` | `% at max` |
| :-- | --: | --: | --: | --: | --: |
| `T_minus` | 207 | 7 | 3 | 1.00e+07 | 94.5% |
| `Base` | 415 | 9 | 6 | 5.00e+06 | 95.8% |
| `T_plus` | 832 | 16 | 15 | 2.50e+06 | 95.6% |
| `T_plus2` | 1675 | 31 | 33 | 1.25e+06 | 95.0% |
| `F` | 838 | 16 | 16 | 2.50e+06 | 93.7% |

- Next step: T_plus3 (c=0.125, hosted, timeout_sec=5400) is being dispatched next to inspect 3 successive differences (age_at_end, age_at_xc_{0p5,0p3,0p1}, mean_center_h1).

### `1.5M_with_diffusion` Cost-Error Front

| Arm | `steps` | `retries` | `num_zones_end` | `wall_s` | `peak_rss_gb` | `|age_at_end-lim|` | `|log_surface_c12_at_xc_0p3-lim|` | `|mean_log_L_1p2e9_1p95e9-lim|` |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| `C4` | 112 | 1 | 453 | 76.91 | 3.44 | 1.022e+07 | 4.794e-01 | 9.787e-05 |
| `C2` | 218 | 0 | 885 | 226.31 | 3.50 | 1.234e+06 | 1.089e-01 | 4.248e-05 |
| `T_minus` | 217 | 0 | 1774 | 1042.84 | 3.50 | 1.118e+07 | 5.396e-02 | 7.358e-05 |
| `M_minus` | 432 | 0 | 885 | 252.91 | 3.50 | 2.539e+06 | 1.081e-01 | 1.469e-05 |
| `Base` | 430 | 0 | 1767 | 623.86 | 3.50 | 6.459e+06 | 5.131e-02 | 3.115e-05 |
| `M_plus` | 430 | 0 | 3453 | 2361.11 | 3.60 | 7.826e+06 | 1.619e-02 | 9.913e-05 |
| `T_plus` | 863 | 0 | 1764 | 1069.23 | 3.46 | 2.989e+06 | 2.358e-02 | 9.051e-05 |
| `F` | 870 | 2 | 3444 | 7930.56 | 3.51 | 6.184e+06 | 0.000e+00 | 0.000e+00 |
| `T_plus2` | 1739 | 0 | 1743 | 1153.36 | 3.44 | 1.033e+05 | 5.567e-03 | 1.344e-04 |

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

## Conservation Gates (`log_rel_run_E_err_at_end`, separate)

- `16M_predictive_mix`: `Base=-9.6184`, `F=-8.9743`, `F2=-8.5249`, `T_plus2=-8.4425`, `sc_span=2.127e-01`
- `1.5M_with_diffusion`: `Base=-9.5994`, `F=-8.9968`, `T_plus2=-8.9926`, `sc_span=5.496e-02`

## Provenance (Relative Artifacts & GitHub Run IDs)

| Dataset | Run ID(s) | Artifact | SHA-256 |
| :-- | :-- | :-- | :-- |
| `16M_predictive_mix_10rung` | `51843479096+51859898856+51872768619` | `16M_predictive_mix/scores_10rung.json` | `c239d46e3661fa64714b7eb2b1786bce490b85b3572fe324b26a1053bad8ea2d` |
| `16M_predictive_mix_9mesh_scatter` | `51867107051` | `16M_predictive_mix/scores_9mesh_scatter.json` | `82be3e39c960f0323b7cb1dbec699eed9a4e51446b50e135641ddaad3fcbf8ad` |
| `1.5M_with_diffusion_9rung_fixed_xc` | `51843482421+51859907416` | `1.5M_with_diffusion/scores_9rung_fixed_xc.json` | `73ef0c6521c9a096472319d5bf601cb1e5c6bd3224ad16250b6ec50c34ba56f8` |
| `1.5M_with_diffusion_9mesh_scatter_fixed_xc` | `51872776712` | `1.5M_with_diffusion/scores_9mesh_scatter_fixed_xc.json` | `65b5cb554a81f6e972863a6cb5884b128b4151a75ed48419f47d8478d1d486e9` |
| `1.3M_ms_high_Z_9rung` | `51870540330` | `1.3M_ms_high_Z/scores_9rung.json` | `c840a2609e5bd08cf6ffb1bfee08ce7f90ae6a5e7bf5aba100c7469ad6ddf8c1` |
| `timing_9rung` | `51869354870` | `timing/scores_9rung.json` | `8b376fa579afce9183bd45b585698bb4b77e5123dbcdef8631a6beec4d7e690b` |
