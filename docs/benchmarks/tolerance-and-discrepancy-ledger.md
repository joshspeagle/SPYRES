# Tolerance & Discrepancy Ledger

`SPYRES` enforces strict numerical governance over test tolerances and upstream comparisons. Test tolerances are governed prospectively against widening (`#142`). Only Safe Rust `"strict"` mode is compared against MESA release `26.4.1` (Zenodo `19722306`; `#141`, `#165`). Safe Rust `"fast"` mode (`std` `f64` intrinsics with `mul_add`) is checked only against `"strict"` and never replaces MESA `26.4.1` as a reference. Tracking and discrepancy updates on this page follow [#142](https://github.com/joshspeagle/SPYRES/issues/142) and [#178](https://github.com/joshspeagle/SPYRES/issues/178).

---

## 1. Three-Level Numerics Policy (`#165`) & Test-Suite Tolerance Classes

### 1.1 Three Fidelity Levels for Canonical Rust `"strict"` Mode

| Level | Requirement | Enforcement Gate |
| :--- | :--- | :--- |
| **Level 1** | `"strict"` mode is bit-identical across machines (`x86_64`, `aarch64`) and thread counts (`1` vs. `4`) | Enforced per PR in CI (`strict-determinism` and `strict-cross-machine-gate` via `scripts/check_strict_determinism.py`) |
| **Level 2** | `"strict"` kernels match MESA `26.4.1` bit for bit wherever evaluation order aligns | Tested against 16-digit hexadecimal MESA `26.4.1` vectors (`474,062` math vectors across `47` sections in `mesa_26_4_1_vectors.rs`, extended under `#141`) |
| **Level 3** | Uncapped `"strict"` evolutions match full MESA `26.4.1` histories across columns, rows, parts, non-provenance headers, step counts, terminations, and declared artifacts against `mesa_artifacts` (`101` pass, `5` declared artifact gaps in `known_gaps.toml` under `#1742` and `#1024`) | Enforced by full-history comparison, `known_gaps.toml`, and `--gate` (`baseline_regression.py` via `#978`/`#979`); `"tolerance pass"` tracks manifest bounds while driving non-identical cases to `0 ULP` |

### 1.2 Automated Test-Suite Tolerance Classes (`pytest` & `cargo test`)

| Check Class | Target Operators & Modules | Acceptance Criterion | Comparison Target |
| :--- | :--- | :--- | :--- |
| **Module Reference & Autodiff Checks** | Physical constants (`constants`), elementary intrinsics (`math`), dual/hyperdual math (`auto_diff`), splines (`interp_1d`, `interp_2d`), linear solvers (`mtx`), composition (`chem`), neutrinos (`neu`), rates (`rates`), atmospheres (`atm`), networks (`net`), Roche geometry (`binary`), acoustic integrals (`astero`) | $\le 10^{-14}$ to $10^{-10}$ (`0 ULP` on `neu` `300,000/300,000` and `atm` `'fixed'`/`'iterated'`/`t_tau_rel`)<br>$\le 10^{-10}$ (1st-order AD vs. IFT/finite checks) | Fortran MESA `<pkg>/test/test_output` files (`#141`), `benchmarks/fortran_mesa/*_oracles/`, and analytical derivative identities |
| **Iterative Solvers & Tangent Identities** | Brent/Newton root finders (`num`), Dormand-Prince `dopri5` atmospheres (`atm/private/atm_t_tau_varying.f90:182-279`, `num/private/mod_dopri5.f`), Rosenbrock 1-zone burners (`net`), `(P_gas, T)` inversions (`eos_pt_get`), implicit Kuhfuss `TDC` (`set_tdc`), 3rd-order `Skye` heat capacities | $\le 10^{-10}$ to $10^{-8}$ (converged roots, `dopri5` $\ln P_{\mathrm{surf}} \le 5 \times 10^{-12}$, and 2nd derivatives)<br>$\le 10^{-7}$ (`atm` `'varying'` finite-difference $\partial\ln P_{\mathrm{surf}}/\partial(L, \ln R, \ln M)$) | Implicit Function Theorem identities ($\partial y^*/\partial\theta = -(\partial Q/\partial y)^{-1}(\partial Q/\partial\theta)$) and MESA `26.4.1` `dopri5` oracles |
| **End-to-End Trajectory Harness (`#143`, `#969`)** | Uncapped `star` (`90`), `binary` (`8`), and `astero` (`8`) `test_suite` evolutions in `"strict"` mode | Strict `"pass"`: `0 ULP` across every column, row, part, and non-provenance header scalar, exact step counts, byte-equal artifacts.<br>`"tolerance pass"` (`"tolerance pass (#NNN)"`): Final `0.0005` to `0.002`, track `0.002` to `0.005` (`case_manifest.toml`), or format print precision | Un-thinned Fortran MESA `26.4.1` `runs/` (`LOGS*`, `stage_logs/`, `binary_history.data`, `53`-column `astero` `tracks/`, and declared artifacts; `#141`, `#143`, `#969`) |

---

## 2. Documented Upstream Fortran MESA Discrepancies

Line-by-line inspection against Fortran MESA `26.4.1` identified several upstream bugs and implicit precision behaviors. This ledger explains how each issue arises in MESA and how Safe Rust implements it today. In §2.8 (`RSP2`), all four MESA `26.4.1` solver-AD behaviors now match upstream in `crates/spyres-star/src/rsp/rsp2_ad.rs` (post-`v0.1.0` cleanup tracked in [#178](https://github.com/joshspeagle/SPYRES/issues/178)).

### 2.1 Implicit 32-Bit `REAL` (`f32`) Hermite Basis Variables in `interp_2d/private/bicub_db.f`

- **Upstream Location**: `interp_2d/private/bicub_db.f:24,1371-1698` (`fvbicub_db`) and callers such as `atm/private/table_atm.f90:405` and `ionization/private/ion_tables_eval.f90`.
- **Root Cause**: The Fortran 77 routine `fvbicub_db` omits `implicit none`. Arguments and spline coefficients use `real(dp)` (`f64`). However, local basis variables (`xp`, `yp`, `cx`, `cy`, `hx2`, `hy2`, `z36th = 1.0/36.0`) default to 32-bit `REAL` (`f32`, $\epsilon_{\mathrm{mach}} \approx 1.19 \times 10^{-7}$).
- **Measured Effect**: Off-knot queries in `interp_2d`, `ion_fe56`, and `atm` (`photosphere`, `tau_*`) differ from pure `f64` by up to `7.86 \times 10^6` ULP. This produces a $4.83 \times 10^{-9}$ to $7.20 \times 10^{-9}$ truncation floor. Exact knot queries (`WD_tau_25`, `DB_WD_tau_25`) match pure `f64` to $\le 5 \times 10^{-14}$.
- **`SPYRES` Behavior**: In `crates/spyres-interp2d/src/bicub_eval.rs`, `NumericsMode::Strict` (default) reproduces MESA `26.4.1`'s implicit-`f32` basis scalars (`xp`, `yp`, `cx`, `cy`, `hx2`, `hy2`, `z36th`) bit for bit (`0 ULP`). `NumericsMode::Fast` evaluates basis terms in pure `f64`. Post-baseline review of the upstream `f32` truncation is tracked in [#169](https://github.com/joshspeagle/SPYRES/issues/169) and [#161](https://github.com/joshspeagle/SPYRES/issues/161) (see also `known_gaps.toml` `#295`).

### 2.2 Missing Density Factor $\rho$ in `HELM` Mixed Density-Composition Derivatives (`dpepdda`, `dpepddz`)

- **Upstream Location**: `eos/private/helm_electron_positron.dek`, lines 566 to 567.
- **Root Cause**: `HELM` tabulates electron-positron pressure $P_{\mathrm{ele}}(\text{din}, T)$ against $\text{din} = Y_e \rho$ ($Y_e = \bar{Z}/\bar{A}$). Writing `dindd` $= Y_e$, `dindda` $= -\rho Y_e / \bar{A}$, `ww` $= \partial P_{\mathrm{ele}}/\partial\text{din}$, and `zz` $= \partial^2 P_{\mathrm{ele}}/\partial\text{din}^2$, differentiating $\partial P_{\mathrm{ele}}/\partial\rho = \text{ww}\,Y_e$ gives:

$$\frac{\partial^2 P_{\mathrm{ele}}}{\partial\rho\,\partial\bar{A}} = \frac{\partial\,\text{ww}}{\partial\text{din}}\frac{\partial\text{din}}{\partial\bar{A}}\,Y_e + \text{ww}\,\frac{\partial Y_e}{\partial\bar{A}} = (\text{zz}\cdot\text{din} + \text{ww})\,\text{dindda}$$

  Upstream lines 566 to 567 instead write:

  ```fortran
  dpepdda = (zz*dindd + ww)*dindda
  dpepddz = (zz*dindd + ww)*dinddz
  ```

  This replaces `din` ($= Y_e\rho$) with `dindd` ($= Y_e$), omitting a factor of $\rho$ whenever $\text{zz} \neq 0$.
- **`SPYRES` Resolution**: Safe Rust `HELM` evaluation in `crates/spyres-eos/src/helm/elec_pos.rs` preserves upstream lines 566 to 567. Across all `17` `HELM` test states (`1,360` values and derivatives) in `mesa_26_4_1_eos_oracles.tsv`, Safe Rust `"strict"` matches MESA `26.4.1` within $< 10^{-12}$. This check uses `zero_atol = 1e-14` on cancelled slots (`crates/spyres-eos/tests/eos/helm_core.rs`, `tests/physics/test_eos_wave3a2.py`).

### 2.3 Factored Analytical Basis Derivatives in `HELM` (`psi0`, `dpsi0`, `xpsi0`, `xdpsi0`)

- **Upstream Location**: `eos/private/helm_polynomials.f90` and `eos/private/helm_electron_positron.dek` (`psi0`, `dpsi0`, `ddpsi0`, `xpsi0`, `xdpsi0`).
- **Root Cause**: Naive unfactored automatic differentiation shifts by 1 to 2 ULPs ($\sim 2.2 \times 10^{-16}$) against MESA's factored Horner polynomials. Because `HELM` divides derivatives by $\Delta\rho^2$, a 1-ULP shift amplifies by $O(\Delta\rho^{-2}) \sim 10^{10}$ at $\rho \sim 10^{-6}\,\mathrm{g\,cm^{-3}}$.
- **`SPYRES` Resolution**: `crates/spyres-eos/src/helm/polynomials.rs` implements MESA's explicit analytical factored derivative functions (`dpsi0`, `ddpsi0`, `dddpsi0`, `xdpsi0`, `xddpsi0`, `xdddpsi0`) directly alongside `psi0` and `xpsi0`.

### 2.4 Near-Center Pressure Scale-Height Cap in `star/private/hydro_vars.f90`

- **Upstream Location**: `star/private/hydro_vars.f90` (`alt_scale_height`).
- **Root Cause**: Near the center ($r \to 0$), pressure scale height $H_P = P / (\rho g)$ diverges as $g = G m / r^2 \to 0$. Upstream MESA caps $H_P$ via:

$$H_P = \min\!\left(\frac{P}{\rho g},\, \sqrt{\frac{P}{G\rho^2}}\right)$$

  In innermost cores where $\sqrt{P/(G\rho^2)} < P/(\rho g)$, $H_P$ depends only on $(P, \rho)$, so $\partial H_P / \partial\ln r = 0$.
- **`SPYRES` Resolution**: `crates/spyres-star/src/hydro/vars.rs` implements the `alt_scale_height_flag` cap identically to upstream MESA. Radial Jacobian checks (`tests/physics/test_star_wave4_1.py`) test $\partial H_P / \partial\ln r \neq 0$ outside the central fallback core.

### 2.5 Thin-Zone Energy Scaling, Chemical Rate Floor, & Photospheric Table Boundaries (`star/test_suite`)

- **Upstream Locations**: `star/private/star_utils.f90:3678-3697` (`set_energy_eqn_scal`), `star/private/hydro_chem_eqns.f90:130` (`do1_chem_eqns`), and `star/private/hydro_vars.f90:779-1030` (`get_surf_PT`).
- **Root Cause**: Three scaling sensitivities affect Henyey conditioning on multi-thousand-zone stellar grids:
  1. In thin envelopes ($\Delta q_k \sim 10^{-13}$, $\Delta m_k \sim 10^{21}\,\mathrm{g}$), 1 ULP in $L_k - L_{k+1}$ over $\Delta m_k$ reaches $\sim 3.5 \times 10^{-4}$. `set_energy_eqn_scal` caps scaling at $(e_{\mathrm{start},k}\Delta m_k / E_{\mathrm{int,start}})\,\mathrm{dedt\_eqn\_r\_scale}$ (`1e8`), cancelling $\Delta m_k$ below $10^{-8}$ internal energy.
  2. `do1_chem_eqns` (`hydro_chem_eqns.f90:130`) scales abundance rates by $\max(\mathrm{min\_chem\_eqn\_scale}, \mathrm{x\_scale}_{j,k}/\Delta t)$ (`min_chem_eqn_scale = 1.0` $\mathrm{s^{-1}}$) so long steps do not inflate residual norms.
  3. At cool TP-AGB photospheres (`atm_option = 'table'`), $\partial\ln\kappa/\partial\ln\rho < -1$ flips the sign of $1 + (P_{\mathrm{surf}}/P_0)(\partial\ln\kappa/\partial\ln\rho)$.
- **`SPYRES` Resolution**: `crates/spyres-star/src/hydro/energy.rs` (`set_energy_eqn_scal`), `crates/spyres-star/src/hydro/eqns.rs` (`do1_chem_eqns`), and `crates/spyres-star/src/hydro/{vars.rs,brunt_surf.rs}` (`get_surf_PT`) implement all three behaviors identically to MESA `26.4.1`.

### 2.6 Hardcoded `1d-8` Newton Stopping Tolerance in `eos/private/eospt_eval.f90`

- **Upstream Locations**: `eos/private/eospt_eval.f90:180-191` (`Get_PT_Results_using_DT`) and `num/private/mod_root.f90:102` (`do_safe_root_with_guess`).
- **Root Cause**: Upstream `(P_gas, T) -> rho` inversion hardcodes `other_tol = 1d-8`, `logRho_tol = 1d-8`, and `max_iter = 20`. `do_safe_root_with_guess` stops as soon as $|y(x_i)| < \max(\epsilon_y, |\mathrm{d}y/\mathrm{d}x|\,\epsilon_x)$ for $x = \log_{10}\rho$ and $y(x) = \ln P_{\mathrm{gas}}(x) - \ln P_{\mathrm{gas,target}}$. Tightening `logRho_tol` beyond `1d-8` shifts converged densities by $\sim 5 \times 10^{-11}\,\mathrm{dex}$ and shifts the `atm/test/test_output` reference (`4.3649748642304882e-3`). On `mesa-FreeEOS_100z00x_CO` ($\rho = 100\,\mathrm{g\,cm^{-3}}, T = 10^7\,\mathrm{K}$), Newton step $i = 2$ hits $|y(x_2)| = 3.31 \times 10^{-10} < 2.30 \times 10^{-8}$. That yields $|\rho - \rho_{\mathrm{true}}|/\rho_{\mathrm{true}} = 1.44 \times 10^{-10}$.
- **`SPYRES` Resolution**: `crates/spyres-eos/src/eos_pt.rs` preserves MESA's `1d-8` stopping rule. Safe Rust `"strict"` matches all `40` `test1_eosPT` scalars (`eos/test/test_output`) to $< 10^{-12}$. It also matches `eosPT_get`, `eosPT_get_T`, `eosDT_get_T`, and `eosDT_get_Rho` oracle rows in `mesa_26_4_1_eos_oracles.tsv` within $< 10^{-12}$ to $< 10^{-8}$. See `crates/spyres-eos/tests/eos/{skye_inverse,dt_pt_golden}.rs`, `tests/physics/test_eos_wave3a3.py`, and `tests/physics/test_eos_wave3b1.py`. In `benchmarks/history_harness/known_gaps.toml`, 36 `test_gaps` remain across four issues. Twenty-one frozen-JAX vs. Rust diffs sit under [#295](https://github.com/joshspeagle/SPYRES/issues/295), including three `PC` `EXCOR7` and one `HELM` ideal-edge checks. [#286](https://github.com/joshspeagle/SPYRES/issues/286) tracks 8 on-demand `op_mono` checks, [#1410](https://github.com/joshspeagle/SPYRES/issues/1410) tracks 6 interior-knot unset-hint checks (`atm`, `ionization`), and [#1606](https://github.com/joshspeagle/SPYRES/issues/1606) tracks 1 `GYRE` `dgesvd` NaN sign-bit entry. Upstream `eos/defaults/eos.defaults:163` (`CMS` `include_radiation`) and `eos/defaults/eos.defaults:225-228` (`Get_Skye_alfa_simple` `real(4)` bounds) align under [#149](https://github.com/joshspeagle/SPYRES/issues/149).

### 2.7 Zeroed Secant Step `D = F2*(T4_0 - T4_0)/(F2 - F1)` in `RSP` `STAH` Anchor-Temperature Root Finder

- **Upstream Location**: `star/private/rsp_build.f90:675-676` and `star/private/rsp_build.f90:772` (`stah` and `get_T_estimate`).
- **Root Cause**: During `create_RSP_model`, `stah` solves for anchor shell mass $\Delta m_N$ where temperature hits $T_{\mathrm{anchor}} = 1.1 \times 10^4\,\mathrm{K}$ (`TH0_tol = 1d-8`). Line 772 computes `D = F2 * (T4_0 - T4_0) / (F2 - F1)`, which is identically `0.0d0`, reducing `stah` to pure bisection. Additionally, `get_T_estimate` uses `epsx = 1d-5, epsy = 1d-5` (`rsp_build.f90:675-676`). That introduces $\sim 2 \times 10^{-5}$ quantization jumps in $T_N(\Delta m_N)$ on low-$Z$ tables (`Z = 0.0014`).
- **`SPYRES` Note**: `crates/spyres-star/src/rsp/stah.rs` preserves upstream `epsx = 1e-5, epsy = 1e-5` inner steps and bisection updates (`crates/spyres-star/tests/rsp/rsp_build_lina.rs`; post-`#178` alignment review tracked in [#178](https://github.com/joshspeagle/SPYRES/issues/178)).

### 2.8 Turbulent Pressure ($w^4$), `Cp` Flux Limiter, and $\partial D_r / \partial w$ in `RSP2`

- **Upstream Locations**: `star/private/star_utils.f90:3334`, `star/private/star_utils.f90:3341-3342`, `star/private/star_utils.f90:3346` (`calc_Ptrb_ad_tw`), and `star/private/hydro_rsp2.f90:311,567,912,922`.
- **Root Cause**: Four defects exist in MESA `26.4.1`'s `RSP2` turbulent-convection solver:
  1. `calc_Ptrb_ad_tw` (`star_utils.f90:3341-3342`) multiplies `Ptrb_div_etrb` by `etrb = w^2` twice, producing dimensionally invalid `w^4` pressure. Line 3346 also omits `x_ALFAP = 2/3` from `Ptrb_start`, and line 3334 checks `RSP_nz_div_IBOTOM` instead of `RSP2_nz_div_IBOTOM`.
  2. `compute_PII_face` (`hydro_rsp2.f90:567`) sets `T_face = alfa*Cp_00 + beta*Cp_m1` instead of `alfa*T_00 + beta*T_m1` inside `use_TDC_enthalpy_flux_limiter`.
  3. `compute_Dr` (`hydro_rsp2.f90:912,922`) wraps `w_00` on line 912 yet multiplies by scalar `get_etrb(s, k)` on line 922, dropping $\partial D_r / \partial w_k$.
  4. `do1_turbulent_energy_eqn` (`hydro_rsp2.f90:311`) divides non-turbulent residual `w_00` by unwrapped trial `s% csound(k)`, dropping $(\ln\rho_k, \ln T_k)$ partials when trial $w_k \neq 0$.
- **Current Crate State (Aligned in `rsp2_ad.rs` Under `#178`)**:
  - All four `RSP2` items match MESA `26.4.1` in `crates/spyres-star/src/rsp/rsp2_ad.rs`. Specifically, `calc_ptrb_ad_tw` applies `w^4`, skips `X_ALFAP` in `ptrb_start`, and reads `rsp_nz_div_ibotom_cells` (`rsp2_ad.rs:377-413`). `compute_pii_face` sets `t_face = alfa * cp_00 + beta * cp_m1` under `use_tdc_enthalpy_flux_limiter` (`rsp2_ad.rs:563`). `compute_dr` multiplies by unwrapped scalar `pow2(w_val(m, k))` (`rsp2_ad.rs:732`), and `do1_turbulent_energy_eqn` divides `w_00` by scalar `model.csound[k]` (`rsp2_ad.rs:1045`).
  - Standalone helpers in `crates/spyres-star/src/rsp/rsp2.rs` retain physical `eval_rsp2_zone` ($\frac{2}{3}\alpha_p\rho w^2$) and explicit `t_face` in `eval_rsp2_face` (`tests/rsp/rsp2.rs`). Upstream cleanup remains tracked in [#178](https://github.com/joshspeagle/SPYRES/issues/178).

### 2.9 MLT Cubic Cancellation Near Marginal Convection (`mlt.f90`)

- **Upstream Location**: `turb/private/mlt.f90:132-151` (Cardano/Cox convective efficiency polynomial).
- **Root Cause**: Near marginal convective neutrality ($0 < \delta = a_0 B^3 \ll 1$), direct IEEE-754 `f64` cubic root evaluation cancels nearly equal terms. This causes positive-ULP spikes ($\Gamma \sim +10^{-16} \implies \zeta \to 1$) and discontinuous $\partial\nabla_T / \partial\ln T$ jumps when $0 < \delta \lesssim 10^{-12}$.
- **`SPYRES` Behavior**: `crates/spyres-turb/src/mlt.rs` evaluates the closed-form cubic root identically to upstream (`turb/private/mlt.f90:132-151`). A small-$\delta$ series departure was removed and recorded as deferred enhancement [#322](https://github.com/joshspeagle/SPYRES/issues/322).

### 2.10 Mass-Change Heating, Mass-Adjustment Clamping, and Stop-Condition Upstream Bugs

- **Upstream Locations**: `star/private/eps_mdot.f90:472-704`, `star/private/adjust_mass.f90:239-265`, `star/private/do_one_utils.f90:635,738-745,790-796`, and `star/private/history.f90:1956-1957`.
- **Upstream Behavior**: `adjust_mass` evaluates $\delta e_{\mathrm{tot}}$ in 128-bit `real(qp)` to avoid gravitational-potential cancellation. Upstream MESA `26.4.1` also contains three audited bugs tracked under [#169](https://github.com/joshspeagle/SPYRES/issues/169):
  1. `adjust_mass.f90:239-265` ([#263](https://github.com/joshspeagle/SPYRES/issues/263)): clamping against `min_star_mass_for_loss` or `max_star_mass_for_gain` leaves `s% xmstar` and `s% mstar` unclamped on the crossing step.
  2. `do_one_utils.f90:738-745` and `do_one_utils.f90:790-796` ([#264](https://github.com/joshspeagle/SPYRES/issues/264)): `mesa_error` aborts above `0.75 * peak_burn_vconv_div_cs_limit` before reaching the `>= limit` stop condition.
  3. `do_one_utils.f90:635` and `history.f90:1956-1957` ([#265](https://github.com/joshspeagle/SPYRES/issues/265)): `v_surf_div_v_kh` divides `v_surf` by `R_phot_Rsun / kh_timescale_yr` in mixed CGS/solar/year units.
- **`SPYRES` Note (`#159`)**: `crates/spyres-star/src/mesh/eps_mdot.rs` (`calculate_eps_mdot`, taking `AdjustMassRecord` and `eval_total_energy_profile`) computes $\Delta r_k$ and $\Delta\phi_k$ in `f64`. `crates/spyres-star/src/mesh/adjust_mass.rs`, `crates/spyres-star/src/evolve/termination.rs`, and `crates/spyres-star/src/io/history/eval.rs` reproduce `#263`, `#264`, and `#265` pending post-`v0.1.0` triage in [#169](https://github.com/joshspeagle/SPYRES/issues/169).

### 2.11 Swapped `(d_alfa_dlogT, d_alfa_dlogRho)` Arguments in `HELM`-to-Ideal Blend

- **Upstream Location**: `eos/private/eosdt_eval.f90:728` (`call get_helm_alfa`) and `eos/private/eosdt_eval.f90:749-750` (`subroutine get_helm_alfa`).
- **Root Cause**: `subroutine get_helm_alfa` declares `d_alfa_dlogT` before `d_alfa_dlogRho` (`eosdt_eval.f90:749-750`), while `eval_eosDT_helm_and_ideal` passes `(d_alfa_dlogRho, d_alfa_dlogT)` (`eosdt_eval.f90:728`). This swaps blend-weight derivatives across the edge ramp ($\log_{10}\rho \in [10.8, 10.9]$ and $\log_{10} T \in [2.9, 3.1]$ without $e^-e^+$ pairs).
- **`SPYRES` Behavior (`#176`, Review in `#169`)**: `crates/spyres-eos/src/blend_dt.rs` (`eval_lvl6`) reproduces MESA `26.4.1`'s swapped argument order without extra flags. It matches `eosdt_helm_ideal_hi_rho_blend` and `eosdt_helm_ideal_lo_t_noep_blend` oracle rows (`< 10^{-13}` in `"strict"` mode). Post-baseline disposition is tracked in [#169](https://github.com/joshspeagle/SPYRES/issues/169) and [#176](https://github.com/joshspeagle/SPYRES/issues/176).

---

## 3. Script-Generated Trajectory & Numerics Reports (`#142`, `#143`, `#165`, `#174`)

Hand-typed benchmark claims were removed during the repository audit ([#142](https://github.com/joshspeagle/SPYRES/issues/142)). All live benchmark tables are generated directly from repository manifests and logs:

- **End-to-End `test_suite` Status (`106` MESA `26.4.1` Cases)**: Published on [Live Progress Dashboard](progress-dashboard.md), [Case Status History](case-status-history.md), [Declared Known Gaps](known-gaps.md), and [`notes/audit/case_table.md`](https://github.com/joshspeagle/SPYRES/blob/main/notes/audit/case_table.md) ([#143](https://github.com/joshspeagle/SPYRES/issues/143), [#174](https://github.com/joshspeagle/SPYRES/issues/174)).
- **Module Coverage & `Fast` vs. `Strict` Numerics (`#165`)**: Published on [Port Coverage Map](coverage-map.md) and [`notes/audit/fast_vs_strict.md`](https://github.com/joshspeagle/SPYRES/blob/main/notes/audit/fast_vs_strict.md) (`scripts/audit/generate_fast_vs_strict_report.py`).

---

## Programmatic Tolerance Comparison Example

```python
import numpy as np

# Compare two 64-bit thermodynamic arrays against a relative tolerance bound
ref = np.array([1.43822426e02, 5.68883671e03], dtype=np.float64)
val = ref * (1.0 + 2.0e-15)
max_rel = float(np.max(np.abs(val - ref) / np.abs(ref)))
assert max_rel <= 1.0e-12
print(f"Relative tolerance check passed: max_rel_err = {max_rel:.3e}")
```
