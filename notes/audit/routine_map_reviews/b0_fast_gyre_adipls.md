# Independent Review of `B0-fast-gyre-adipls` Routine Maps (`gyre` + `adipls`)

- **Proposal / Branch:** `b0-fast-gyre-adipls` (base commit `8c6dfaa5`, part of `#1100`).
- **Upstream:** `MESA 26.4.1` (`gyre/`: `983` routines across `171` files; `adipls/`: `221` routines across `133` files; `1,204` total).
- **Parity Issues:** `#1175` (`gyre` `scale_` checked `i32` overflow panic + `adipls` `kiner` uninit/stale-common divergence), plus existing `#170`, `#171`, `#1156`.
- **Sampling & Empirical Method (`seed = 20261206`):**
  - **`gyre` (`983` routines):** Pass 2 (`libgyre.a` Fortran-vs-Rust probes) exhaustively tested `41/41` surviving `full` claims (`37` PASS at `0`-bit diff; **`4` over-claims demoted to `partial`**: `ext_real_m.fypp::scale_`, `ext_complex_m.fypp::scale_`, `rad_eqns_m.fypp::stencil`, `rad_trans_m.fypp::stencil`), plus `40` `Random(20261206)` non-full rows (`20` `partial`, `8` `na`, `12` `unmapped`): `0` under-claims, `0` wrong targets, `0` not ported. Added `freq_shift_context_` (`partial`); preserved omission of `3` ambiguous duplicate `routine_key` templates (`solve_root_${S}$_`, `narrow_bracket_${S}$_`, `expand_bracket_${S}$_`) in `root_m.fypp` for `routine_gate` compliance (`37` `full`, `247` `partial` mapped, `25` `na` incl `12` `USE_GYRE=NO` `stub` entries, `674` `unmapped`).
  - **`adipls` (`221` routines):** Pass 2 (`libadipls.a` Fortran-vs-Rust probes) exhaustively tested `9/9` surviving `full` claims (`8` PASS; **`1` over-claim demoted to `partial`**: `kiner.n.d.f::kiner`), plus `36` `Random(20261206)` non-full rows (`14` `partial`, `8` `na`, `14` `unmapped`): `0` under-claims, `0` wrong targets, `0` not ported. Raised `srdist.c.d.f` and `res_adipar.c.d.f` from `absent` to `partial`, and retargeted `setups_adi.c.d.f::setups_adi` to `crates/spyres-adipls/src/rhs.rs::setups_adi`.

| Module | Total | Final `full` | Final `partial` | Final `na` | Final `unmapped` | Pass 2 `full` Over-Claims | Manifest Adjustments |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `gyre` | `983` | `37` | `247` | `25` | `674` | `4` (`ext_{real,complex}::scale_`, `rad_{eqns,trans}::stencil`) | `1` new (`freq_shift_context_`); `5` `root_m` dup keys omitted |
| `adipls` | `221` | `8` | `40` | `32` | `141` | `1` (`kiner`) | `2` `absent->partial` (`srdist`, `res_adipar`), `1` target fix (`setups_adi`) |
| **Total** | **`1204`** | **`45`** | **`287`** | **`57`** | **`815`** | **`5`** | **`2` raised files** |

## Sampled `full` Audit (`50/50` Probed vs `libgyre.a` / `libadipls.a`)

| Module | Routine | Verdict | Notes |
| :--- | :--- | :--- | :--- |
| `gyre` | `gyre/gyre/src/context/context_m.fypp::omega_c_r_` | `PASS` | Exact formula `omega - f64::from(self.m) * omega_rot`; 60/60 `CX_OMC_*` probes (m=0,1,-2,1e6; +/-0.0, +Inf, +qNaN) match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::op_minus_cx_` | `PASS` | Exact negation `Cplx(-re, -im)` keeping `e`; 16/16 direct bit-identical `ECD_NEG_*` probes match `libgyre.a` with 0 bit diffs (16/16 also test +/-0.0, +/-Inf, +/-qNaN; ER/EC input- |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::op_eq_cx_cx_` | `PASS` | Exact `self.e == that.e && self.f.feq(that.f)`; 512/512 direct bit-identical `ECD_EQ_{S,D}_*` probes (incl. +/-0.0, Inf, qNaN) match `libgyre.a` with 0 diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::real_` | `PASS` | Calls `self.to_cplx().re` matching Fortran `REAL(cmplx(cx))`; 80/80 `ECD_REAL_*` + `EC_REAL_IMIN` probes (e in [-2^31..2000], +/-0.0, +/-Inf, +/-qNaN) match `libgyre.a` with 0 bit  |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::cmplx_` | `PASS` | Exact `e >= MINEXPONENT` vs clamped subnormal scaling; 80/80 `ECD_CPLX_*` + `EC_CPLX_IMIN` probes match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::valid_` | `PASS` | Exact `re.abs() >= 0.5 && re.abs() < 1.0` matching `abs(REAL(cx%f)) >= 0.5 .AND. < 1.0` (`ext_complex_m.fypp:680`); 16/16 `ECD_VAL_*` probes (incl. (0.5, 5.0)->T, (0.25, 0.75)->F,  |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::conjg_` | `PASS` | Exact `Cplx(re, -im)` keeping `e`; 16/16 `ECD_CONJ_*` probes match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::scale_` | `OVER_CLAIM` | ext_complex.rs:117 computes `self.e + de` using checked signed i32 addition without `.wrapping_add(de)`, panicking (`attempt to add with overflow`) in Rust dev/test profile on extr |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::op_minus_rx_` | `PASS` | Exact `-self.f` keeping `e`; 15/15 direct bit-identical `ERD_NEG_*` probes match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::op_eq_rx_rx_` | `PASS` | Exact `self.e == that.e && self.f == that.f`; 450/450 direct `ERD_EQ_*` probes match `libgyre.a` with 0 diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::op_lt_rx_rx_` | `PASS` | Exact zero-branch + `1.0_f64.copysign(f)` sign-bit comparison matching Fortran `SIGN(1._RD, f)` even on +/-qNaN and +/-sNaN; 450/450 `ERD_LT_*` probes match `libgyre.a` with 0 diff |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::op_gt_rx_rx_` | `PASS` | Exact `that.lt(self)`; 450/450 `ERD_GT_*` probes match `libgyre.a` with 0 diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::op_le_rx_rx_` | `PASS` | Exact `!self.gt(that)`; 450/450 `ERD_LE_*` probes match `libgyre.a` with 0 diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::op_ge_rx_rx_` | `PASS` | Exact `!self.lt(that)`; 450/450 `ERD_GE_*` probes match `libgyre.a` with 0 diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::real_` | `PASS` | Exact `e >= MINEXPONENT` vs clamped subnormal `powi_var(2.0, ...)`; 75/75 `ERD_REAL_*` + `ER_REAL_IMIN/IMIN1/SUB1/SUB2/MINN` probes match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::valid_` | `PASS` | Exact `f.abs() >= 0.5 && f.abs() < 1.0`; 15/15 `ERD_VAL_*` probes (incl. 0.25, 1.0, -1.0, +/-Inf, +/-NaN) match `libgyre.a` with 0 diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::abs_` | `PASS` | Exact `f.abs()` keeping `e`; 15/15 `ERD_ABS_*` probes match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::max_` | `PASS` | Exact `copysign` + exponent/mantissa comparison matching Fortran `SIGN` + `MAX` on all signed zeros and NaNs; 450/450 `ERD_MAX_*` probes match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::min_` | `PASS` | Exact `ExtR::max(a.negate(), b.negate()).negate()`; 450/450 `ERD_MIN_*` probes match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::scale_` | `OVER_CLAIM` | ext_real.rs:95 computes `self.e + de` using checked signed i32 addition without `.wrapping_add(de)`, panicking (`attempt to add with overflow`) in Rust dev/test profile on valid `e |
| `gyre` | `gyre/gyre/src/grid/grid_m.fypp::pt_i` | `PASS` | Exact `self.pt[0]` (empty grid panic is Rule 6(a)/(b) OOB guard); all GR1/GR2/GR3 probes match with 0 diffs. |
| `gyre` | `gyre/gyre/src/grid/grid_m.fypp::pt_o` | `PASS` | Exact `self.pt[n - 1]` (empty grid panic is Rule 6(a)/(b) OOB guard); all GR1/GR2/GR3 probes match with 0 diffs. |
| `gyre` | `gyre/gyre/src/grid/grid_m.fypp::s_i` | `PASS` | Exact `self.pt_i().s`; all GR1/GR2/GR3/GRNEG probes match with 0 diffs. |
| `gyre` | `gyre/gyre/src/grid/grid_m.fypp::s_o` | `PASS` | Exact `self.pt_o().s`; all GR1/GR2/GR3/GRNEG probes match with 0 diffs. |
| `gyre` | `gyre/gyre/src/grid/grid_m.fypp::x_i` | `PASS` | Exact `self.pt_i().x`; all GR1/GR2/GR3 probes match with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/grid/grid_m.fypp::x_o` | `PASS` | Exact `self.pt_o().x`; all GR1/GR2/GR3 probes match with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/grid/grid_m.fypp::j_s_i` | `PASS` | Exact 1-based first index with `s`, or `n + 1` when absent; GR1_JSI_99, GR2_JSI_{-1..5}, GRNEG_JSI_* match with 0 diffs. |
| `gyre` | `gyre/gyre/src/grid/grid_m.fypp::j_s_o` | `PASS` | Exact 1-based last index with `s`, or `0` when absent; GR1_JSO_99, GR2_JSO_{-1..5}, GRNEG_JSO_* match with 0 diffs. |
| `gyre` | `gyre/gyre/src/matrix/block_sysmtx_m.fypp::block_sysmtx_${S}$_` | `PASS` | Generic `BlockSysmtx<T>::new` covers both `rt` (`f64`) and `ct` (`Cplx`), matching n=0,1,3 det/soln probes (`29/29` SMR/SMC 0 bit diffs); omitted `@:CHECK_BOUNDS` is compiled off i |
| `gyre` | `gyre/gyre/src/matrix/block_sysmtx_m.fypp::set_B_i_${S}$_` | `PASS` | Generic col-major slice copy `Rule 6(b)/(d)` (`copy_from_slice` length mismatch panics in lieu of UB); SMR/SMC det & soln match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/matrix/block_sysmtx_m.fypp::set_B_o_${S}$_` | `PASS` | Generic col-major slice copy `Rule 6(b)/(d)`; SMR/SMC det & soln match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/mode/wave_m.fypp::x` | `PASS` | Exact 1-based `self.gr.pt[j - 1].x` (`Rule 6(b)` OOB panic); 4/4 direct `WD_X_*` probes and 6/6 modes match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/mode/wave_m.fypp::y_i` | `PASS` | Exact `self.scl * self.y_c[(i - 1) + 6 * (j - 1)]`; 24/24 direct bit-identical `WD_YI_*` probes match `libgyre.a` with 0 bit diffs (1-2 ULP diffs in full solver MODE_{2,4} originat |
| `gyre` | `gyre/gyre/src/mode/wave_m.fypp::Yt_2` | `PASS` | Exact `self.y_i(2, j) - self.y_i(1, j)`; 4/4 direct bit-identical `WD_YT2_*` probes and MODE_{1,3,5,6} match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/rad/rad_eqns_m.fypp::stencil` | `OVER_CLAIM` | rad.rs:227-252 calls four `partial` callees (`ml.check`, `ml.is_vacuum`, `ml.coeff`, and `self.tr.stencil`), returns `Result<(), GyreError>` (`Err(GyreError::Assert)` on vacuum poi |
| `gyre` | `gyre/gyre/src/rad/rad_trans_m.fypp::stencil` | `OVER_CLAIM` | rad.rs:67-86 calls four `partial` callees (`ml.check` -> `check_model`, `ml.is_vacuum` -> `is_vacuum`, `ml.coeff` -> `coeff`, `ml.dcoeff` -> `dcoeff`), returns `Result<(), GyreErro |
| `gyre` | `gyre/gyre/src/rad/rad_trans_m.fypp::G_jcd_` | `PASS` | Private helper `[1.0, 0.0, 0.0, 1.0 / (c_1 * sq(omega))]` matching `rad_trans_m.fypp:360-392`; 64/64 `TR_JCD_E21_*` probes across center/interior/surface & omega=0,0.7,2.3,1e160 ma |
| `gyre` | `gyre/gyre/src/rad/rad_trans_m.fypp::H_jcd_` | `PASS` | Private helper `[1.0, 0.0, 0.0, c_1 * sq(omega)]` matching `rad_trans_m.fypp:454-486`; 64/64 `TR_JCD_H_*` + 32/32 `TR_JCD_VARS_*` match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/rad/rad_trans_m.fypp::dH_jcd_` | `PASS` | Private helper `[0.0, 0.0, 0.0, c_1 * dc_1 * sq(omega)]` matching `rad_trans_m.fypp:547-580`; 64/64 `TR_JCD_EQ0_*` + 64/64 `TR_JCD_EQ1_*` match `libgyre.a` with 0 bit diffs. |
| `gyre` | `gyre/gyre/src/rot/null_rot_m.fypp::l_e_${S}$_` | `PASS` | Consolidated private helper `rt_l_e` (`Rule 6(d)` covers both `rt`/`ct` returns); 14/14 `NR_LE_{R,C}_*` probes (l=0,1,2,10,-1,46340,46341) match `libgyre.a` with 0 bit diffs in deb |
| `gyre` | `gyre/gyre/src/rot/null_rot_m.fypp::lambda_${S}$_` | `PASS` | Consolidated private helper `rt_lambda` (`Rule 6(d)` covers both `rt`/`ct` returns); 12/12 `NR_LAM_{R,C}_1..6` probes (l=0,1,2,10,-1,46340) match `libgyre.a` with 0 bit diffs. Cave |
| `adipls` | `adipls/adipack.c/adipls/adirhs.c.d.f:1-252::adirhs` | `PASS` | vectors=12, exact=12; iplneq=1 (incl els=0), radial el<=1e-6_f32 (0, exact 1e-6_f32, +1 ULP), Cowling nonradial, full nonradial, iturpr in {0,1,2,8}, anres={0,0.35,0.75}, irotsl=1  |
| `adipls` | `adipls/adipack.c/adipls/kiner.n.d.f:1-85::kiner` | `OVER_CLAIM` | vectors=16, exact=14, divergent=2; nn1_iekinr1_lir_err: libadipls.a=0000000000000000 (uninitialized stack yi on lir error -1) vs Rust=fff8000000000000 (let _ = lir(...) leaves yi=[ |
| `adipls` | `adipls/adipack.c/adipls/sclasl.c.d.f:1-45::sclasl` | `PASS` | vectors=6, exact=6; spherical el=2 (icxm=0), el=15.0 (icxm=0), el=15.0+1 ULP (icxm=1), plane-parallel iplneq=1, nw1>nev1 noop, x=-0.0 / y=-0.0 / qNaN / +-Inf. |
| `adipls` | `adipls/adipack.c/adipls/setssm.n.d.f:1-59::setssm` | `PASS` | vectors=10, exact=10; Stateful csmodp=[-1;4] sequence across first reset, repeated model, cs(21)<=0 (-0.0, NaN), cs(27)<=0 (16.666666667/cs(25) incl cs(25)=0), exact 1e-5_f32 thres |
| `adipls` | `adipls/adipack.c/adipls/sigscn.c.d.f:443-480::signw_pg` | `PASS` | vectors=11, exact=11; Stateful isig=1,2,3,10,-1 sequence, sig1=-0.0, sig1=sig2 (beta=0 -> Inf/NaN), iscan=1 (div 0), qNaN, sNaN (quiesced identically 7ff8000000000001), +Inf. |
| `adipls` | `adipls/adipack.c/adipls/xlmult.d.f:1-122::xlmult` | `PASS` | vectors=35, exact=35; Stateful samex caching across y=+-0.0 early exit, negative x (odd/even/frac/+-2^31/+-2^31+-1/+-Inf/3e9 el), x=+-0.0 (el<0->-2, el==0->y, el>0->0, el=NaN->0),  |
| `adipls` | `adipls/adipack.c/gensr/notwin.d.f:1-21::notwin` | `PASS` | vectors=16, exact=16; xw1>xw2, xw1==xw2, +-1 ULP boundaries, -0.0/+0.0, +-Inf, qNaN & sNaN in x/xw1/xw2. |
| `adipls` | `adipls/adipack.c/gensr/notwni.f:1-12::notwni` | `PASS` | vectors=9, exact=9; kw1>kw2, kw1==kw2, inclusive/exclusive bounds, i32::MIN/i32::MAX. |
| `adipls` | `adipls/adipack.c/gensr/store.d.f:1-21::store` | `PASS` | vectors=3, exact=3; n=0 noop (canary preserved), n=1 sNaN bit preservation (7ff0000000000001), n=6 (+0.0, -0.0, subnormal, +-Inf, -qNaN). |

## Sampled Non-Full Audit (`gyre`: `40`, `adipls`: `36`)

| Module | Routine | Class | Verdict |
| :--- | :--- | :--- | :--- |
| `gyre` | `gyre/gyre/src/mode/mode_m.fypp::mode_t_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/rad/rad_bound_m.fypp::build_regular_i_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/ad/ad_eqns_m.fypp::xA` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/nad/nad_diff_m.fypp::nad_diff_t_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::ext_ct_r_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/model/evol_model_m.fypp::Delta_g` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/rad/rad_diff_m.fypp::build` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/ext/ext_complex_m.fypp::split_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/matrix/block_sysmtx_m.fypp::factor_${S}$_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/par/osc_par_m.fypp::read_osc_par` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/rad/rad_diff_m.fypp::rad_diff_t_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/rad/rad_trans_m.fypp::H_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/ext/ext_real_m.fypp::op_minus_rx_rx_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/forum/src/lib/order_m.fypp::unique_indices_${suffix}$_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/nad/nad_bound_m.fypp::stencil_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/diff/diff_factory_m.fypp::diff_${S}$_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/ad/ad_bound_m.fypp::build_vacuum_o_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/interp/cubic_interp_m.fypp::dpsi_dt_` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/mode/wave_m.fypp::lambda` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/par/scan_par_m.fypp::read_scan_par` | `partial` | `CONFIRMED_PARTIAL` |
| `gyre` | `gyre/gyre/src/forum/src/lib/cinter_m.fypp::f_c_string_ptr_` | `na` | `CONFIRMED_NA` |
| `gyre` | `gyre/gyre/src/common/util_m.fypp::set_log_level` | `na` | `CONFIRMED_NA` |
| `gyre` | `gyre/public/gyre_mesa_m_stub.f90::final` | `na` | `CONFIRMED_NA` |
| `gyre` | `gyre/public/gyre_mesa_m_stub.f90::freq` | `na` | `CONFIRMED_NA` |
| `gyre` | `gyre/public/gyre_mesa_m_stub.f90::set_constant_c_` | `na` | `CONFIRMED_NA` |
| `gyre` | `gyre/gyre/src/lib/gyre_mesa_m.fypp::final` | `na` | `CONFIRMED_NA` |
| `gyre` | `gyre/gyre/src/forum/src/lib/cinter_m.fypp::c_f_len_arr_` | `na` | `CONFIRMED_NA` |
| `gyre` | `gyre/gyre/src/output/hdf_writer_m.fypp::final` | `na` | `CONFIRMED_NA` |
| `gyre` | `gyre/gyre/src/output/hdf_writer_m.fypp::count` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/mode/wave_m.fypp::tau_tr` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/model/gsm_file_m.fypp::read_gsm_data::read_gsm_data_v1_00_` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/math/minim_m.fypp::narrow_bisect_${S}$_` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/math/intrinsic/math_m.fypp::tanpi_${S_X}$_` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/grid/grid_weights_m.fypp::geo_weights::geom_func_` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/forum/src/lib/hdf5io_m.fypp::hdf5io_t_file_` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/mode/wave_m.fypp::E_g` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/frontend/tools/build_tar_fit.fypp::build_tar_fit` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/model/evol_model_m.fypp::P` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/model/anapoly_5_1_model_m.fypp::coeff_U_D` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `gyre` | `gyre/gyre/src/output/txt_writer_m.fypp::write_${S}$_1` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/gensr/zero.d.f::zero` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/geninh.d.f::geninh` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/sigint.n.d.f::sigint` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/signew.n.d.f::signew` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.c.f::ofiles` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/sigscn.c.d.f::sigscn` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/stevft.n.d.f::stevft` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/setups_adi.c.d.f::leqdet` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adiajobs/sr/srdist.c.d.f::srdist` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/setups_adi.c.d.f::setups_adi` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.c.f::nscfil` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/varfrq.n.d.f::varfrq` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/res_adimod.c.d.f::res_adimod` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/adipls/adipls.c.d.f::adipls` | `partial` | `CONFIRMED_PARTIAL` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.c.f::close_file` | `na` | `CONFIRMED_NA` |
| `adipls` | `adipls/adipack.c/gensr/blstio.f::blstio` | `na` | `CONFIRMED_NA` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.c.f::stfile` | `na` | `CONFIRMED_NA` |
| `adipls` | `adipls/adipack.c/adipls/nrtssl.d.f::printw` | `na` | `CONFIRMED_NA` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.c.f::dmpfil` | `na` | `CONFIRMED_NA` |
| `adipls` | `adipls/adipack.c/gensr/skpcom.f::skpcom` | `na` | `CONFIRMED_NA` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.c.f::openfs` | `na` | `CONFIRMED_NA` |
| `adipls` | `adipls/adipack.c/adipls/adipls.c.d.f::dump_csumma` | `na` | `CONFIRMED_NA` |
| `adipls` | `adipls/adipack.c/gensr/craysub.d.f::saxpy` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.f::openf` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/adipls/nrkm.d.f::nrkm` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/gensr/craysub.d.f::ismax` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/adiajobs/sr/setssm.d.f::setssm` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/adiajobs/setexec.d.f::wrtssm` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/adiajobs/freqdif.d.f::rnekin` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/adipls/decicd.d.f::decicd` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/adiajobs/scan-ssm.d.f::main` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/gensr/craysub.d.f::ismin` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/adipls/sph.d.f::rhskdbsph` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.f::close_file` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/adiajobs/asymp-scale.d.f::main` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `adipls` | `adipls/adipack.c/gensr/ofiles.f::ofiles` | `unmapped` | `CONFIRMED_UNMAPPED` |
