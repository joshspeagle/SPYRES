# Independent Review of `B0-fast-rates-net` Routine Maps (`rates` + `net`)

- **Proposal / Branch:** `b0-fast-rates-net` (base commit `31701ea1`, part of `#1100`).
- **Upstream:** `MESA 26.4.1` (`rates/`: `477` routines across `26` files; `net/`: `195` routines across `16` files; `672` total).
- **Consolidated Parity Issues:** `#1169` (`rates`), `#1170` (`net`), plus existing `#744`, `#773`, `#826`, `#896`, `#1020`.
- **Sampling & Empirical Method (`seed = 20261206`):**
  - **`rates` (`477` routines):** Pass 2 (`librates.a` + `libchem.a` Fortran-vs-Rust binary probes) exhaustively tested `19/19` surviving `full` claims (`17` PASS at `0`-ULP across finite/cutoff/`±0`/`±Inf`; **`2` over-claims**: `rates_initialize.f90::{is_pp_reaction, is_cno_reaction}` trailing-blank `character(len=*) ==` mismatch in `crates/spyres-net/src/reaction_synth.rs:98-139,304-307`), plus `40` `Random(20261206)` non-full rows (`20` `partial`, `5` `na`, `15` `unmapped`): `0` under-claims, `0` wrong targets, `0` not ported.
  - **`net` (`195` routines):** Pass 2 (`libnet.a` Fortran-vs-Rust probes) exhaustively tested `3/3` surviving `full` claims (`approx21_eval_PPII_fraction` `26/26`, `approx21_pa_pg_fractions::set1` `27/27`, `eval_fe56ec_fake_factor` `25/25`: `3/3` PASS), plus `43` non-full checks (`36` `Random(20261206)`: `20` `partial`, `8` `na`, `8` `unmapped`; `7` extra): `0` over-claims, `0` under-claims, `0` wrong targets, `0` not ported. Retargeted `approx21_pa_pg_fractions::set1` to `crates/spyres-net/src/approx21_rates.rs::set1` and lowered the `4` empty `burner_*.inc` callback include files to `status = "absent"` (`files = []` raised from `absent` to `partial`).

| Module | Total | Final `full` | Final `partial` | Final `na` | Final `unmapped` | Pass 2 `full` Over-Claims | Non-Full Issues |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rates` | `477` | `17` | `209` | `45` | `206` | `2` (`is_pp_reaction`, `is_cno_reaction`) | `0` |
| `net` | `195` | `3` | `121` | `32` | `39` | `0` | `0` (`1` target fix + `4` `burner_*.inc -> absent`) |
| **Total** | **`672`** | **`20`** | **`330`** | **`77`** | **`245`** | **`2`** | **`0`** |

## Sampled `full` Audit (`22/22` Probed vs `librates.a` / `libnet.a`)

| Module | Routine | Verdict | Notes |
| :--- | :--- | :--- | :--- |
| `rates` | `rates/private/eval_psi.f90::fd_integral` | `PASS` | Pure 3-line wrapper calling verified spyres_eos::gauss_fermi::dfermi(dk, y.val, 0.0) and multiplying [df_dy * y.d1[0], df_dy * y.d1[1]]; pro |
| `rates` | `rates/private/pycno.f90::FL_epsnuc_3alf` | `PASS` | Exact Fushiki & Lamb (1987) constants, powers, u<1 strong-screening and u>=1 pycnonuclear regime branches (5.458e3>r6t, 1.836e4>r6t), r/g1/g |
| `rates` | `rates/private/ratelib.f90::rate_pep_fxt` | `PASS` | Exact LOW_T9_PP_CUTOFF (1e-5) and t9 <= 3.0 branch constants (1.36e-20, 3.380, 0.729, 9.82, 7.3824387e-21); 33 finite/boundary/raw-T_Factors |
| `rates` | `rates/private/ratelib.f90::rate_dpg_fxt` | `PASS` | Exact LOW_T9_PP_CUTOFF (1e-5) and aa/bb/rev constants (2.24e3, 3.720, 0.112, 3.38, 2.65, 1.63e10, 63.750); 33 finite/boundary/raw-T_Factors  |
| `rates` | `rates/private/ratelib.f90::rate_png_fxt` | `PASS` | Exact LOW_T9_PP_CUTOFF (1e-5) and aa/rev polynomial constants (0.8504, 0.4895, 0.09623, 8.471e-3, 2.80e-4, 4.742e4, 4.71e9, 25.82); 33 finit |
| `rates` | `rates/private/ratelib.f90::rate_hep_fxt` | `PASS` | Exact LOW_T9_PP_CUTOFF (1e-5) and t9 <= 3.0 branch constants (8.78e-13, 6.141, 5.9733434e-15); 33 finite/boundary/raw-T_Factors probes again |
| `rates` | `rates/private/ratelib.f90::rate_he3ng_fxt` | `PASS` | Exact LOW_T9_CUTOFF (1e-3) and term/rev constants (6.62, 905.0, 2.61e10, 238.81); 33 finite/boundary/raw-T_Factors probes against librates.a |
| `rates` | `rates/private/ratelib.f90::rate_be7em_fxt` | `PASS` | Exact LOW_T9_PP_CUTOFF (1e-5) and (1e-3..=3.0).contains(&tf.t9) branch constants (0.0027, 2.515e-3, 0.537, 3.86, 1.34e-10); 33 finite/bounda |
| `rates` | `rates/private/ratelib.f90::rate_b8ep` | `PASS` | Exact constant (LN2 / 0.77, 0.0) matching upstream MESA; 33 probes against librates.a::__ratelib_MOD_rate_b8ep yield 0 bit diffs across ever |
| `rates` | `rates/private/ratelib.f90::rate_o16pg_nacre` | `PASS` | Resolves r1b vs r1a tension consistently under Refined Rule 6 (matching eos Confirm R1/R2 quiet-NaN precedent): private callee rnacre_rev(tf |
| `rates` | `rates/private/ratelib.f90::rate_o16o16g_fxt` | `PASS` | Exact LOW_T9_CUTOFF (1e-3) and 0.10 * rate_o16o16_fxt constants (7.10e36, 135.93, 0.629, 0.445, 0.0103, 0.10); 33 probes against librates.a: |
| `rates` | `rates/private/ratelib.f90::rate_ne20pg_nacre` | `PASS` | Exact LOW_T9_CUTOFF (1e-3) and gs/bb/rev constants; checked .min(1.0) at ratelib.rs:462 explicitly: bb depends solely on (t9, t9i), both of  |
| `rates` | `rates/private/ratelib.f90::get_partition_fcn_indx` | `PASS` | Exact T_PART[24] table and 8-step binary search preserving upstream missing early return for T9 > 10.0; 25 probes across grid points, adjace |
| `rates` | `rates/private/ratelib.f90::ecapnuc` | `PASS` | Exact const_def constants (ME, CLIGHT, KERG, LN2, PI2) and QN1/QN2/FT literals, t9 < 1e-3 // rho < 1e-9 // etakep < -50.0 cutoffs, eta <= 68 |
| `rates` | `rates/private/rates_initialize.f90::is_pp_reaction` | `OVER_CLAIM` | Resolves r3 tension under Refined Rule 6: upstream rates_initialize.f90:462-475 uses Fortran character(len=*) == which ignores trailing blan |
| `rates` | `rates/private/rates_initialize.f90::is_cno_reaction` | `OVER_CLAIM` | Resolves r3 tension under Refined Rule 6: upstream rates_initialize.f90:478-502 uses Fortran character(len=*) == ignoring trailing blanks (C |
| `rates` | `rates/public/rates_lib.f90::eval_salpeter_screening` | `PASS` | Unpacks Screen_Info fields (temp, den, zbar, abar, z2bar) and omits unused constant ierr=0 under Rule 6(2)/(6)(d); exact 1.88e8 formula and  |
| `rates` | `rates/public/rates_lib.f90::eval_ecapnuc_rate` | `PASS` | Thin public upstream wrapper forwarding directly to verified ecapnuc; mapped to crates/spyres-rates/src/ecapnuc.rs::eval_ecapnuc_rate, match |
| `rates` | `rates/public/rates_lib.f90::eval_FL_epsnuc_3alf` | `PASS` | Thin public upstream wrapper forwarding directly to verified FL_epsnuc_3alf; mapped to crates/spyres-rates/src/pycno.rs::eval_fl_epsnuc_3alf |
| `net` | `net/private/net_approx21.f90:1547-1559::approx21_eval_PPII_fraction` | `PASS` | vectors=26, hex_matches=26; 1e-50 - 1 ULP (0x359633199e1b3018 -> 0.5), == 1e-50 (1.0), +1 ULP (1.0); -0.0 + +0.0 -> 0.5; r2=-0.0 with rsum>=1e-50 -> -0.0 (0x8000000000000000) |
| `net` | `net/private/net_approx21.f90:250-278::approx21_pa_pg_fractions::set1` | `PASS` | vectors=27, hex_matches=27; Exercised via approx21_pa_pg_fractions slot irr1 (iralpg/iralpa); 81/81 64-bit IEEE-754 outputs match bit-for-bit across Fortran libnet.a, Rust debug, and Rust release. port_manife |
| `net` | `net/private/net_approx21.f90:3328-3336::eval_fe56ec_fake_factor` | `PASS` | vectors=25, hex_matches=25; objdump of net_approx21.o (__net_approx21_MOD_eval_fe56ec_fake_factor) confirms `comisd (%rsi), %xmm0; jb 0.0; movsd (%rdi), %xmm0` matches Rust `if temp >= min_t { fe56ec_fake_fac |

## Sampled Non-Full Audit (`rates`: 40, `net`: 36+7)

| Module | Routine | Class | Verdict |
| :--- | :--- | :--- | :--- |
| `rates` | `rates/private/reaclib_eval.f90::do_reaclib_lookup` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/load_ecapture.f90::load_ecapture_transitions_list` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/public/rates_lib.f90::is_weak_reaction` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::rate_he3he4_nacre` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/suzuki_tables.f90::private_load_suzuki_tables` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::rate_na23pa_jina` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/raw_rates.f90::get_interp_table` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::rate_o16o16_jina` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::rate_ti44ap_jina` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/public/rates_lib.f90::get_raw_rate` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::rate_fe54an_jina` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/eval_coulomb.f90::mui_coulomb_DGC1973` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::try1_reaclib_2_4` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/screen_chugunov.f90::eval_screen_chugunov` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::rate_n14pg_nacre` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/load_ecapture.f90::load_ecapture_data` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::try1_reaclib_4_2` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/rates_initialize.f90::rate_from_file` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/suzuki_tables.f90::interpolate_suzuki_table::do_linear_interp` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/private/ratelib.f90::rate_na23pg_jina` | `partial` | `CONFIRMED_PARTIAL` |
| `rates` | `rates/public/rates_def.f90::reaclib_init` | `na` | `CONFIRMED_NA` |
| `rates` | `rates/private/ratelib.f90::show_nacre_terms` | `na` | `CONFIRMED_NA` |
| `rates` | `rates/private/suzuki_tables.f90::private_load_suzuki_tables::failed` | `na` | `CONFIRMED_NA` |
| `rates` | `rates/public/rates_def.f90::create_ecapture_dict_key` | `na` | `CONFIRMED_NA` |
| `rates` | `rates/public/rates_lib.f90::rates_shutdown` | `na` | `CONFIRMED_NA` |
| `rates` | `rates/private/ratelib.f90::rate_ne22pg_jina` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/ratelib.f90::rate_s32ap_fxt` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/ratelib.f90::rate_fe52ag_fxt` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/ratelib.f90::rate_cr48ag_fxt` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/ratelib.f90::rate_c12c12_fxt` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/weaklib_tables.f90::setup_weaklib_table::create_pm_T9_interpolant` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/ratelib.f90::rate_mg24ap_fxt` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/ratelib.f90::rate_c13pg_jina` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/ratelib.f90::rate_s32ag_fxt` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/suzuki_tables.f90::private_load_suzuki_tables::load_suzuki_rxn` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/reaclib_support.f90::get_reaction_handle` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/ratelib.f90::rate_o16pg_jina` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/rates_initialize.f90::read_reaction_parameters::read_screening_info` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/load_weak.f90::private_load_weak_tables::adjust_name` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `rates` | `rates/private/rates_initialize.f90::read_reaction_parameters::check_std_reaction_neuQs` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/private/net_initialize.f90::do_read_net_file::do_basic_reactions_for_isos` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_screen.f90::screen_net::set_combo_screen_rates` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_approx21.f90::approx21_eps_info::m5` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_initialize.f90::remove_reactions_for_iso` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_burn_const_p.f90::burn_1_zone_const_P::burn_jacob` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_initialize.f90::do_read_net_file::add_this_reaclib_reverse_reaction` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/public/net_lib.f90::net_finish_def` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_derivs.f90::get_derivs::get_general_1_to_1_derivs` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_initialize.f90::set_reaction_max_Z` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_screen.f90::screen_net::set_rate_screening` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/public/net_lib.f90::read_net_file` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/public/net_lib.f90::net_get_symbolic_d_dxdt_dx` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_derivs.f90::get_derivs::get_basic_2_to_1_derivs` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_derivs.f90::update_special_rates` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_initialize.f90::remove_net_reaction` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_burn_const_p.f90::burn_1_zone_const_P` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_approx21.f90::approx21_special_reactions` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_eval.f90::eval_net_approx21_procs` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_initialize.f90::do_read_net_file::add_reaction_for_this_handle` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/private/net_screen.f90::screen_net::eval_screen_pair` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/public/net_def.f90::zero_net_timing` | `na` | `CONFIRMED_NA` |
| `net` | `net/private/net_approx21.f90::init_approx21` | `na` | `CONFIRMED_NA` |
| `net` | `net/public/net_def.f90::do_alloc_net` | `na` | `CONFIRMED_NA` |
| `net` | `net/public/net_def.f90::init_net_handle_data` | `na` | `CONFIRMED_NA` |
| `net` | `net/public/net_lib.f90::net_shutdown` | `na` | `CONFIRMED_NA` |
| `net` | `net/private/net_initialize.f90::setup_net_info` | `na` | `CONFIRMED_NA` |
| `net` | `net/public/net_lib.f90::show_net_params` | `na` | `CONFIRMED_NA` |
| `net` | `net/public/net_lib.f90::show_net_reactions_and_info` | `na` | `CONFIRMED_NA` |
| `net` | `net/private/net_initialize.f90::add_net_reactions` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/public/net_lib.f90::net_remove_reaction` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/public/net_lib.f90::get_chem_id_table` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/public/net_lib.f90::net_add_iso` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/public/net_lib.f90::eval_neutrino_Q` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/public/burner_finish_substep.inc::burner_finish_substep` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/public/net_lib.f90::get_net_iso_table` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/private/net_initialize.f90::remove_net_reactions` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/private/burner_derivs.inc::derivs` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/private/burner_jakob.inc::jakob` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/private/net_approx21.f90::approx21_pa_pg_fractions` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/public/burner_const_density_get_eos_info.inc::get_eos_info_for_burn_at_const_density` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `net` | `net/public/net_lib.f90::net_setup_tables` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/public/net_lib.f90::clean_up_fractions` | `partial` | `CONFIRMED_PARTIAL` |
| `net` | `net/public/net_lib.f90::clean1` | `partial` | `CONFIRMED_PARTIAL` |
