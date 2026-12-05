# Oracle provenance report

<!-- GENERATED VIA scripts/dashboard/build_routine_table.py (DECISIONS #80). Do not edit by hand. -->

Each `[[tests.oracles]]` entry of `benchmarks/dashboard/test_taxonomy.toml` is checked by `spyres.testing.inventory._oracle_provenance`: the reference is a committed MESA 26.4.1 artifact with a recipe, the test reads it, embedded values appear in it, a `#[test]` function reaches both the routine and the data, and exact entries compare at 0 ULP. A routine counts at the routine table's oracle levels only through a verified claim.

| Measure | Value |
| :--- | ---: |
| Claims (test, reference, routine) | 252 |
| Claims verified | 238 |
| Routines claimed | 201 |
| Routines verified exact (0 ULP) | 108 |
| Routines verified at print precision only | 89 |
| Routines not counted | 4 |
| Not counted only because of `scope` or `precision` | 3 |

## Routines claimed but not counted

| Routine | Test | Reference | Failing checks |
| :--- | :--- | :--- | :--- |
| `neu/private/mod_neu.f90::ifermi12` | `crates/spyres-neu/tests/neu/mesa_26_4_1_oracles.rs` | `benchmarks/fortran_mesa/neu_oracles/mesa_26_4_1_neu_oracles.tsv` | `scope`: no #[test] function reaches both a call to ['ifermi12'] and the reference data |
| `neu/private/mod_neu.f90::zfermim12` | `crates/spyres-neu/tests/neu/mesa_26_4_1_oracles.rs` | `benchmarks/fortran_mesa/neu_oracles/mesa_26_4_1_neu_oracles.tsv` | `scope`: no #[test] function reaches both a call to ['zfermim12'] and the reference data |
| `star/private/hydro_chem_eqns.f90::do1_chem_eqns` | `crates/spyres-star/tests/micro/equ_he3_parity.rs` | `mesa_stepdumps:mesa_stepdumps/star/1.3M_ms_high_Z.stepdump` | `consts`: embedded values need a committed repository reference, not a bundle member |
| `star/private/rsp_lina.f90::do_LINA` | `crates/spyres-star/tests/rsp/rsp_parity.rs` | `tests/fixtures/golden/rsp/lina_26_4_1.tsv` | `scope`: no #[test] function reaches both a call to ['do_lina'] and the reference data |

## Verified routines

| Routine | Level |
| :--- | :--- |
| `eos/private/eos_blend.f90::is_contained` | exact |
| `eos/private/eos_blend.f90::min_distance_to_polygon` | exact |
| `eos/private/eosdt_eval.f90::Get_eosDT_Results` | exact |
| `eos/private/eosdt_eval.f90::get_Rho` | exact |
| `eos/private/eosdt_eval.f90::get_T` | exact |
| `eos/private/eospc_eval.f90::Get_PC_alfa` | exact |
| `eos/private/eospt_eval.f90::Get_PT_Results_using_DT` | exact |
| `eos/private/eospt_eval.f90::get_Pgas` | exact |
| `eos/private/helm.f90::helmeos2` | exact |
| `eos/private/ideal.f90::get_ideal_eos_results` | exact |
| `eos/private/ideal.f90::get_ideal_for_eosdt` | exact |
| `eos/private/ion_offset.f90::compute_ion_offset` | exact |
| `eos/private/skye.f90::Get_Skye_alfa_simple` | exact |
| `eos/public/eos_lib.f90::eosDT_get` | exact |
| `eos/public/eos_lib.f90::eosDT_get_Rho` | exact |
| `eos/public/eos_lib.f90::eosDT_get_T` | exact |
| `eos/public/eos_lib.f90::eosPT_get` | exact |
| `eos/public/eos_lib.f90::helmeos2_eval` | exact |
| `interp_1d/private/interp_1d_misc.f90::do_integrate_values` | exact |
| `interp_1d/private/interp_1d_misc.f90::do_interp_values` | exact |
| `interp_1d/public/interp_1d_lib.f90::integrate_values` | exact |
| `interp_1d/public/interp_1d_lib.f90::interp_3_to_2` | exact |
| `interp_1d/public/interp_1d_lib.f90::interp_4pt_pm` | exact |
| `interp_1d/public/interp_1d_lib.f90::interp_m3q` | exact |
| `interp_1d/public/interp_1d_lib.f90::interp_pm` | exact |
| `interp_1d/public/interp_1d_lib.f90::interp_values` | exact |
| `interp_2d/private/bicub_db.f::do_mkbicub_db` | exact |
| `interp_2d/private/bicub_db.f::evbicub_db` | exact |
| `interp_2d/private/bipm_db.f90::do_evbipm_db` | exact |
| `interp_2d/private/bipm_db.f90::do_mkbipm_db` | exact |
| `interp_2d/public/interp_2d_lib_db.f90::interp_evbicub_db` | exact |
| `interp_2d/public/interp_2d_lib_db.f90::interp_evbipm_db` | exact |
| `interp_2d/public/interp_2d_lib_db.f90::interp_mkbicub_db` | exact |
| `interp_2d/public/interp_2d_lib_db.f90::interp_mkbipm_db` | exact |
| `math/public/math_lib_crmath.f90::math_init` | exact |
| `math/public/math_lib_crmath.f90::pow_r_` | exact |
| `mtx/private/mtx_support.f90::do_multiply_xa` | exact |
| `mtx/private/my_lapack95.f90::my_getf2` | exact |
| `mtx/private/my_lapack95.f90::my_getrs` | exact |
| `mtx/public/mtx_lapack95.dek::my_getf2_95` | exact |
| `mtx/public/mtx_lapack95.dek::my_getrs_95` | exact |
| `mtx/public/mtx_lib.f90::multiply_xa` | exact |
| `mtx/public/mtx_solve_routines.inc::my_getf2` | exact |
| `mtx/public/mtx_solve_routines.inc::my_getrs` | exact |
| `mtx/public/mtx_solve_routines.inc::my_getrs1` | exact |
| `neu/private/mod_neu.f90::neutrinos` | exact |
| `neu/public/neu_lib.f90::neu_get` | exact |
| `num/private/mod_brent.f90::eval_global_min` | exact |
| `num/private/mod_brent.f90::eval_local_min` | exact |
| `num/private/mod_dop853.f::do_dop853` | exact |
| `num/private/mod_dop853.f::dp86co` | exact |
| `num/private/mod_dopri5.f::do_dopri5` | exact |
| `num/private/mod_dopri5.f::dopcor` | exact |
| `num/private/mod_newuoa.f::BIGDEN` | exact |
| `num/private/mod_newuoa.f::do_newuoa` | exact |
| `num/private/mod_qsort.f90::sortp_dp` | exact |
| `num/private/mod_root.f90::do_look_for_brackets` | exact |
| `num/private/mod_root.f90::do_safe_root_with_brackets` | exact |
| `num/private/mod_rosenbrock.f::do_rodas` | exact |
| `num/private/mod_rosenbrock.f::do_rodas3` | exact |
| `num/private/mod_rosenbrock.f::do_rodas4` | exact |
| `num/private/mod_rosenbrock.f::do_rodasp` | exact |
| `num/private/mod_rosenbrock.f::do_ros2` | exact |
| `num/private/mod_rosenbrock.f::do_ros3p` | exact |
| `num/private/mod_rosenbrock.f::do_ros3pl` | exact |
| `num/private/mod_rosenbrock.f::do_rose2` | exact |
| `num/public/num_binary_search.dek::binary_search` | exact |
| `num/public/num_brent.dek::brent_global_min` | exact |
| `num/public/num_brent.dek::brent_local_min` | exact |
| `num/public/num_dop853.dek::dop853` | exact |
| `num/public/num_dopri5.dek::dopri5` | exact |
| `num/public/num_lib.f90::find0_quadratic` | exact |
| `num/public/num_lib.f90::find_max_quadratic` | exact |
| `num/public/num_lib.f90::integrate` | exact |
| `num/public/num_lib.f90::qsort` | exact |
| `num/public/num_newuoa.dek::newuoa` | exact |
| `num/public/num_rodas3.dek::rodas3` | exact |
| `num/public/num_rodas4.dek::rodas4` | exact |
| `num/public/num_rodasp.dek::rodasp` | exact |
| `num/public/num_ros2.dek::ros2` | exact |
| `num/public/num_ros3p.dek::ros3p` | exact |
| `num/public/num_ros3pl.dek::ros3pl` | exact |
| `num/public/num_rose2.dek::rose2` | exact |
| `num/public/num_safe_root.dek::look_for_brackets` | exact |
| `num/public/num_safe_root.dek::safe_root_with_brackets` | exact |
| `num/public/num_safe_root.dek::safe_root_without_brackets` | exact |
| `num/public/num_safe_root_x.dek::look_for_brackets` | exact |
| `num/public/num_safe_root_x.dek::safe_root_with_brackets` | exact |
| `star/private/diffusion_support.f90::get_matrix_coeffs` | exact |
| `star/private/eps_mdot.f90::calculate_eps_mdot` | exact |
| `star/private/init_model.f90::get_zams_model` | exact |
| `star/private/mix_info.f90::update_rotation_mixing_info` | exact |
| `star/private/neu.f90::do_neu_for_cell` | exact |
| `star/private/overshoot_utils.f90::eval_conv_bdy_Hp` | exact |
| `star/private/overshoot_utils.f90::eval_conv_bdy_r` | exact |
| `star/private/paquette_coeffs.f90::free_collision_integrals` | exact |
| `star/private/paquette_coeffs.f90::initialise_collision_integrals` | exact |
| `star/private/paquette_coeffs.f90::paquette_coefficients` | exact |
| `star/private/solve_omega_mix.f90::do_solve_omega_mix` | exact |
| `star/private/winds.f90::do_set_mdot` | exact |
| `star/private/winds.f90::eval_rlo_wind` | exact |
| `star/private/winds.f90::eval_super_eddington_wind` | exact |
| `turb/private/mlt.f90::calc_MLT` | exact |
| `turb/private/semiconvection.f90::calc_semiconvection` | exact |
| `turb/public/turb.f90::set_MLT` | exact |
| `turb/public/turb.f90::set_TDC` | exact |
| `turb/public/turb.f90::set_semiconvection` | exact |
| `turb/public/turb.f90::set_thermohaline` | exact |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::abs_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::acos_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::acosh_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::asin_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::asinh_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::atan_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::atanh_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::cos_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::cosh_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::dim_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::dim_self_real` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::exp_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::log10_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::log_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::max_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::max_self_real` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow2_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow3_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow4_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow5_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow6_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow7_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow_real_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow_self_int` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::pow_self_real` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::safe_log10_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::safe_log_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::sin_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::sinh_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::tan_self` | print |
| `auto_diff/private/auto_diff_real_1var_order1_module.f90::tanh_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::abs_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::acos_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::acosh_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::asin_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::asinh_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::atan_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::atanh_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::cos_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::cosh_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::dim_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::dim_self_real` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::exp_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::log10_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::log_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::max_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::max_self_real` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::min_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::min_self_real` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow2_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow3_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow4_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow5_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow6_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow7_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow_real_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow_self_int` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::pow_self_real` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::safe_log10_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::safe_log_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::sin_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::sinh_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::tan_self` | print |
| `auto_diff/private/auto_diff_real_2var_order1_module.f90::tanh_self` | print |
| `auto_diff/private/auto_diff_real_star_order1_module.f90::exp_self` | print |
| `auto_diff/private/auto_diff_real_star_order1_module.f90::pow2_self` | print |
| `eos/private/eos_helm_eval.f90::get_helm_for_eosdt` | print |
| `eos/private/eoscms_eval.f90::get_CMS_for_eosdt` | print |
| `eos/private/eosde_eval.f90::Get_eos_gamma_DE_Results` | print |
| `eos/private/eosdt_eval.f90::get1_for_eosdt` | print |
| `eos/private/eospc_eval.f90::get_PC_for_eosdt` | print |
| `eos/private/eospt_eval.f90::get_T` | print |
| `eos/private/gauss_fermi.f90::dfermi` | print |
| `eos/private/skye.f90::Get_Skye_alfa` | print |
| `eos/private/skye.f90::get_Skye_for_eosdt` | print |
| `eos/public/eos_lib.f90::eosPT_get_T` | print |
| `eos/public/eos_lib.f90::eos_fermi_dirac_integral` | print |
| `eos/public/eos_lib.f90::eos_gamma_DE_get` | print |
| `mtx/private/bcyclic.f90::bcyclic_factor` | print |
| `mtx/private/bcyclic.f90::bcyclic_solve` | print |
| `mtx/private/mtx_support.f90::do_block_dble_mv` | print |
| `mtx/private/mtx_support.f90::read_block_tridiagonal` | print |
| `mtx/public/mtx_lib.f90::block_dble_mv` | print |
| `mtx/public/mtx_lib.f90::mtx_read_block_tridiagonal` | print |
| `star/private/diffusion.f90::do_solve_diffusion` | print |
| `star/private/phase_separation.f90::do_phase_separation` | print |
| `star/private/rsp.f90::build_rsp_model` | print |
| `star/private/rsp_build.f90::do_rsp_build` | print |
