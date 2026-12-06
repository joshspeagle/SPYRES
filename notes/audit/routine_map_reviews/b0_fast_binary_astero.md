# Independent Review of `B0-fast-binary-astero` Routine Maps (`binary` + `astero`)

- **Proposal / Branch:** `b0-fast-binary-astero` (base commit `31701ea1`, part of `#1100`).
- **Upstream:** `MESA 26.4.1` (`binary/`: `394` routines across `42` source files + `5` header/extra files in manifest; `astero/`: `204` routines across `13` source files + `1` include file in manifest; `598` total routines; `pgbinary_*` and `pgstar_astero_plots*` remain tracked in `plotting.toml`).
- **Parity Issues:** `#1171` (`binary` Pass 2 findings) plus existing `#160`, `#186`, `#790`, `#480`, `#644`, `#750`, `#754`, `#870`, `#1058`.
- **Sampling & Empirical Method (`seed = 20261206`):**
  - **`binary` (`394` routines):** Exhaustively tested `8/8` surviving `full` claims via `libbinary.a` Fortran-vs-Rust probes (`4` PASS: `kap`, `T_the`, `eval_rlobe`, `binary_eval_rlobe`; **`4` over-claims demoted to `partial`**: `set_ignore_rlof_flag`, `default_jdot_gr`, `default_jdot_ml`, `default_jdot_missing_wind`), plus `40` `Random(20261206)` non-full rows (`20` `partial`, `10` `na`, `10` `unmapped`): `0` under-claims, `1` `wrong_target` fixed (`binary_mdot.f90::set_accretion_composition` -> `crates/spyres-binary/src/system/rlof.rs::set_accretion_composition`), `0` not ported.
  - **`astero` (`204` routines):** Exhaustively tested `3/3` surviving `full` claims via `libastero.a`/`libadipls.a` probes (`set_adipls_controls`, `interpolate_ratio_r010`, `get_max_sequence`: `3/3` PASS), plus `40` `Random(20261206)` non-full rows (`22` `partial`, `9` `na`, `9` `unmapped`): `0` over-claims, `0` under-claims, `0` wrong targets, `0` not ported.
  - **Files raised (`absent -> partial`, `5` total listed in `files`):** `astero/private/adipls_support.f90`, `astero/private/adipls_support_procs.f90`, `astero/private/gyre_support.f90`, `binary/other/mod_other_binary_extras.f90`, `binary/private/binary_private_def.f90`. All `7` previously `ported_unchecked` `binary` files (`run_binary.f90`, `binary_{disk,edot,irradiation,jdot,mdot,wind}.f90`) lowered to `partial`.

| Module | Total | Final `full` | Final `partial` | Final `na` | Final `unmapped` | Pass 2 `full` Over-Claims | Non-Full Issues |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `binary` | `394` | `4` | `120` | `200` | `70` | `4` (`set_ignore_rlof_flag`, `default_jdot_{gr,ml,missing_wind}`) | `1` target fix (`set_accretion_composition`) |
| `astero` | `204` | `3` | `116` | `55` | `30` | `0` | `0` |
| **Total** | **`598`** | **`7`** | **`236`** | **`255`** | **`100`** | **`4`** | **`1`** |

## Sampled `full` Audit (`11/11` Probed vs `libbinary.a` / `libastero.a` / `libadipls.a`)

| Module | Routine | Verdict | Notes |
| :--- | :--- | :--- | :--- |
| `binary` | `binary/private/binary_disk.f90::kap` | `PASS` | Verbatim f64 Kramers formula 0.34 + 3.0e24 * rho * pow(t, -3.5) with CRMATH pow_strict in NumericsMode::Strict (both Fortran binary_disk.o:450-488 and Rust compute (3e24 * rho) before multiplying pow(t, -3.5)). 26 probes |
| `binary` | `binary/private/binary_disk.f90::T_the` | `PASS` | Evaluates (8.0 * the * the + 1.0 - 2.0 * (phi_l2 - phi_rd) / (gm2 / rd)) / (3.0 * c2). Disassembly of binary_disk.o:e0-126 confirms Fortran computes 8.0 * (the * the) vs Rust (8.0 * the) * the, which cannot diverge on an |
| `binary` | `binary/private/binary_utils.f90::eval_rlobe` | `PASS` | Verbatim Eggleton (1983) formula with pow(m1/m2, ONE_THIRD) and log1p_rz(q) in identical left-to-right IEEE-754 evaluation order (binary_utils.o:0-80). 26 probes against libbinary.a::__binary_utils_MOD_eval_rlobe match 2 |
| `binary` | `binary/public/binary_lib.f90::binary_eval_rlobe` | `PASS` | Pure 1-line public wrapper calling binary_utils::eval_rlobe(m1, m2, a) with identical signature and zero extra state/ierr parameters. 26 probes against libbinary.a::__binary_lib_MOD_binary_eval_rlobe match 26/26 exact 64 |
| `binary` | `binary/private/binary_utils.f90::set_ignore_rlof_flag` | `OVER_CLAIM` | Consistency resolution with binary_lib::binary_set_ignore_rlof_flag (partial in consolidated b2): upstream set_ignore_rlof_flag(binary_id, ignore_rlof_flag, ierr) and binary_set_ignore_rlof_flag(binary_id, ignore_rlof_fl |
| `binary` | `binary/private/binary_jdot.f90::default_jdot_gr` | `OVER_CLAIM` | Drops (binary_id, ierr), binary_ptr invalid-ID error path (default_jdot_gr(0, ierr) empirically sets ierr=-1, prints 'failed in binary_ptr', and leaves b% jdot_gr untouched), and BinaryInfo::jdot_gr state mutation; extra |
| `binary` | `binary/private/binary_jdot.f90::default_jdot_ml` | `OVER_CLAIM` | Drops (binary_id, ierr), binary_ptr invalid-ID error path (default_jdot_ml(11, ierr) empirically sets ierr=-1, prints 'failed in binary_ptr', and leaves b% jdot_ml untouched), and BinaryInfo::jdot_ml state mutation; extr |
| `binary` | `binary/private/binary_jdot.f90::default_jdot_missing_wind` | `OVER_CLAIM` | Drops (binary_id, ierr), binary_ptr invalid-ID error path (default_jdot_missing_wind(-1, ierr) empirically sets ierr=-1, prints 'failed in binary_ptr', and leaves b% jdot_missing_wind untouched), BinaryInfo::jdot_missing |
| `astero` | `astero/private/adipls_support.f90::set_adipls_controls` | `PASS` | Sets the exact 14 fields across cadr_param (el=dble(el), els1, dels, sig1, sig2, dfsig), cadi_param (nsel, itrsig, nsig, iscan), and coutpt (irotkr, nprtkr, igm1kr, npgmkr) leaving all other 6 cadr_param, 4 cadi_param, a |
| `astero` | `astero/private/astero_support.f90::interpolate_ratio_r010` | `PASS` | Replaces Fortran module global ratios_n and 1-based offset parameter `first` cleanly with slice view inputs while preserving exact empty (0.0), <= first, >= last, < knot linear interpolation (alfa, beta = 1 - alfa), and  |
| `astero` | `astero/private/astero_support.f90::get_max_sequence` | `PASS` | Replaces module global delta_nu and nl with (freqs: &[f64], dnu: f64) while preserving identical 1-based max_seq_i, max_seq_n, nl<2 -> (0,0), > 1.5*delta_nu threshold, and strict > tie-breaking; 20 probes (GMS_01..08d in |

## Sampled Non-Full Audit (`binary`: `40`, `astero`: `40`)

| Module | Routine | Class | Verdict |
| :--- | :--- | :--- | :--- |
| `binary` | `binary/private/binary_roche_deformation.f90::eval_psi` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/public/binary_lib.f90::binary_set_point_mass_i` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_ctrls_io.f90::read_binary_controls` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_utils.f90::set_angular_momentum_j` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_history.f90::do_binary_history_info::do_col` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_tides.f90::f2` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/public/binary_lib.f90::binary_set_separation_eccentricity` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_history.f90::do_binary_history_info::write_val` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_mdot.f90::set_accretion_composition` | `partial` | `WRONG_TARGET` |
| `binary` | `binary/private/run_binary_support.f90::do_binary_job_controls_after` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/public/binary_lib.f90::binary_eval_mdot_edd` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/public/binary_lib.f90::binary_L2_mass_loss_fraction` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_history_specs.f90::add_binary_history_columns::insert_spec` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_jdot.f90::default_jdot_ls` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_utils.f90::set_period_eccentricity` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_history.f90::do_binary_history_info` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/other/mod_other_binary_extras.f90::null_extras_binary_check_model` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_mdot.f90::pick_mdot_for_implicit_rlo` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/binary_tides.f90::sync_spin_orbit_torque` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/public/binary_lib.f90::run1_binary` | `partial` | `CONFIRMED_PARTIAL` |
| `binary` | `binary/private/pgbinary_history_panels.f90::do_History_Panels1_plot` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/binary_job_ctrls_io.f90::set_binary_job_controls_for_writing` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/pgbinary_star.f90::Star2_plot` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/pgbinary_stub.f90::update_pgbinary_plots` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/pgbinary_summary_history.f90::do_summary_history_plot::get1_yvec` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/pgbinary_history_panels.f90::do_History_Panels3_plot` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/pgbinary_summary_history.f90::summary_history_plot` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/pgbinary_summary_history.f90::do_summary_history_plot::plot` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/pgbinary_full.f90::do_pgbinary_plots::failed` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/pgbinary_support.f90::show_xaxis_label_pgbinary` | `na` | `CONFIRMED_NA` |
| `binary` | `binary/private/binary_photos.f90::binary_photo_write` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/work/src/run_binary_extras.f90::data_for_extra_binary_history_columns` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/private/binary_ctrls_io.f90::get_binary_control` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/private/binary_photos.f90::do_saves_for_binary` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/other/mod_other_e2.f90::null_other_e2` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/work/src/run_binary_extras.f90::extras_binary_startup` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/other/mod_other_binary_jdot.f90::null_other_jdot_ls` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/job/binary_test_suite_extras.inc::test_suite_after_evolve` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/private/binary_history.f90::get_binary_history_specs` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `binary` | `binary/other/mod_other_binary_jdot.f90::null_other_jdot_mb` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/private/extras_support.f90::save_best_info` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/public/astero_def.f90::show_best` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/adipls_support_procs.f90::spcout_adi` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/public/astero_def.f90::show_sample_header` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_frequency_ratios` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/extras_support.f90::astero_extras_after_evolve` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_kjeldsen_nonradial_freq_corr` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/extras_support.f90::do_astero_extras_check_model::check_too_many_bad` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/public/astero_def.f90::show_best_el_info` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_no_freq_corr` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_cubic_freq_corr_alt_up` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/public/astero_def.f90::save_sample_results_to_file` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_one_el_info::find_closest` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/adipls_support.f90::store_model_for_adipls` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_power_law_freq_corr_alt_up` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/extras_support.f90::astero_how_many_extra_history_columns` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_kjeldsen_radial_freq_corr` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/adipls_support.f90::fgong_amdl` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_power_law_freq_corr_alt_down` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_sonoi_freq_corr_alt_up` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/extras_support.f90::astero_data_for_extra_history_columns` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/private/astero_support.f90::get_kjeldsen_freq_corr` | `partial` | `CONFIRMED_PARTIAL` |
| `astero` | `astero/public/astero_def.f90::read1_sample_from_file::read1_int` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/private/pgstar_astero_plots.f90::do_ratios_plot::show_r02` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/public/astero_def.f90::read1_sample_from_file::read1_dbl` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/private/adipls_support_stub.f90::set_adipls_controls` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/public/astero_def.f90::alloc_sample_ptrs` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/private/extras_support.f90::move_extra_info::move_flg` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/public/astero_def.f90::init_sample_ptrs` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/private/pgstar_astero_plots.f90::do_echelle_plot` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/public/astero_def.f90::realloc_integer2_modes` | `na` | `CONFIRMED_NA` |
| `astero` | `astero/work/src/run_star_extras.f90::how_many_extra_history_columns` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/private/astero_support.f90::check_search_controls` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/private/extras_support.f90::astero_how_many_extra_profile_columns` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/private/adipls_support.f90::show_adipls_results` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/work/src/run_star_extras.f90::data_for_extra_history_header_items` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/private/adipls_support.f90::dump` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/private/adipls_support.f90::check_arg_data::is_bad` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/work/src/run_star_extras.f90::data_for_extra_history_columns` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `astero` | `astero/private/astero_run_support.f90::simplex_inverse` | `unmapped` | `CONFIRMED_UNMAPPED` |
