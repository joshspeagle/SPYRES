// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration and round-trip tests for MESA `26.4.1` `LOGS/history.data`,
//! `LOGS/profileN.data`, and `LOGS/profiles.index` writers and readers (`#163`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::similar_names
)]

use spyres_runner::{run_test_suite_case_with_extras};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres_star_163_{label}_{}_{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

use spyres_chem::category_id;
use spyres_const::{MixingType, L_SUN, SECYER};
use spyres_star::{default_star_history_specs, evaluate_star_history_row, extract_history_row, format_mesa_dbl, format_mesa_int, load_zams_model, mesh::remove_surface_cut::remove_surface_at_cell_k, parse_star_history_columns, parse_star_profile_columns, read_mesa_log_file, read_mesa_log_str, read_photo_bytes, read_profiles_index_file, read_profiles_index_str, safe_log10, set_hydro_vars, star_evolve_step, write_photo_bytes, ExtrasDirective, IncrementalHistoryWriter, InlistLoadOptions, MesaCellValue, MesaHeaderValue, OutputControls, StarControls, StarError, StarExtras, StarJobControls, StarLogsOptions, StarLogsWriter, StarModel, StepReportContext};

/// Verbatim 10-line output produced by upstream Fortran MESA `26.4.1` (`gfortran 15.2.0`,
/// `MESA SDK x86_64-linux-26.6.1`, `CRMATH`) on `star/test` (`LOGS/history.data`).
const REAL_MESA_26_4_1_STAR_TEST_HISTORY: &str = "\
                                       1                                        2                                        3                                        4                                        5                                        6                                        7                                        8                                        9                                       10                                       11 
                          version_number                                 compiler                                    build                         MESA_SDK_version                             math_backend                                     date                                burn_min1                                burn_min2                                     msun                                     rsun                                     lsun 
                               \"r26.4.1\"                               \"gfortran\"                                 \"15.2.0\"                    \"x86_64-linux-26.6.1\"                                 \"CRMATH\"                               \"20261115\"                  5.0000000000000000E+001                  1.0000000000000000E+003                  1.9884098706980504E+033                  6.9570000000000000E+010                  3.8280000000000003E+033 

                                       1                                        2                                        3                                        4                                        5                                        6                                        7                                        8                                        9                                       10                                       11                                       12                                       13                                       14                                       15                                       16                                       17                                       18                                       19                                       20                                       21                                       22                                       23                                       24                                       25                                       26                                       27                                       28                                       29                                       30                                       31                                       32                                       33                                       34                                       35                                       36                                       37                                       38                                       39                                       40                                       41                                       42                                       43                                       44                                       45                                       46                                       47                                       48                                       49                                       50                                       51                                       52                                       53                                       54                                       55                                       56                                       57                                       58                                       59                                       60 
                            model_number                                num_zones                                 star_age                                   log_dt                                star_mass                               log_xmstar                             log_abs_mdot                           mass_conv_core                             conv_mx1_top                             conv_mx1_bot                             conv_mx2_top                             conv_mx2_bot                                  mx1_top                                  mx1_bot                                  mx2_top                                  mx2_bot                       log_power_nuc_burn                           power_nuc_burn                                   log_LH                                  log_LHe                                   log_LZ                                 log_Lnuc                                     Lnuc                                       pp                                      cno                                tri_alpha                               epsnuc_M_1                               epsnuc_M_2                               epsnuc_M_3                               epsnuc_M_4                               epsnuc_M_5                               epsnuc_M_6                               epsnuc_M_7                               epsnuc_M_8                             he_core_mass                             co_core_mass                            one_core_mass                             fe_core_mass                   neutron_rich_core_mass                                 log_Teff                                    log_L                                    log_R                                    log_g                        v_div_csound_surf                               log_cntr_P                             log_cntr_Rho                               log_cntr_T                                center_mu                                center_ye                              center_abar                                center_h1                               center_he4                               center_c12                               center_o16                              surface_c12                              surface_o16                            total_mass_h1                           total_mass_he4                              num_retries                                num_iters 
                                       1                                     2464                  3.1250000000000005E+003                  3.4948500216800937E+000                  4.0000000000000000E+000                  3.3900565901688630E+001                 -9.8999999999999986E+001                  8.8327623010735568E-001                  2.2073838924941963E-001                  7.8127322307788849E-008                  9.9999999982745025E-001                  9.9999999947312157E-001                  2.2073838924941963E-001                  7.8127322307788849E-008                  9.9999999982745025E-001                  9.9999999947312157E-001                  2.3746817314331112E+000                  2.3696365036935427E+002                  2.3746817314331112E+000                 -3.4525621634463619E+001                 -9.8999999999999986E+001                  2.3746817314331112E+000                  2.3696365036935427E+002                  1.2539862454307353E+000                  2.3404775929014501E+000                 -3.4525621634463619E+001                  0.0000000000000000E+000                  0.0000000000000000E+000                  2.8504313200105948E+032                  1.3244710613248378E+033                 -2.0000000000000000E+001                 -2.0000000000000000E+001                 -2.0000000000000000E+001                 -2.0000000000000000E+001                  0.0000000000000000E+000                  0.0000000000000000E+000                  0.0000000000000000E+000                  0.0000000000000000E+000                  0.0000000000000000E+000                  4.1698363731360653E+000                  2.3744642077011577E+000                  3.7021251844294467E-001                  4.2997025817452057E+000                  0.0000000000000000E+000                  1.6983158868200547E+001                  1.4370590954340996E+000                  7.4124145557482217E+000                  6.1830803755850239E-001                  8.4849256460888067E-001                  1.3006873417765605E+000                  6.9698465072387150E-001                  2.8247727106593346E-001                  4.1410753289359172E-005                  9.1330393301320475E-003                  3.4468833607860759E-003                  9.3805276451495428E-003                  2.7968035031409166E+000                  1.1224004028953543E+000                                        0                                        3 
                                      11                                      992                  1.0000000000000000E+005                  4.2759817101445359E+000                  4.0000000000000000E+000                  3.3900565901688630E+001                 -9.8999999999999986E+001                  8.7165174350008434E-001                  2.1743938464920787E-001                  7.8127320031831649E-008                  9.9999999982745025E-001                  9.9999999947891793E-001                  2.1743938464920787E-001                  7.8127320031831649E-008                  9.9999999982745025E-001                  9.9999999947891793E-001                  2.3751527377308568E+000                  2.3722078445983041E+002                  2.3751527377308568E+000                 -3.4522428241910902E+001                 -9.8999999999999986E+001                  2.3751527377308568E+000                  2.3722078445983041E+002                  1.2508049803411379E+000                  2.3412465179715189E+000                 -3.4522428241910902E+001                  0.0000000000000000E+000                  0.0000000000000000E+000                  2.9337608936285420E+032                  1.3363764443602442E+033                 -2.0000000000000000E+001                 -2.0000000000000000E+001                 -2.0000000000000000E+001                 -2.0000000000000000E+001                  0.0000000000000000E+000                  0.0000000000000000E+000                  0.0000000000000000E+000                  0.0000000000000000E+000                  0.0000000000000000E+000                  4.1698543093610319E+000                  2.3748530992639290E+000                  3.7037109177439709E-001                  4.2993854350823009E+000                  0.0000000000000000E+000                  1.6983530260439228E+001                  1.4374477694970942E+000                  7.4124833425502450E+000                  6.1842925291720463E-001                  8.4836544208327125E-001                  1.3010086577706363E+000                  6.9673042024974685E-001                  2.8273473123506193E-001                  4.1562882659198952E-005                  9.1077544595079343E-003                  3.4468833607860759E-003                  9.3805276451495428E-003                  2.7965682165662291E+000                  1.1226285581611799E+000                                        0                                        3 
";

/// Verbatim header + first 3 outer zones from upstream Fortran MESA `26.4.1`
/// `star/test/LOGS/profile1.data`.
const REAL_MESA_26_4_1_STAR_TEST_PROFILE_EXCERPT: &str = "\
                                       1                                        2                                        3                                        4                                        5                                        6                                        7                                        8                                        9                                       10                                       11                                       12                                       13                                       14                                       15                                       16                                       17                                       18                                       19                                       20                                       21                                       22                                       23                                       24                                       25                                       26                                       27                                       28                                       29                                       30                                       31                                       32                                       33                                       34                                       35                                       36                                       37                                       38                                       39                                       40                                       41                                       42                                       43                                       44                                       45                                       46                                       47                                       48                                       49 
                            model_number                                num_zones                             initial_mass                                initial_z                                 star_age                                time_step                                     Teff                            photosphere_L                            photosphere_r                               center_eta                                center_h1                               center_he3                               center_he4                               center_c12                               center_n14                               center_o16                              center_ne20                                star_mass                                star_mdot                             star_mass_h1                            star_mass_he3                            star_mass_he4                            star_mass_c12                            star_mass_n14                            star_mass_o16                           star_mass_ne20                             he_core_mass                             co_core_mass                             fe_core_mass                   neutron_rich_core_mass                             dynamic_time                             kh_timescale                            nuc_timescale                           power_nuc_burn                             power_h_burn                            power_he_burn                                power_neu                                burn_min1                                burn_min2                             time_seconds                           version_number                                 compiler                                    build                         MESA_SDK_version                             math_backend                                     date                                     msun                                     rsun                                     lsun 
                                       1                                     2464                  4.0000000000000000E+000                  2.0000000000000000E-002                  3.1250000000000005E+003                  3.1250000000000005E+003                  1.4785512171929237E+004                  2.3684499283806815E+002                  2.3453762251799066E+000                 -3.8159739983414753E+000                  6.9698465072387150E-001                  1.4354816690010983E-006                  2.8247727106593346E-001                  4.1410753289359172E-005                  5.1999463919718183E-003                  9.1330393301320475E-003                  2.0850244238757956E-003                  4.0000000000000000E+000                  0.0000000000000000E+000                  2.7968035031409242E+000                  8.7709596062066753E-005                  1.1224004028953527E+000                  9.3531182972628503E-003                  9.4296490636994953E-003                  3.7276631994176378E-002                  8.3400976955009653E-003                  0.0000000000000000E+000                  0.0000000000000000E+000                  0.0000000000000000E+000                  0.0000000000000000E+000                  1.7974045568066078E+004                  6.7830366670284548E+005                  1.6888682982353845E+008                  2.3696365036935427E+002                  2.3696365036935430E+002                  2.9811124997774564E-035                  1.7118554685743199E+001                  5.0000000000000000E+001                  1.0000000000000000E+003                  9.8617500000000015E+010                                \"r26.4.1\"                               \"gfortran\"                                 \"15.2.0\"                    \"x86_64-linux-26.6.1\"                                 \"CRMATH\"                               \"20261115\"                  1.9884098706980504E+033                  6.9570000000000000E+010                  3.8280000000000003E+033 

                                       1                                        2                                        3                                        4                                        5                                        6                                        7                                        8                                        9                                       10                                       11                                       12 
                                    zone                                     mass                                     logR                                     logT                                   logRho                                     logP                        x_mass_fraction_H                       y_mass_fraction_He                   z_mass_fraction_metals                                       pp                                      cno                                tri_alpha 
                                       1                  4.0000000000000000E+000                  3.7021251844294467E-001                  4.1729181762195129E+000                 -9.0401365116830554E+000                  3.2514112412172045E+000                  6.9999999999999518E-001                  2.8000000000000502E-001                  1.9999999999999796E-002                  1.3369537640597871E-028                  0.0000000000000000E+000                  0.0000000000000000E+000 
                                       2                  3.9999999999983995E+000                  3.7018475489712405E-001                  4.1774608027585991E+000                 -9.0107464785605487E+000                  3.2847255883466029E+000                  6.9999999999999518E-001                  2.8000000000000502E-001                  1.9999999999999796E-002                  1.4305640072583255E-028                  0.0000000000000000E+000                  0.0000000000000000E+000 
                                       3                  3.9999999999976001E+000                  3.7017177963885306E-001                  4.1804337769147795E+000                 -8.9925576876133970E+000                  3.3055975596563307E+000                  6.9999999999999518E-001                  2.8000000000000502E-001                  1.9999999999999796E-002                  1.4917520387164350E-028                  0.0000000000000000E+000                  0.0000000000000000E+000 
";

/// Verbatim `star/test/LOGS/profiles.index` produced by upstream Fortran MESA `26.4.1`.
const REAL_MESA_26_4_1_STAR_TEST_PROFILES_INDEX: &str = concat!(
    "           2 models.    lines hold model number, priority, and profile number.\n",
    "           1           2           1\n",
    "          11           3           2\n",
);

#[test]
fn test_real_mesa_26_4_1_logs_roundtrip_and_default_column_alignment() {
    let hist = read_mesa_log_str(REAL_MESA_26_4_1_STAR_TEST_HISTORY)
        .expect("parse real MESA 26.4.1 history.data");
    assert_eq!(hist.header.len(), 11);
    assert_eq!(
        hist.header_value("version_number"),
        Some(&MesaHeaderValue::Text(String::from("r26.4.1")))
    );
    assert_eq!(hist.num_rows, 2);
    assert_eq!(hist.column_names.len(), 60);

    let default_specs = default_star_history_specs();
    let expected_names: Vec<String> = default_specs
        .iter()
        .map(spyres_star::HistoryColumnSpec::column_name)
        .collect();
    assert_eq!(hist.column_names, expected_names);

    let orig_row1 = REAL_MESA_26_4_1_STAR_TEST_HISTORY
        .lines()
        .nth(6)
        .expect("row 1");
    let int_cols = ["model_number", "num_zones", "num_retries", "num_iters"];
    let mut reformatted_row1 = String::new();
    for (j, cname) in hist.column_names.iter().enumerate() {
        let v = hist.column_values[j][0];
        if int_cols.contains(&cname.as_str()) {
            reformatted_row1.push_str(&format_mesa_int(v as i64));
        } else {
            reformatted_row1.push_str(&format_mesa_dbl(v));
        }
    }
    assert_eq!(reformatted_row1, orig_row1);

    let prof = read_mesa_log_str(REAL_MESA_26_4_1_STAR_TEST_PROFILE_EXCERPT)
        .expect("parse real MESA 26.4.1 profile1.data");
    assert_eq!(prof.header.len(), 49);
    assert_eq!(prof.column_names.len(), 12);
    assert_eq!(prof.num_rows, 3);
    assert_eq!(
        prof.header_value("model_number"),
        Some(&MesaHeaderValue::Int(1))
    );
    assert_eq!(
        prof.header_value("num_zones"),
        Some(&MesaHeaderValue::Int(2464))
    );

    let idx =
        read_profiles_index_str(REAL_MESA_26_4_1_STAR_TEST_PROFILES_INDEX)
            .expect("parse real MESA 26.4.1 profiles.index");
    assert_eq!(idx.entries.len(), 2);
    assert_eq!(idx.format_text(), REAL_MESA_26_4_1_STAR_TEST_PROFILES_INDEX);
}

#[test]
fn test_f4_28_log_lh_separates_hydrogen_helium_and_metal_burning_powers() {
    let controls = StarControls {
        initial_mass: 2.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.dt = 100.0 * SECYER;
    // As in a step after `prepare_for_new_step` (`star/private/evolve.f90:
    // 384`): a fresh star's `set_vars` skips `set_cz_bdy_mass`
    // (`star/private/init.f90:757`, `star/private/hydro_vars.f90:81`), and
    // this row reads the convective core it sets.
    model.aux.mixing.have_new_generation = true;
    set_hydro_vars(&mut model, false, false).expect("hydro");

    let i_pp = category_id("pp") - 1;
    let i_cno = category_id("cno") - 1;
    let i_3a = category_id("tri_alpha") - 1;
    let i_ca = category_id("c_alpha") - 1;
    let i_pn = category_id("photo") - 1;

    let m_tot = model.dm.iter().sum::<f64>();
    let target_lh_lsun = 12.5_f64;
    let target_lhe_lsun = 85.0_f64;
    let target_lz_lsun = 0.4_f64;
    let target_photo_lsun = -0.1_f64;

    for k in 0..model.nz {
        model.aux.eps_nuc_categories[k].fill(0.0);
        model.aux.eps_nuc_categories[k][i_pp] =
            0.25 * target_lh_lsun * L_SUN / m_tot;
        model.aux.eps_nuc_categories[k][i_cno] =
            0.75 * target_lh_lsun * L_SUN / m_tot;
        model.aux.eps_nuc_categories[k][i_3a] = target_lhe_lsun * L_SUN / m_tot;
        model.aux.eps_nuc_categories[k][i_ca] = target_lz_lsun * L_SUN / m_tot;
        model.aux.eps_nuc_categories[k][i_pn] =
            target_photo_lsun * L_SUN / m_tot;
        model.eps_nuc[k] = model.aux.eps_nuc_categories[k].iter().sum();
    }

    // Configure an inner convective core (`k >= nz/2`) so `mass_conv_core > 0`.
    let k_core = model.nz / 2;
    for k in 0..model.nz {
        if k >= k_core {
            model.mixing_type[k] = MixingType::ConvectiveMixing;
            model.d_mix[k] = 1.0e14;
            model.gradr[k] = 0.45;
            model.gradl[k] = 0.40;
        } else {
            model.mixing_type[k] = MixingType::NoMixing;
            model.d_mix[k] = 0.0;
            model.gradr[k] = 0.25;
            model.gradl[k] = 0.40;
        }
    }

    let hr = extract_history_row(&model).expect("extract_history_row");
    assert!(
        (hr.log_lh - safe_log10(target_lh_lsun)).abs() < 1.0e-12,
        "#163 regression: log_lh={} != log10(L_H)={}",
        hr.log_lh,
        safe_log10(target_lh_lsun)
    );
    assert!((hr.log_lhe - safe_log10(target_lhe_lsun)).abs() < 1.0e-12);
    // `report.f90:101`: `power_z_burn = power_nuc_burn - (power_h_burn + power_he_burn)`,
    // while `history.f90:1615`: `Lnuc = power_nuc_burn - power_photo`.
    let expected_lz_lsun = target_lz_lsun + target_photo_lsun;
    assert!((hr.log_lz - safe_log10(expected_lz_lsun)).abs() < 1.0e-12);
    let expected_lnuc_nonphoto =
        target_lh_lsun + target_lhe_lsun + target_lz_lsun;
    assert!((hr.log_lnuc - safe_log10(expected_lnuc_nonphoto)).abs() < 1.0e-12);
    assert!(hr.mass_conv_core > 0.0 && hr.mass_conv_core < hr.star_mass);

    let custom_list = "\
        include ''\n\
        mixing_regions 3\n\
        burning_regions 2\n\
    ";
    let specs = parse_star_history_columns(custom_list, None, &model)
        .expect("parse custom history columns");
    let row = evaluate_star_history_row(&model, &specs).expect("history row");
    let find_f64 = |col: &str| -> f64 {
        row.iter()
            .find_map(|(n, v)| {
                (n == col).then_some(match *v {
                    MesaCellValue::Float(x) => x,
                    MesaCellValue::Int(i) => i as f64,
                })
            })
            .unwrap_or_else(|| panic!("missing column {col}"))
    };
    assert!((find_f64("log_LH") - safe_log10(target_lh_lsun)).abs() < 1.0e-12);
    assert!(
        (find_f64("log_LHe") - safe_log10(target_lhe_lsun)).abs() < 1.0e-12
    );
    assert!(
        (find_f64("log_LZ") - safe_log10(expected_lz_lsun)).abs() < 1.0e-12
    );
    assert!(
        (find_f64("log_Lnuc") - safe_log10(expected_lnuc_nonphoto)).abs()
            < 1.0e-12
    );
    assert!(
        (find_f64("tri_alpha") - safe_log10(target_lhe_lsun)).abs() < 1.0e-12
    );
    assert_eq!(find_f64("mix_type_1") as i64, 1);
    assert!(find_f64("mix_qtop_1") > 0.0 && find_f64("mix_qtop_1") < 1.0);
}

#[test]
fn test_incremental_flush_survives_mid_run_drop_and_profiles_evict_by_priority()
{
    let tmp = TempTestDir::new("flush_evict");
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        output: OutputControls {
            history_interval: 3,
            profile_interval: 2,
            priority_profile_interval: 4,
            max_num_profile_models: 2,
            ..OutputControls::default()
        },
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.dt = 1.0e3 * SECYER;
    set_hydro_vars(&mut model, false, false).expect("hydro");
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    model.save_start_values().expect("save_start_values");

    let abort_hist_path = tmp.path().join("aborted_history.data");
    {
        let mut writer = IncrementalHistoryWriter::new(
            abort_hist_path.clone(),
            default_star_history_specs(),
        );
        model.model_number = 1;
        writer.write_step(&mut model).expect("step 1");
        model.model_number = 2;
        model.star_age += 100.0;
        writer.write_step(&mut model).expect("step 2");
        // Drop `writer` without calling any explicit close method.
    }
    let recovered =
        read_mesa_log_file(&abort_hist_path).expect("read flushed partial log");
    assert_eq!(recovered.num_rows, 2);
    assert_eq!(recovered.column("model_number"), Some(&[1.0, 2.0][..]));

    // Exercise `StarLogsWriter` priority eviction across steps 1..=5. The
    // writer follows the flags `do_one_check_model` latches
    // (`star/private/do_one_utils.f90:1520-1539`, `terminal_interval = 1`
    // so every model is logged), set here as upstream would:
    // - step 1 (first model): history (`evolve.f90:1942`) + priority-2 profile1
    // - step 2 (`% 2 == 0`): priority-1 profile2, no history row
    // - step 3 (`% 3 == 0`): history only
    // - step 4 (`% 4 == 0`): priority-2 profile -> evicts priority-1 model 2 (reusing slot 2!)
    // - step 5 (`is_terminating = true`): history + priority-3 profile ->
    //   evicts oldest priority-2 model 1 (reusing slot 1!)
    let mut logs =
        StarLogsWriter::for_stage(&model, tmp.path(), tmp.path(), None, None)
            .expect("init StarLogsWriter");
    for step in 1..=5_usize {
        model.model_number = step;
        model.star_age = (step as f64) * 1.0e3;
        let sh = &mut model.aux.step_hist;
        sh.need_to_update_history_now = step == 1 || step % 3 == 0;
        sh.need_to_save_profiles_now = step == 1 || step % 2 == 0;
        sh.save_profiles_model_priority =
            if step == 1 || step % 4 == 0 { 2 } else { 1 };
        logs.record_step(&mut model, step == 1, step == 5)
            .expect("record step");
    }

    let log_dir = tmp.path().join("LOGS");
    let hist_tbl = read_mesa_log_file(&log_dir.join("history.data"))
        .expect("history.data");
    assert_eq!(hist_tbl.column("model_number"), Some(&[1.0, 3.0, 5.0][..]));

    let idx = read_profiles_index_file(&log_dir.join("profiles.index"))
        .expect("profiles.index");
    assert_eq!(idx.entries.len(), 2);
    assert_eq!(idx.entries[0].model_number, 4);
    assert_eq!(idx.entries[0].priority, 2);
    assert_eq!(idx.entries[0].profile_number, 2);
    assert_eq!(idx.entries[1].model_number, 5);
    assert_eq!(idx.entries[1].priority, 3);
    assert_eq!(idx.entries[1].profile_number, 1);

    let p1 =
        read_mesa_log_file(&log_dir.join("profile1.data")).expect("profile1");
    assert_eq!(
        p1.header_value("model_number"),
        Some(&MesaHeaderValue::Int(5))
    );
    assert_eq!(p1.num_rows, model.nz);
}

#[test]
fn incremental_history_recreates_deleted_file_with_header_on_next_row() {
    // Upstream checks for the history file before each row and, when it is
    // gone, opens a new one and writes its header
    // (`star/private/history.f90:312-314`); the rows before the deletion
    // are lost.
    let tmp = TempTestDir::new("recreate_deleted");
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.dt = 1.0e3 * SECYER;
    set_hydro_vars(&mut model, false, false).expect("hydro");
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    model.save_start_values().expect("save_start_values");

    let path = tmp.path().join("history.data");
    let mut writer = IncrementalHistoryWriter::new(
        path.clone(),
        default_star_history_specs(),
    );
    for n in 1..=2_usize {
        model.model_number = n;
        writer.write_step(&mut model).expect("row before deletion");
    }
    fs::remove_file(&path).expect("delete history.data");
    for n in 3..=4_usize {
        model.model_number = n;
        writer.write_step(&mut model).expect("row after deletion");
    }
    let tbl = read_mesa_log_file(&path).expect("recreated history.data");
    assert_eq!(tbl.column("model_number"), Some(&[3.0, 4.0][..]));
    assert!(
        tbl.header_value("version_number").is_some(),
        "recreated file has the header"
    );
}

#[test]
fn test_unknown_history_and_profile_columns_fail_loudly() {
    let model =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("zams");
    let err_h = parse_star_history_columns(
        "model_number\nnot_a_mesa_col\n",
        None,
        &model,
    )
    .expect_err("unknown history column must fail");
    assert!(matches!(err_h, StarError::InvalidInput(_)));

    let err_p =
        parse_star_profile_columns("zone\nnot_a_mesa_profile_col\n", None)
            .expect_err("unknown profile column must fail");
    assert!(matches!(err_p, StarError::InvalidInput(_)));
}

#[test]
fn test_two_step_evolve_writes_mesa_logs_and_split_headers() {
    let tmp = TempTestDir::new("two_step");
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        output: OutputControls {
            history_interval: 1,
            profile_interval: 2,
            ..OutputControls::default()
        },
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.dt = 1.0e4 * SECYER;
    model.dt_next = model.dt;
    set_hydro_vars(&mut model, false, false).expect("hydro");
    model.save_start_values().expect("save_start_values");

    let mut logs =
        StarLogsWriter::for_stage(&model, tmp.path(), tmp.path(), None, None)
            .expect("logs");
    for step in 1..=2_usize {
        star_evolve_step(&mut model, false, true, true).expect("evolve step");
        model.mstar_start = model.mstar;
        model.sync_mesh_and_pack().expect("sync");
        set_hydro_vars(&mut model, false, false).expect("hydro");
        model.save_start_values().expect("save_start_values");
        logs.record_step(&mut model, step == 1, step == 2)
            .expect("record");
    }

    let hist =
        read_mesa_log_file(&tmp.path().join("LOGS").join("history.data"))
            .expect("read written history.data");
    assert_eq!(hist.num_rows, 2);
    assert!(hist.column("star_age").expect("star_age")[1] > 0.0);

    // Verify split-header support (`star_history_header_name` & `profile_data_header_suffix`)
    // and stale-file clearing across stages.
    let split_tmp = TempTestDir::new("split_headers");
    let mut split_model = model;
    split_model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.star_history_header_name =
            String::from("history.hdr");
        ctl_mut.output.profile_data_header_suffix =
            String::from(".hdr");
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.profile_interval = 1;
    }).unwrap();
    let mut split_logs = StarLogsWriter::for_stage(
        &split_model,
        split_tmp.path(),
        split_tmp.path(),
        Some(1),
        Some(true),
    )
    .expect("split logs");
    split_logs
        .record_step(&mut split_model, true, true)
        .expect("record split");
    let log_dir = split_tmp.path().join("LOGS");
    let h_hdr =
        fs::read_to_string(log_dir.join("history.hdr")).expect("history.hdr");
    let h_dat =
        fs::read_to_string(log_dir.join("history.data")).expect("history.data");
    assert_eq!(h_hdr.lines().count(), 6);
    assert_eq!(h_dat.lines().count(), 1);
    let combined_h = format!("{h_hdr}{h_dat}");
    assert_eq!(
        read_mesa_log_str(&combined_h)
            .expect("parse split hist")
            .num_rows,
        1
    );

    let p_hdr = fs::read_to_string(log_dir.join("profile1.data.hdr"))
        .expect("profile1.data.hdr");
    let p_dat = fs::read_to_string(log_dir.join("profile1.data"))
        .expect("profile1.data");
    assert_eq!(p_hdr.lines().count(), 6);
    assert_eq!(p_dat.lines().count(), split_model.nz);
}

fn init_split_header_model_step1(tmp_name: &str) -> (StarModel, TempTestDir) {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        output: OutputControls {
            star_history_header_name: String::from("history.hdr"),
            write_profiles_flag: false,
            history_interval: 1,
            ..OutputControls::default()
        },
        ..StarControls::default()
    };
    let mut split_model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    split_model.dt = 1.0e3 * SECYER;
    set_hydro_vars(&mut split_model, false, false).expect("set_hydro_vars");
    split_model.save_start_values().expect("save_start_values");
    let _ =
        star_evolve_step(&mut split_model, false, true, true).expect("step 1");
    split_model.doing_first_model_of_run = false;

    let split_tmp = TempTestDir::new(tmp_name);
    let mut initial_logs = StarLogsWriter::for_stage(
        &split_model,
        split_tmp.path(),
        split_tmp.path(),
        Some(1),
        Some(false),
    )
    .expect("initial logs");
    initial_logs
        .record_step(&mut split_model, true, false)
        .expect("record step 1");
    (split_model, split_tmp)
}

#[test]
fn test_1011_split_headers_preserve_and_append_across_stages() {
    let (mut split_model, split_tmp) =
        init_split_header_model_step1("split_append_1011");

    let log_dir = split_tmp.path().join("LOGS");
    assert!(log_dir.join("history.data").is_file());
    assert!(log_dir.join("history.hdr").is_file());

    // Upstream MESA (`star/private/history.f90:311-322`) leaves existing
    // `history.data` and `history.hdr` intact at stage start; when
    // `!doing_first_model_of_run`, the next row appends without rewriting
    // `history.hdr`, whereas `is_first_step = true` replaces both (#1011).
    let mut cont_logs = StarLogsWriter::for_stage(
        &split_model,
        split_tmp.path(),
        split_tmp.path(),
        Some(1),
        Some(false),
    )
    .expect("cont logs");
    assert!(log_dir.join("history.data").is_file());
    assert!(log_dir.join("history.hdr").is_file());

    let _ = star_evolve_step(&mut split_model, false, true, true)
        .expect("step 2 split");
    cont_logs
        .record_step(&mut split_model, false, false)
        .expect("append step 2 split");
    let h_hdr_after =
        fs::read_to_string(log_dir.join("history.hdr")).expect("history.hdr");
    let h_dat_after =
        fs::read_to_string(log_dir.join("history.data")).expect("history.data");
    assert_eq!(h_hdr_after.lines().count(), 6);
    assert_eq!(h_dat_after.lines().count(), 2);
    let appended_tbl =
        read_mesa_log_str(&format!("{h_hdr_after}{h_dat_after}"))
            .expect("parse appended split hist");
    assert_eq!(appended_tbl.column("model_number"), Some(&[1.0, 2.0][..]));
}

#[test]
fn test_1011_split_headers_empty_data_append_and_first_step_replace() {
    let (mut split_model, split_tmp) =
        init_split_header_model_step1("split_empty_replace_1011");
    let log_dir = split_tmp.path().join("LOGS");

    // `star/private/history.f90:310-322`: upstream checks only
    // `inquire(file = trim(fname), exist = history_file_exists)` on
    // `star_history_name`: even a 0-byte data file with a missing header
    // file opens for append (`i0 = 3`) when `doing_first_model_of_run` and
    // `need_to_set_history_names_etc` are false.
    fs::write(log_dir.join("history.data"), b"")
        .expect("truncate history.data");
    fs::remove_file(log_dir.join("history.hdr")).expect("remove history.hdr");
    let _ = star_evolve_step(&mut split_model, false, true, true)
        .expect("step 2 split");
    let mut empty_append_logs = StarLogsWriter::for_stage(
        &split_model,
        split_tmp.path(),
        split_tmp.path(),
        Some(1),
        Some(false),
    )
    .expect("empty append logs");
    assert!(!empty_append_logs.needs_history_header_for(&split_model, false));
    empty_append_logs
        .record_step(&mut split_model, false, false)
        .expect("append to 0-byte history.data without recreating hdr");
    assert!(!log_dir.join("history.hdr").exists());
    assert_eq!(
        fs::read_to_string(log_dir.join("history.data"))
            .expect("0-byte appended history.data")
            .lines()
            .count(),
        1
    );

    let mut replace_logs = StarLogsWriter::for_stage(
        &split_model,
        split_tmp.path(),
        split_tmp.path(),
        Some(1),
        Some(false),
    )
    .expect("replace logs");
    let _ = star_evolve_step(&mut split_model, false, true, true)
        .expect("step 3 split");
    replace_logs
        .record_step(&mut split_model, true, false)
        .expect("replace step 3 split");
    let h_dat_rep =
        fs::read_to_string(log_dir.join("history.data")).expect("history.data");
    let h_hdr_rep =
        fs::read_to_string(log_dir.join("history.hdr")).expect("history.hdr");
    assert_eq!(h_hdr_rep.lines().count(), 6);
    assert_eq!(h_dat_rep.lines().count(), 1);
    let replaced_tbl = read_mesa_log_str(&format!("{h_hdr_rep}{h_dat_rep}"))
        .expect("parse replaced split hist");
    assert_eq!(replaced_tbl.column("model_number"), Some(&[3.0][..]));
}

#[test]
fn test_multistage_rn_logs_dir_routing() {
    let ms_case = TempTestDir::new("multistage_case");
    let ms_out = TempTestDir::new("multistage_out");
    fs::write(
        ms_case.path().join("rn"),
        "#!/bin/sh\ndo_one inlist_s1 s1.mod LOGS_s1\ndo_one inlist_s2 s2.mod LOGS_s2\n",
    )
    .expect("write rn");
    fs::write(
        ms_case.path().join("inlist_s1"),
        "&star_job\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 's1.mod'\n\
           steps_to_take_before_terminate = 1\n\
         /\n\
         &controls\n\
           initial_mass = 1.0\n\
           initial_z = 0.02\n\
           history_interval = 1\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist_s1");
    fs::write(
        ms_case.path().join("inlist_s2"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 's1.mod'\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 's2.mod'\n\
           steps_to_take_before_terminate = 1\n\
         /\n\
         &controls\n\
           initial_mass = 1.0\n\
           initial_z = 0.02\n\
           history_interval = 1\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist_s2");
    let cache_dir = TempTestDir::new("rates_cache_ms");
    let rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        cache_dir.path(),
        || {
            spyres_runner::run_test_suite_case_with_logs(
                ms_case.path(),
                true,
                Some(1),
                false,
                spyres_star::StarLogsOptions {
                    output_root: Some(ms_out.path()),
                    explicit_history_file: None,
                    history_interval_override: Some(1),
                    write_profiles_override: Some(false),
                    save_search_tracks: false,
                },
            )
        },
    )
    .expect("run 2-stage case");
    assert_eq!(rep.stages.len(), 2);
    let h1 =
        read_mesa_log_file(&ms_out.path().join("LOGS_s1").join("history.data"))
            .expect("LOGS_s1/history.data");
    let h2 =
        read_mesa_log_file(&ms_out.path().join("LOGS_s2").join("history.data"))
            .expect("LOGS_s2/history.data");
    assert_eq!(h1.num_rows, 1);
    assert_eq!(h2.num_rows, 1);
    assert!(!ms_out.path().join("LOGS").exists());
    let _ = fs::remove_file(ms_case.path().join("s1.mod"));
    let _ = fs::remove_file(ms_case.path().join("s2.mod"));
}

fn collect_history_columns_files_in_namelist(
    case_dir: &std::path::Path,
    rel_file: &str,
    visited: &mut std::collections::HashSet<PathBuf>,
    out: &mut Vec<String>,
) {
    let path = case_dir.join(rel_file);
    if !visited.insert(path.clone()) {
        return;
    }
    let Ok(blocks) = spyres_schema::parse_namelist_file(&path) else {
        return;
    };
    let mut read_extra = [false; 6];
    let mut extra_name: [Option<String>; 6] = std::array::from_fn(|_| None);
    for blk in &blocks {
        if !blk.name.eq_ignore_ascii_case("star_job") {
            continue;
        }
        for a in &blk.assignments {
            let k = a.name.to_ascii_lowercase();
            if k == "history_columns_file" {
                if let spyres_schema::ControlValue::String(s) = &a.value {
                    let hcf = s.trim();
                    if !hcf.is_empty() && !out.iter().any(|f| f == hcf) {
                        out.push(hcf.to_owned());
                    }
                }
            } else if k == "read_extra_star_job_inlist" {
                if let Some(sub) =
                    a.subscript.as_deref().and_then(|s| s.parse::<usize>().ok())
                {
                    if (1..=5).contains(&sub) {
                        if let spyres_schema::ControlValue::Logical(b) = a.value
                        {
                            read_extra[sub] = b;
                        }
                    }
                }
            } else if k == "extra_star_job_inlist_name" {
                if let Some(sub) =
                    a.subscript.as_deref().and_then(|s| s.parse::<usize>().ok())
                {
                    if (1..=5).contains(&sub) {
                        if let spyres_schema::ControlValue::String(s) = &a.value
                        {
                            extra_name[sub] = Some(s.trim().to_owned());
                        }
                    }
                }
            }
        }
    }
    for i in 1..=5 {
        if read_extra[i] {
            if let Some(ref f) = extra_name[i] {
                collect_history_columns_files_in_namelist(
                    case_dir, f, visited, out,
                );
            }
        }
    }
}

fn case_history_column_files(case_dir: &std::path::Path) -> Vec<String> {
    let mut candidate_files = vec![
        String::from("history_columns.list"),
        String::from("history_columns_rsp.list"),
        String::from("astero_history_columns.list"),
    ];
    let mut visited = std::collections::HashSet::new();
    if let Ok(stages) = spyres_star::parse_rn_stages(case_dir, false) {
        for st in stages {
            if let spyres_star::RnStage::DoOne { inlist, .. } = st {
                collect_history_columns_files_in_namelist(
                    case_dir,
                    &inlist,
                    &mut visited,
                    &mut candidate_files,
                );
            }
        }
    }
    candidate_files
}

#[test]
fn test_upstream_test_suite_history_column_lists_parse_or_fail_loudly() {
    let model =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("zams");
    let Some(star_suite_dir) =
        spyres_utils::require_mesa_test_input_path("star/test_suite")
    else {
        return;
    };
    let base = star_suite_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("upstream MESA root")
        .to_path_buf();

    // All upstream history_columns.list files parse cleanly (#161, #435).
    let expected_unported: [&str; 0] = [];
    let mut unexpected_failures = Vec::new();
    let mut loud_error_cases = std::collections::BTreeSet::new();
    for rel_suite in
        ["star/test_suite", "binary/test_suite", "astero/test_suite"]
    {
        let suite = base.join(rel_suite);
        if !suite.is_dir() {
            continue;
        }
        for entry in fs::read_dir(&suite).expect("read suite") {
            let case_dir = entry.expect("entry").path();
            if !case_dir.is_dir() {
                continue;
            }
            let cname =
                case_dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
            for fname in case_history_column_files(&case_dir) {
                let p = case_dir.join(&fname);
                if p.is_file() {
                    let txt = fs::read_to_string(&p).expect("read list");
                    match parse_star_history_columns(
                        &txt,
                        Some(&case_dir),
                        &model,
                    ) {
                        Ok(_) => {}
                        Err(StarError::InvalidInput(_))
                            if expected_unported.contains(&cname) =>
                        {
                            loud_error_cases.insert(cname.to_owned());
                        }
                        Err(e) => {
                            unexpected_failures
                                .push(format!("{}: {e:?}", p.display()));
                        }
                    }
                }
            }
        }
    }
    assert!(
        unexpected_failures.is_empty(),
        "unexpected history_columns.list parse failures:\n{}",
        unexpected_failures.join("\n")
    );
    if base.join("binary/test_suite/double_bh").is_dir() {
        let expected_present: std::collections::BTreeSet<String> =
            expected_unported
                .iter()
                .copied()
                .filter(|c| {
                    base.join("star/test_suite").join(c).is_dir()
                        || base.join("binary/test_suite").join(c).is_dir()
                })
                .map(str::to_owned)
                .collect();
        assert_eq!(loud_error_cases, expected_present);
    }
}

struct StageFinishCutExtras {
    hist_path: PathBuf,
    hdr_calls: std::sync::atomic::AtomicUsize,
    cut_done: bool,
    observed_mid_models: Option<Vec<f64>>,
    observed_mid_headers: usize,
    observed_mid_hdr_calls: usize,
}

impl StageFinishCutExtras {
    fn new(hist_path: PathBuf) -> Self {
        Self {
            hist_path,
            hdr_calls: std::sync::atomic::AtomicUsize::new(0),
            cut_done: false,
            observed_mid_models: None,
            observed_mid_headers: 0,
            observed_mid_hdr_calls: 0,
        }
    }
}

impl StarExtras for StageFinishCutExtras {
    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        if model.controls.x_integer_ctrl[0] == 3 {
            let text = fs::read_to_string(&self.hist_path).map_err(|e| {
                StarError::IoError(format!(
                    "failed to read {}: {e}",
                    self.hist_path.display()
                ))
            })?;
            self.observed_mid_headers = text
                .lines()
                .filter(|line| line.contains("version_number"))
                .count();
            let tbl = read_mesa_log_str(&text)?;
            self.observed_mid_models =
                tbl.column("model_number").map(<[f64]>::to_vec);
            self.observed_mid_hdr_calls =
                self.hdr_calls.load(Ordering::Relaxed);
        }
        Ok(())
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if model.controls.x_integer_ctrl[0] == 2 && !self.cut_done {
            self.cut_done = true;
            let k_cut = model
                .q
                .iter()
                .position(|&q| q <= 0.999)
                .map_or(2, |idx| idx + 1);
            if let Err(err) = remove_surface_at_cell_k(
                model,
                k_cut,
                None,
                &mut spyres_star::DefaultStarExtras,
            ) {
                return ExtrasDirective::Error(err.to_string());
            }
        }
        ExtrasDirective::KeepGoing
    }

    fn extra_history_header_items(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.hdr_calls.fetch_add(1, Ordering::Relaxed);
        Ok(vec![(String::from("custom_hdr_item"), 7.5)])
    }
}

/// Three-stage `do_one` fixture mirroring upstream
/// `star/test_suite/make_co_wd/rn:14-16` (`co_core.mod`, `co_wd.mod`,
/// `final.mod`) and its per-stage `save_model_when_terminate = .true.` +
/// `save_model_filename` settings (`inlist_co_core:7-8`,
/// `inlist_remove_env:7-8`, `inlist_settle:7-8`), parameterizing stage 2's
/// `num_trace_history_values` and `terminal_interval`.
fn write_three_stage_append_replace_case(
    case_dir: &Path,
    stage2_trace_values: isize,
    stage2_terminal_interval: isize,
    stage2_max_entropy_steps: isize,
) {
    fs::write(
        case_dir.join("history_columns.list"),
        "model_number\nstar_age\nstar_mass\n",
    )
    .expect("write history_columns.list");
    fs::write(
        case_dir.join("rn"),
        "#!/usr/bin/env bash\n\
         do_one inlist_s1 s1.mod\n\
         do_one inlist_s2 s2.mod\n\
         do_one inlist_s3 s3.mod\n",
    )
    .expect("write rn");
    fs::write(
        case_dir.join("inlist_s1"),
        "&star_job\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 's1.mod'\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           x_integer_ctrl(1) = 1\n\
           history_interval = 3\n\
           max_model_number = 4\n\
         /\n",
    )
    .expect("write inlist_s1");
    fs::write(
        case_dir.join("inlist_s2"),
        format!(
            "&star_job\n\
               load_saved_model = .true.\n\
               load_model_filename = 's1.mod'\n\
               save_model_when_terminate = .true.\n\
               save_model_filename = 's2.mod'\n\
               remove_surface_by_relax_to_star_cut = .true.\n\
               remove_surface_do_entropy = .true.\n\
               timescale_for_relax_composition = 1d-2\n\
               num_steps_to_relax_composition = 2\n\
               timescale_for_relax_entropy = 1d-2\n\
               max_steps_to_relax_entropy = {stage2_max_entropy_steps}\n\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               initial_z = 0.02d0\n\
               x_integer_ctrl(1) = 2\n\
               history_interval = 3\n\
               terminal_interval = {stage2_terminal_interval}\n\
               num_trace_history_values = {stage2_trace_values}\n\
               max_model_number = 9\n\
               limit_for_rel_error_in_energy_conservation = 1d10\n\
               hard_limit_for_rel_error_in_energy_conservation = 1d10\n\
             /\n"
        ),
    )
    .expect("write inlist_s2");
    fs::write(
        case_dir.join("inlist_s3"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 's2.mod'\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 's3.mod'\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           x_integer_ctrl(1) = 3\n\
           history_interval = 3\n\
           terminal_interval = 10\n\
           num_trace_history_values = 2\n\
           max_model_number = 12\n\
           limit_for_rel_error_in_energy_conservation = 1d10\n\
           hard_limit_for_rel_error_in_energy_conservation = 1d10\n\
         /\n",
    )
    .expect("write inlist_s3");
}

#[test]
fn test_1011_multistage_finish_step_cut_without_trace_replaces_history() {
    let case_dir = TempTestDir::new("case_1011_ms_notrace");
    let out_dir = TempTestDir::new("out_1011_ms_notrace");
    // Stage 2 sets `num_trace_history_values = 0` (`do_one_utils.f90:468`), so
    // `do_get_data_for_history_columns` does not run and
    // `need_to_set_history_names_etc = true` from `init.f90:583` survives the
    // `extras_finish_step` cut/relax (`remove_shells.f90:1384`); the first
    // stage-2 history row (`6`) replaces stage 1's `[1, 3, 4]` (`history.f90:313`).
    write_three_stage_append_replace_case(case_dir.path(), 0, 1, 1);

    let cache_dir = TempTestDir::new("rates_cache_1011");
    let hist_path = out_dir.path().join("LOGS").join("history.data");
    let mut extras = StageFinishCutExtras::new(hist_path.clone());
    let rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        cache_dir.path(),
        || {
            run_test_suite_case_with_extras(
                case_dir.path(),
                true,
                None,
                false,
                StarLogsOptions::from_target(out_dir.path(), true, true, false),
                InlistLoadOptions::default(),
                &mut extras,
            )
        },
    )
    .expect("three-stage replace case runs");
    assert!(rep.passed, "expected pass, got {}", rep.termination_code);

    assert_eq!(extras.observed_mid_headers, 1);
    assert_eq!(extras.observed_mid_models.as_deref(), Some(&[6.0, 9.0][..]));
    assert_eq!(extras.observed_mid_hdr_calls, 2);

    let final_tbl = read_mesa_log_file(&hist_path).expect("read final hist");
    assert_eq!(final_tbl.column("model_number"), Some(&[10.0, 12.0][..]));
    assert_eq!(extras.hdr_calls.load(Ordering::Relaxed), 3);
}

#[test]
fn test_1011_multistage_shared_logs_appends_when_finish_step_relaxes() {
    let case_dir = TempTestDir::new("case_1011_ms");
    let out_dir = TempTestDir::new("out_1011_ms");
    // Mirror `make_co_wd` (`part_03 -> part_04 -> part_05`): stage 2 has
    // `num_trace_history_values = 2` and `terminal_interval = 2`. Model 5
    // (`5 % 2 != 0`) relaxes in `extras_finish_step`, clearing
    // `doing_first_model_of_run` + `need_to_update_history_now` without
    // clearing `need_to_set_history_names_etc` (`remove_shells.f90:1321,1384,1388`,
    // `evolve.f90:1942`). On model 6 (`6 % 2 == 0`), `do_terminal_summary`
    // evaluates trace values before `write_history_info`, clearing
    // `need_to_set_history_names_etc = false` (`do_one_utils.f90:469`,
    // `history.f90:499`) so `[6, 9]` appends onto stage 1's `[1, 3, 4]`.
    write_three_stage_append_replace_case(case_dir.path(), 2, 2, 1);

    let cache_dir = TempTestDir::new("rates_cache_1011_ms");
    let hist_path = out_dir.path().join("LOGS").join("history.data");
    let mut extras = StageFinishCutExtras::new(hist_path.clone());
    let rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        cache_dir.path(),
        || {
            run_test_suite_case_with_extras(
                case_dir.path(),
                true,
                None,
                false,
                StarLogsOptions::from_target(out_dir.path(), true, true, false),
                InlistLoadOptions::default(),
                &mut extras,
            )
        },
    )
    .expect("three-stage case runs");
    assert!(rep.passed, "expected pass, got {}", rep.termination_code);

    assert_eq!(extras.observed_mid_headers, 1);
    assert_eq!(
        extras.observed_mid_models.as_deref(),
        Some(&[1.0, 3.0, 4.0, 6.0, 9.0][..])
    );
    assert_eq!(extras.observed_mid_hdr_calls, 1);

    // Stage 3 ran without relax (`doing_first_model_of_run = true`,
    // `terminal_interval = 10` on `10` runs before or alongside; either way
    // `doing_first_model_of_run = true` replaces `LOGS/history.data` at `10`).
    let final_tbl = read_mesa_log_file(&hist_path).expect("read final hist");
    assert_eq!(final_tbl.column("model_number"), Some(&[10.0, 12.0][..]));
    assert_eq!(
        final_tbl
            .header
            .iter()
            .find(|(k, _)| k == "custom_hdr_item")
            .map(|(_, v)| v),
        Some(&MesaHeaderValue::Float(7.5))
    );
    assert_eq!(extras.hdr_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn test_1011_multistage_relax_ending_on_history_interval_multiple_replaces() {
    let case_dir = TempTestDir::new("case_1011_ms_relax_mult");
    let out_dir = TempTestDir::new("out_1011_ms_relax_mult");
    // Here `num_steps_to_relax_composition = 2` (models `1..3`) and
    // `max_steps_to_relax_entropy = 2` (models `4..6`), so the relax terminates
    // on relax model `6` (`6 % history_interval(3) == 0`). `do_bare_bones_check_model`
    // -> `get_history_info` (`do_one_utils.f90:514-551`) arms
    // `need_to_update_history_now = true` (`:534`) while `remove_shells.f90:1321`
    // zeroed `num_trace_history_values = 0` leaving `need_to_set_history_names_etc
    // = true`; `relax.f90:3986,4173,4231` saves/restores `do_history_file`, and
    // `remove_shells.f90:1384-1388` clears `doing_first_model_of_run = false`.
    // Main `star_finish_step` (`run_star_support.f90:742`, `evolve.f90:2325`) then
    // calls `write_history_info` (`history.f90:313,499`) on model 5, replacing
    // stage 1's `[1, 3, 4]` with `[5, 6, 9]`.
    write_three_stage_append_replace_case(case_dir.path(), 2, 2, 2);

    let cache_dir = TempTestDir::new("rates_cache_1011_mult");
    let hist_path = out_dir.path().join("LOGS").join("history.data");
    let mut extras = StageFinishCutExtras::new(hist_path.clone());
    let rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        cache_dir.path(),
        || {
            run_test_suite_case_with_extras(
                case_dir.path(),
                true,
                None,
                false,
                StarLogsOptions::from_target(out_dir.path(), true, true, false),
                InlistLoadOptions::default(),
                &mut extras,
            )
        },
    )
    .expect("three-stage multiple case runs");
    assert!(rep.passed, "expected pass, got {}", rep.termination_code);

    assert_eq!(extras.observed_mid_headers, 1);
    assert_eq!(
        extras.observed_mid_models.as_deref(),
        Some(&[5.0, 6.0, 9.0][..])
    );
    assert_eq!(extras.observed_mid_hdr_calls, 2);

    let final_tbl = read_mesa_log_file(&hist_path).expect("read final hist");
    assert_eq!(final_tbl.column("model_number"), Some(&[10.0, 12.0][..]));
    assert_eq!(extras.hdr_calls.load(Ordering::Relaxed), 3);
}

#[test]
fn test_1011_explicit_history_file_and_incremental_append_semantics() {
    let case_dir = TempTestDir::new("case_1011_exp");
    let out_dir = TempTestDir::new("out_1011_exp");
    write_three_stage_append_replace_case(case_dir.path(), 2, 2, 1);
    // Drop stage 3 so the case stops after stage 2 and leaves the appended
    // file in `out_history.data`.
    fs::write(
        case_dir.path().join("rn"),
        "#!/usr/bin/env bash\n\
         do_one inlist_s1 s1.mod\n\
         do_one inlist_s2 s2.mod\n",
    )
    .expect("rewrite rn");
    let cache_dir = TempTestDir::new("rates_cache_1011_exp");
    let out_file = out_dir.path().join("explicit_history.data");
    let mut extras = StageFinishCutExtras::new(out_file.clone());
    let rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        cache_dir.path(),
        || {
            run_test_suite_case_with_extras(
                case_dir.path(),
                true,
                None,
                false,
                StarLogsOptions::from_target(&out_file, false, true, false),
                InlistLoadOptions::default(),
                &mut extras,
            )
        },
    )
    .expect("two-stage explicit file runs");
    assert!(rep.passed, "expected pass, got {}", rep.termination_code);

    let text = fs::read_to_string(&out_file).expect("read explicit history");
    assert_eq!(
        text.lines()
            .filter(|line| line.contains("version_number"))
            .count(),
        1
    );
    let tbl = read_mesa_log_str(&text).expect("parse explicit history");
    assert_eq!(
        tbl.column("model_number"),
        Some(&[1.0, 3.0, 4.0, 6.0, 9.0][..])
    );
    assert_eq!(extras.hdr_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn test_1011_incremental_history_append_and_need_names_replace() {
    let tmp = TempTestDir::new("direct_1011");
    let hist_file = tmp.path().join("LOGS").join("history.data");
    let specs = parse_star_history_columns(
        "model_number\nstar_mass\n",
        None,
        &load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("zams"),
    )
    .expect("specs");

    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    model.dt = 1.0e3 * SECYER;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model.save_start_values().expect("save_start_values");

    model.model_number = 1;
    model.doing_first_model_of_run = true;
    let mut hw1 =
        IncrementalHistoryWriter::new(hist_file.clone(), specs.clone());
    let ctx1 = StepReportContext::compute_checked(&model).expect("ctx1");
    hw1.write_step_with_ctx_and_extras(&mut model, &ctx1, &[], &[])
        .expect("write row 1");
    drop(hw1);

    model.model_number = 2;
    model.doing_first_model_of_run = false;
    let mut hw2 =
        IncrementalHistoryWriter::new(hist_file.clone(), specs.clone());
    assert!(!hw2.will_write_header(&model, false));
    let ctx2 = StepReportContext::compute_checked(&model).expect("ctx2");
    hw2.write_step_with_ctx_and_extras(&mut model, &ctx2, &[], &[])
        .expect("append row 2");
    drop(hw2);
    let after_append = read_mesa_log_file(&hist_file).expect("read appended");
    assert_eq!(after_append.column("model_number"), Some(&[1.0, 2.0][..]));

    // `need_to_set_history_names_etc = true` replaces on the next history write
    // (`history.f90:312-313`) and clears the flag ONLY after writing (`:499`).
    let mut slw = StarLogsWriter::for_stage(
        &model,
        tmp.path(),
        tmp.path(),
        Some(1),
        Some(false),
    )
    .expect("slw");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = true;
    }).unwrap();
    slw.sync_history_target(&model);
    assert!(model.controls.output.need_to_set_history_names_etc);
    assert!(slw.needs_history_header_for(&model, false));
    model.model_number = 3;
    slw.record_step(&mut model, false, false)
        .expect("replace via need_to_set_history_names_etc");
    assert!(!model.controls.output.need_to_set_history_names_etc);
    let after_rot = read_mesa_log_file(&hist_file).expect("read rotated");
    assert_eq!(after_rot.column("model_number"), Some(&[3.0][..]));

    // Explicit-history-file `StarLogsWriter` also leaves the flag armed across
    // `sync_history_target`, replaces once on write, and clears after (`history.f90:313, 499`).
    let exp_file = tmp.path().join("explicit_rot.data");
    let mut exp_slw = StarLogsWriter::for_explicit_history_file(
        &model,
        tmp.path(),
        exp_file.clone(),
        Some(1),
    )
    .expect("exp_slw");
    model.model_number = 1;
    exp_slw
        .record_step(&mut model, true, false)
        .expect("explicit initial write");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = true;
    }).unwrap();
    exp_slw.sync_history_target(&model);
    assert!(model.controls.output.need_to_set_history_names_etc);
    assert!(exp_slw.needs_history_header_for(&model, false));
    model.model_number = 2;
    exp_slw
        .record_step(&mut model, false, false)
        .expect("explicit replace write");
    assert!(!model.controls.output.need_to_set_history_names_etc);
    model.model_number = 3;
    exp_slw
        .record_step(&mut model, false, false)
        .expect("explicit append after replace");
    let exp_tbl = read_mesa_log_file(&exp_file).expect("read explicit rot");
    assert_eq!(exp_tbl.column("model_number"), Some(&[2.0, 3.0][..]));
}

#[test]
fn test_1011_photo_restart_preserves_need_to_set_history_names_etc() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    // Mid-run `.photo` after history initialization cleared `need_to_set_history_names_etc`
    // (`star/private/photo_out.f90:151`, `star/private/photo_in.f90:248-250`),
    // while `need_to_update_history_now` is NOT serialized in `.photo` (`photo_out.f90`).
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.output.need_to_set_history_names_etc = false;
        })
        .unwrap();
    model.aux.step_hist.need_to_update_history_now = true;
    let photo_false = write_photo_bytes(&model);
    let mut ctrl_true = model.controls.get().clone();
    ctrl_true.output.need_to_set_history_names_etc = true;
    let restarted_false =
        read_photo_bytes(&photo_false, ctrl_true, model.job.get().clone())
            .expect("restart false");
    assert!(
        !restarted_false
            .controls
            .output
            .need_to_set_history_names_etc
    );
    assert!(
        !restarted_false.aux.step_hist.need_to_update_history_now,
        "need_to_update_history_now must not serialize into .photo"
    );

    // Pre-history-write `.photo` (`need_to_set_history_names_etc = true`) restores `true`
    // even when caller supplies `OutputControls::default()` (`false`).
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.output.need_to_set_history_names_etc = true;
        })
        .unwrap();
    let photo_true = write_photo_bytes(&model);
    let mut ctrl_false = model.controls.get().clone();
    ctrl_false.output.need_to_set_history_names_etc = false;
    let restarted_true =
        read_photo_bytes(&photo_true, ctrl_false, model.job.get().clone())
            .expect("restart true");
    assert!(restarted_true.controls.output.need_to_set_history_names_etc);
    assert!(!restarted_true.aux.step_hist.need_to_update_history_now);
}
