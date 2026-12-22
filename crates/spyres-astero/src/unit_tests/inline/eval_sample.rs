// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `eval/sample.rs`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_star::controls::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation, StarControls, StarError,
    StarJobControls,
};
use spyres_star::state::model::StarModel;
use spyres_star::{load_zams_model, set_hydro_vars};

use super::{eval_model_astero_sample, eval_spectro_and_delta_nu_chi2};
use crate::eval::mode_scan::scan_and_save_mode_at_number;
use crate::inlist::controls::{AsteroSearchControls, MAX_CONSTRAINTS};

static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spyres_sample_eval_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, rel: &str, text: &str) {
        fs::write(self.path.join(rel), text).expect("write fixture file");
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

const VALID_L0_GYRE_IN: &str = "\
&model
/
&mode
  l = 0
/
&osc
  outer_bound = 'VACUUM'
  variables_set = 'JCD'
/
&rot
/
&num
  diff_scheme = 'COLLOC_GL4'
/
&scan
  grid_type = 'LINEAR'
  freq_min = 1500
  freq_max = 3500
  freq_min_units = 'UHZ'
  freq_max_units = 'UHZ'
  n_freq = 40
/
&grid
/
";

fn hydrated_solar_zams() -> StarModel {
    let controls = StarControls {
        zbase: 0.02,
        calculate_brunt_n2: true,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    spyres_star::io::report::set_phot_info(&mut model);
    model
}

fn base_gyre_ctrl(gyre_file: &str, gyre_non_ad: bool) -> AsteroSearchControls {
    let mut ctrl = AsteroSearchControls {
        oscillation_code: String::from("gyre"),
        gyre_input_file: String::from(gyre_file),
        gyre_non_ad,
        mesa_dir: Some(PathBuf::from(".")),
        nl: [1, 0, 0, 0],
        ..AsteroSearchControls::default()
    };
    ctrl.freq_target[0] = vec![2000.0];
    ctrl.freq_sigma[0] = vec![1.0];
    ctrl.weights.chi2_seismo_fraction = 1.0;
    ctrl
}

#[test]
fn gyre_init_failure_returns_explicit_error_without_bvp_fallback() {
    let tmp = TempDirGuard::new("gyre_init_err");
    let mut model = hydrated_solar_zams();
    model.model_number = 5;

    // 1. Missing gyre_input_file must return IoError, not BVP modes.
    let missing_ctrl = base_gyre_ctrl("missing_gyre.in", false);
    let missing_err = eval_model_astero_sample(
        &model,
        &missing_ctrl,
        &[0.0; MAX_CONSTRAINTS],
        missing_ctrl.first_params(),
        1,
        &tmp.path,
    )
    .expect_err("missing gyre.in must fail loudly");
    assert!(
        matches!(missing_err, StarError::IoError(_)),
        "expected IoError, got {missing_err:?}"
    );

    // 2. Empty gyre_input_file must return InvalidInput.
    let empty_ctrl = base_gyre_ctrl("   ", false);
    let empty_err = eval_model_astero_sample(
        &model,
        &empty_ctrl,
        &[0.0; MAX_CONSTRAINTS],
        empty_ctrl.first_params(),
        1,
        &tmp.path,
    )
    .expect_err("empty gyre_input_file must fail loudly");
    assert!(
        matches!(empty_err, StarError::InvalidInput(_)),
        "expected InvalidInput, got {empty_err:?}"
    );

    // 3. Invalid GYRE namelist (e.g. missing &model) must propagate
    //    AsteroGyre::init's InvalidInput error (even when outer_bound is
    //    present) rather than falling back to BVP.
    tmp.write("bad_gyre.in", "&osc\n  outer_bound = 'VACUUM'\n/\n");
    let bad_ctrl = base_gyre_ctrl("bad_gyre.in", false);
    let bad_err = eval_model_astero_sample(
        &model,
        &bad_ctrl,
        &[0.0; MAX_CONSTRAINTS],
        bad_ctrl.first_params(),
        1,
        &tmp.path,
    )
    .expect_err("malformed gyre.in must fail loudly");
    assert!(
        matches!(bad_err, StarError::InvalidInput(ref m) if m.contains("&model")),
        "expected GYRE &model InvalidInput, got {bad_err:?}"
    );

    let mut save_ctrl = bad_ctrl;
    save_ctrl.save_mode_model_number = 5;
    let save_err =
        scan_and_save_mode_at_number(&model, &save_ctrl, &tmp.path, &tmp.path)
            .expect_err("save_mode path must also fail loudly on init");
    assert!(
        matches!(save_err, StarError::InvalidInput(ref m) if m.contains("&model")),
        "expected GYRE &model InvalidInput, got {save_err:?}"
    );
}

#[test]
fn gyre_non_ad_is_accepted_and_ignored_like_upstream() {
    let tmp = TempDirGuard::new("gyre_non_ad_ignored");
    tmp.write("gyre.in", VALID_L0_GYRE_IN);
    let mut model = hydrated_solar_zams();
    model.model_number = 7;

    let ctrl_ad = base_gyre_ctrl("gyre.in", false);
    let ctrl_non_ad = base_gyre_ctrl("gyre.in", true);

    let res_ad = eval_model_astero_sample(
        &model,
        &ctrl_ad,
        &[0.0; MAX_CONSTRAINTS],
        ctrl_ad.first_params(),
        1,
        &tmp.path,
    )
    .expect("l=0 GYRE sample eval with gyre_non_ad = false succeeds");
    let res_non_ad = eval_model_astero_sample(
        &model,
        &ctrl_non_ad,
        &[0.0; MAX_CONSTRAINTS],
        ctrl_non_ad.first_params(),
        1,
        &tmp.path,
    )
    .expect("l=0 GYRE sample eval must accept and ignore gyre_non_ad");

    assert_eq!(res_non_ad.chi2.to_bits(), res_ad.chi2.to_bits());
    assert_eq!(res_non_ad.model_orders, res_ad.model_orders);
    assert_eq!(
        res_non_ad.model_freqs[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        res_ad.model_freqs[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        res_non_ad.model_inertias[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        res_ad.model_inertias[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    let mut save_ctrl = ctrl_non_ad;
    save_ctrl.save_mode_model_number = 7;
    save_ctrl.el_to_save = -1;
    scan_and_save_mode_at_number(&model, &save_ctrl, &tmp.path, &tmp.path)
        .expect("save_mode path must accept and ignore gyre_non_ad");
}

#[test]
fn gyre_undefined_upstream_get_modes_returns_explicit_error_without_bvp_fallback(
) {
    let tmp = TempDirGuard::new("gyre_undefined_err");
    // A FILE scan whose record holds a list-directed null value: upstream's
    // `read(unit, *) freq(i)` leaves the element holding memory it never
    // set (search/scan_m.fypp:257-259), so the port returns
    // GyreError::UndefinedUpstream instead of a frequency.
    tmp.write("freqs.txt", ",\n");
    let freqs = tmp.path.join("freqs.txt");
    tmp.write(
        "gyre_l1_dziem.in",
        &format!(
            "\
&model
/
&mode
  l = 1
/
&osc
  outer_bound = 'VACUUM'
/
&rot
/
&num
  diff_scheme = 'COLLOC_GL4'
/
&scan
  grid_type = 'FILE'
  file = '{}'
  freq_units = 'UHZ'
/
&grid
/
",
            freqs.display()
        ),
    );
    let model = hydrated_solar_zams();
    let mut ctrl = AsteroSearchControls {
        oscillation_code: String::from("gyre"),
        gyre_input_file: String::from("gyre_l1_dziem.in"),
        gyre_non_ad: false,
        mesa_dir: Some(PathBuf::from(".")),
        nl: [0, 1, 0, 0],
        ..AsteroSearchControls::default()
    };
    ctrl.freq_target[1] = vec![2000.0];
    ctrl.freq_sigma[1] = vec![1.0];
    ctrl.weights.chi2_seismo_fraction = 1.0;

    let err = eval_model_astero_sample(
        &model,
        &ctrl,
        &[0.0; MAX_CONSTRAINTS],
        ctrl.first_params(),
        1,
        &tmp.path,
    )
    .expect_err("undefined-upstream GYRE path must fail loudly");
    assert!(
        matches!(
            err,
            StarError::InvalidInput(ref m) if m.contains("undefined upstream")
        ),
        "expected GYRE undefined-upstream error, got {err:?}"
    );
}

#[test]
fn chi2_spectro_reproduces_upstream_zero_neg_sigma_and_empty_cnt() {
    use crate::eval::ratios_chi2::eval_astero_chi2;

    let model = hydrated_solar_zams();
    let values = [0.0_f64; MAX_CONSTRAINTS];

    // 1. Empty spectroscopic selection: NaN when normalized, 0.0 when unnormalized.
    let mut ctrl = AsteroSearchControls {
        include_age_in_chi2_spectro: false,
        ..AsteroSearchControls::default()
    };
    ctrl.weights.normalize_chi2_spectro = true;
    let (chi2_empty_norm, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &values)
            .expect("eval_spectro_and_delta_nu_chi2");
    assert!(chi2_empty_norm.is_nan());

    ctrl.weights.normalize_chi2_spectro = false;
    let (chi2_empty_raw, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &values)
            .expect("eval_spectro_and_delta_nu_chi2");
    assert_eq!(chi2_empty_raw.to_bits(), 0.0_f64.to_bits());

    // 2. Constraint with `sigma == 0`: `+Inf` if `value != target`, `NaN` if equal.
    ctrl.weights.normalize_chi2_spectro = true;
    ctrl.indexed_constraints[0].include = true;
    ctrl.indexed_constraints[0].target = 5777.0;
    ctrl.indexed_constraints[0].sigma = 0.0;
    let mut vals_diff = values;
    vals_diff[0] = 5800.0;
    let (chi2_inf, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &vals_diff)
            .expect("eval_spectro_and_delta_nu_chi2");
    assert!(chi2_inf.is_infinite() && chi2_inf.is_sign_positive());

    let mut vals_eq = values;
    vals_eq[0] = 5777.0;
    let (chi2_zero_div_zero, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &vals_eq)
            .expect("eval_spectro_and_delta_nu_chi2");
    assert!(chi2_zero_div_zero.is_nan());

    // 3. `include_age_in_chi2_spectro = true` with `age_sigma == 0` -> Inf.
    ctrl.indexed_constraints[0].include = false;
    ctrl.include_age_in_chi2_spectro = true;
    ctrl.age_target = model.star_age + 1.0e8;
    ctrl.age_sigma = 0.0;
    let (chi2_age_inf, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &values)
            .expect("eval_spectro_and_delta_nu_chi2");
    assert!(chi2_age_inf.is_infinite() && chi2_age_inf.is_sign_positive());

    // 4. Negative sigma is squared and included in `cnt`, matching `get_chi2_spectro`.
    ctrl.include_age_in_chi2_spectro = false;
    ctrl.indexed_constraints[0].include = true;
    ctrl.indexed_constraints[0].target = 5777.0;
    ctrl.indexed_constraints[0].sigma = -10.0;
    let (chi2_neg_sig, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &vals_diff)
            .expect("eval_spectro_and_delta_nu_chi2");
    let expected_term0 = spyres_math::pow2((5800.0_f64 - 5777.0) / -10.0);
    assert_eq!(chi2_neg_sig.to_bits(), 0x4015_28F5_C28F_5C28);
    assert_eq!(chi2_neg_sig.to_bits(), expected_term0.to_bits());

    // Adding a second constraint confirms `cnt == 2` includes the negative-sigma term.
    ctrl.indexed_constraints[1].include = true;
    ctrl.indexed_constraints[1].target = 1.0;
    ctrl.indexed_constraints[1].sigma = 2.0;
    vals_diff[1] = 3.0;
    let (chi2_two_terms, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &vals_diff)
            .expect("eval_spectro_and_delta_nu_chi2");
    assert_eq!(
        chi2_two_terms.to_bits(),
        ((expected_term0 + 1.0) / 2.0).to_bits()
    );

    // Meanwhile `get_chi2` (`eval_astero_chi2`) still guards `sigma > 0`.
    let (_, _, chi2_get_chi2, _, _, _) = eval_astero_chi2(
        &ctrl.weights,
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        &[5777.0],
        &[-10.0],
        &[5800.0],
    );
    assert_eq!(chi2_get_chi2.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn kjeldsen_pre_have_all_l0_delta_nu_model_regression_snapshot() {
    // Self-derived regression snapshot (`#145`): verifies that
    // `get_one_el_info(0)` (`astero_support.f90:207`) updates
    // `delta_nu_model` before `have_all_l0_freqs` (`extras_support.f90:552-556`).
    let mut ctrl = AsteroSearchControls {
        correction_scheme: String::from("kjeldsen"),
        correction_factor: 1.0,
        correction_b: 4.25,
        delta_nu: 135.0,
        nu_max: 2500.0,
        nl: [3, 0, 0, 0],
        ..AsteroSearchControls::default()
    };
    ctrl.freq_target[0] = vec![1900.0, 2035.0, 2170.0];
    ctrl.freq_sigma[0] = vec![1.0; 3];
    ctrl.l0_n_obs = vec![13.0, 14.0, 15.0];

    // Duplicate matched radial frequency triggers `have_all_l0_freqs() == false`
    // (`extras_support.f90:552-556`), yet `get_one_el_info(0)` (`astero_support.f90:207`)
    // already computed `delta_nu_model = sum_1 / sum_2` and left `surf_coef1/2` untouched.
    let dup_pos = [1900.0, 1900.0, 2100.0];
    let ine = [1.0e-7; 3];
    let dummy_model = StarModel::new(
        0,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let out_pos = super::eval_l0_surface_stage(
        &dummy_model,
        false,
        &ctrl,
        &dup_pos,
        &ine,
        135.0,
        2500.0,
        2600.0,
        3078.0,
        99.5,
    )
    .expect("l0 stage pos");
    assert!(out_pos.mode_match_failed);
    assert!(!out_pos.freq_corr_applied);
    assert_eq!(out_pos.delta_nu_uhz, 100.0);
    assert!(out_pos.correction_r > 0.0);
    assert_eq!(out_pos.a_div_r, 0.0);
    assert_eq!(out_pos.model_freqs_corr_0, dup_pos);

    // When duplicate `l=0` match also yields `r <= 0`, `delta_nu_model` is
    // still updated, `correction_r` holds the computed `<= 0` value, and
    // `a_div_r` keeps `-1.0`.
    let dup_mod = [1000.0, 1000.0, 2500.0];
    let out_dup = super::eval_l0_surface_stage(
        &dummy_model,
        false,
        &ctrl,
        &dup_mod,
        &ine,
        135.0,
        2500.0,
        2600.0,
        3078.0,
        99.5,
    )
    .expect("l0 stage neg r");
    assert!(out_dup.mode_match_failed);
    assert!(!out_dup.freq_corr_applied);
    assert_eq!(out_dup.delta_nu_uhz, 750.0);
    assert_eq!(out_dup.a_div_r, -1.0);
    assert!(out_dup.correction_r < 0.0);
    assert_eq!(out_dup.model_freqs_corr_0, dup_mod);

    // With `correction_factor = 0.0` and distinct `l=0` modes, `get_freq_corr`
    // runs and preserves `-1.0` sentinels on both `a_div_r`/`correction_r`
    // and `surf_coef1`/`surf_coef2` (`astero_support.f90:182,1282-1283`),
    // leaving `delta_nu_model` at `s% delta_nu`.
    ctrl.correction_factor = 0.0;
    let ok_mod = [1900.0, 2035.0, 2170.0];
    let out_cf0 = super::eval_l0_surface_stage(
        &dummy_model,
        false,
        &ctrl,
        &ok_mod,
        &ine,
        135.0,
        2500.0,
        2600.0,
        3078.0,
        142.25,
    )
    .expect("cf=0 l0 stage");
    assert!(!out_cf0.mode_match_failed);
    assert!(out_cf0.freq_corr_applied);
    assert_eq!(out_cf0.delta_nu_uhz, 142.25);
    assert_eq!(out_cf0.a_div_r, -1.0);
    assert_eq!(out_cf0.correction_r, -1.0);
    assert_eq!(out_cf0.surf_coef1, -1.0);
    assert_eq!(out_cf0.surf_coef2, -1.0);
}

#[test]
fn photosphere_cache_required_and_used_by_delta_nu_and_chi2() {
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    let mut ctrl = AsteroSearchControls {
        delta_nu: 135.0,
        delta_nu_sigma: 2.0,
        ..AsteroSearchControls::default()
    };
    let values = [0.0_f64; MAX_CONSTRAINTS];

    assert!(matches!(
        super::eval_model_delta_nu_and_nu_max(&model),
        Err(spyres_star::StarError::InvalidInput(_))
    ));
    assert!(matches!(
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &values),
        Err(spyres_star::StarError::InvalidInput(_))
    ));

    spyres_star::io::report::set_phot_info(&mut model);
    let cached = spyres_star::io::report::cached_photosphere_info(&model)
        .expect("cached");
    let expected_dnu =
        super::eval_model_delta_nu_and_nu_max(&model).expect("cached dnu");
    let (_, chi2_before, dnu_before) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &values)
            .expect("cached chi2");

    // Mutate live `eval_photosphere_info` without refreshing cache (`report.f90:327`).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 0.5;
    }).unwrap();
    model.tau_base = 1.0e99;
    model.l_center = 16.0 * spyres_const::L_SUN;
    let live = spyres_star::io::report::eval_photosphere_info(&model);
    assert_ne!(live.r_rsun.to_bits(), cached.r_rsun.to_bits());

    let got_dnu = super::eval_model_delta_nu_and_nu_max(&model)
        .expect("dnu ignores uncached live change");
    let (_, chi2_after, dnu_after) =
        eval_spectro_and_delta_nu_chi2(&model, &ctrl, &values)
            .expect("chi2 ignores uncached live change");
    assert_eq!(got_dnu.0.to_bits(), expected_dnu.0.to_bits());
    assert_eq!(got_dnu.1.to_bits(), expected_dnu.1.to_bits());
    assert_eq!(dnu_after.to_bits(), dnu_before.to_bits());
    assert_eq!(chi2_after.to_bits(), chi2_before.to_bits());
    ctrl.delta_nu_sigma = -1.0;
    assert!(eval_spectro_and_delta_nu_chi2(&model, &ctrl, &values).is_ok());
}

#[test]
fn sample_rejects_bad_seismo_fraction_and_matches_have_all_l0_prev_anchor() {
    let tmp = TempDirGuard::new("bad_frac_l0");
    let model = hydrated_solar_zams();
    let mut bad_ctrl = AsteroSearchControls::default();
    bad_ctrl.weights.chi2_seismo_fraction = -0.1;
    let err_lo = eval_model_astero_sample(
        &model,
        &bad_ctrl,
        &[0.0; MAX_CONSTRAINTS],
        bad_ctrl.first_params(),
        1,
        &tmp.path,
    )
    .expect_err("chi2_seismo_fraction < 0 must error");
    assert!(matches!(err_lo, StarError::InvalidInput(_)));

    bad_ctrl.weights.chi2_seismo_fraction = 1.25;
    let err_hi = eval_model_astero_sample(
        &model,
        &bad_ctrl,
        &[0.0; MAX_CONSTRAINTS],
        bad_ctrl.first_params(),
        1,
        &tmp.path,
    )
    .expect_err("chi2_seismo_fraction > 1 must error");
    assert!(matches!(err_hi, StarError::InvalidInput(_)));

    // `have_all_l0_freqs` (`extras_support.f90:606-616`) anchors `prev = model_freq(0, 1)`.
    let mut l0_ctrl = AsteroSearchControls {
        correction_scheme: String::from("none"),
        nl: [3, 0, 0, 0],
        ..AsteroSearchControls::default()
    };
    l0_ctrl.freq_target[0] = vec![1900.0, 2035.0, 2170.0];
    l0_ctrl.freq_sigma[0] = vec![1.0; 3];
    let dummy_model = StarModel::new(
        0,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let ok_tail_dup = super::eval_l0_surface_stage(
        &dummy_model,
        false,
        &l0_ctrl,
        &[1900.0, 2035.0, 2035.0],
        &[1.0e-7; 3],
        135.0,
        2500.0,
        2500.0,
        3078.0,
        135.0,
    )
    .expect("tail repeat passes prev = freq[0]");
    assert!(!ok_tail_dup.mode_match_failed);

    let fail_prev_dup = super::eval_l0_surface_stage(
        &dummy_model,
        false,
        &l0_ctrl,
        &[1900.0, 2035.0, 1900.0],
        &[1.0e-7; 3],
        135.0,
        2500.0,
        2500.0,
        3078.0,
        135.0,
    )
    .expect("repeat of freq[0] fails");
    assert!(fail_prev_dup.mode_match_failed);
}

#[test]
fn other_astero_freq_corr_dispatches_and_missing_hook_fails() {
    struct ShiftCorr;
    impl spyres_star::OtherAsteroFreqCorrHook for ShiftCorr {
        fn call(
            &self,
            args: &spyres_star::OtherAsteroFreqCorrArgs<'_>,
        ) -> Result<spyres_star::OtherAsteroFreqCorrOut, spyres_star::StarError>
        {
            assert!(args.radial_only);
            Ok(spyres_star::OtherAsteroFreqCorrOut {
                corrected: args.model_freqs.iter().map(|f| f + 12.5).collect(),
                a_div_r: 0.25,
                correction_r: 4.5,
                surf_coef1: 1.5,
                surf_coef2: -2.5,
                delta_nu_uhz: 141.0,
            })
        }
    }
    struct AsteroExtrasWithCorr;
    impl spyres_star::inlist::runner::StarExtras for AsteroExtrasWithCorr {
        fn other_astero_freq_corr_handle(
            &self,
        ) -> Option<spyres_star::OtherAsteroFreqCorrHandle> {
            Some(spyres_star::OtherAsteroFreqCorrHandle::new(ShiftCorr))
        }
    }
    let mut ctrl = AsteroSearchControls {
        correction_scheme: String::from("none"),
        nl: [3, 0, 0, 0],
        ..AsteroSearchControls::default()
    };
    ctrl.freq_target[0] = vec![1900.0, 2035.0, 2170.0];
    ctrl.freq_sigma[0] = vec![1.0; 3];
    let freqs = [1900.0, 2035.0, 2170.0];
    let ine = [1.0e-7; 3];

    let mut m = StarModel::new(
        0,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let err = super::eval_l0_surface_stage(
        &m, true, &ctrl, &freqs, &ine, 135.0, 2500.0, 2500.0, 3078.0, 135.0,
    )
    .err()
    .expect("missing hook must fail loudly");
    assert!(
        err.to_string().contains("#1707")
            && err.to_string().contains("use_other_astero_freq_corr"),
        "{err}"
    );

    spyres_star::inlist::runner::install_star_aux_hooks(
        &AsteroExtrasWithCorr,
        &mut m,
    );
    let off = super::eval_l0_surface_stage(
        &m, false, &ctrl, &freqs, &ine, 135.0, 2500.0, 2500.0, 3078.0, 135.0,
    )
    .expect("flag false preserves default");
    assert_eq!(off.model_freqs_corr_0, freqs);
    assert_eq!(off.surf_coef1, 0.0);

    let on = super::eval_l0_surface_stage(
        &m, true, &ctrl, &freqs, &ine, 135.0, 2500.0, 2500.0, 3078.0, 135.0,
    )
    .expect("custom hook dispatches");
    assert_eq!(on.model_freqs_corr_0, vec![1912.5, 2047.5, 2182.5]);
    assert_eq!(on.a_div_r, 0.25);
    assert_eq!(on.correction_r, 4.5);
    assert_eq!(on.surf_coef1, 1.5);
    assert_eq!(on.surf_coef2, -2.5);
    assert_eq!(on.delta_nu_uhz, 141.0);
}

#[test]
fn astero_case_hooks_other_adipls_mode_info_default_and_override() {
    use crate::pulse::adipls_support::AdiplsModeInfoFn;
    use crate::search::driver::AsteroCaseHooks;
    #[allow(clippy::unnecessary_wraps)]
    fn custom_cb(
        _el: i32,
        _order: i32,
        _em: i32,
        _freq: f64,
        _inertia: f64,
        _x: &[f64],
        _y: &[f64],
        _iy: usize,
        _nn: usize,
    ) -> Result<(), spyres_star::StarError> {
        Ok(())
    }
    struct DefaultHooks;
    impl AsteroCaseHooks for DefaultHooks {
        fn set_param(
            &mut self,
            _: &mut spyres_star::inlist::parser::InlistBundle,
            _: &AsteroSearchControls,
            _: &str,
            _: f64,
        ) -> Result<(), spyres_star::StarError> {
            Ok(())
        }
        fn set_constraint_value(
            &mut self,
            _: &StarModel,
            _: &AsteroSearchControls,
            _: &str,
        ) -> Result<f64, spyres_star::StarError> {
            Ok(0.0)
        }
    }
    struct CustomHooks;
    impl AsteroCaseHooks for CustomHooks {
        fn set_param(
            &mut self,
            _: &mut spyres_star::inlist::parser::InlistBundle,
            _: &AsteroSearchControls,
            _: &str,
            _: f64,
        ) -> Result<(), spyres_star::StarError> {
            Ok(())
        }
        fn set_constraint_value(
            &mut self,
            _: &StarModel,
            _: &AsteroSearchControls,
            _: &str,
        ) -> Result<f64, spyres_star::StarError> {
            Ok(0.0)
        }
        fn other_adipls_mode_info(&self) -> Option<AdiplsModeInfoFn> {
            Some(custom_cb)
        }
    }
    assert!(DefaultHooks.other_adipls_mode_info().is_none());
    assert!(CustomHooks.other_adipls_mode_info().is_some());
}
