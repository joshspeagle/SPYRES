// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `mix/mix_info.rs`.

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::hydro::vars::set_hydro_vars;
use crate::init::zams::load_zams_model;
use crate::io::report::eval_conv_and_mx_summary;
use crate::mix::mix_info::{
    clean_mixing_glitches, close_convection_gaps, close_semiconvection_gaps,
    close_thermohaline_gaps, compute_convection_sigmas, eval_dxdt_mix,
    locate_convection_boundaries, set_cz_bdy_mass, set_gradt_excess_alpha,
    set_mixing_info,
};
use crate::mix::mixing_state::MAX_NUM_MIXING_REGIONS;
use crate::mix::overshoot::{
    add_overshooting, eval_overshoot_exp, eval_overshoot_step,
};
use crate::state::model::StarModel;
use spyres_chem::NuclideCatalog;
use spyres_const::{MixingType, M_SUN};

fn make_alternating_conv_model(
    n_regions: usize,
    core_convective: bool,
    top_to_surface: bool,
) -> (StarModel, Vec<(f64, f64)>) {
    // Each convective region uses one convective cell followed by one
    // radiative cell; `set_cz_bdy_mass` walks `k` from `nz - 1` (center)
    // down to `1` (`k = nz-2` down to `1` in `0`-based indexing, matching
    // `do k = nz-1, 2, -1` in `star/private/mix_info.f90:496`).
    let nz = 2 * n_regions + 5;
    let cat = NuclideCatalog::builtin_ref();
    let cid_h1 = cat.get_nuclide_index("h1").expect("h1");
    let cid_he4 = cat.get_nuclide_index("he4").expect("he4");
    let mut model = StarModel::new(
        nz,
        vec![cid_h1, cid_he4],
        StarJobControls::default(),
        StarControls::default(),
    );
    let m_center = 0.25 * M_SUN;
    let xmstar = 2.0 * M_SUN;
    let mstar = m_center + xmstar;
    let dq_val = 1.0 / f64::from(u32::try_from(nz).expect("nz fits u32"));
    model.m_center = m_center;
    model.xmstar = xmstar;
    model.mstar = mstar;
    model.dq = vec![dq_val; nz];
    model.q = (0..nz)
        .map(|k| {
            f64::from(u32::try_from(nz - k).expect("nz - k fits u32")) * dq_val
        })
        .collect();
    model.m = model.q.iter().map(|&q| m_center + q * xmstar).collect();
    model.mixing_type = vec![MixingType::NoMixing; nz];
    model.aux.mixing.cz_bdy_dq = (0..nz)
        .map(|k| {
            0.05 * dq_val
                * f64::from(u32::try_from((k % 3) + 1).expect("fits u32"))
        })
        .collect();

    let mass_at = |m: &StarModel, k: usize| {
        m.m_center + (m.q[k] - m.aux.mixing.cz_bdy_dq[k]) * m.xmstar
    };

    let mut expected = Vec::with_capacity(n_regions);
    let mut k = nz - 1;
    for idx in 0..n_regions {
        if idx == 0 && core_convective {
            model.mixing_type[nz - 1] = MixingType::ConvectiveMixing;
            let k_top = nz - 2;
            model.mixing_type[k_top] = MixingType::NoMixing;
            expected.push((m_center, mass_at(&model, k_top)));
            k = k_top - 1;
        } else {
            if k == nz - 1 {
                k -= 1;
            }
            let k_bot = k;
            model.mixing_type[k_bot] = MixingType::ConvectiveMixing;
            if idx + 1 == n_regions && top_to_surface {
                for mt in &mut model.mixing_type[0..=k_bot] {
                    *mt = MixingType::ConvectiveMixing;
                }
                expected.push((mass_at(&model, k_bot), mstar));
            } else {
                let k_top = k_bot - 1;
                model.mixing_type[k_top] = MixingType::NoMixing;
                expected.push((mass_at(&model, k_bot), mass_at(&model, k_top)));
                k = k_top - 1;
            }
        }
    }
    (model, expected)
}

#[test]
fn test_set_cz_bdy_mass_below_and_at_max_num_mixing_regions() {
    // Source: hand-derived from MESA 26.4.1 `star/private/mix_info.f90:
    // 484-518` and `star_data/public/star_data_def.inc:359`
    // (`max_num_mixing_regions = 100`).
    for &(n_regions, core_conv, to_surf) in &[
        (0_usize, false, false),
        (3, true, true),
        (MAX_NUM_MIXING_REGIONS, false, false),
        (MAX_NUM_MIXING_REGIONS, true, true),
    ] {
        let (mut model, expected) =
            make_alternating_conv_model(n_regions, core_conv, to_surf);
        set_cz_bdy_mass(&mut model);
        assert!(model.aux.mixing.have_new_cz_bdy_info);
        assert_eq!(model.aux.mixing.cz_bot_mass.len(), n_regions);
        assert_eq!(model.aux.mixing.cz_top_mass.len(), n_regions);
        for (i, &(exp_bot, exp_top)) in expected.iter().enumerate() {
            assert_eq!(
                model.aux.mixing.cz_bot_mass[i].to_bits(),
                exp_bot.to_bits(),
                "bot mismatch at region {i} for n_regions={n_regions}"
            );
            assert_eq!(
                model.aux.mixing.cz_top_mass[i].to_bits(),
                exp_top.to_bits(),
                "top mismatch at region {i} for n_regions={n_regions}"
            );
        }
    }
}

#[test]
fn test_set_cz_bdy_mass_caps_at_100_and_overwrites_last_cz_top_mass() {
    // Source: hand-derived from MESA 26.4.1 `star/private/mix_info.f90:
    // 496-516` and `star/private/report.f90:463-470`: once `n_conv_regions == 100`,
    // `cz_bot_mass` keeps only the first 100 bottoms, while every later
    // region's top (`:499`) and final `mstar` (`:515`) overwrite entry 99.
    let (mut m_internal, expected_internal) =
        make_alternating_conv_model(102, true, false);
    m_internal.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.conv_core_gap_dq_limit = 1.0;
    }).unwrap();
    set_cz_bdy_mass(&mut m_internal);
    assert_eq!(m_internal.aux.mixing.cz_bot_mass.len(), 100);
    assert_eq!(m_internal.aux.mixing.cz_top_mass.len(), 100);
    for i in 0..99 {
        assert_eq!(
            m_internal.aux.mixing.cz_bot_mass[i].to_bits(),
            expected_internal[i].0.to_bits()
        );
        assert_eq!(
            m_internal.aux.mixing.cz_top_mass[i].to_bits(),
            expected_internal[i].1.to_bits()
        );
    }
    assert_eq!(
        m_internal.aux.mixing.cz_bot_mass[99].to_bits(),
        expected_internal[99].0.to_bits()
    );
    // Region 102 (index 101) overwrote region 100's and 101's tops.
    assert_ne!(
        m_internal.aux.mixing.cz_top_mass[99].to_bits(),
        expected_internal[99].1.to_bits()
    );
    assert_ne!(
        m_internal.aux.mixing.cz_top_mass[99].to_bits(),
        expected_internal[100].1.to_bits()
    );
    assert_eq!(
        m_internal.aux.mixing.cz_top_mass[99].to_bits(),
        expected_internal[101].1.to_bits()
    );
    let summary = eval_conv_and_mx_summary(&m_internal);
    assert_eq!(
        summary.mass_conv_core.to_bits(),
        (expected_internal[101].1 / M_SUN).to_bits()
    );

    // When region 101 extends to the surface, `:515` sets entry 99 to
    // `model.mstar` while keeping region 100's `cz_bot_mass[99]`.
    let (mut m_surface, expected_surface) =
        make_alternating_conv_model(101, false, true);
    set_cz_bdy_mass(&mut m_surface);
    assert_eq!(m_surface.aux.mixing.cz_bot_mass.len(), 100);
    assert_eq!(m_surface.aux.mixing.cz_top_mass.len(), 100);
    assert_eq!(
        m_surface.aux.mixing.cz_bot_mass[99].to_bits(),
        expected_surface[99].0.to_bits()
    );
    assert_eq!(
        m_surface.aux.mixing.cz_top_mass[99].to_bits(),
        m_surface.mstar.to_bits()
    );
}

#[test]
fn test_eval_overshoot_exp_and_step_wrappers_and_short_brunt_b_error() {
    let ctrl = StarControls {
        initial_mass: 4.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("4 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    locate_convection_boundaries(&mut model).expect("locate CZ boundaries");
    assert_ne!(model.aux.mixing.conv_bdy_loc, []);

    let nz = model.nz;
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            let ov0 = &mut ctl_mut.mix_wind.overshoot_sets[0];
            ov0.scheme = String::from("exponential");
            ov0.zone_type = String::from("any");
            ov0.zone_loc = String::from("core");
            ov0.bdy_loc = String::from("top");
            ov0.f = 0.016;
            ov0.f0 = 0.004;
        })
        .unwrap();

    let mut d_exp = vec![0.0; nz];
    let mut vc_exp = vec![0.0; nz];
    let (ka_exp, kb_exp) =
        eval_overshoot_exp(&model, 0, 0, &mut d_exp, &mut vc_exp)
            .expect("eval_overshoot_exp");
    assert!(ka_exp >= kb_exp);
    assert!(d_exp[kb_exp..=ka_exp].iter().any(|&d| d > 0.0));

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.overshoot_sets[0].scheme = String::from("step");
    }).unwrap();
    let mut d_step = vec![0.0; nz];
    let mut vc_step = vec![0.0; nz];
    let (ka_step, kb_step) =
        eval_overshoot_step(&model, 0, 0, &mut d_step, &mut vc_step)
            .expect("eval_overshoot_step");
    assert!(ka_step >= kb_step);
    assert!(d_step[kb_step..=ka_step].iter().any(|&d| d > 0.0));

    // Verify out-of-range rule index and short output buffers fail loudly.
    assert!(
        eval_overshoot_exp(&model, 0, 999, &mut d_exp, &mut vc_exp).is_err()
    );
    let mut short_buf = vec![0.0; nz - 1];
    assert!(
        eval_overshoot_step(&model, 0, 0, &mut short_buf, &mut vc_step)
            .is_err()
    );

    // Truncated `unsmoothed_brunt_b` when `overshoot_brunt_B_max > 0` must fail loudly.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.overshoot_brunt_b_max = 1.0e-3;
        ctl_mut.calculate_brunt_n2 = true;
        ctl_mut.calculate_brunt_b = true;
    }).unwrap();
    model.aux.mixing.unsmoothed_brunt_b.clear();
    assert!(add_overshooting(&mut model).is_err());
}

#[test]
fn test_close_gap_helpers_and_remove_tiny_mixing_with_zero_threshold() {
    let nz = 7_usize;
    let mut base = StarModel::new(
        nz,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    base.r = (0..nz).map(|k| ((nz - k) as f64) * 1.0e10).collect();
    base.peos = vec![1.0e15; nz];
    base.rho = vec![1.0; nz];
    base.grav = vec![1.0e3; nz]; // Hp = 1e12 cm >> dr = 1e10 cm
    base.d_mix = vec![1.0e8, 1.0e8, 0.0, 0.0, 1.0e8, 1.0e8, 0.0];
    base.conv_vel = vec![1.0e4; nz];
    base.aux.mixing.cdc = vec![1.0e30; nz];

    for (mt, close_fn) in [
        (
            MixingType::ConvectiveMixing,
            close_convection_gaps
                as fn(&mut StarModel) -> Result<(), StarError>,
        ),
        (
            MixingType::ThermohalineMixing,
            close_thermohaline_gaps
                as fn(&mut StarModel) -> Result<(), StarError>,
        ),
        (
            MixingType::SemiconvectiveMixing,
            close_semiconvection_gaps
                as fn(&mut StarModel) -> Result<(), StarError>,
        ),
    ] {
        let mut m = base.clone();
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.min_convective_gap = 1.0;
            ctl_mut.mix_wind.min_thermohaline_gap = 1.0;
            ctl_mut.mix_wind.min_semiconvection_gap = 1.0;
        }).unwrap();
        m.mixing_type = vec![
            mt,
            mt,
            MixingType::NoMixing,
            MixingType::NoMixing,
            mt,
            mt,
            MixingType::NoMixing,
        ];
        close_fn(&mut m).expect("close gaps");
        assert_eq!(m.mixing_type[2], mt);
        assert_eq!(m.mixing_type[3], mt);
    }

    // With `clip_d_limit = 0.0`, negative `d_mix` must still be zeroed verbatim.
    // Clear adjacent `cdc[3]` so `remove_mixing_singletons` does not refill it.
    let mut m_neg = base;
    m_neg.mixing_type = vec![MixingType::ConvectiveMixing; nz];
    m_neg.aux.mixing.cdc[3] = 0.0;
    m_neg.d_mix[2] = -1.0e-20;
    clean_mixing_glitches(&mut m_neg, 0.0, -1.0);
    assert_eq!(m_neg.d_mix[2], 0.0);
    assert_eq!(m_neg.mixing_type[2], MixingType::NoMixing);
    assert_eq!(m_neg.d_mix[1], 1.0e8);
}

#[test]
fn test_compute_convection_sigmas_preserves_sig_raw_below_one_and_bad_nums() {
    let nz = 4_usize;
    let mut model = StarModel::new(
        nz,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.xmstar = 1.0e33;
    model.dq = vec![0.25; nz];
    model.rho = vec![1.0; nz];
    model.r = vec![4.0e10, 3.0e10, 2.0e10, 1.0e10];
    model.d_mix = vec![0.0; nz];
    let sentinel = 42.5_f64;
    model.aux.mixing.sig_raw = vec![sentinel; nz];

    compute_convection_sigmas(&mut model, 1.0e6, 0.0, 1.0e10).unwrap();
    assert_eq!(
        model.aux.mixing.sig_raw,
        vec![sentinel; nz],
        "max_sig < 1 must return before overwriting sig_raw"
    );

    // Non-finite `sig` aborts under `stop_for_bad_nums` and caps to `1e99` otherwise
    // before `sig_term_limit` clipping reduces `sig`.
    model.d_mix[2] = f64::NAN;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    assert!(compute_convection_sigmas(&mut model, 1.0e6, 1.0, 1.0e10).is_err());

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = false;
    }).unwrap();
    compute_convection_sigmas(&mut model, 1.0e6, 1.0, 1.0e10).unwrap();
    assert_eq!(model.aux.mixing.sig_raw[2], 1.0e99);
    let expected_lim = 1.0e10 * model.xmstar * 0.25 / 1.0e6;
    assert_eq!(model.sig[2].to_bits(), expected_lim.to_bits());

    // Check `set_mixing_info` still runs cleanly on finite tiny values.
    model.d_mix.fill(0.0);
    model.mlt_d.fill(0.0);
    model.aux.eps_nuc_categories = vec![[0.0; 24]; nz];
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    set_mixing_info(&mut model).expect("RSP path succeeds");
}

#[test]
fn test_eval_dxdt_mix_uses_exact_cell_mass_without_floor() {
    let nz = 3_usize;
    let mut model = StarModel::new(
        nz,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    let tiny_dm = 1.0e-120_f64;
    model.dm = vec![1.0e30, tiny_dm, 1.0e30];
    model.sig = vec![0.0, 2.0, 3.0];
    model.xa = vec![0.8, 0.5, 0.1];

    let got = eval_dxdt_mix(&model);
    let flux00 = -2.0 * (0.8 - 0.5);
    let fluxp1 = -3.0 * (0.5 - 0.1);
    let want_mid = (fluxp1 - flux00) / tiny_dm;
    assert_eq!(got[1].to_bits(), want_mid.to_bits());
}

#[test]
fn test_gradt_excess_alpha_and_rsp2_lval_nan_operand_order() {
    let mut m = StarModel::new(
        3,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    m.pgas = vec![1.0, 1.0, 1.0];
    m.peos = vec![2.0, 2.0, 2.0];
    m.t = vec![1.0e5, 2.0e5, 3.0e5];
    m.r = vec![3.0e10, 2.0e10, 1.0e10];
    m.dm_bar = vec![1.0e30, 1.0e30, 1.0e30];
    m.cgrav = vec![6.674e-8; 3];
    m.m_grav = vec![1.0e33; 3];
    m.generations = 2;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.okay_to_reduce_gradt_excess = true;
        ctl_mut.mix_wind.gradt_excess_lambda1 = 1.0;
        ctl_mut.mix_wind.gradt_excess_lambda2 = 0.5;
        ctl_mut.mix_wind.gradt_excess_beta1 = 0.6;
        ctl_mut.mix_wind.gradt_excess_beta2 = 0.6;
        ctl_mut.mix_wind.gradt_excess_dbeta = f64::NAN;
        ctl_mut.mix_wind.gradt_excess_age_fraction = 0.0;
    }).unwrap();
    m.aux.mixing.gradt_excess_alpha_old = 0.6;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.gradt_excess_max_change = 0.25;
    }).unwrap();
    set_gradt_excess_alpha(&mut m).expect("set_gradT_excess_alpha");
    assert!(
        (m.aux.mixing.gradt_excess_alpha - 0.35).abs() <= 1.0e-15,
        "turb_info.o:0xe64 maxsd selects alpha_old - max_change over NaN smoothed dst, got {}",
        m.aux.mixing.gradt_excess_alpha
    );

    let (mut rsp2, _) = make_alternating_conv_model(1, true, false);
    let nz = rsp2.nz;
    rsp2.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2_flag = true;
        ctl_mut.mixing_length_alpha = 1.5;
    }).unwrap();
    rsp2.aux.eps_nuc_categories = vec![[0.0; 24]; nz];
    rsp2.aux.rsp.w = vec![1.0e5; nz];
    rsp2.aux.rsp.hp_face = vec![1.0e8; nz];
    rsp2.aux.rsp.lc_rsp = vec![0.0; nz];
    rsp2.aux.rsp.lt_rsp = vec![0.0; nz];
    rsp2.aux.rsp.lt_rsp[1] = 1.0e-10;
    rsp2.lum[1] = f64::NAN;
    set_mixing_info(&mut rsp2).expect("RSP2 path succeeds");
    assert_eq!(
        rsp2.mixing_type[1],
        MixingType::OvershootMixing,
        "mix_info.o:0xcac7 floors NaN lum[1] to 1e-99 so lt_rsp classifies as OvershootMixing"
    );
}

/// Records `(mix_type, min_gap)` for each `other_close_gaps` call.
struct RecordingCloseGaps(
    std::sync::Arc<std::sync::Mutex<Vec<(MixingType, f64)>>>,
);

impl crate::state::aux_hooks::OtherCloseGapsHook for RecordingCloseGaps {
    fn call(
        &self,
        _model: &mut StarModel,
        mix_type: MixingType,
        min_gap: f64,
    ) -> Result<(), StarError> {
        self.0.lock().expect("lock").push((mix_type, min_gap));
        Ok(())
    }
}

/// Counts `other_D_mix` / `other_after_set_mixing_info` calls.
struct CountingHook(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl crate::state::aux_hooks::StarModelHook for CountingHook {
    fn apply(&self, _model: &mut StarModel) -> Result<(), StarError> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn use_other_close_gaps_calls_hook_per_mixing_type_and_errors_without_one() {
    use std::sync::{Arc, Mutex};
    let nz = 5_usize;
    let mut m = StarModel::new(
        nz,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_close_gaps = true;
        ctl_mut.mix_wind.min_convective_gap = 0.5;
        ctl_mut.mix_wind.min_thermohaline_gap = 0.25;
        ctl_mut.mix_wind.min_semiconvection_gap = 0.125;
    }).unwrap();
    // Upstream's `other_close_gaps` pointer is `null()` by default
    // (`star_data/public/star_data_procedures.inc:131-132`).
    assert!(matches!(
        close_convection_gaps(&mut m),
        Err(StarError::InvalidInput(_))
    ));
    let calls = Arc::new(Mutex::new(Vec::new()));
    m.aux.other_close_gaps =
        Some(crate::state::aux_hooks::OtherCloseGapsHandle::new(
            RecordingCloseGaps(Arc::clone(&calls)),
        ));
    close_convection_gaps(&mut m).expect("convective");
    close_thermohaline_gaps(&mut m).expect("thermohaline");
    close_semiconvection_gaps(&mut m).expect("semiconvective");
    let got = calls.lock().expect("lock").clone();
    assert_eq!(
        got,
        vec![
            (MixingType::ConvectiveMixing, 0.5),
            (MixingType::ThermohalineMixing, 0.25),
            (MixingType::SemiconvectiveMixing, 0.125),
        ]
    );
}

#[test]
fn set_mixing_info_runs_after_set_mixing_info_hook_and_d_mix_hook_when_enabled()
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    let nz = 6_usize;
    let mut model = StarModel::new(
        nz,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.r = (0..nz).map(|k| ((nz - k) as f64) * 1.0e10).collect();
    model.rho = vec![1.0; nz];
    model.dq = vec![1.0 / nz as f64; nz];
    model.aux.eps_nuc_categories = vec![[0.0; 24]; nz];
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    let after = Arc::new(AtomicUsize::new(0));
    let dmix = Arc::new(AtomicUsize::new(0));
    model.aux.other_after_set_mixing_info =
        Some(crate::state::aux_hooks::StarModelHookHandle::new(
            CountingHook(Arc::clone(&after)),
        ));
    model.aux.other_d_mix =
        Some(crate::state::aux_hooks::StarModelHookHandle::new(
            CountingHook(Arc::clone(&dmix)),
        ));
    // `other_after_set_mixing_info` is called unconditionally
    // (`star/private/mix_info.f90:233-234`); `other_D_mix` only with
    // `use_other_D_mix` (`:276-279`).
    set_mixing_info(&mut model).expect("set_mixing_info");
    assert_eq!(after.load(Ordering::SeqCst), 1);
    assert_eq!(dmix.load(Ordering::SeqCst), 0);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_d_mix = true;
    }).unwrap();
    set_mixing_info(&mut model).expect("set_mixing_info with other_D_mix");
    assert_eq!(after.load(Ordering::SeqCst), 2);
    assert_eq!(dmix.load(Ordering::SeqCst), 1);
}
