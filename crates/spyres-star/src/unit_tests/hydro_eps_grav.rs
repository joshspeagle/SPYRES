// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `hydro/eps_grav.rs`.

use crate::controls::StarError;
use crate::controls::{StarControls, StarJobControls};
use crate::hydro::eps_grav::*;
use crate::init::zams::load_zams_model;
use crate::state::model::StarModel;

fn test_solar_model() -> StarModel {
    let mut ctrl = StarControls {
        zbase: 0.02,
        ..StarControls::default()
    };
    ctrl.initial_mass = 1.0;
    let mut model = load_zams_model(ctrl, StarJobControls::default())
        .expect("valid 1 Msun ZAMS model");
    model.dt = 1.0e10;
    crate::micro::micro::set_basic_vars(&mut model)
        .expect("set_basic_vars init");
    crate::micro::micro::do_eos(&mut model).expect("do_eos init");
    model.save_start_values().expect("save_start_values init");
    let nz = model.nz;
    for k in 0..nz {
        model.lnd[k] += 1.0e-3;
        model.ln_t[k] += 0.8e-3;
    }
    crate::micro::micro::set_basic_vars(&mut model).expect("set_basic_vars");
    crate::micro::micro::do_eos(&mut model).expect("do_eos");
    for k in 0..nz {
        model.aux.dxh_lnd[k] = model.lnd[k] - model.lnd_start[k];
        model.aux.dxh_lnt[k] = model.ln_t[k] - model.ln_t_start[k];
    }
    model
}

#[test]
fn test_pc_blend_uses_boolean_eos_frac_pc_and_gam_start() {
    let mut model = test_solar_model();
    let k = model.nz / 2;
    model.gam[k] = 175.0;
    model.save_start_values().expect("save_start_values");
    assert_eq!(model.gam_start[k], 175.0);
    model.lnd[k] += 2.0e-3;
    model.ln_t[k] += 1.5e-3;
    crate::micro::micro::set_basic_vars(&mut model)
        .expect("set_basic_vars pert");
    crate::micro::micro::do_eos(&mut model).expect("do_eos pert");
    model.aux.dxh_lnd[k] = model.lnd[k] - model.lnd_start[k];
    model.aux.dxh_lnt[k] = model.ln_t[k] - model.ln_t_start[k];

    // Moving live `gam` below full_off does not alter blend when `gam_start >= gam_on`.
    model.gam[k] = 50.0;
    model.aux.eos_frac_pc[k] = 0.25;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.include_composition_in_eps_grav = true;
    }).unwrap();
    let base = k * model.species;
    model.aux.dln_e_dxa_for_partials[base] = 0.5;
    model.aux.dln_peos_dxa_for_partials[base] = -0.3;

    eval_eps_grav(&mut model).expect("eval_eps_grav full lnS");
    let expected_lns = eval_eps_grav_lns_cell(&model, k);
    assert!(expected_lns.val.abs() > 0.0);
    assert_eq!(
        model.eps_grav_ad[k].val.to_bits(),
        expected_lns.val.to_bits()
    );
    assert!(model.aux.d_eps_grav_dx[base..base + model.species]
        .iter()
        .all(|&v| v == 0.0));

    // When `eos_frac_pc == 0.0`, high `gam_start` still takes `do_std_eps_grav`.
    model.aux.eos_frac_pc[k] = 0.0;
    model.gam_start[k] = 200.0;
    eval_eps_grav(&mut model).expect("eval_eps_grav std when eos_frac_pc=0");
    let expected_std =
        eval_eps_grav_std_cell(&model, k).expect("eval_eps_grav_std_cell");
    assert!(expected_std.val.abs() > 0.0);
    assert_eq!(
        model.eps_grav_ad[k].val.to_bits(),
        expected_std.val.to_bits()
    );
    assert!(model.aux.d_eps_grav_dx[base].abs() > 0.0);

    // Intermediate `gam_start` with `eos_frac_pc > 0` blends using `alfa`,
    // then applies `eps_grav_factor` once at the end.
    model.aux.eos_frac_pc[k] = 0.25;
    model.gam_start[k] = 135.0;
    model.gam[k] = 10.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.eps_grav_factor = 0.75;
    }).unwrap();
    eval_eps_grav(&mut model).expect("eval_eps_grav blended");
    let eg_lns = eval_eps_grav_lns_cell(&model, k);
    let eg_std =
        eval_eps_grav_std_cell(&model, k).expect("eval_eps_grav_std_cell");
    let expected_blend = 0.75 * (0.5 * eg_lns + 0.5 * eg_std);
    assert_eq!(
        model.eps_grav_ad[k].val.to_bits(),
        expected_blend.val.to_bits()
    );
}

#[test]
fn test_eps_grav_factor_zero_still_runs_d_eps_grav_dx_and_bad_checks() {
    let mut model = test_solar_model();
    let k = model.nz / 2;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.eps_grav_factor = 0.0;
        ctl_mut.include_composition_in_eps_grav = true;
    }).unwrap();
    let base = k * model.species;
    model.aux.dln_e_dxa_for_partials[base] = 0.5;
    model.aux.dln_peos_dxa_for_partials[base] = -0.3;

    eval_eps_grav(&mut model).expect("eval_eps_grav factor=0");
    assert!(model.eps_grav_ad.iter().all(|a| a.val == 0.0));
    assert!(model
        .eps_grav_ad
        .iter()
        .all(|a| a.d1 == [0.0; crate::state::star_ad::NUM_STAR_AD_VARS]));
    assert!(model.aux.d_eps_grav_dx[base].abs() > 0.0);

    model.cp[k] = f64::NAN;
    assert!(matches!(
        eval_eps_grav(&mut model),
        Err(StarError::MicrophysicsError(_))
    ));
}

#[test]
fn test_eps_grav_nonpositive_dt_errors_and_use_other_eps_grav_runs_null_default(
) {
    let mut model = test_solar_model();
    model.dt = 0.0;
    assert!(matches!(
        eval_eps_grav(&mut model),
        Err(StarError::MicrophysicsError(_))
    ));
    model.dt = -1.0;
    assert!(matches!(
        eval_eps_grav(&mut model),
        Err(StarError::MicrophysicsError(_))
    ));

    // `use_other_eps_grav` calls upstream's `null_other_eps_grav`, which
    // leaves `eps_grav_ad` as the standard evaluation set it before scaling by
    // `eps_grav_factor` (`star/private/eps_grav.f90:60-64, 67`).
    let mut base = test_solar_model();
    base.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.eps_grav_factor = 0.5;
    }).unwrap();
    eval_eps_grav(&mut base).expect("standard eps_grav");
    let mut model = test_solar_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.eps_grav_factor = 0.5;
        ctl_mut.use_other_eps_grav = true;
    }).unwrap();
    eval_eps_grav(&mut model).expect("eps_grav with null_other_eps_grav");
    for k in 0..model.nz {
        assert_eq!(
            model.eps_grav_ad[k].val.to_bits(),
            base.eps_grav_ad[k].val.to_bits()
        );
    }
}

#[test]
fn test_other_eps_grav_custom_hook_dispatches_and_flag_false_keeps_default() {
    use crate::inlist::runner::{install_star_aux_hooks, StarExtras};
    use crate::state::aux_hooks::{OtherEpsGravHandle, OtherEpsGravHook};
    use crate::state::star_ad::StarAdOrder1;

    struct OffsetEpsGrav;
    impl OtherEpsGravHook for OffsetEpsGrav {
        fn call(
            &self,
            model: &mut StarModel,
            k: usize,
            _dt: f64,
        ) -> Result<(), StarError> {
            model.eps_grav_ad[k] = StarAdOrder1::constant(123.0 + k as f64);
            Ok(())
        }
    }
    struct EpsGravExtras;
    impl StarExtras for EpsGravExtras {
        fn other_eps_grav_handle(&self) -> Option<OtherEpsGravHandle> {
            Some(OtherEpsGravHandle::new(OffsetEpsGrav))
        }
    }

    let mut base = test_solar_model();
    eval_eps_grav(&mut base).expect("baseline eps_grav");

    let mut m_off = test_solar_model();
    install_star_aux_hooks(&EpsGravExtras, &mut m_off);
    eval_eps_grav(&mut m_off).expect("flag false ignores hook");
    for k in 0..m_off.nz {
        assert_eq!(
            m_off.eps_grav_ad[k].val.to_bits(),
            base.eps_grav_ad[k].val.to_bits()
        );
    }

    let mut m_on = test_solar_model();
    install_star_aux_hooks(&EpsGravExtras, &mut m_on);
    m_on.override_controls_with("test", "test setup", |c| {
        c.use_other_eps_grav = true;
        c.eps_grav_factor = 0.5;
    })
    .unwrap();
    eval_eps_grav(&mut m_on).expect("custom other_eps_grav runs");
    for k in 0..m_on.nz {
        assert_eq!(
            m_on.eps_grav_ad[k].val.to_bits(),
            (0.5 * (123.0 + k as f64)).to_bits()
        );
    }
}
