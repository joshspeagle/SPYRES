// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `init/relax_mass_comp.rs` (`#[cfg(test)] #[path]`).

use super::{
    do1_relax_l_center, do1_relax_r_center, do_relax_m_center, RelaxMCenter,
};
use crate::init::relax_driver::RelaxHooks;
use crate::inlist::runner::DefaultStarExtras;
use crate::{
    hydro::vars::set_vars, load_zams_model, StarControls, StarJobControls,
};

#[test]
fn relax_r_center_and_l_center_sync_xh_across_set_vars_unpack_xh() {
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.pack_xh();

    let new_r_center = 1.0e8_f64;
    do1_relax_r_center(&mut model, new_r_center).expect("do1_relax_r_center");
    let new_l_center = 2.5e32_f64;
    do1_relax_l_center(&mut model, new_l_center).expect("do1_relax_l_center");

    let want_lnr = model.ln_r.clone();
    let want_lum = model.lum.clone();
    let nvar = model.layout.nvar_hydro;
    for k in 0..model.nz {
        assert_eq!(
            model.xh[k * nvar + model.layout.i_lnr].to_bits(),
            want_lnr[k].to_bits()
        );
        assert_eq!(
            model.xh[k * nvar + model.layout.i_lum].to_bits(),
            want_lum[k].to_bits()
        );
    }

    set_vars(&mut model).expect("set_vars unpack_xh must preserve relax");
    for k in 0..model.nz {
        assert_eq!(model.ln_r[k].to_bits(), want_lnr[k].to_bits());
        assert_eq!(model.lum[k].to_bits(), want_lum[k].to_bits());
    }
}

#[test]
fn relax_m_center_enter_exit_and_before_evolve_write_controls() {
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            max_model_number: Some(999),
            max_years_for_timestep: 50.0,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.pack_xh();
    crate::io::report::do_report_summaries(&mut model)
        .expect("do_report_summaries");

    let mut hooks = RelaxMCenter {
        new_mass: model.mstar / spyres_const::M_SUN * 1.001,
        dlgm_per_step: 0.01,
        dt_seconds: 1.0e2 * spyres_const::SECYER,
    };
    hooks.before_evolve(&mut model).expect("before_evolve");
    assert_eq!(model.controls.max_model_number, None);

    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            max_model_number: Some(999),
            max_years_for_timestep: 50.0,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.pack_xh();
    crate::io::report::do_report_summaries(&mut model)
        .expect("do_report_summaries");
    let target_mass = model.mstar / spyres_const::M_SUN * 1.001;
    let dt_sec = 1.0e2 * spyres_const::SECYER;
    let want_dt_yr = dt_sec / spyres_const::SECYER;
    let mut extras = DefaultStarExtras;
    do_relax_m_center(&mut model, target_mass, 0.01, dt_sec, &mut extras)
        .expect("do_relax_m_center");
    let events = model.controls.write_log().events();
    assert!(events.iter().any(|ev| {
        ev.site_id.as_deref() == Some("relax:do_relax_m_center:enter")
            && ev.key == "max_model_number"
            && matches!(
                &ev.value,
                spyres_schema::ProvenanceValue::String(s) if s == "<none>"
            )
    }));
    assert!(events.iter().any(|ev| {
        ev.site_id.as_deref() == Some("relax:do_relax_m_center:enter")
            && ev.key == "max_years_for_timestep"
            && ev.value.float_bits() == Some(want_dt_yr.to_bits())
    }));
    assert!(events.iter().any(|ev| {
        ev.site_id.as_deref() == Some("relax:do_relax_m_center:exit")
            && ev.key == "max_model_number"
            && matches!(&ev.value, spyres_schema::ProvenanceValue::Int(999))
    }));
    assert!(events.iter().any(|ev| {
        ev.site_id.as_deref() == Some("relax:do_relax_m_center:exit")
            && ev.key == "max_years_for_timestep"
            && ev.value.float_bits() == Some(50.0_f64.to_bits())
    }));
    assert_eq!(model.controls.max_model_number, Some(999));
    assert_eq!(
        model.controls.max_years_for_timestep.to_bits(),
        50.0_f64.to_bits()
    );
}
