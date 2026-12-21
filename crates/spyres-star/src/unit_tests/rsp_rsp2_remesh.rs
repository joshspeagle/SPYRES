// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rsp/rsp2_remesh.rs`.

use crate::controls::StarError;
use crate::controls::{StarControls, StarJobControls};
use crate::hydro::vars::set_hydro_vars;
use crate::init::zams::load_zams_model;
use crate::rsp::rsp2_remesh::*;
use spyres_const::MixingType;

#[test]
fn remesh_for_rsp2_initial_setvars_preserves_upstream_skipped_fields() {
    let mut controls = StarControls {
        v_flag: true,
        rsp2_flag: true,
        initial_mass: 1.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    controls.rsp2.nz = 120;
    controls.rsp2.nz_outer = 30;

    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    model.dt = 100.0;
    let nz = model.nz;
    model.aux.rsp.resize(nz);
    model.save_start_values().expect("save_start_values");
    set_hydro_vars(&mut model, false, false).expect("warmup");
    // Seed a positive `w` so `seed_rsp2_w_from_mlt_vc_if_needed` reads
    // existing turbulent energy without running its unseeded MLT fallback.
    let k = nz / 2;
    model.aux.rsp.w[k] = 1.0e4;
    // Stop right after `setvars` + `eval_surf_bc` (before mesh cloning) so
    // pre-remesh fields on `model` can be inspected directly.
    {
        let val_rhs = spyres_math::exp(model.ln_t[0]) * 0.5;
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.t_anchor = val_rhs;
        }).unwrap();
    }

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_cgrav = true;
        ctl_mut.use_other_alpha_mlt = true;
        ctl_mut.use_other_momentum = true;
        ctl_mut.irradiation_flux = 1.0e11;
        ctl_mut.column_depth_for_irradiation = 1.0e3;
        ctl_mut.rotation_flag = true;
        ctl_mut.w_div_wc_flag = false;
        ctl_mut.calculate_brunt_b = true;
        ctl_mut.use_ledoux_criterion = true;
        ctl_mut.calculate_brunt_n2 = true;
        ctl_mut.mix_wind.use_t_tau_gradr_factor = true;
    }).unwrap();
    model.aux.mixing.okay_to_set_mixing_info = true;
    model.aux.mixing.have_new_generation = true;

    let half_cgrav = 0.5 * spyres_const::STANDARD_CGRAV;
    model.cgrav[..nz].fill(half_cgrav);
    model.eps_nuc[k] = 1234.5;
    model.non_nuc_neu[k] = -7.75e-3;
    model.aux.irradiation_heat[k] = 42.25;
    model.omega[k] = 1.25e-4;
    model.aux.i_rot[k] = 3.5e18;
    model.aux.fp_rot[k] = 0.9125;
    model.aux.ft_rot[k] = 0.9625;
    model.brunt_b[k] = 0.03125;
    model.aux.mixing.gradl_composition_term[k] = 0.015625;
    model.brunt_n2[k] = 2.5e-5;
    model.conv_vel[k] = 9876.5;
    model.d_mix[k] = 1.25e12;
    model.mixing_type[k] = MixingType::OvershootMixing;
    model.aux.mixing.mlt_mixing_type[k] = MixingType::ThermohalineMixing;
    model.gradt[k] = 0.4321;
    model.aux.mixing.gradt_sub_grada[k] = 0.1234;
    model.aux.mixing.alpha_mlt[k] = 2.75;
    model.aux.mixing.gradr_factor[k] = 1.375;
    model.mlt_vc[k] = 5432.1;
    model.aux.abs_du_div_cs[k] = 0.42;
    model.aux.mixing.cz_bot_mass = vec![1.1e32];
    model.aux.mixing.cz_top_mass = vec![2.2e32];

    // Sentinels for active updates inside `setvars` + `eval_surf_bc`.
    model.peos[k] = -1.0;
    model.opacity[k] = -1.0;
    model.m_grav[k] = -1.0;
    model.grav[k] = -1.0;
    model.surf_pt.ln_p = -999.0;

    let err = remesh_for_rsp2(&mut model)
        .expect_err("T_anchor below surface must return right after setvars");
    assert!(matches!(err, StarError::InvalidInput(_)), "{err}");
    assert!(format!("{err}").contains("T_anchor"), "{err}");

    assert_eq!(model.eps_nuc[k].to_bits(), 1234.5_f64.to_bits());
    // Upstream `remesh_for_RSP2` passes `skip_neu = .true., skip_kap = .false.`
    // (`hydro_rsp2_support.f90:104-105`), and `do1_neu_kap` ignores `skip_neu`
    // whenever `!skip_kap` (`star/private/micro.f90:104-105, 221-236`), so
    // `non_nuc_neu` is re-evaluated rather than preserving the negative sentinel.
    assert_ne!(model.non_nuc_neu[k].to_bits(), (-7.75e-3_f64).to_bits());
    assert!(model.non_nuc_neu[k] >= 0.0);
    assert_eq!(model.cgrav[k].to_bits(), half_cgrav.to_bits());
    assert_eq!(model.aux.irradiation_heat[k].to_bits(), 42.25_f64.to_bits());
    assert_eq!(model.omega[k].to_bits(), 1.25e-4_f64.to_bits());
    assert_eq!(model.aux.i_rot[k].to_bits(), 3.5e18_f64.to_bits());
    assert_eq!(model.aux.fp_rot[k].to_bits(), 0.9125_f64.to_bits());
    assert_eq!(model.aux.ft_rot[k].to_bits(), 0.9625_f64.to_bits());
    assert_eq!(model.brunt_b[k].to_bits(), 0.03125_f64.to_bits());
    assert_eq!(
        model.aux.mixing.gradl_composition_term[k].to_bits(),
        0.015625_f64.to_bits()
    );
    assert_eq!(model.brunt_n2[k].to_bits(), 2.5e-5_f64.to_bits());
    assert_eq!(model.conv_vel[k].to_bits(), 9876.5_f64.to_bits());
    assert_eq!(model.d_mix[k].to_bits(), 1.25e12_f64.to_bits());
    assert_eq!(model.mixing_type[k], MixingType::OvershootMixing);
    assert_eq!(
        model.aux.mixing.mlt_mixing_type[k],
        MixingType::ThermohalineMixing
    );
    assert_eq!(model.gradt[k].to_bits(), 0.4321_f64.to_bits());
    assert_eq!(
        model.aux.mixing.gradt_sub_grada[k].to_bits(),
        0.1234_f64.to_bits()
    );
    assert_eq!(model.aux.mixing.alpha_mlt[k].to_bits(), 2.75_f64.to_bits());
    assert_eq!(
        model.aux.mixing.gradr_factor[k].to_bits(),
        1.375_f64.to_bits()
    );
    assert_eq!(model.mlt_vc[k].to_bits(), 5432.1_f64.to_bits());
    assert_eq!(model.aux.abs_du_div_cs[k].to_bits(), 0.42_f64.to_bits());
    assert_eq!(model.aux.mixing.cz_bot_mass, vec![1.1e32]);
    assert_eq!(model.aux.mixing.cz_top_mass, vec![2.2e32]);

    assert!(model.peos[k] > 0.0);
    assert!(model.opacity[k] > 0.0);
    assert!(model.m_grav[k] > 0.0);
    assert!(model.grav[k] > 0.0);
    // `get_PT_surf` inside `remesh_for_RSP2` returns `P_surf` to the remesh
    // only (`star/private/hydro_rsp2_support.f90:125-152`); it does not set
    // the surface boundary state.
    assert_eq!(model.surf_pt.ln_p.to_bits(), (-999.0_f64).to_bits());
}
