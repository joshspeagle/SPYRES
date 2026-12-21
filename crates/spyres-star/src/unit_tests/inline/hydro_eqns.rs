// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `hydro/eqns.rs` (`#[cfg(test)] #[path]`).

use super::*;

#[test]
fn test_max_one_ad_heaviside_at_equality_halves_the_derivatives() {
    // `Heaviside(0) = 0.5` (`auto_diff/private/support_functions.f90:63`).
    let at_one = StarAdOrder1::variable(1.0, I_LNT_00);
    let m = max_one_ad(at_one);
    assert_eq!(m.val, 1.0);
    assert_eq!(m.d1[I_LNT_00], 0.5);
    let above = max_one_ad(StarAdOrder1::variable(2.0, I_LNT_00));
    assert_eq!((above.val, above.d1[I_LNT_00]), (2.0, 1.0));
    let below = max_one_ad(StarAdOrder1::variable(0.5, I_LNT_00));
    assert_eq!((below.val, below.d1[I_LNT_00]), (1.0, 0.0));
}

#[test]
fn test_assemble_henyey_system_zeros_rti_rates_when_rti_flag_is_false() {
    use crate::controls::{StarControls, StarJobControls};
    use crate::evolve::support::record_start_of_step_energy_integrals;
    use crate::hydro::riemann_ad::do_uface_and_pface;
    use crate::hydro::vars::set_hydro_vars;
    use crate::init::zams::load_zams_model;

    let ctrl = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        u_flag: true,
        rti_flag: false,
        use_compression_outer_bc: true,
        ..StarControls::default()
    };
    let mut model = load_zams_model(ctrl, StarJobControls::default())
        .expect("load 1 Msun ZAMS with u_flag");
    model.dt = 1.0e5;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model.save_start_values().expect("save_start_values");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars 2");
    record_start_of_step_energy_integrals(&mut model);
    let nz = model.nz;
    model.aux.dxh_lnd.resize(nz, 0.0);
    model.aux.dxh_u.resize(nz, 0.0);
    do_uface_and_pface(&mut model).expect("do_uface_and_pface");

    // Pre-seed stale non-zero values; upstream `setup_RTI_diffusion`
    // (`star/private/hydro_energy.f90:351`) and `do1_dudt_eqn`
    // (`star/private/hydro_riemann.f90:283`) overwrite them to 0.0 for all
    // zones evaluated, while `use_compression_outer_BC` leaves `k == 0`
    // `dudt_rti` untouched (`star/private/hydro_eqns.f90:176, 758-760`).
    model.aux.dedt_rti = vec![77.0; nz];
    model.aux.dudt_rti = vec![99.0; nz];
    let mut sys = HenyeySystem::new(0, 0, Vec::new());
    assemble_henyey_system(&mut model, false, &mut sys)
        .expect("assemble with compression BC");
    assert!(model.aux.dedt_rti.iter().all(|&v| v.to_bits() == 0));
    assert!(model.aux.dudt_rti[1..].iter().all(|&v| v.to_bits() == 0));
    assert_eq!(model.aux.dudt_rti[0].to_bits(), 99.0_f64.to_bits());

    // With `use_momentum_outer_BC`, `set_momentum_BC` calls
    // `do_surf_Riemann_dudt_eqn` -> `do1_dudt_eqn` at `k == 0`
    // (`star/private/hydro_eqns.f90:1076-1077`), zeroing `dudt_rti[0]` too.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_compression_outer_bc = false;
        ctl_mut.use_momentum_outer_bc = true;
    }).unwrap();
    model.aux.dudt_rti = vec![99.0; nz];
    assemble_henyey_system(&mut model, false, &mut sys)
        .expect("assemble with momentum outer BC");
    assert!(model.aux.dudt_rti.iter().all(|&v| v.to_bits() == 0));
}
