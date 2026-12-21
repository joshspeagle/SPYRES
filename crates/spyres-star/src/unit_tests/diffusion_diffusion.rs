// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `diffusion/diffusion.rs`.

use crate::diffusion::diffusion::*;

#[test]
fn set_diffusion_classes_treats_unset_a_max_as_zero() {
    let a = [1.0, 4.0, 16.0, 56.0];
    let class = set_diffusion_classes(7, &a, &[2.0, 4.0], false);
    assert_eq!(class, vec![0, 1, 6, 6]);
}

#[test]
fn isolve_solver_name_matches_trailing_blanks_only() {
    assert!(IsolveSolver::from_name("ros2_solver   ").is_ok());
    assert!(IsolveSolver::from_name(" ros2_solver").is_err());
    assert!(IsolveSolver::from_name("ROS2_SOLVER").is_err());
}

#[test]
fn use_other_diffusion_flags_reproduce_upstream_defaults() {
    use crate::controls::{StarControls, StarJobControls};
    use crate::diffusion::element::do_element_diffusion_step;
    use crate::hydro::vars::set_hydro_vars;
    use crate::init::zams::load_zams_model;
    use crate::DiffusionControls;

    let base_model = || {
        let ctrl = StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            do_element_diffusion: true,
            diffusion: DiffusionControls {
                diffusion_dt_limit: 0.0,
                diffusion_use_full_net: true,
                diffusion_use_cgs_solver: true,
                ..DiffusionControls::default()
            },
            ..StarControls::default()
        };
        let mut m =
            load_zams_model(ctrl, StarJobControls::default()).expect("1M ZAMS");
        set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
        m
    };

    // 1. `use_other_diffusion = .true.` runs `null_other_diffusion`, zeroing
    // `aux.edv` and returning cleanly.
    let mut m_null = base_model();
    let nz = m_null.nz;
    let sp = m_null.species;
    m_null.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.diffusion.use_other_diffusion = true;
    }).unwrap();
    m_null.aux.edv.resize(nz * sp, 42.0);
    do_element_diffusion_step(&mut m_null, 1.0e11)
        .expect("null_other_diffusion succeeds");
    assert_eq!(m_null.aux.edv.len(), nz * sp);
    assert!(m_null.aux.edv.iter().all(|&v| v == 0.0));

    // 2. `use_other_diffusion_factor = .true.` runs
    // `default_other_diffusion_factor` (= 1.0), matching the standard step.
    let mut m_std = base_model();
    do_element_diffusion_step(&mut m_std, 1.0e11)
        .expect("baseline diffusion step");
    let mut m_fac = base_model();
    m_fac.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.diffusion.use_other_diffusion_factor = true;
    }).unwrap();
    do_element_diffusion_step(&mut m_fac, 1.0e11)
        .expect("default_other_diffusion_factor succeeds");
    assert_eq!(m_fac.aux.extra_diffusion_factor.len(), nz * sp);
    assert!(m_fac.aux.extra_diffusion_factor.iter().all(|&v| v == 1.0));
    assert_eq!(
        m_fac
            .aux
            .edv
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        m_std
            .aux
            .edv
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );

    // 3. `use_other_diffusion_coefficients = .true.` keeps Paquette
    // coefficients (`diffusion_support.f90:404-432`) and calls the empty no-op
    // `null_other_diffusion_coefficients`, matching `diffusion_use_paquette`.
    let mut m_paq = base_model();
    m_paq.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.diffusion.diffusion_use_paquette = true;
    }).unwrap();
    do_element_diffusion_step(&mut m_paq, 1.0e11)
        .expect("paquette diffusion step");
    let mut m_other_coef = base_model();
    m_other_coef
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.diffusion.diffusion_use_paquette = false;
            ctl_mut.diffusion.use_other_diffusion_coefficients = true;
        })
        .unwrap();
    do_element_diffusion_step(&mut m_other_coef, 1.0e11)
        .expect("null_other_diffusion_coefficients matches Paquette");
    assert_ne!(
        m_paq
            .aux
            .edv
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        m_std
            .aux
            .edv
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        m_other_coef
            .aux
            .edv
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        m_paq
            .aux
            .edv
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        m_other_coef
            .xa
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        m_paq.xa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
}
