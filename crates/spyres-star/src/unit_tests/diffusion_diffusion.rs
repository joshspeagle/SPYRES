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
fn use_other_diffusion_flags_fail_loudly_when_unwired() {
    use crate::controls::{StarControls, StarError, StarJobControls};
    use crate::diffusion::element::do_element_diffusion_step;
    use crate::state::model::StarModel;
    use spyres_chem::NuclideCatalog;

    let cat = NuclideCatalog::builtin_ref();
    let chem_id = vec![
        cat.get_by_name("h1").expect("h1").chem_id,
        cat.get_by_name("he4").expect("he4").chem_id,
    ];
    let base = || {
        let mut ctrl = StarControls {
            do_element_diffusion: true,
            ..StarControls::default()
        };
        ctrl.diffusion.diffusion_dt_limit = 0.0;
        StarModel::new(4, chem_id.clone(), StarJobControls::default(), ctrl)
    };

    let mut m_diff = base();
    m_diff.controls.diffusion.use_other_diffusion = true;
    let err_diff = do_element_diffusion_step(&mut m_diff, 1.0e11)
        .expect_err("use_other_diffusion must fail");
    assert!(
        matches!(err_diff, StarError::InvalidInput(_))
            && err_diff.to_string().contains("use_other_diffusion"),
        "{err_diff}"
    );

    let mut m_coef = base();
    m_coef.controls.diffusion.use_other_diffusion_coefficients = true;
    let err_coef = do_element_diffusion_step(&mut m_coef, 1.0e11)
        .expect_err("use_other_diffusion_coefficients must fail");
    assert!(
        matches!(err_coef, StarError::InvalidInput(_))
            && err_coef
                .to_string()
                .contains("use_other_diffusion_coefficients"),
        "{err_coef}"
    );

    let mut m_fac = base();
    m_fac.controls.diffusion.use_other_diffusion_factor = true;
    let err_fac = do_element_diffusion_step(&mut m_fac, 1.0e11)
        .expect_err("use_other_diffusion_factor must fail");
    assert!(
        matches!(err_fac, StarError::InvalidInput(_))
            && err_fac.to_string().contains("use_other_diffusion_factor"),
        "{err_fac}"
    );
}
