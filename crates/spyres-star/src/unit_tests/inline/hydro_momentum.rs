// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `hydro/momentum.rs` (`#[cfg(test)] #[path]`).

use std::fs;
use std::path::PathBuf;

use spyres_const::LN10;

use super::{
    do1_radius_eqn, expected_non_hse_term, setup_rti_momentum_terms, wrap_d_00,
    wrap_d_m1, StarAdExt, StarAdOrder1, I_LND_00, I_LNR_00, I_V_00,
};
use crate::controls::{StarControls, StarError, StarJobControls};
use crate::hydro::eqns::HenyeySystem;
use crate::hydro::vars::set_hydro_vars;
use crate::init::zams::load_zams_model;
use crate::inlist::parser::InlistBundle;
use crate::solver::support::set_vars_for_solver;
use crate::state::model::StarModel;
use crate::state::star_ad::I_LND_M1;

struct TempInlistDir(PathBuf);

impl Drop for TempInlistDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_expected_non_hse_term_uses_dxh_v_above_logt_bound() {
    let ctrl = StarControls {
        v_flag: true,
        velocity_logt_lower_bound: 4.0,
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(3, vec![1], StarJobControls::default(), ctrl);
    model.dt = 10.0;
    model.ln_t = vec![5.0 * LN10; 3];
    model.ln_t_old = vec![5.0 * LN10, 5.0 * LN10, 3.0 * LN10];
    model.v = vec![3.0e5, 4.0e5, 5.0e5];
    model.v_start = vec![1.0e5, 2.0e5, 3.0e5];
    // Intentionally distinct from `v - v_start = 2.0e5` so any fallback is caught.
    model.aux.dxh_v = vec![0.5e5, 0.5e5, 0.5e5];

    let term_above = expected_non_hse_term(&mut model, 1).expect("tdc");
    assert!((term_above.val - (-0.5e5 / 10.0)).abs() < 1.0e-12);
    assert!((term_above.d1[I_V_00] - (-1.0 / 10.0)).abs() < 1.0e-12);

    let term_below = expected_non_hse_term(&mut model, 2).expect("tdc");
    assert!((term_below.val - (-2.0 * 5.0e5 / 10.0)).abs() < 1.0e-12);
    assert!((term_below.d1[I_V_00] - (-2.0 / 10.0)).abs() < 1.0e-12);
}

#[test]
fn test_expected_non_hse_term_gates_extra_grav_on_use_other_momentum() {
    let ctrl = StarControls::default();
    let mut model =
        StarModel::new(3, vec![1], StarJobControls::default(), ctrl);
    model.aux.extra_grav = vec![StarAdOrder1::constant(-125.0); 3];

    assert!(
        expected_non_hse_term(&mut model, 1).expect("tdc").val.abs() < 1.0e-15
    );

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_momentum = true;
    }).unwrap();
    assert!(
        (expected_non_hse_term(&mut model, 1).expect("tdc").val - (-125.0))
            .abs()
            < 1.0e-12
    );

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_momentum = false;
        ctl_mut.use_other_momentum_implicit = true;
    }).unwrap();
    assert!(
        (expected_non_hse_term(&mut model, 1).expect("tdc").val - (-125.0))
            .abs()
            < 1.0e-12
    );
}

#[test]
fn test_unpack_xh_clears_and_set_vars_for_solver_stores_dxh_v() {
    let ctrl = StarControls {
        v_flag: true,
        zbase: 0.02,
        initial_mass: 1.0,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("load zams");
    model.pack_xh();
    model.aux.dxh_v = vec![123.0; model.nz];
    model.unpack_xh();
    assert!(model.aux.dxh_v.iter().all(|&x| x == 0.0));

    let xh_start = model.xh.clone();
    let nvar = model.layout.nvar(true);
    let iv = model.layout.i_v.expect("i_v with v_flag");
    let mut solver_dx = vec![0.0; model.nz * nvar];
    for k in 0..model.nz {
        let k_f64 = f64::from(u32::try_from(k).expect("nz fits u32"));
        solver_dx[k * nvar + iv] = 42.5 + k_f64;
    }
    set_vars_for_solver(&mut model, true, &xh_start, &mut solver_dx)
        .expect("set_vars_for_solver");
    for k in 0..model.nz {
        let expected = 42.5 + f64::from(u32::try_from(k).expect("nz fits u32"));
        assert!((model.aux.dxh_v[k] - expected).abs() < 1.0e-12);
    }
}

#[test]
fn test_use_other_momentum_default_noop_and_custom_hook() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_other_mom_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let _guard = TempInlistDir(dir.clone());
    let inlist_path = dir.join("inlist_project");
    fs::write(
        &inlist_path,
        "&controls\n  use_other_momentum = .true.\n/\n",
    )
    .expect("write inlist");

    let bundle = InlistBundle::from_file(&inlist_path)
        .expect("parse use_other_momentum");
    assert!(bundle.controls.use_other_momentum);

    let ctrl = StarControls {
        zbase: 0.02,
        initial_mass: 1.0,
        ..StarControls::default()
    };
    let mut m_off =
        load_zams_model(ctrl, StarJobControls::default()).expect("load zams");
    let mut m_default = m_off.clone();
    set_hydro_vars(&mut m_off, false, false).expect("flag off");

    m_default.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_momentum = true;
    }).unwrap();
    m_default.aux.other_momentum = None;
    set_hydro_vars(&mut m_default, false, false)
        .expect("default other_momentum no-op");
    for k in 0..m_off.nz {
        assert_eq!(
            m_default.aux.extra_grav[k].val.to_bits(),
            m_off.aux.extra_grav[k].val.to_bits()
        );
        assert_eq!(m_default.gradt[k].to_bits(), m_off.gradt[k].to_bits());
    }

    struct ConstExtraGrav;
    impl crate::state::aux_hooks::StarModelHook for ConstExtraGrav {
        fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
            for g in &mut model.aux.extra_grav {
                *g = StarAdOrder1::constant(-42.0);
            }
            Ok(())
        }
    }
    let mut m_hook = m_off.clone();
    m_hook.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_momentum = true;
    }).unwrap();
    m_hook.aux.other_momentum = Some(
        crate::state::aux_hooks::StarModelHookHandle::new(ConstExtraGrav),
    );
    // `other_momentum` runs in `update_vars` (`set_vars` /
    // `set_hydro_vars_keep_rotation_info`), not `set_hydro_vars`
    // (`star/private/hydro_vars.f90:249-266`, `#634`).
    set_hydro_vars(&mut m_hook, false, false)
        .expect("set_hydro_vars ignores other_momentum");
    assert_eq!(m_hook.aux.extra_grav[0].val, 0.0);

    crate::hydro::vars::set_vars(&mut m_hook).expect("custom other_momentum");
    assert_eq!(m_hook.aux.extra_grav[0].val, -42.0);
}

#[test]
fn test_setup_rti_momentum_terms_runs_without_vel_flags_and_uses_u_face_ad() {
    let ctrl = StarControls {
        rti_flag: true,
        dlnddt_rti_diffusion_factor: 0.75,
        dudt_rti_diffusion_factor: 0.0,
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(4, vec![1], StarJobControls::default(), ctrl);
    model.dt = 5.0;
    model.aux.eta_rti[1] = 2.0e14;
    model.rho = vec![1.0e-3, 2.5e-3, 3.0e-3, 4.0e-3];
    let dm_div_a = StarAdOrder1::constant(1.0e4);

    let kick = setup_rti_momentum_terms(&model, 1, dm_div_a);
    let exp_kick = 0.75 * 2.0e14 / dm_div_a
        * (wrap_d_00(&model, 1) - wrap_d_m1(&model, 1))
        / 5.0;
    assert!(kick.val.abs() > 0.0);
    assert!((kick.val - exp_kick.val).abs() < 1.0e-12);
    assert!((kick.d1[I_LND_00] - exp_kick.d1[I_LND_00]).abs() < 1.0e-12);
    assert!((kick.d1[I_LND_M1] - exp_kick.d1[I_LND_M1]).abs() < 1.0e-12);

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = true;
        ctl_mut.dlnddt_rti_diffusion_factor = 0.0;
        ctl_mut.dudt_rti_diffusion_factor = 1.2;
    }).unwrap();
    model.dm_bar[1] = 1.0e28;
    model.aux.sigmid_rti[0] = 1.5e22;
    model.aux.sigmid_rti[1] = 2.5e22;
    model.u = vec![1.0e4, 2.0e4, 3.0e4, 4.0e4];
    model.aux.u_face_ad[0] = StarAdOrder1::from_dlnd_dlnt_00(1.0e5, 3.0e2, 0.0);
    model.aux.u_face_ad[1] = StarAdOrder1::variable(3.0e5, I_V_00);
    model.aux.u_face_ad[2] = StarAdOrder1::variable(7.0e5, I_V_00);

    let diff = setup_rti_momentum_terms(&model, 1, dm_div_a);
    let exp_diff = (1.2
        * 2.5e22
        * (model.aux.u_face_ad[2].shift_p1() - model.aux.u_face_ad[1])
        - 1.2
            * 1.5e22
            * (model.aux.u_face_ad[1] - model.aux.u_face_ad[0].shift_m1()))
        / model.dm_bar[1];
    assert!((diff.val - exp_diff.val).abs() < 1.0e-12);
    for (a, b) in diff.d1.iter().zip(exp_diff.d1.iter()) {
        assert!((a - b).abs() < 1.0e-15);
    }
}

#[test]
fn test_do1_radius_eqn_errors_without_vel_flag_and_uses_start_arrays() {
    let ctrl_none = StarControls::default();
    let m_none =
        StarModel::new(3, vec![1], StarJobControls::default(), ctrl_none);
    let nvar_none = m_none.layout.nvar(false);
    let mut sys_none =
        HenyeySystem::new(3, nvar_none, vec![1.0; 3 * nvar_none]);
    let res = do1_radius_eqn(&m_none, 0, &mut sys_none);
    assert!(matches!(
        res,
        Err(StarError::InvalidInput(ref msg))
            if msg.contains("must have either v or u")
    ));

    let ctrl_u = StarControls {
        u_flag: true,
        using_velocity_time_centering: true,
        velocity_q_upper_bound: 2.0,
        velocity_tau_lower_bound: -1.0,
        velocity_logt_lower_bound: 4.0,
        ..StarControls::default()
    };
    let mut mu = StarModel::new(3, vec![1], StarJobControls::default(), ctrl_u);
    mu.dt = 10.0;
    mu.q = vec![1.0, 0.5, 0.1];
    mu.tau = vec![1.0e5; 3];
    mu.ln_t = vec![15.0; 3];
    mu.ln_t_start = vec![15.0; 3];
    let r_start = spyres_math::exp(25.0);
    mu.ln_r_start = vec![25.0; 3];
    mu.aux.r_start = vec![r_start; 3];
    mu.aux.dxh_lnr = vec![1.0e-3; 3];
    mu.u = vec![1.0e5; 3];
    mu.u_start = vec![9.0e5; 3];
    let mut uf = StarAdOrder1::variable(4.0e5, I_V_00);
    uf.d1[I_LND_00] = 7.0;
    mu.aux.u_face_ad[1] = uf;
    mu.aux.u_face_start[1] = 2.0e5;

    let nvar_u = mu.layout.nvar(false);
    let mut sys_u = HenyeySystem::new(3, nvar_u, vec![1.0; 3 * nvar_u]);
    do1_radius_eqn(&mu, 1, &mut sys_u).expect("do1_radius_eqn u_flag");
    let i_equ_u = mu.layout.i_dlnr_dt.expect("i_dlnr_dt");
    let iu = mu.layout.i_u.expect("i_u");
    let exp_u = 0.5 * (uf + 2.0e5) * 10.0 / r_start
        - StarAdOrder1::variable(1.0e-3, I_LNR_00).expm1();
    assert!((sys_u.equ[nvar_u + i_equ_u] - exp_u.val).abs() < 1.0e-12);
    assert!(
        (sys_u.dblk[nvar_u * nvar_u + i_equ_u * nvar_u + iu]
            - exp_u.d1[I_V_00])
            .abs()
            < 1.0e-15
    );
    assert!(
        (sys_u.dblk[nvar_u * nvar_u + i_equ_u * nvar_u + mu.layout.i_lnd]
            - exp_u.d1[I_LND_00])
            .abs()
            < 1.0e-15
    );
    assert!(
        (sys_u.dblk[nvar_u * nvar_u + i_equ_u * nvar_u + mu.layout.i_lnr]
            - exp_u.d1[I_LNR_00])
            .abs()
            < 1.0e-15
    );

    let ctrl_v = StarControls {
        v_flag: true,
        using_velocity_time_centering: true,
        velocity_q_upper_bound: 2.0,
        velocity_tau_lower_bound: -1.0,
        velocity_logt_lower_bound: 4.0,
        ..StarControls::default()
    };
    let mut mv = StarModel::new(3, vec![1], StarJobControls::default(), ctrl_v);
    mv.dt = 10.0;
    mv.q = vec![1.0, 0.5, 0.1];
    mv.tau = vec![1.0e5; 3];
    mv.ln_t = vec![15.0; 3];
    mv.ln_t_start = vec![15.0; 3];
    mv.ln_r_start = vec![25.0; 3];
    mv.aux.r_start = vec![r_start; 3];
    mv.aux.dxh_lnr = vec![1.0e-3; 3];
    mv.v = vec![6.0e5; 3];
    mv.v_start = vec![2.0e5; 3];

    let nvar_v = mv.layout.nvar(false);
    let mut sys_v = HenyeySystem::new(3, nvar_v, vec![1.0; 3 * nvar_v]);
    do1_radius_eqn(&mv, 1, &mut sys_v).expect("do1_radius_eqn v_flag");
    let i_equ_v = mv.layout.i_dlnr_dt.expect("i_dlnr_dt");
    let iv = mv.layout.i_v.expect("i_v");
    let exp_v = 0.5 * (StarAdOrder1::variable(6.0e5, I_V_00) + 2.0e5) * 10.0
        / r_start
        - StarAdOrder1::variable(1.0e-3, I_LNR_00).expm1();
    assert!((sys_v.equ[nvar_v + i_equ_v] - exp_v.val).abs() < 1.0e-12);
    assert!(
        (sys_v.dblk[nvar_v * nvar_v + i_equ_v * nvar_v + iv]
            - exp_v.d1[I_V_00])
            .abs()
            < 1.0e-15
    );
}

#[test]
fn test_dvdt_drag_value_matches_mesa_autodiff_div_self_real_oracle() {
    // Oracle source: MESA 26.4.1 `star/private/hydro_momentum.f90:400,
    // 424-428`, `auto_diff/private/auto_diff_real_star_order1_module.f90:
    // 1041-1047,1077-1085`, and `math/private/math_pown.f90:69`; IEEE-754
    // bits generated by compiled MESA 26.4.1 Fortran oracle
    // `benchmarks/fortran_mesa/drag_oracle/gen_drag_oracle.f90` (linked
    // against `libauto_diff.a`, `libmath.a`, and `libcrmath`). Plain
    // `-(c * v) / dt` drifts by 1 ULP from `-(c * v) * (1.0 / dt)`.
    use super::dvdt_drag_value;

    let dt = f64::from_bits(0x4048_5d31_b7d3_fb43);
    let ctrl = StarControls {
        v_flag: true,
        drag_coefficient: 1.0,
        min_q_for_drag: 0.8,
        velocity_logt_lower_bound: 99.0,
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(4, vec![1], StarJobControls::default(), ctrl);
    model.dt = dt;
    model.q = vec![0.95, 0.90, 0.80, 0.50];
    model.ln_t = vec![15.0; 4];
    model.ln_t_old = vec![15.0; 4];
    model.v = vec![0.0, 1.26e7, 1.26e7, 1.26e7];

    model.aux.dvdt_drag = vec![99.0; 4];
    let dv1 = dvdt_drag_value(&model, 1);
    assert_eq!(dv1.to_bits(), 0xc10f_908e_746a_56b1);
    let non_hse = expected_non_hse_term(&mut model, 1).expect("tdc");
    assert_eq!(model.aux.dvdt_drag[1].to_bits(), dv1.to_bits());
    // Algebraic identity check combining plain-division acceleration with `dv1`
    // (not an independent Fortran oracle value).
    let accel_only = -(2.0 * model.v[1] / dt);
    assert_eq!(non_hse.val, accel_only + dv1);

    // Non-unity `drag_coefficient = 0.35` with negative velocity.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.drag_coefficient = 0.35;
    }).unwrap();
    model.v[1] = -1.2575e7;
    let _ = expected_non_hse_term(&mut model, 1).expect("tdc");
    assert_eq!(model.aux.dvdt_drag[1].to_bits(), 0x40f6_0d2a_a1af_4463);
    assert_eq!(dvdt_drag_value(&model, 1).to_bits(), 0x40f6_0d2a_a1af_4463);

    // Strict `q > min_q_for_drag` boundary and `v_flag = false` gate clear `dvdt_drag`.
    let _ = expected_non_hse_term(&mut model, 2).expect("tdc");
    assert_eq!(model.aux.dvdt_drag[2], 0.0);
    assert_eq!(dvdt_drag_value(&model, 2), 0.0);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = false;
    }).unwrap();
    let _ = expected_non_hse_term(&mut model, 1).expect("tdc");
    assert_eq!(model.aux.dvdt_drag[1], 0.0);
    assert_eq!(dvdt_drag_value(&model, 1), 0.0);
}
