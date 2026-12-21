// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests of `state/star_utils_xh.rs`, `state/star_utils_face.rs` and the
//! composition wrappers of `state/star_lib.rs`. Expected values are the
//! upstream formulas evaluated in the test (regression checks of the
//! transcription, not MESA oracle values).

use spyres_chem::NuclideCatalog;
use spyres_const::{CLIGHT, CRAD, PI};

use crate::controls::{StarControls, StarJobControls};
use crate::state::model::StarModel;
use crate::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LND_00, I_LND_M1, I_LNT_00, I_LNT_M1,
};
use crate::state::star_lib::{
    current_abundance_at_point, get_current_abundance, get_current_y,
    get_current_y_at_point, get_current_z_in_section,
    set_abundance_ratio_in_section, star_set_y,
};
use crate::state::star_utils_face::{
    get_face_values, get_face_weights, get_grada_face, get_gradr_face,
    get_peos_face_val, get_prad_face, get_qq_cell, get_rho_face,
    get_rho_face_val, get_scale_height_face, get_scale_height_face_val,
    get_t_face, safe_div_val,
};
use crate::state::star_utils_xh::{
    get_lnr_from_xh, get_r_and_lnr_from_xh, get_rho_and_lnd_from_xh,
    get_t_and_lnt_from_xh, store_lnd_in_xh, store_r_in_xh, store_t_in_xh,
};

fn cid(name: &str) -> usize {
    NuclideCatalog::builtin_ref()
        .get_nuclide_index(name)
        .expect("nuclide")
}

fn model3() -> StarModel {
    let mut m = StarModel::new(
        3,
        vec![cid("h1"), cid("he3"), cid("he4"), cid("c12")],
        StarJobControls::default(),
        StarControls::default(),
    );
    m.dq = vec![0.2, 0.3, 0.5];
    m.dm = vec![2.0e32, 3.0e32, 5.0e32];
    m.rho = vec![1.0e-3, 2.0e-2, 3.0];
    m.t = vec![1.0e4, 2.0e5, 3.0e6];
    m.peos = vec![1.0e10, 2.0e13, 3.0e16];
    m.ln_peos_ad = (0..3)
        .map(|k| {
            StarAdOrder1::from_dlnd_dlnt_00(
                spyres_math::log(m.peos[k]),
                1.1,
                0.9,
            )
        })
        .collect();
    m.r = vec![7.0e10, 5.0e10, 2.0e10];
    m.m_grav = vec![2.0e33, 1.8e33, 1.0e33];
    m.cgrav = vec![6.67e-8; 3];
    m.lum = vec![3.8e33, 3.7e33, 1.0e33];
    m.lum_start = vec![3.6e33, 3.5e33, 0.9e33];
    m.opacity = vec![0.4, 1.2, 3.4];
    m.d_opacity_dlnd = vec![0.1, 0.2, 0.3];
    m.d_opacity_dlnt = vec![-0.4, -0.5, -0.6];
    m.chi_t = vec![1.0, 0.9, 0.8];
    m.chi_rho = vec![1.0, 0.95, 0.9];
    m.grada = vec![0.4, 0.38, 0.3];
    m.gamma1 = vec![1.66, 1.6, 1.5];
    m.ln_t = m.t.iter().map(|&t| spyres_math::log(t)).collect();
    m.xa = vec![
        0.7, 1.0e-5, 0.28, 0.01999, //
        0.6, 1.0e-5, 0.38, 0.01999, //
        0.1, 0.0, 0.88, 0.02,
    ];
    m
}

#[test]
fn xh_accessors_read_and_store_the_lnr_lnt_lnd_slots() {
    let mut m = model3();
    m.ln_r = m.r.iter().map(|&r| spyres_math::log(r)).collect();
    m.lnd = m.rho.iter().map(|&r| spyres_math::log(r)).collect();
    m.pack_xh();
    let (r, ln_r) = get_r_and_lnr_from_xh(&m, 1, None).expect("in xh");
    assert_eq!(ln_r.to_bits(), m.ln_r[1].to_bits());
    assert_eq!(r.to_bits(), spyres_math::exp(m.ln_r[1]).to_bits());
    store_r_in_xh(&mut m, 2, 4.0e10, None).expect("in xh");
    assert_eq!(
        get_lnr_from_xh(&m, 2, None).expect("in xh").to_bits(),
        spyres_math::log(4.0e10).to_bits()
    );
    store_t_in_xh(&mut m, 0, 5.0e3, None).expect("in xh");
    let (t, ln_t) = get_t_and_lnt_from_xh(&m, 0, None).expect("in xh");
    assert_eq!(ln_t.to_bits(), spyres_math::log(5.0e3).to_bits());
    assert_eq!(t.to_bits(), spyres_math::exp(ln_t).to_bits());
    // `xh_in` is written instead of `s% xh`.
    let mut other = m.xh.clone();
    store_lnd_in_xh(&mut m, 1, -7.5, Some(&mut other)).expect("in xh_in");
    let (_, lnd_other) =
        get_rho_and_lnd_from_xh(&m, 1, Some(&other)).expect("in xh_in");
    assert_eq!(lnd_other, -7.5);
    let (_, lnd_own) = get_rho_and_lnd_from_xh(&m, 1, None).expect("in xh");
    assert_eq!(lnd_own.to_bits(), m.lnd[1].to_bits());
    // A cell past the array is an explicit error (#169).
    assert!(get_lnr_from_xh(&m, 3, None).is_err());
}

#[test]
fn face_weights_stop_at_the_surface_and_interpolate_by_mass_inside() {
    let m = model3();
    assert!(get_face_weights(&m, 0).is_err());
    let (alfa, beta) = get_face_weights(&m, 2).expect("interior face");
    assert_eq!(alfa.to_bits(), (0.3_f64 / (0.3 + 0.5)).to_bits());
    assert_eq!(beta.to_bits(), (1.0 - alfa).to_bits());
    let mut v_face = vec![0.0; 3];
    get_face_values(&m, &m.rho, &mut v_face).expect("sized");
    assert_eq!(v_face[0], m.rho[0]);
    let expect =
        (m.rho[1] * m.dq[0] + m.rho[0] * m.dq[1]) / (m.dq[0] + m.dq[1]);
    assert_eq!(v_face[1].to_bits(), expect.to_bits());
    assert_eq!(
        get_rho_face_val(&m, 2).to_bits(),
        (alfa * m.rho[2] + beta * m.rho[1]).to_bits()
    );
    assert_eq!(
        get_peos_face_val(&m, 2).to_bits(),
        (alfa * m.peos[2] + beta * m.peos[1]).to_bits()
    );
    assert_eq!(safe_div_val(1.0, 1.0e-21, None), 0.0);
    assert_eq!(
        safe_div_val(1.0, 1.0e-21, Some(1.0e-22)).to_bits(),
        (1.0_f64 / 1.0e-21).to_bits()
    );
}

#[test]
fn ad_face_values_carry_cell_and_neighbour_partials() {
    let m = model3();
    let rho0 = get_rho_face(&m, 0);
    assert_eq!(rho0.val, m.rho[0]);
    assert_eq!(rho0.d1[I_LND_00], m.rho[0]);
    let (alfa, beta) = get_face_weights(&m, 1).expect("interior face");
    let rho1 = get_rho_face(&m, 1);
    assert_eq!(
        rho1.val.to_bits(),
        (alfa * m.rho[1] + beta * m.rho[0]).to_bits()
    );
    assert_eq!(rho1.d1[I_LND_00].to_bits(), (alfa * m.rho[1]).to_bits());
    assert_eq!(rho1.d1[I_LND_M1].to_bits(), (beta * m.rho[0]).to_bits());
    let t1 = get_t_face(&m, 1);
    assert_eq!(t1.d1[I_LNT_00].to_bits(), (alfa * m.t[1]).to_bits());
    assert_eq!(t1.d1[I_LNT_M1].to_bits(), (beta * m.t[0]).to_bits());
    let prad = get_prad_face(&m, 1);
    assert_eq!(prad.val.to_bits(), (CRAD * t1.pow4() / 3.0).val.to_bits());
    let qq = get_qq_cell(&m, 2);
    // `auto_diff` division takes `x*powm1(y)`.
    let expect = m.chi_t[2] * (1.0 / (m.rho[2] * m.t[2] * m.chi_rho[2]));
    assert_eq!(qq.val.to_bits(), expect.to_bits());
}

#[test]
fn gradr_face_time_centers_l_only_with_its_control() {
    let mut m = model3();
    let plain = get_gradr_face(&m, 1);
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.include_mlt_in_velocity_time_centering = true;
    }).unwrap();
    // Without velocity time centering, `L_theta = 1`.
    let tc_off = get_gradr_face(&m, 1);
    assert_eq!(plain.val.to_bits(), tc_off.val.to_bits());
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.using_velocity_time_centering = true;
        ctl_mut.include_l_in_velocity_time_centering = true;
        ctl_mut.l_theta_for_velocity_time_centering = 0.5;
    }).unwrap();
    let tc = get_gradr_face(&m, 1);
    let p = crate::state::star_utils_face::get_peos_face(&m, 1);
    let kap = crate::state::star_utils_face::get_kap_face(&m, 1);
    let l = 0.5
        * StarAdOrder1::variable(m.lum[1], crate::state::star_ad::I_L_00)
        + (1.0 - 0.5) * m.lum_start[1];
    let pr = get_prad_face(&m, 1);
    let expect =
        p * kap * l / (16.0 * PI * CLIGHT * m.m_grav[1] * m.cgrav[1] * pr);
    assert_eq!(tc.val.to_bits(), expect.val.to_bits());
    assert_ne!(tc.val.to_bits(), plain.val.to_bits());
}

#[test]
fn grada_face_adds_mlt_pturb_only_when_every_gate_is_set() {
    let mut m = model3();
    m.aux.mlt_vc_old = vec![1.0e5, 2.0e5, 3.0e5];
    let plain = get_grada_face(&m, 1);
    m.aux.have_mlt_vc = true;
    m.aux.okay_to_set_mlt_vc = true;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mlt_pturb_factor = 2.0;
    }).unwrap();
    assert_eq!(get_grada_face(&m, 1).val.to_bits(), plain.val.to_bits());
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.include_mlt_pturb_in_thermodynamic_gradients = true;
    }).unwrap();
    let with = get_grada_face(&m, 1);
    assert_ne!(with.val.to_bits(), plain.val.to_bits());
    // The surface face never takes the correction.
    assert_eq!(get_grada_face(&m, 0).val, m.grada[0]);
}

#[test]
fn scale_height_rsp_form_with_alt_flag_keeps_the_rsp_value_or_errors() {
    let mut m = model3();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_rsp_form_of_scale_height = true;
        ctl_mut.mix_wind.alt_scale_height_flag = true;
    }).unwrap();
    // `real(dp)` locals hold the `-finit-real=snan` value: the alternative is
    // NaN and the RSP form is kept (#1491).
    let (alfa, beta) = get_face_weights(&m, 1).expect("interior face");
    let grav = m.cgrav[1] * m.m_grav[1] / (m.r[1] * m.r[1]);
    let expect =
        (alfa * (m.peos[1] / m.rho[1]) + beta * (m.peos[0] / m.rho[0])) / grav;
    assert_eq!(get_scale_height_face_val(&m, 1).to_bits(), expect.to_bits());
    // The `auto_diff` locals are not initialised: explicit error (#169).
    assert!(get_scale_height_face(&m, 1).is_err());
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.alt_scale_height_flag = false;
    }).unwrap();
    assert!(get_scale_height_face(&m, 1).is_ok());
    // The surface face uses the HSE form.
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.alt_scale_height_flag = true;
    }).unwrap();
    assert!(get_scale_height_face(&m, 0).is_ok());
}

#[test]
fn composition_wrappers_follow_the_star_lib_cell_ranges() {
    let mut m = model3();
    let y_all = get_current_y(&m).expect("h1 and he4 present");
    let total = 2.0e32 + 3.0e32 + 5.0e32;
    let he = 2.0e32 * 0.28
        + 2.0e32 * 1.0e-5
        + 3.0e32 * 0.38
        + 3.0e32 * 1.0e-5
        + 5.0e32 * 0.88
        + 5.0e32 * 0.0;
    assert!((y_all - he / total).abs() <= 1.0e-15);
    assert_eq!(
        get_current_y_at_point(&m, 2).expect("cell").to_bits(),
        ((5.0e32_f64 * 0.88 + 5.0e32 * 0.0) / 5.0e32).to_bits()
    );
    // An empty section gives 0/0, as upstream.
    assert_eq!(
        get_current_z_in_section(&m, 2, 1).expect("empty").to_bits(),
        0xFFF8_0000_0000_0000
    );
    assert_eq!(get_current_abundance(&m, cid("o16")).expect("absent"), 0.0);
    assert_eq!(
        current_abundance_at_point(&m, cid("c12"), 2).expect("cell"),
        0.02
    );
    // A species missing from the net: `ierr = -1`.
    assert!(set_abundance_ratio_in_section(
        &mut m,
        cid("o16"),
        cid("h1"),
        1.0,
        0,
        2
    )
    .is_err());
    star_set_y(&mut m, 0.3).expect("set_y");
    let y = get_current_y(&m).expect("h1 and he4 present");
    assert!((y - 0.3).abs() < 1.0e-12);
}

#[test]
fn model_number_strings_follow_the_fortran_formats() {
    use crate::state::star_utils_misc::get_string_for_model_number as f;
    assert_eq!(f("x", 42, 3).expect("ok"), "x042");
    assert_eq!(f("x", 1000, 3).expect("ok"), "1000");
    assert_eq!(f("", 7, 0).expect("ok"), "7");
    // A negative value does not fit `iD.D`: asterisks.
    assert_eq!(f("x", -5, 3).expect("ok"), "x***");
    assert!(f("x", 5, 10).is_err());
}

#[test]
fn lpp_reconstruction_branches() {
    use crate::state::star_utils_misc::get1_lpp;
    let d = (1.0, 1.0, 1.0);
    // Local extremum: no slope.
    assert_eq!(
        get1_lpp(2, 3, d, (1.0, 2.0, 1.0), true, true),
        (2.0, 0.0, 0.0)
    );
    // Boundary cells use one-sided slopes.
    assert_eq!(get1_lpp(1, 3, d, (0.0, 3.0, 1.0), false, false).1, 2.0);
    assert_eq!(get1_lpp(3, 3, d, (3.0, 1.0, 0.0), false, false).1, 2.0);
    // Minmod picks the smallest slope of a monotonic run.
    let (_, c1, c2) = get1_lpp(2, 3, d, (3.0, 2.0, 0.0), false, false);
    assert_eq!((c1, c2), (1.0, 0.0));
    // Harmonic mean with curvature.
    let (c0, c1, c2) = get1_lpp(2, 3, d, (3.0, 2.0, 0.0), true, false);
    assert_eq!(c1, 1.0 * 2.0 * 2.0 / (2.0 + 1.0));
    assert_eq!(c2, (1.0 - c1) / 2.0);
    assert_eq!(c0, 2.0 - c2 / 24.0);
}

#[test]
fn xyz_clips_and_csound_flags_negative_squares() {
    let mut m = model3();
    let xa = [0.7, 1.0e-5, 0.28, 0.01999];
    let (x, y, z) = crate::state::star_utils_misc::get_xyz(&m, &xa);
    assert_eq!(x, 0.7);
    assert_eq!(y.to_bits(), (0.0_f64 + 1.0e-5 + 0.28).to_bits());
    assert_eq!(z.to_bits(), (1.0 - (x + y)).to_bits());
    m.gamma1[1] = -1.0;
    assert_eq!(crate::state::star_utils_misc::eval_csound(&m, 1), (0.0, -1));
    assert_eq!(
        crate::state::star_utils_misc::eval_kh_timescale(1.0, 2.0, 1.0, 0.0),
        0.0
    );
}
