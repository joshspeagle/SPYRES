// SPDX-License-Identifier: GPL-3.0-or-later
//! Smoke tests for the `wave_m` accessors and integrals, the `ext_*` mixed
//! operators, and `find_turn_parfait_`. Expected values are exact identities
//! of the inputs or structural checks, not MESA references.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_precision_loss
)]

use spyres_const as fc;
use spyres_gyre::constants::GyreConstants;
use spyres_gyre::context::Context;
use spyres_gyre::ext_complex::ExtC;
use spyres_gyre::ext_real::ExtR;
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::mode::{find_turn_parfait, Wave};
use spyres_gyre::model::{idx, EvolModel};
use spyres_gyre::par::{ModePar, ModelPar, NumPar, OscPar, RotPar};
use spyres_gyre::rot::TarRot;
use spyres_gyre::GyreError;

fn standard_constants() -> GyreConstants {
    let mut k = GyreConstants::new();
    k.set_real("G_GRAVITY", fc::STANDARD_CGRAV)
        .expect("G_GRAVITY");
    k.set_real("C_LIGHT", fc::CLIGHT).expect("C_LIGHT");
    k.set_real("A_RADIATION", fc::CRAD).expect("A_RADIATION");
    k.set_real("M_SUN", fc::MSUN).expect("M_SUN");
    k.set_real("R_SUN", fc::RSUN).expect("R_SUN");
    k.set_real("L_SUN", fc::LSUN).expect("L_SUN");
    k.set_char("GYRE_DIR", "inline").expect("GYRE_DIR");
    k
}

/// Builds a synthetic hydrostatic uniform-density compressible sphere model in
/// MESA version-101 18-column format (`P(x) = P_c (1 - 0.99 x^2)`).
fn uniform_sphere_mesa_data(
    n: usize,
    n2_scale: f64,
    ups_t_val: f64,
    omega_rot_val: f64,
) -> (Vec<f64>, Vec<Vec<f64>>, i32) {
    let k = standard_constants();
    let pi = k.math.pi;
    let m_star = fc::MSUN;
    let r_star = fc::RSUN;
    let l_star = fc::LSUN;
    let r3 = r_star * r_star * r_star;
    let rho_0 = 3.0 * m_star / (4.0 * pi * r3);
    let p_c = (2.0 / 3.0) * pi * k.g_gravity * rho_0 * rho_0 * r_star * r_star;
    let eps_0 = l_star / m_star;

    let mut rows = Vec::with_capacity(n);
    let nm1 = (n - 1) as f64;
    for j in 0..n {
        let x = (j as f64) / nm1;
        let x2 = x * x;
        let x3 = x * x2;
        let r = r_star * x;
        let m_r = m_star * x3;
        let l_r = l_star * x3;
        let factor = 1.0 - 0.99 * x2;
        let p = p_c * factor;
        let t = 1.0e6 * factor;
        let rho = rho_0;
        let nabla = 0.25;
        let n2 = n2_scale * x2;
        let gamma_1 = 5.0 / 3.0;
        let nabla_ad = 0.4;
        let ups_t = ups_t_val;
        let kap = 1.0;
        let kap_kap_t = -3.5 * kap;
        let kap_kap_rho = 1.0 * kap;
        let eps = eps_0;
        let eps_eps_t = 4.0 * eps;
        let eps_eps_rho = 1.0 * eps;
        rows.push(vec![
            r,
            m_r,
            l_r,
            p,
            t,
            rho,
            nabla,
            n2,
            gamma_1,
            nabla_ad,
            ups_t,
            kap,
            kap_kap_t,
            kap_kap_rho,
            eps,
            eps_eps_t,
            eps_eps_rho,
            omega_rot_val,
        ]);
    }
    (vec![m_star, r_star, l_star], rows, 101)
}

/// Wave on the uniform sphere with constant `y_c = (1, 1/2, 1/10, 1/5,
/// 1/20, 1/100)` at every point.
fn with_wave<R>(l: i32, f: impl FnOnce(&Wave<'_>, &EvolModel) -> R) -> R {
    let k = standard_constants();
    let (global, rows, version) = uniform_sphere_mesa_data(41, 0.0, 0.0, 0.0);
    let ml =
        EvolModel::from_mesa(&ModelPar::default(), &global, &rows, version, &k)
            .expect("from_mesa");
    let gr = ml.gr.clone();
    let md_p = ModePar {
        l,
        ..ModePar::default()
    };
    let nm_p = NumPar::default();
    let os_p = OscPar::default();
    let rt_p = RotPar::default();
    let cx = Context::new(&ml, &k, &gr, &md_p, &os_p, &rt_p).expect("context");
    let mut y_c = Vec::new();
    for _ in 0..gr.n() {
        for v in [1.0, 0.5, 0.1, 0.2, 0.05, 0.01] {
            y_c.push(Cplx::from_real(v));
        }
    }
    let wv = Wave::new(
        Cplx::from_real(3.0),
        y_c,
        ExtC::from_real(0.0),
        &cx,
        &gr,
        &md_p,
        &nm_p,
        &os_p,
        1,
    )
    .expect("wave");
    f(&wv, &ml)
}

#[test]
fn wave_radial_potential_is_y3_over_c1_and_cache_matches_integral() {
    with_wave(0, |wv, ml| {
        for j in 2..=wv.n {
            let c_1 = ml.coeff(idx::C_1, wv.gr.pt[j - 1]).unwrap();
            let phi = wv.eul_phi(j).unwrap();
            assert_eq!(phi.re.to_bits(), (0.1 / c_1).to_bits());
            assert_eq!(phi.im, 0.0);
        }
        assert_eq!(wv.e_with_cache(false).unwrap(), wv.e());
        assert_eq!(wv.psi_g(), std::f64::consts::PI);
        assert_eq!(wv.state().omega.re, 3.0);
        assert_eq!(wv.state().omega_r, 3.0);
        assert_eq!(wv.grid().n(), wv.n);
    });
}

#[test]
fn wave_dipole_gradient_is_y4_over_c1_and_zeta_needs_cpow() {
    with_wave(1, |wv, ml| {
        let c_1 = ml.coeff(idx::C_1, wv.gr.pt[4]).unwrap();
        assert_eq!(wv.deul_phi(5).unwrap().re.to_bits(), (0.2 / c_1).to_bits());
        // x = 0: dzeta_dx is exactly zero without the real**complex factor.
        assert_eq!(wv.dzeta_dx(1).unwrap(), Cplx::from_real(0.0));
        assert!(matches!(wv.dzeta_dx(5), Err(GyreError::Unported { .. })));
        assert!(matches!(wv.zeta(), Err(GyreError::Unported { .. })));
        assert!(matches!(wv.omega_int(), Err(GyreError::Unported { .. })));
        assert!(matches!(wv.dx_min(), Err(GyreError::Unported { .. })));
        assert!(wv.f_g().unwrap() <= 0.0);
        assert!(wv.q().unwrap().re.is_finite());
        assert!(wv.eta().unwrap().is_finite());
    });
}

#[test]
fn ext_mixed_operators_follow_the_converted_operand() {
    let two = ExtR::from_real(2.0);
    assert_eq!(ExtR::r_add(1.0, two).to_real(), 3.0);
    assert_eq!(ExtR::r_div(8.0, two).to_real(), 4.0);
    assert!(two.eq_r(2.0));
    assert!(two.neq_r(3.0));
    assert!(two.lt_r(3.0) && two.le_r(2.0) && two.ge_r(2.0) && !two.gt_r(2.0));
    assert!(ExtR::r_lt(1.0, two) && ExtR::r_neq(1.0, two));
    assert_eq!(ExtR::from_cplx(Cplx::new(6.0, 9.0)).to_real(), 6.0);

    let z = ExtC::from_parts(1.0, 2.0);
    assert_eq!(z.plus_r(1.0).to_cplx(), Cplx::new(2.0, 2.0));
    assert_eq!(ExtC::r_minus(5.0, z).to_cplx(), Cplx::new(4.0, -2.0));
    assert_eq!(
        z.times_c(Cplx::new(0.0, 1.0)).to_cplx(),
        Cplx::new(-2.0, 1.0)
    );
    assert_eq!(z.plus_rx(two).to_cplx(), Cplx::new(3.0, 2.0));
    assert!(z.eq_c(Cplx::new(1.0, 2.0)) && z.neq_r(1.0));
    assert!(!z.neq(z));
    assert_eq!(z.exponent(), 2);
    assert_eq!(z.fraction(), Cplx::new(0.25, 0.5));
}

#[test]
fn find_turn_parfait_returns_first_positive_abscissa() {
    let k = standard_constants();
    let (global, rows, version) = uniform_sphere_mesa_data(11, 0.0, 0.0, 0.0);
    let ml =
        EvolModel::from_mesa(&ModelPar::default(), &global, &rows, version, &k)
            .expect("from_mesa");
    let (j, x) = find_turn_parfait(&ml.gr).unwrap();
    assert_eq!(j, 2);
    assert_eq!(x, ml.gr.pt[1].x);
}

#[test]
fn tar_rot_fit_table_name_uses_signed_azimuthal_order_and_k() {
    let md_p = ModePar {
        l: 3,
        m: -1,
        ..ModePar::default()
    };
    let mut rt_p = RotPar::default();
    assert_eq!(TarRot::fit_k(&md_p, &rt_p), 2);
    assert_eq!(
        TarRot::fit_path("G", &md_p, &rt_p),
        "G/data/tar/tar_fit.m-1.k+2.h5"
    );
    rt_p.rossby = true;
    assert_eq!(TarRot::fit_k(&md_p, &rt_p), -3);
}
