// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests for starspots (`star/private/starspots.f90:1-102`) comparing
//! `gradr` tweaking (value + `d/d ln P`) and surface `PT` tweaking/restoration
//! (surface `ln P`, `ln T`, `d/d ln L`, `d/d ln R`, `Teff`) against the frozen
//! `spyres-star` engine and exact closed-form / central-FD references.

use spyres_const::{CGAS, STANDARD_CGRAV};
use spyres_math::{exp, log, pow, pow4};
use spyres_next_num::{Exact, Real};
use spyres_next_star::consts::{FOUR_PI, SIGMA_SB};
use spyres_next_star::dual::Dual;
use spyres_next_star::mlt::{
    mlt_criterion, starspot_alp, starspot_pb_i, starspot_tweak_gradr,
    Convection, Criterion, FaceIn, StarspotFace, HENYEY_NU, HENYEY_Y,
};
use spyres_next_star::recipe::StarConfig;
use spyres_next_star::surface::{t_tau_fixed, TTau, TTauOpacity, TTauRelation};
use spyres_star::controls::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation, StarControls, StarJobControls,
};
use spyres_star::hydro::brunt_surf::eval_surf_bc;
use spyres_star::StarModel;

type D2 = Dual<Exact, 2>;

fn assert_rel(label: &str, got: f64, want: f64, tol: f64) {
    let scale = want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tol * scale,
        "{label}: got={got:.17e} want={want:.17e} diff={:.3e} tol={tol:.1e}",
        (got - want).abs()
    );
}

#[test]
fn starspot_defaults_match_frozen_star_controls() {
    let next = StarConfig::new("basic.net", 0.02, 1.95);
    let frozen = StarControls::default();
    assert_eq!(next.do_starspots, frozen.do_starspots);
    assert_eq!(next.fspot.to_bits(), frozen.fspot.to_bits());
    assert_eq!(next.xspot.to_bits(), frozen.xspot.to_bits());
}

#[test]
fn starspot_tweak_gradr_matches_mesa_formula_and_lnp_partial() {
    let fspot = 0.34_f64;
    let xspot = 0.85_f64;
    let rho_0 = 2.0e-7_f64;
    let mu_0 = 1.25_f64;
    let r_0 = 6.2e10_f64;
    let lum_0 = 2.0e33_f64;
    let pb_i = starspot_pb_i(rho_0, mu_0, r_0, lum_0, xspot);
    let teff_local = pow(lum_0 / (FOUR_PI * SIGMA_SB * r_0 * r_0), 0.25);
    let want_pb_i = (CGAS * rho_0 / mu_0) * (1.0 - xspot) * teff_local;
    assert_rel("pb_i", pb_i, want_pb_i, 1.0e-14);
    assert!(pb_i.is_finite() && pb_i > 0.0);

    let sp = StarspotFace { fspot, pb_i };
    let ln_p0 = log(5.0e4_f64);
    let gr0 = 0.8_f64;
    let p_ad = D2::var(ln_p0, 0).exp();
    let gr_ad = D2::var(gr0, 1);
    let got = starspot_tweak_gradr(p_ad, gr_ad, sp);

    let eval_f = |ln_p: f64, gr: f64| {
        let p = exp(ln_p);
        let x = (p - want_pb_i) / p;
        let x2 = x * x;
        gr / (fspot * x2 * x2 + 1.0 - fspot)
    };
    let want = eval_f(ln_p0, gr0);
    assert_rel("gradr_spot", got.v, want, 1.0e-14);

    let h = 1.0e-6;
    let fd_lnp = (eval_f(ln_p0 + h, gr0) - eval_f(ln_p0 - h, gr0)) / (2.0 * h);
    let fd_gr = (eval_f(ln_p0, gr0 + h) - eval_f(ln_p0, gr0 - h)) / (2.0 * h);
    assert_rel("d_gradr_dlnp", got.d[0], fd_lnp, 1.0e-8);
    assert_rel("d_gradr_dgr", got.d[1], fd_gr, 1.0e-10);

    // End-to-end check inside mlt_criterion: starspot modifies grad_rad while
    // starspot: None leaves it untouched.
    let face_off = FaceIn {
        t: D2::cst(4.0e4),
        rho: D2::cst(1.0e-5),
        p: D2::var(ln_p0, 0).exp(),
        kap: D2::cst(10.0),
        cp: D2::cst(2.0e8),
        grad_ad: D2::cst(0.35),
        chi_rho: D2::cst(1.0),
        chi_t: D2::cst(1.1),
        m: 1.8e33,
        r: D2::cst(r_0),
        lum: D2::cst(lum_0),
        gradr_factor: D2::cst(1.0),
        starspot: None,
        thermo: None,
        cgrav: spyres_next_star::consts::G,
    };
    let face_on = face_off.with_starspot(Some(sp));
    let conv = Convection {
        alpha: 1.95,
        criterion: Criterion::Schwarzschild,
        schwarzschild_small_d_limit: None,
        henyey_y: HENYEY_Y,
        henyey_nu: HENYEY_NU,
        option: spyres_next_star::mlt::MltOption::Henyey,
        zeta_form: spyres_next_star::mlt::ZetaForm::Identity,
    };
    let (out_off, _) = mlt_criterion(&face_off, &conv, 0.0);
    let (out_on, _) = mlt_criterion(&face_on, &conv, 0.0);
    let x = (exp(ln_p0) - pb_i) / exp(ln_p0);
    let fac = fspot * pow4(x) + 1.0 - fspot;
    assert_rel(
        "mlt_grad_rad",
        out_on.grad_rad.v,
        out_off.grad_rad.v / fac,
        1.0e-13,
    );
}

#[test]
fn starspot_surface_pt_matches_frozen_eval_surf_bc() {
    let fspot = 0.34_f64;
    let xspot = 0.85_f64;
    let alp = starspot_alp(fspot, xspot);
    let want_alp = 1.0 - fspot + fspot * pow4(xspot);
    assert_rel("alp", alp, want_alp, 1.0e-15);

    let lum = 2.0e33_f64;
    let r = 6.2e10_f64;
    let m_star = 1.8e33_f64;
    let kap = 0.8_f64;

    let mut fm = StarModel::new(
        1,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    fm.override_controls_with("test:starspots_oracles", "setup", |c| {
        c.do_starspots = true;
        c.fspot = fspot;
        c.xspot = xspot;
        c.use_other_surface_pt = false;
        c.atm_option = AtmOption::TTau;
        c.atm_t_tau_relation = AtmTTauRelation::Eddington;
        c.atm_t_tau_opacity = AtmTTauOpacity::Fixed;
        c.pextra_factor = 2.0;
    })
    .expect("override controls");
    fm.cgrav[0] = STANDARD_CGRAV;
    fm.lum[0] = lum;
    fm.r[0] = r;
    fm.m[0] = m_star;
    fm.opacity[0] = kap;
    fm.d_opacity_dlnd[0] = 0.0;
    fm.d_opacity_dlnt[0] = 0.0;
    fm.peos[0] = 1.0e5;
    fm.ln_peos[0] = log(1.0e5_f64);
    fm.t[0] = 5000.0;
    fm.ln_t[0] = log(5000.0_f64);
    eval_surf_bc(&mut fm).expect("frozen eval_surf_bc");

    // Frozen restores L(1) and Teff from unspotted L(1).
    assert_eq!(fm.lum[0].to_bits(), lum.to_bits());
    let want_teff = pow(lum / (FOUR_PI * SIGMA_SB * r * r), 0.25);
    assert_rel("restored_teff", fm.teff, want_teff, 1.0e-13);

    // Next surface evaluated at lum_atm = L / alp with duals in (ln L, ln R).
    let s = TTau {
        relation: TTauRelation::Eddington,
        tau_base: TTauRelation::Eddington.tau_base(),
        opacity: TTauOpacity::Fixed,
        pextra_factor: 2.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    };
    let lum_ad = D2::var(log(lum), 0).exp();
    let r_ad = D2::var(log(r), 1).exp();
    let lum_atm = lum_ad / D2::cst(alp);
    let next =
        t_tau_fixed(&s, s.tau_surf(), lum_atm, r_ad, m_star, D2::cst(kap))
            .expect("next t_tau_fixed");

    assert_rel("ln_t", next.ln_t.v, fm.surf_pt.ln_t, 1.0e-12);
    assert_rel("ln_p", next.ln_p.v, fm.surf_pt.ln_p, 1.0e-12);
    // MESA's `starspot_restore_PT` (`hydro_vars.f90:442-456`) restores `L(1)`
    // without dividing `dlnT_dL` or `dlnP_dL` by `alp`, so frozen
    // `fm.surf_pt.dln*_dl` is `dln*/dL_spot` rather than `dln*/dL_init`.
    // Multiply by `L_spot = lum / alp` to compare the exact `dln*/dlnL`.
    assert_rel(
        "dlnt_dlnl",
        next.ln_t.d[0],
        fm.surf_pt.dlnt_dl * (lum / alp),
        1.0e-12,
    );
    assert_rel(
        "dlnp_dlnl",
        next.ln_p.d[0],
        fm.surf_pt.dlnp_dl * (lum / alp),
        1.0e-12,
    );
    assert_rel("dlnt_dlnr", next.ln_t.d[1], fm.surf_pt.dlnt_dlnr, 1.0e-12);
    assert_rel("dlnp_dlnr", next.ln_p.d[1], fm.surf_pt.dlnp_dlnr, 1.0e-12);
    assert_rel(
        "teff_spot",
        next.teff.v,
        want_teff / pow(alp, 0.25),
        1.0e-13,
    );
}
