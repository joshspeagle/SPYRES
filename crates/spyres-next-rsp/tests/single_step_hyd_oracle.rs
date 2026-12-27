// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle parity tests comparing `spyres_next_rsp` (`init_hyd`, step 1, and
//! step 10) against frozen `spyres_star::rsp` on `rsp_Cepheid` (`#2407`, M2).

use spyres_next_rsp::driver::RspRunner;
use spyres_next_rsp::envelope::{build_envelope, DerivedConsts};
use spyres_next_rsp::hyd::{copy_results, init_hyd};
use spyres_next_rsp::lina::LinaOutput;
use spyres_next_rsp::micro::RspMicro;
use spyres_next_rsp::params::RspParams;
use spyres_next_rsp::state::{RspState, RspWorkspace};
use spyres_star::rsp::build::build_rsp_envelope_model;
use spyres_star::rsp::driver::rsp_one_step;
use spyres_star::{StarControls, StarJobControls};

const REL_TOL: f64 = 1.0e-10;
/// End-to-end tolerance accounting for frozen `STAH`'s `rho_tol = 5e-10`.
const E2E_REL_TOL: f64 = 1.0e-8;
/// E2E velocity tolerance: ~38x LINA/hydro amplification of frozen
/// `STAH`'s `rho_tol = 5e-10` (exact-input velocity matches <= 1e-10).
const E2E_VEL_REL_TOL: f64 = 5.0e-8;

fn assert_rel_tol(label: &str, got: f64, want: f64, tol: f64) {
    let denom = want.abs().max(1.0e-30);
    let rel = (got - want).abs() / denom;
    assert!(
        rel <= tol,
        "{label}: got={got:.17e}, want={want:.17e}, rel={rel:.3e} > {tol:.1e}"
    );
}

fn assert_rel_scaled_tol(
    label: &str,
    got: f64,
    want: f64,
    scale: f64,
    tol: f64,
) {
    let denom = want.abs().max(scale).max(1.0e-30);
    let rel = (got - want).abs() / denom;
    assert!(
        rel <= tol,
        "{label}: got={got:.17e}, want={want:.17e}, scale={scale:.3e}, \
         rel={rel:.3e} > {tol:.1e}"
    );
}

fn frozen_cepheid() -> spyres_star::StarModel {
    let params = RspParams::cepheid_default();
    let controls = StarControls {
        rsp_mass: params.mass,
        rsp_teff: params.teff,
        rsp_l: params.lum,
        rsp_x: params.x,
        rsp_z: params.z,
        zbase: params.zbase,
        ..StarControls::default()
    };
    let job = StarJobControls {
        create_rsp_model: true,
        initial_zfracs: i32::try_from(params.initial_zfracs)
            .expect("initial_zfracs fits i32"),
        ..StarJobControls::default()
    };
    build_rsp_envelope_model(controls, job).expect("frozen envelope")
}

fn state_from_frozen(
    frozen: &spyres_star::StarModel,
    params: &RspParams,
    template: &RspState,
) -> RspState {
    let nz = frozen.nz;
    let mut s = template.clone();
    s.nz = nz;
    s.mstar = frozen.mstar;
    s.xmstar = frozen.xmstar;
    s.m_center = frozen.m_center;
    s.r_center = frozen.r_center;
    s.r_center_start = frozen.r_center;
    s.v_center = frozen.v_center;
    s.l_center = frozen.l_center;
    s.tau_base = frozen.tau_base;
    s.tau_factor = frozen.controls.tau_factor;
    s.teff = frozen.teff;
    s.psurf = if params.fixed_psurf {
        frozen.aux.rsp.psurf_from_atm
    } else {
        params.psurf
    };
    s.period = frozen.aux.rsp.period;
    s.period_lin = frozen.aux.rsp.period_lin;
    s.dt = frozen.dt;
    s.have_set_velocities = frozen.aux.rsp.have_set_velocities;
    s.just_set_velocities = frozen.aux.rsp.just_set_velocities;
    s.m = frozen.m[..nz].to_vec();
    s.dm = frozen.dm[..nz].to_vec();
    s.dm_bar = frozen.dm_bar[..nz].to_vec();
    s.rmid = frozen.rmid[..nz].to_vec();
    s.t = frozen.t[..nz].to_vec();
    s.r = frozen.r[..nz].to_vec();
    s.v = frozen.v[..nz].to_vec();
    s.rho = frozen.rho[..nz].to_vec();
    s.vol = frozen.aux.rsp.vol_rsp[..nz].to_vec();
    s.pgas = frozen.pgas[..nz].to_vec();
    s.prad = frozen.prad[..nz].to_vec();
    s.pvsc = frozen.aux.rsp.pvsc_rsp[..nz].to_vec();
    s.egas = frozen.aux.rsp.egas_rsp[..nz].to_vec();
    s.erad = frozen.aux.rsp.erad_rsp[..nz].to_vec();
    s.et = frozen.aux.rsp.et_rsp[..nz].to_vec();
    s.cp = frozen.cp[..nz].to_vec();
    s.qq = frozen.aux.rsp.qq_rsp[..nz].to_vec();
    s.opacity = frozen.opacity[..nz].to_vec();
    s.csound = frozen.csound[..nz].to_vec();
    s.lum = frozen.lum[..nz].to_vec();
    s.fr = frozen.aux.rsp.fr_rsp[..nz].to_vec();
    s.lc = frozen.aux.rsp.lc_rsp[..nz].to_vec();
    s.lt = frozen.aux.rsp.lt_rsp[..nz].to_vec();
    s.ptrb = frozen.aux.rsp.ptrb_rsp[..nz].to_vec();
    s.chi = frozen.aux.rsp.chi_rsp[..nz].to_vec();
    s.eq = frozen.aux.rsp.eq_rsp[..nz].to_vec();
    s.coupl = frozen.aux.rsp.coupl_rsp[..nz].to_vec();
    s.hp_face = frozen.aux.rsp.hp_face[..nz].to_vec();
    s.y_face = frozen.aux.rsp.y_face_rsp[..nz].to_vec();
    s.pii_face = frozen.aux.rsp.pii_rsp[..nz].to_vec();
    s
}

fn assert_state_matches_tol(
    tag: &str,
    got: &RspState,
    want: &spyres_star::StarModel,
    tol: f64,
    v_tol: f64,
) {
    assert_eq!(got.nz, want.nz, "{tag}: nz");
    assert_rel_tol(
        &format!("{tag} r_center"),
        got.r_center,
        want.r_center,
        tol,
    );
    assert_rel_tol(&format!("{tag} teff"), got.teff, want.teff, tol);
    let v_scale = want.v[0].abs().max(1.0);
    for k in 0..got.nz {
        assert_rel_tol(&format!("{tag} r[{k}]"), got.r[k], want.r[k], tol);
        assert_rel_tol(&format!("{tag} t[{k}]"), got.t[k], want.t[k], tol);
        assert_rel_scaled_tol(
            &format!("{tag} v[{k}]"),
            got.v[k],
            want.v[k],
            v_scale,
            v_tol,
        );
        assert_rel_tol(
            &format!("{tag} rho[{k}]"),
            got.rho[k],
            want.rho[k],
            tol,
        );
        assert_rel_tol(
            &format!("{tag} pgas[{k}]"),
            got.pgas[k],
            want.pgas[k],
            tol,
        );
        assert_rel_tol(
            &format!("{tag} prad[{k}]"),
            got.prad[k],
            want.prad[k],
            tol,
        );
        assert_rel_tol(
            &format!("{tag} egas[{k}]"),
            got.egas[k],
            want.aux.rsp.egas_rsp[k],
            tol,
        );
        assert_rel_tol(
            &format!("{tag} erad[{k}]"),
            got.erad[k],
            want.aux.rsp.erad_rsp[k],
            tol,
        );
        assert_rel_tol(
            &format!("{tag} et[{k}]"),
            got.et[k],
            want.aux.rsp.et_rsp[k],
            tol,
        );
        assert_rel_tol(
            &format!("{tag} opacity[{k}]"),
            got.opacity[k],
            want.opacity[k],
            tol,
        );
        assert_rel_tol(
            &format!("{tag} fr[{k}]"),
            got.fr[k],
            want.aux.rsp.fr_rsp[k],
            tol,
        );
        assert_rel_scaled_tol(
            &format!("{tag} lc[{k}]"),
            got.lc[k],
            want.aux.rsp.lc_rsp[k],
            got.l_center,
            tol,
        );
        assert_rel_scaled_tol(
            &format!("{tag} lt[{k}]"),
            got.lt[k],
            want.aux.rsp.lt_rsp[k],
            got.l_center,
            tol,
        );
        assert_rel_tol(
            &format!("{tag} lum[{k}]"),
            got.lum[k],
            want.lum[k],
            tol,
        );
    }
}

#[test]
fn init_hyd_identical_frozen_input_matches_1e10() {
    let params = RspParams::cepheid_default();
    let micro = RspMicro::cepheid_default().expect("micro");
    let env = build_envelope(&params, &micro).expect("envelope");
    let dc = DerivedConsts::from_params(&params, env.nz);
    let frozen = frozen_cepheid();
    let base = RspState::from_envelope(&env);
    let mut state = state_from_frozen(&frozen, &params, &base);
    let mut ws = RspWorkspace::new(state.nz);
    init_hyd(&mut state, &micro, &params, &dc, &mut ws).expect("init_hyd");
    copy_results(&mut state, &dc).expect("copy_results");

    for k in 0..state.nz {
        assert_rel_tol(
            &format!("init lum[{k}]"),
            state.lum[k],
            frozen.lum[k],
            REL_TOL,
        );
        assert_rel_scaled_tol(
            &format!("init lc[{k}]"),
            state.lc[k],
            frozen.aux.rsp.lc_rsp[k],
            state.l_center,
            REL_TOL,
        );
        assert_rel_scaled_tol(
            &format!("init lt[{k}]"),
            state.lt[k],
            frozen.aux.rsp.lt_rsp[k],
            state.l_center,
            REL_TOL,
        );
    }
}

#[test]
fn steps_1_and_10_identical_frozen_input_match_1e10() {
    let params = RspParams::cepheid_default();
    let micro = RspMicro::cepheid_default().expect("micro");
    let env = build_envelope(&params, &micro).expect("envelope");
    let mut frozen = frozen_cepheid();
    let base = RspState::from_envelope(&env);
    let state = state_from_frozen(&frozen, &params, &base);
    let lina = LinaOutput {
        periods_sec: frozen.aux.rsp.lina_periods.to_vec(),
        growth_rates: frozen.aux.rsp.lina_growth_rates.to_vec(),
        q_days: vec![0.0; 3],
        kinetic_energies: vec![0.0; 3],
        vel_modes: Vec::new(),
    };
    let mut runner =
        RspRunner::from_initialized_state(params, micro, state, lina, env.rng);

    for step in 1..=10 {
        frozen.model_number = step;
        let (f_iters, f_retries) =
            rsp_one_step(&mut frozen, None).expect("frozen rsp_one_step");
        let rep = runner.step().expect("next step");
        if step == 1 || step == 10 {
            assert_eq!(rep.iters, f_iters, "exact step {step}: iters");
            assert_eq!(rep.retries, f_retries, "exact step {step}: retries");
            assert_rel_tol(
                &format!("exact step {step} dt"),
                rep.dt,
                frozen.dt,
                REL_TOL,
            );
            assert_state_matches_tol(
                &format!("exact step {step}"),
                runner.state(),
                &frozen,
                REL_TOL,
                REL_TOL,
            );
        }
    }
}

#[test]
fn steps_1_and_10_e2e_from_cepheid_default() {
    let mut runner = RspRunner::cepheid_default().expect("runner");
    let mut frozen = frozen_cepheid();

    for step in 1..=10 {
        frozen.model_number = step;
        let (f_iters, f_retries) =
            rsp_one_step(&mut frozen, None).expect("frozen rsp_one_step");
        let rep = runner.step().expect("next step");
        if step == 1 || step == 10 {
            assert_eq!(rep.iters, f_iters, "e2e step {step}: iters");
            assert_eq!(rep.retries, f_retries, "e2e step {step}: retries");
            assert_rel_tol(
                &format!("e2e step {step} dt"),
                rep.dt,
                frozen.dt,
                E2E_REL_TOL,
            );
            assert_state_matches_tol(
                &format!("e2e step {step}"),
                runner.state(),
                &frozen,
                E2E_REL_TOL,
                E2E_VEL_REL_TOL,
            );
        }
    }
}
