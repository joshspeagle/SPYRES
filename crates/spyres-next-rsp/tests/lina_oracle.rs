// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle parity tests for `spyres_next_rsp::lina` and
//! `spyres_next_rsp::state` against frozen `spyres_star::rsp::lina` (`#2407`).

use std::time::Instant;

use spyres_next_rsp::envelope::{build_envelope, DerivedConsts};
use spyres_next_rsp::lina::{apply_velocity_kick, run_lina};
use spyres_next_rsp::micro::RspMicro;
use spyres_next_rsp::params::RspParams;
use spyres_next_rsp::state::{RspState, RspWorkspace, LD_ABB, NV};
use spyres_star::rsp::build::build_rsp_envelope_model;
use spyres_star::rsp::def::RspDerivedConsts;
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::rsp::grid::RspEnvGrid;
use spyres_star::rsp::lina::do_lina;
use spyres_star::{StarControls, StarJobControls};

const REL_TOL: f64 = 1.0e-10;

const E2E_PERIOD_TOL: f64 = 1.0e-9;
const E2E_Q_TOL: f64 = 1.0e-9;
const E2E_KE_TOL: f64 = 1.0e-8;
/// `4 * pi / eta ~ 868x` amplification of frozen `STAH`'s `rho_tol = 5e-10`.
const E2E_GROWTH_TOL: f64 = 1.0e-6;

fn assert_rel_tol(label: &str, got: f64, want: f64, tol: f64) {
    let denom = want.abs().max(1.0e-30);
    let rel = (got - want).abs() / denom;
    assert!(
        rel <= tol,
        "{label}: got={got:.17e}, want={want:.17e}, rel={rel:.3e} > {tol:.1e}"
    );
}

fn assert_rel(label: &str, got: f64, want: f64) {
    assert_rel_tol(label, got, want, REL_TOL);
}

#[test]
fn workspace_allocates_exact_dimensions() {
    let ws = RspWorkspace::new(150);
    assert_eq!(ws.t_buf.len(), 150);
    assert_eq!(ws.vol_buf.len(), 150);
    assert_eq!(ws.micro_out.len(), 150);
    assert_eq!(ws.hyd.w.len(), 150);
    assert_eq!(ws.hyd.dvol_dr_00.len(), 152);
    assert_eq!(ws.band.n, NV * 150 + 1);
    assert_eq!(ws.band.ab.len(), LD_ABB * (NV * 150 + 1));
    assert_eq!(ws.band.hr.len(), NV * 150 + 2);
    assert_eq!(ws.band.hd.len(), NV * 150 + 2);
    assert_eq!(ws.band.ipiv.len(), NV * 150 + 1);
}

#[test]
#[allow(clippy::too_many_lines)]
fn lina_matches_frozen_do_lina_on_rsp_cepheid() {
    let params = RspParams::cepheid_default();
    let micro = RspMicro::cepheid_default().expect("micro");
    let env = build_envelope(&params, &micro).expect("envelope");
    let dc = DerivedConsts::from_params(&params, env.nz);

    let t_next = Instant::now();
    let got = run_lina(&env, &micro, &params, &dc).expect("next run_lina");
    let next_ms = t_next.elapsed().as_secs_f64() * 1.0e3;

    // Build matching frozen model and invoke frozen `do_lina`.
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
    let mut frozen_model = build_rsp_envelope_model(controls, job)
        .expect("frozen build_rsp_envelope_model");
    let frozen_chem = RspChemCache::from_controls(
        &frozen_model.chem_id,
        &frozen_model.job,
        &frozen_model.controls,
    )
    .expect("frozen chem");
    let frozen_dc = RspDerivedConsts::from_config(
        &frozen_model.controls.rsp,
        frozen_model.nz,
    );
    let nzn = frozen_model.nz;
    let mut grid = RspEnvGrid::new(nzn);
    grid.m[0] = frozen_model.m_center;
    grid.r[0] = frozen_model.r_center;
    for i in 1..=nzn {
        let k0 = nzn - i;
        grid.m[i] = frozen_model.m[k0];
        grid.dm[i] = frozen_model.dm[k0];
        grid.dm_bar[i] = frozen_model.dm_bar[k0];
        grid.r[i] = frozen_model.r[k0];
        grid.vol[i] = frozen_model.aux.rsp.vol_rsp[k0];
        grid.t[i] = frozen_model.t[k0];
        grid.et[i] = frozen_model.aux.rsp.et_rsp[k0];
        grid.lr[i] = 4.0
            * spyres_const::PI
            * frozen_model.r[k0]
            * frozen_model.r[k0]
            * frozen_model.aux.rsp.fr_rsp[k0];
        grid.lc[i] = frozen_model.aux.rsp.lc_rsp[k0];
    }
    let l_surf = frozen_model.controls.rsp_l * frozen_dc.sunl;
    let t_frozen = Instant::now();
    let want = do_lina(
        &mut frozen_model,
        &frozen_chem,
        &frozen_dc,
        &grid,
        l_surf,
        params.nmodes,
        None,
    )
    .expect("frozen do_lina");
    let frozen_ms = t_frozen.elapsed().as_secs_f64() * 1.0e3;
    println!(
        "rsp_Cepheid LINA: next={next_ms:.2} ms, frozen={frozen_ms:.2} ms, \
         nzn={nzn}, mode0_P_d={:.6}, mode0_eta={:.6e}",
        got.periods_sec[0] / 86_400.0,
        got.growth_rates[0]
    );

    assert_eq!(got.periods_sec.len(), 3);
    assert_eq!(want.periods_sec.len(), 3);
    for m in 0..3 {
        assert_rel_tol(
            &format!("periods_sec[{m}]"),
            got.periods_sec[m],
            want.periods_sec[m],
            E2E_PERIOD_TOL,
        );
        assert_rel_tol(
            &format!("q_days[{m}]"),
            got.q_days[m],
            want.q_days[m],
            E2E_Q_TOL,
        );
        assert_rel_tol(
            &format!("kinetic_energies[{m}]"),
            got.kinetic_energies[m],
            want.kinetic_energies[m],
            E2E_KE_TOL,
        );
        assert_rel_tol(
            &format!("growth_rates[{m}]"),
            got.growth_rates[m],
            want.growth_rates[m],
            E2E_GROWTH_TOL,
        );
        for (label, g, w) in [
            ("growth_rates", got.growth_rates[m], want.growth_rates[m]),
            ("q_days", got.q_days[m], want.q_days[m]),
            (
                "kinetic_energies",
                got.kinetic_energies[m],
                want.kinetic_energies[m],
            ),
        ] {
            let rel = (g - w).abs() / w.abs().max(1.0e-30);
            println!(
                "rsp_Cepheid LINA e2e {label}[{m}]: got={g:.17e}, want={w:.17e}, rel={rel:.3e}"
            );
        }
    }

    let mut state = RspState::from_envelope(&env);
    apply_velocity_kick(&mut state, &got, &params).expect("kick");
    assert_eq!(state.v_center, 0.0);
    assert!(state.have_set_velocities);
    assert!(state.just_set_velocities);
    let f1 = params.fraction_1st_overtone;
    let f2 = params.fraction_2nd_overtone;
    let kick = 1.0e5 * params.kick_vsurf_km_per_sec;
    let want_v0 = kick
        * ((1.0 - f1 - f2) * want.vel_modes[0][nzn]
            + f1 * want.vel_modes[1][nzn]
            + f2 * want.vel_modes[2][nzn]);
    assert_rel("kicked v[0]", state.v[0], want_v0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn lina_on_identical_frozen_state_matches_do_lina() {
    let params = RspParams::cepheid_default();
    let micro = RspMicro::cepheid_default().expect("micro");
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
    let mut frozen_model = build_rsp_envelope_model(controls, job)
        .expect("frozen build_rsp_envelope_model");
    let frozen_chem = RspChemCache::from_controls(
        &frozen_model.chem_id,
        &frozen_model.job,
        &frozen_model.controls,
    )
    .expect("frozen chem");
    let frozen_dc = RspDerivedConsts::from_config(
        &frozen_model.controls.rsp,
        frozen_model.nz,
    );
    let nzn = frozen_model.nz;
    let mut grid = RspEnvGrid::new(nzn);
    grid.m[0] = frozen_model.m_center;
    grid.r[0] = frozen_model.r_center;
    for i in 1..=nzn {
        let k0 = nzn - i;
        grid.m[i] = frozen_model.m[k0];
        grid.dm[i] = frozen_model.dm[k0];
        grid.dm_bar[i] = frozen_model.dm_bar[k0];
        grid.r[i] = frozen_model.r[k0];
        grid.vol[i] = frozen_model.aux.rsp.vol_rsp[k0];
        grid.t[i] = frozen_model.t[k0];
        grid.et[i] = frozen_model.aux.rsp.et_rsp[k0];
        grid.lr[i] = 4.0
            * spyres_const::PI
            * frozen_model.r[k0]
            * frozen_model.r[k0]
            * frozen_model.aux.rsp.fr_rsp[k0];
        grid.lc[i] = frozen_model.aux.rsp.lc_rsp[k0];
    }
    let l_surf = frozen_model.controls.rsp_l * frozen_dc.sunl;
    let want = do_lina(
        &mut frozen_model,
        &frozen_chem,
        &frozen_dc,
        &grid,
        l_surf,
        params.nmodes,
        None,
    )
    .expect("frozen do_lina");

    // Construct an identical `EnvelopeModel` from the frozen model arrays.
    let mut env = build_envelope(&params, &micro).expect("envelope");
    env.nz = nzn;
    env.m_center = frozen_model.m_center;
    env.r_center = frozen_model.r_center;
    env.m = frozen_model.m[..nzn].to_vec();
    env.dm = frozen_model.dm[..nzn].to_vec();
    env.dm_bar = frozen_model.dm_bar[..nzn].to_vec();
    env.r = frozen_model.r[..nzn].to_vec();
    env.vol = frozen_model.aux.rsp.vol_rsp[..nzn].to_vec();
    env.t = frozen_model.t[..nzn].to_vec();
    env.et = frozen_model.aux.rsp.et_rsp[..nzn].to_vec();
    env.lr = (0..nzn)
        .map(|k| {
            4.0 * spyres_const::PI
                * frozen_model.r[k]
                * frozen_model.r[k]
                * frozen_model.aux.rsp.fr_rsp[k]
        })
        .collect();
    env.lc = frozen_model.aux.rsp.lc_rsp[..nzn].to_vec();
    let dc = DerivedConsts::from_params(&params, nzn);
    let got = run_lina(&env, &micro, &params, &dc).expect("next run_lina");

    for m in 0..3 {
        assert_rel(
            &format!("exact periods_sec[{m}]"),
            got.periods_sec[m],
            want.periods_sec[m],
        );
        assert_rel(
            &format!("exact growth_rates[{m}]"),
            got.growth_rates[m],
            want.growth_rates[m],
        );
        assert_rel(
            &format!("exact q_days[{m}]"),
            got.q_days[m],
            want.q_days[m],
        );
        assert_rel(
            &format!("exact kinetic_energies[{m}]"),
            got.kinetic_energies[m],
            want.kinetic_energies[m],
        );
        for i in 1..=nzn {
            assert_rel(
                &format!("exact vel_modes[{m}][{i}]"),
                got.vel_modes[m][i],
                want.vel_modes[m][i],
            );
        }
    }
}
