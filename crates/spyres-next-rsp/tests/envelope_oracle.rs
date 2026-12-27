// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle test comparing `spyres-next-rsp` `build_envelope` against frozen
//! `spyres-star::rsp::build::build_rsp_envelope_model` for `rsp_Cepheid`
//! (`#2407`, M1b).

use std::time::Instant;

use spyres_next_rsp::envelope::build_envelope;
use spyres_next_rsp::micro::RspMicro;
use spyres_next_rsp::params::RspParams;
use spyres_star::rsp::build::build_rsp_envelope_model;
use spyres_star::{StarControls, StarJobControls};

const REL_TOL: f64 = 1.0e-10;

fn assert_rel(name: &str, got: f64, want: f64) {
    let denom = want.abs().max(1.0e-30);
    let rel = (got - want).abs() / denom;
    assert!(
        rel <= REL_TOL,
        "{name}: got={got:.17e}, want={want:.17e}, rel={rel:.3e} > {REL_TOL:.1e}"
    );
}

#[test]
fn cepheid_envelope_matches_frozen_build_rsp_envelope_model() {
    let params = RspParams::cepheid_default();
    let micro = RspMicro::cepheid_default().expect("RspMicro::cepheid_default");

    let t0 = Instant::now();
    let env = build_envelope(&params, &micro).expect("next build_envelope");
    let next_ms = t0.elapsed().as_secs_f64() * 1.0e3;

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
        initial_zfracs: 6,
        ..StarJobControls::default()
    };
    let t1 = Instant::now();
    let frozen = build_rsp_envelope_model(controls, job)
        .expect("frozen build_rsp_envelope_model");
    let frozen_ms = t1.elapsed().as_secs_f64() * 1.0e3;

    eprintln!(
        "rsp_Cepheid envelope build: next={next_ms:.2} ms, \
         frozen={frozen_ms:.2} ms, nz={}",
        env.nz
    );

    assert_eq!(env.nz, frozen.nz);
    assert_eq!(env.nz, 150);
    assert_eq!(env.ibotom, 5);
    assert_rel("mstar", env.mstar, frozen.mstar);
    assert_rel("xmstar", env.xmstar, frozen.xmstar);
    assert_rel("m_center", env.m_center, frozen.m_center);
    assert_rel("r_center", env.r_center, frozen.r_center);
    assert_rel("l_center", env.l_center, frozen.l_center);
    assert_rel("psurf_from_atm", env.psurf, frozen.aux.rsp.psurf_from_atm);

    for k in 0..env.nz {
        let tag = format!("k={k}");
        assert_rel(&format!("m {tag}"), env.m[k], frozen.m[k]);
        assert_rel(&format!("dm {tag}"), env.dm[k], frozen.dm[k]);
        assert_rel(&format!("dm_bar {tag}"), env.dm_bar[k], frozen.dm_bar[k]);
        assert_rel(&format!("r {tag}"), env.r[k], frozen.r[k]);
        assert_rel(&format!("rmid {tag}"), env.rmid[k], frozen.rmid[k]);
        assert_rel(&format!("rho {tag}"), env.rho[k], frozen.rho[k]);
        assert_rel(
            &format!("vol {tag}"),
            env.vol[k],
            frozen.aux.rsp.vol_rsp[k],
        );
        assert_rel(&format!("t {tag}"), env.t[k], frozen.t[k]);
        assert_rel(&format!("p {tag}"), env.p[k], frozen.peos[k]);
        assert_rel(&format!("pgas {tag}"), env.pgas[k], frozen.pgas[k]);
        assert_rel(&format!("prad {tag}"), env.prad[k], frozen.prad[k]);
        assert_rel(
            &format!("e {tag}"),
            env.e[k],
            frozen.aux.rsp.egas_rsp[k] + frozen.aux.rsp.erad_rsp[k],
        );
        assert_rel(
            &format!("egas {tag}"),
            env.egas[k],
            frozen.aux.rsp.egas_rsp[k],
        );
        assert_rel(
            &format!("erad {tag}"),
            env.erad[k],
            frozen.aux.rsp.erad_rsp[k],
        );
        assert_rel(&format!("et {tag}"), env.et[k], frozen.aux.rsp.et_rsp[k]);
        // Post-`init_hyd` `lc`/`lt`/`lum` parity (`hyd_flux.rs:208-220` and
        // `grid.rs:566-569`) is deferred to M2 (`hyd.rs`). Here verify that
        // `env.l` stays finite and strictly positive across all shells while
        // `fr` and all 18 geometric/thermodynamic arrays match frozen to
        // `<= 1e-10` relative.
        assert!(
            env.l[k].is_finite() && env.l[k] > 0.0,
            "l {tag}: expected finite positive, got {}",
            env.l[k]
        );
        assert_rel(&format!("fr {tag}"), env.fr[k], frozen.aux.rsp.fr_rsp[k]);
        assert_rel(&format!("op {tag}"), env.op[k], frozen.opacity[k]);
        assert_rel(&format!("qq {tag}"), env.qq[k], frozen.aux.rsp.qq_rsp[k]);
        assert_rel(&format!("csnd {tag}"), env.csnd[k], frozen.csound[k]);
    }
}
