// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate `spyres-next-rsp` envelope build test with zero `spyres-star`
//! imports, verifying cold and warm build timing and basic physical sanity
//! (`#2407`, M1b).

use std::time::Instant;

use spyres_next_rsp::envelope::{build_envelope, EnvelopeModel};
use spyres_next_rsp::micro::RspMicro;
use spyres_next_rsp::params::RspParams;

fn assert_positive_finite(name: &str, vals: &[f64]) {
    assert_eq!(vals.len(), 150, "{name}: len != 150");
    for (k, &v) in vals.iter().enumerate() {
        assert!(v.is_finite() && v > 0.0, "{name}[{k}] = {v}");
    }
}

fn assert_envelope_sane(env: &EnvelopeModel) {
    assert_eq!(env.nz, 150);
    assert_eq!(env.ibotom, 5);
    assert!(env.mstar.is_finite() && env.mstar > 0.0);
    assert!(env.xmstar.is_finite() && env.xmstar > 0.0);
    assert!(env.m_center.is_finite() && env.m_center > 0.0);
    assert!(env.r_center.is_finite() && env.r_center > 0.0);
    assert!(env.l_center.is_finite() && env.l_center > 0.0);
    // `psurf` is `0.0` when `use_prad_for_psurf` and
    // `use_atm_grey_with_kap_for_psurf` are both false.
    assert!(env.psurf.is_finite() && env.psurf >= 0.0);
    assert!(env.psurf_from_atm.is_finite() && env.psurf_from_atm >= 0.0);

    assert_positive_finite("m", &env.m);
    assert_positive_finite("dm", &env.dm);
    assert_positive_finite("dm_bar", &env.dm_bar);
    assert_positive_finite("r", &env.r);
    assert_positive_finite("rmid", &env.rmid);
    assert_positive_finite("rho", &env.rho);
    assert_positive_finite("vol", &env.vol);
    assert_positive_finite("t", &env.t);
    assert_positive_finite("p", &env.p);
    assert_positive_finite("pgas", &env.pgas);
    assert_positive_finite("prad", &env.prad);
    assert_positive_finite("e", &env.e);
    assert_positive_finite("egas", &env.egas);
    assert_positive_finite("erad", &env.erad);
    assert_positive_finite("l", &env.l);
    assert_positive_finite("op", &env.op);
    assert_positive_finite("cp", &env.cp);
    assert_positive_finite("qq", &env.qq);
    assert_positive_finite("csnd", &env.csnd);
}

#[test]
fn cepheid_envelope_next_only_cold_and_warm() {
    let params = RspParams::cepheid_default();
    let micro = RspMicro::cepheid_default().expect("RspMicro::cepheid_default");

    let t_cold = Instant::now();
    let env_cold = build_envelope(&params, &micro).expect("cold build");
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1.0e3;

    let t_warm = Instant::now();
    let env_warm = build_envelope(&params, &micro).expect("warm build");
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1.0e3;

    eprintln!(
        "rsp_Cepheid next-only envelope: cold={cold_ms:.2} ms, \
         warm={warm_ms:.2} ms, nz={}",
        env_cold.nz
    );

    assert_envelope_sane(&env_cold);
    assert_envelope_sane(&env_warm);

    for k in 0..env_cold.nz {
        assert_eq!(env_cold.r[k].to_bits(), env_warm.r[k].to_bits());
        assert_eq!(env_cold.t[k].to_bits(), env_warm.t[k].to_bits());
        assert_eq!(env_cold.rho[k].to_bits(), env_warm.rho[k].to_bits());
        assert_eq!(env_cold.p[k].to_bits(), env_warm.p[k].to_bits());
    }
}
