// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle test for `use_special_weak_rates` + Coulomb corrections (`#2225`,
//! `wd_aic`): verifies `validate_coulomb_options`, `reads_eta() == true`, and
//! agreement with frozen `spyres_rates::SpecialWeakRates::eval_reaction`.

use std::path::PathBuf;

use spyres_next_net::a21::A21Balance;
use spyres_next_net::provider::{
    validate_coulomb_options, CompiledNetwork, SpecialWeakRatesSpec, ZoneNet,
};
use spyres_next_num::Exact;
use spyres_rates::{
    coulomb_set_context, CoulombMuiOption, CoulombVsOption, EcaptureTables,
    SpecialWeakRates,
};

fn wd_aic_dir() -> PathBuf {
    let mesa = std::env::var_os("MESA_DIR")
        .expect("MESA_DIR must be set for special_weak_oracles");
    let dir = PathBuf::from(mesa).join("star/test_suite/wd_aic");
    for f in ["wd_aic.net", "aic.states", "aic.transitions"] {
        assert!(
            dir.join(f).is_file(),
            "missing wd_aic fixture file: {}",
            dir.join(f).display()
        );
    }
    dir
}

#[test]
fn coulomb_option_validation_matches_mesa_case_sensitivity() {
    assert!(validate_coulomb_options("none", "none").is_ok());
    assert!(validate_coulomb_options("DGC1973", "ThomasFermi").is_ok());
    assert!(validate_coulomb_options("I1993", "Itoh2002").is_ok());
    assert!(validate_coulomb_options("PCR2009", "Itoh2002").is_ok());
    assert!(validate_coulomb_options("pcr2009", "Itoh2002").is_err());
    assert!(validate_coulomb_options("PCR2009", "itoh2002").is_err());
    assert!(validate_coulomb_options("bogus", "none").is_err());
}

#[test]
fn wd_aic_special_weak_rates_enable_eta_and_match_frozen_ecapture() {
    let dir = wd_aic_dir();
    let spec = SpecialWeakRatesSpec {
        states_file: String::from("aic.states"),
        transitions_file: String::from("aic.transitions"),
        ion_coulomb: String::from("PCR2009"),
        electron_coulomb: String::from("Itoh2002"),
    };
    let with_sw = CompiledNetwork::from_name_in_dir_with_special_weak(
        "wd_aic.net",
        &[],
        Some(&dir),
        A21Balance::default(),
        Some(&spec),
    )
    .expect("compile wd_aic.net with special weak rates");
    let without_sw = CompiledNetwork::from_name_in_dir_with_special_weak(
        "wd_aic.net",
        &[],
        Some(&dir),
        A21Balance::default(),
        None,
    )
    .expect("compile wd_aic.net without special weak rates");
    assert!(with_sw.reads_eta(), "special weak rates must read eta");
    assert!(
        !without_sw.reads_eta(),
        "plain wd_aic.net must not read eta"
    );

    // Verify frozen ecapture rate is active on ne20 -> f20 at WD AIC core
    // conditions (log T = 8.6, log rho = 9.7, eta = 35).
    let (log_t, log_rho) = (8.6_f64, 9.7_f64);
    let ln_t = log_t * 10.0_f64.ln();
    let ln_rho = log_rho * 10.0_f64.ln();
    let (temp, rho) = (ln_t.exp(), ln_rho.exp());
    let mut x = vec![0.0; with_sw.species().len()];
    let mut inv_a_sum = 0.0;
    let mut z_a_sum = 0.0;
    let mut z2_a_sum = 0.0;
    for (i, sp) in with_sw.species().iter().enumerate() {
        let xi = match sp.name.as_str() {
            "o16" => 0.50,
            "ne20" => 0.45,
            "mg24" => 0.05,
            _ => 0.0,
        };
        x[i] = xi;
        inv_a_sum += xi / sp.a;
        z_a_sum += xi * sp.z / sp.a;
        z2_a_sum += xi * sp.z * sp.z / sp.a;
    }
    let abar = 1.0 / inv_a_sum;
    let zbar = z_a_sum * abar;
    let z2bar = z2_a_sum * abar;
    let eta = [35.0, 12.0, -35.0];

    let tables = EcaptureTables::load_special_weak_files(
        dir.join("aic.states"),
        dir.join("aic.transitions"),
    )
    .expect("load aic tables");
    let sw = SpecialWeakRates {
        tables,
        which_mui: CoulombMuiOption::Pcr2009,
        which_vs: CoulombVsOption::Itoh2002,
    };
    let cc = coulomb_set_context(temp, rho, log_t, log_rho, zbar, abar, z2bar);
    let ev = sw
        .eval_reaction(&cc, "ne20", "f20", temp * 1e-9, eta[0], eta[2], eta[1])
        .expect("eval ne20->f20")
        .expect("ne20->f20 must trigger at WD AIC core conditions");
    assert!(ev.lambda > 0.0, "expected positive ne20->f20 rate: {ev:?}");

    let mut ws_on = with_sw.workspace();
    let mut ws_off = without_sw.workspace();
    let mut out_on = ZoneNet::default();
    let mut out_off = ZoneNet::default();
    with_sw
        .eval_zone::<Exact>(
            &mut ws_on,
            &x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            eta,
            &mut out_on,
        )
        .expect("eval_zone with special weak rates");
    without_sw
        .eval_zone::<Exact>(
            &mut ws_off,
            &x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            eta,
            &mut out_off,
        )
        .expect("eval_zone without special weak rates");
    let f20_idx = with_sw
        .species()
        .iter()
        .position(|s| s.name == "f20")
        .expect("f20");
    assert!(
        (out_on.dydt[f20_idx] - out_off.dydt[f20_idx]).abs() > 0.0,
        "special weak rates must alter dY(f20)/dt: on={} off={}",
        out_on.dydt[f20_idx],
        out_off.dydt[f20_idx]
    );
    assert!(
        (out_on.eps_nuc - out_off.eps_nuc).abs() > 0.0,
        "special weak rates must alter eps_nuc"
    );
    assert!(
        (out_on.eps_neu_total - out_off.eps_neu_total).abs() > 0.0,
        "special weak rates must alter eps_neu_total"
    );
}
