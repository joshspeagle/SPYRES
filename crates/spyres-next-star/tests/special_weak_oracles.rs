// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle test for `use_special_weak_rates` + Coulomb corrections (`#2225`,
//! `wd_aic`): verifies `validate_coulomb_options`, `reads_eta() == true`, and
//! agreement with frozen `spyres_rates::SpecialWeakRates::eval_reaction`.

use std::path::PathBuf;

use spyres_const::QCONV;
use spyres_next_net::a21::A21Balance;
use spyres_next_net::provider::{
    validate_coulomb_options, CompiledNetwork, SpecialWeakRatesSpec, ZoneNet,
};
use spyres_next_num::Exact;
use spyres_rates::{
    coulomb_set_context, CoulombMuiOption, CoulombVsOption, EcaptureTables,
    SpecialWeakRates,
};

const AIC_PAIRS: [(&str, &str); 8] = [
    ("ne20", "f20"),
    ("f20", "ne20"),
    ("f20", "o20"),
    ("o20", "f20"),
    ("mg24", "na24"),
    ("na24", "mg24"),
    ("na24", "ne24"),
    ("ne24", "na24"),
];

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

    // Check two compositions at WD AIC core conditions
    // (log T = 8.6, log rho = 9.7, eta = 35):
    //   1. Initial (no f20/o20/na24/ne24): only ne20->f20 and mg24->na24 active.
    //   2. Populated (all 7 A=16,20,24 species nonzero): all 8 AIC reactions.
    let (log_t, log_rho) = (8.6_f64, 9.7_f64);
    let ln_t = log_t * spyres_math::log(10.0_f64);
    let ln_rho = log_rho * spyres_math::log(10.0_f64);
    let (temp, rho) = (spyres_math::exp(ln_t), spyres_math::exp(ln_rho));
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

    let idx = |name: &str| {
        with_sw
            .species()
            .iter()
            .position(|s| s.name == name)
            .unwrap_or_else(|| panic!("missing species {name}"))
    };
    let f20_idx = idx("f20");

    let comp1: [(&str, f64); 3] =
        [("o16", 0.50), ("ne20", 0.45), ("mg24", 0.05)];
    let comp2: [(&str, f64); 7] = [
        ("o16", 0.40),
        ("ne20", 0.35),
        ("f20", 0.05),
        ("o20", 0.05),
        ("mg24", 0.05),
        ("na24", 0.05),
        ("ne24", 0.05),
    ];

    for (label, fracs, expect_all_8) in [
        ("initial_comp", comp1.as_slice(), false),
        ("populated_comp", comp2.as_slice(), true),
    ] {
        let mut x = vec![0.0; with_sw.species().len()];
        let mut y = vec![0.0; with_sw.species().len()];
        let (mut inv_a_sum, mut z_a_sum, mut z2_a_sum) = (0.0, 0.0, 0.0);
        for &(name, xi) in fracs {
            let i = idx(name);
            let sp = &with_sw.species()[i];
            x[i] = xi;
            y[i] = xi / sp.a;
            inv_a_sum += y[i];
            z_a_sum += y[i] * sp.z;
            z2_a_sum += y[i] * sp.z * sp.z;
        }
        let abar = 1.0 / inv_a_sum;
        let zbar = z_a_sum * abar;
        let z2bar = z2_a_sum * abar;

        let cc =
            coulomb_set_context(temp, rho, log_t, log_rho, zbar, abar, z2bar);
        let eval_pair = |lhs: &str, rhs: &str| {
            sw.eval_reaction(&cc, lhs, rhs, temp * 1e-9, eta[0], eta[2], eta[1])
                .unwrap_or_else(|e| panic!("{label}: eval {lhs}->{rhs}: {e}"))
                .unwrap_or_else(|| {
                    panic!("{label}: {lhs}->{rhs} did not trigger")
                })
        };

        let mut want_eps_neu = 0.0;
        for &(lhs, rhs) in &AIC_PAIRS {
            let y_parent = y[idx(lhs)];
            if !expect_all_8 && y_parent == 0.0 {
                continue;
            }
            let ev = eval_pair(lhs, rhs);
            want_eps_neu += ev.qneu * ev.lambda * y_parent;
        }
        // `net.rs:947,968`: `eps_neu_total = QCONV * sum(Y_parent * lambda * qneu)`.
        want_eps_neu *= QCONV;

        let ev_ne20_f20 = eval_pair("ne20", "f20");
        assert!(
            ev_ne20_f20.lambda > 0.0,
            "{label}: expected positive ne20->f20 rate: {ev_ne20_f20:?}"
        );
        let want_dydt_f20 = if expect_all_8 {
            let ev_o20_f20 = eval_pair("o20", "f20");
            let ev_f20_ne20 = eval_pair("f20", "ne20");
            let ev_f20_o20 = eval_pair("f20", "o20");
            ev_ne20_f20.lambda * y[idx("ne20")]
                + ev_o20_f20.lambda * y[idx("o20")]
                - (ev_f20_ne20.lambda + ev_f20_o20.lambda) * y[f20_idx]
        } else {
            ev_ne20_f20.lambda * y[idx("ne20")]
        };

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

        let rel_err = |got: f64, want: f64| -> f64 {
            (got - want).abs() / want.abs().max(f64::MIN_POSITIVE)
        };
        let err_f20 = rel_err(out_on.dydt[f20_idx], want_dydt_f20);
        assert!(
            err_f20 <= 1e-12,
            "{label}: dY(f20)/dt mismatch: got={} want={} rel_err={err_f20:e} (off={})",
            out_on.dydt[f20_idx],
            want_dydt_f20,
            out_off.dydt[f20_idx]
        );
        let err_neu = rel_err(out_on.eps_neu_total, want_eps_neu);
        assert!(
            err_neu <= 1e-12,
            "{label}: eps_neu_total mismatch: got={} want={} rel_err={err_neu:e} (off={})",
            out_on.eps_neu_total,
            want_eps_neu,
            out_off.eps_neu_total
        );
        assert!(
            (out_on.dydt[f20_idx] - out_off.dydt[f20_idx]).abs() > 0.0,
            "{label}: special weak rates must alter dY(f20)/dt"
        );
        assert!(
            (out_on.eps_nuc - out_off.eps_nuc).abs() > 0.0,
            "{label}: special weak rates must alter eps_nuc"
        );
    }
}
