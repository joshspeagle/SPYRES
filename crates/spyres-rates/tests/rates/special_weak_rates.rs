// SPDX-License-Identifier: GPL-3.0-or-later
//! Special weak rates (`use_special_weak_rates`): the `star_job` Coulomb option
//! strings (`rates/public/rates_lib.f90:930-971`), the `eval_psi.f90` stop
//! conditions (`#884`), the degeneracy gate and dictionary lookup of
//! `rates/private/eval_ecapture.f90`, and one rate against MESA 26.4.1
//! `rates/test` output.

#![allow(clippy::unreadable_literal)]

use spyres_chem::NuclideCatalog;
use spyres_eos::{eos_dt_get, EosConfig, HelmTable, I_ETA};
use spyres_math::{exp10, with_numerics_mode, NumericsMode};
use spyres_rates::{
    coulomb_set_context, CoulombMuiOption, CoulombVsOption, EcaptureTables,
    RatesError, SpecialWeakRates,
};

fn special(
    tables: EcaptureTables,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
) -> SpecialWeakRates {
    SpecialWeakRates {
        tables,
        which_mui,
        which_vs,
    }
}

#[test]
fn star_job_coulomb_strings_map_to_upstream_options() {
    for (s, want) in [
        ("none", CoulombMuiOption::None),
        ("DGC1973", CoulombMuiOption::Dcw1973),
        ("I1993", CoulombMuiOption::Slr1982),
        ("PCR2009", CoulombMuiOption::Pcr2009),
        // Fortran `trim` drops trailing blanks only.
        ("PCR2009   ", CoulombMuiOption::Pcr2009),
    ] {
        assert_eq!(CoulombMuiOption::from_star_job_option(s).unwrap(), want);
    }
    for (s, want) in [
        ("none", CoulombVsOption::None),
        ("ThomasFermi", CoulombVsOption::Throwe1983),
        ("Itoh2002", CoulombVsOption::Itoh2002),
    ] {
        assert_eq!(CoulombVsOption::from_star_job_option(s).unwrap(), want);
    }
}

#[test]
fn star_job_coulomb_strings_outside_upstream_select_case_are_errors() {
    // `get_mui_value` / `get_vs_value` match exact, case-sensitive strings and
    // call `mesa_error` otherwise.
    for s in [
        "pcr2009", "Pcr2009", "DCW1973", "SLR1982", "3", "", " PCR2009",
    ] {
        assert!(
            matches!(
                CoulombMuiOption::from_star_job_option(s),
                Err(RatesError::InvalidOption(_))
            ),
            "ion_coulomb_corrections '{s}' must be rejected"
        );
    }
    for s in ["itoh2002", "Throwe1983", "thomasfermi", "2", ""] {
        assert!(
            matches!(
                CoulombVsOption::from_star_job_option(s),
                Err(RatesError::InvalidOption(_))
            ),
            "electron_coulomb_corrections '{s}' must be rejected"
        );
    }
}

/// A capture `na24 -> ne24` whose initial level lies 20 `MeV` up, so that
/// `zeta = (Qx - Ef + Ei)/kT > -beta`.
fn stop_condition_tables() -> EcaptureTables {
    EcaptureTables::from_str_pair(
        "na24 1\n20.0 4\nne24 1\n0.0 0\n",
        "na24 ne24 1\n1 1 4.0\n",
    )
    .expect("capture tables")
}

#[test]
fn ecapture_stop_condition_zeta_above_minus_beta_is_an_error_884() {
    let sw = special(
        stop_condition_tables(),
        CoulombMuiOption::None,
        CoulombVsOption::None,
    );
    with_numerics_mode(NumericsMode::Strict, || {
        let cc = coulomb_set_context(1.0e9, 1.0e10, 9.0, 10.0, 11.0, 24.0, 0.0);
        // eta_k = 50 at T9 = 1 passes the `eta < 2*beta` gate (beta ~ 5.9).
        let err = sw
            .eval_reaction(&cc, "na24", "ne24", 1.0, 50.0, 0.0, 0.0)
            .expect_err("eval_psi.f90:68 stop must be an error");
        let msg = err.to_string();
        assert!(msg.contains("zeta > -beta"), "{msg}");
        assert!(msg.contains("eval_psi.f90:68"), "{msg}");
    });
}

#[test]
fn ecapture_stop_condition_zeta_below_beta_is_an_error_884() {
    // A decay `ne24 -> na24` into a final level 20 `MeV` up: `zeta < beta`.
    let tables = EcaptureTables::from_str_pair(
        "ne24 1\n0.0 0\nna24 1\n20.0 4\n",
        "ne24 na24 1\n1 1 4.0\n",
    )
    .expect("decay tables");
    let sw = special(tables, CoulombMuiOption::None, CoulombVsOption::None);
    with_numerics_mode(NumericsMode::Strict, || {
        let cc = coulomb_set_context(1.0e9, 1.0e10, 9.0, 10.0, 11.0, 24.0, 0.0);
        let err = sw
            .eval_reaction(&cc, "ne24", "na24", 1.0, 50.0, 0.0, 0.0)
            .expect_err("eval_psi.f90:114 stop must be an error");
        let msg = err.to_string();
        assert!(msg.contains("zeta < beta"), "{msg}");
        assert!(msg.contains("eval_psi.f90:114"), "{msg}");
    });
}

#[test]
fn ecapture_leaves_weaklib_values_when_not_degenerate_or_not_listed() {
    let sw = special(
        stop_condition_tables(),
        CoulombMuiOption::None,
        CoulombVsOption::None,
    );
    with_numerics_mode(NumericsMode::Strict, || {
        let cc = coulomb_set_context(1.0e9, 1.0e10, 9.0, 10.0, 11.0, 24.0, 0.0);
        // `if (eta < 2*beta) return` (`eval_ecapture.f90:114`): eta_k = 0
        // gives eta = beta < 2*beta, so even the stop-condition pair is
        // never evaluated.
        assert!(sw
            .eval_reaction(&cc, "na24", "ne24", 1.0, 0.0, 0.0, 0.0)
            .expect("gate returns before the pair")
            .is_none());
        // A pair outside the transitions dictionary keeps its weaklib values
        // (`eval_ecapture.f90:135-140`).
        assert!(sw
            .eval_reaction(&cc, "mg24", "na24", 1.0, 50.0, 0.0, 0.0)
            .expect("unlisted pair")
            .is_none());
    });
}

#[test]
fn ecapture_pair_without_states_entry_is_an_error() {
    // Upstream stops with `ERROR: ecapture_states_number_dict (rhs states)`
    // (`eval_ecapture.f90:199`).
    let tables = EcaptureTables::from_str_pair(
        "na24 1\n0.0 4\n",
        "na24 ne24 1\n1 1 4.0\n",
    )
    .expect("tables");
    let sw = special(tables, CoulombMuiOption::None, CoulombVsOption::None);
    with_numerics_mode(NumericsMode::Strict, || {
        let cc = coulomb_set_context(1.0e9, 1.0e10, 9.0, 10.0, 11.0, 24.0, 0.0);
        let err = sw
            .eval_reaction(&cc, "na24", "ne24", 1.0, 50.0, 0.0, 0.0)
            .expect_err("missing rhs states must be an error");
        assert!(err.to_string().contains("rhs states"), "{err}");
    });
}

#[test]
fn special_weak_files_missing_or_with_unknown_nuclide_are_errors() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_special_weak_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let states = dir.join("x.states");
    let trans = dir.join("x.transitions");
    std::fs::write(&states, "zz99 1\n0.0 0\n").expect("write states");
    std::fs::write(&trans, "! no transitions\n").expect("write transitions");
    let err = EcaptureTables::load_special_weak_files(&states, &trans)
        .expect_err("unknown nuclide must be an error");
    assert!(err.to_string().contains("unknown nuclide zz99"), "{err}");
    let err = EcaptureTables::load_special_weak_files(
        dir.join("missing.states"),
        &trans,
    )
    .expect_err("missing file must be an error");
    assert!(err.to_string().contains("missing.states"), "{err}");
    std::fs::remove_file(&states).ok();
    std::fs::remove_file(&trans).ok();
    std::fs::remove_dir(&dir).ok();
}

/// MESA 26.4.1 `rates/test` `do_test_special_weak(.true.)`
/// (`rates/test/src/test_ecapture.f90:132-245`): `mg24 -> na24` and
/// `na24 -> mg24` at `logT = 8.3`, `logRho = 9.8`, `X(ne20) = X(mg24) = 0.5`,
/// `PCR2009 + Itoh2002`, with `coulomb_set_context(cc, T, Rho, ...)` and
/// `eta` from `eosDT_get`. Expected bits are records 356 and 357 of the
/// upstream module-hex bundle (`rates/exact_tested_values.tsv`,
/// `test_ecapture.f90:244`), the same values `ecapture_hex_test.rs` checks
/// through the standalone wrapper.
#[test]
fn special_weak_rates_match_mesa_26_4_1_rates_test_output() {
    with_numerics_mode(NumericsMode::Strict, || {
        let ya = [0.5_f64 / 20.0_f64, 0.5_f64 / 24.0_f64];
        let abar = 1.0_f64 / (ya[0] + ya[1]);
        let zbar = abar * (ya[0] * 10.0_f64 + ya[1] * 12.0_f64);
        let cat = NuclideCatalog::builtin();
        let chem_id = [
            cat.get_nuclide_index("ne20").expect("ne20"),
            cat.get_nuclide_index("mg24").expect("mg24"),
        ];
        let temp = exp10(8.3_f64);
        let rho = exp10(9.8_f64);
        let eos = eos_dt_get(
            HelmTable::builtin().expect("HelmTable"),
            rho,
            temp,
            &chem_id,
            &[0.5_f64, 0.5_f64],
            &EosConfig::default(),
        )
        .expect("eos_dt_get");
        let eta = eos.res[I_ETA];
        let t9 = temp * 1.0e-9;
        let z_sq_bar = abar * (ya[0] * 100.0_f64 + ya[1] * 144.0_f64);
        let cc = coulomb_set_context(
            temp, rho, 8.3_f64, 9.8_f64, zbar, abar, z_sq_bar,
        );
        // `aic.states` / `aic.transitions` list the same `mg24` / `na24`
        // levels and transitions as upstream `rates/test/test_special.*`.
        let sw = special(
            EcaptureTables::builtin().clone(),
            CoulombMuiOption::Pcr2009,
            CoulombVsOption::Itoh2002,
        );
        for (lhs, rhs, bits) in [
            ("mg24", "na24", 0x3f6f_8b9e_799a_4357_u64),
            ("na24", "mg24", 0x37c7_7e4b_4a85_3729_u64),
        ] {
            let ev = sw
                .eval_reaction(&cc, lhs, rhs, t9, eta, 0.0, 0.0)
                .expect("special weak rate")
                .expect("degenerate and listed");
            assert_eq!(
                ev.lambda.to_bits(),
                bits,
                "{lhs} -> {rhs}: got {:.17e}, MESA {:.17e}",
                ev.lambda,
                f64::from_bits(bits)
            );
        }
    });
}

#[test]
fn ecapture_with_unset_coulomb_info_errors_only_when_a_coulomb_option_reads_it()
{
    // `eval1_weak_rate` never fills its `Coulomb_Info`
    // (`net/private/net_derivs.f90:1597-1647`); `do_mui_coulomb` and
    // `do_Vs_coulomb` read it only for an option other than `None`
    // (`rates/private/eval_coulomb.f90:51-61`), at
    // `eval_ecapture.f90:242-249`, before the phase-space integrals.
    let read = special(
        stop_condition_tables(),
        CoulombMuiOption::Pcr2009,
        CoulombVsOption::Itoh2002,
    );
    let no_read = special(
        stop_condition_tables(),
        CoulombMuiOption::None,
        CoulombVsOption::None,
    );
    with_numerics_mode(NumericsMode::Strict, || {
        let err = read
            .eval_reaction_unset_coulomb("na24", "ne24", 1.0, 50.0, 0.0, 0.0)
            .expect_err("reading the unset Coulomb_Info must be an error");
        assert!(err.to_string().contains("Coulomb_Info"), "{err}");
        // Below the `eta < 2*beta` gate (`eval_ecapture.f90:114`) nothing is
        // read and the weaklib value stands.
        let below = read
            .eval_reaction_unset_coulomb("na24", "ne24", 1.0, 0.0, 0.0, 0.0)
            .expect("below the gate");
        assert!(below.is_none());
        // With both options `None` the context is never read, so evaluation
        // proceeds to the phase-space integrals (here their `#884` stop).
        let err = no_read
            .eval_reaction_unset_coulomb("na24", "ne24", 1.0, 50.0, 0.0, 0.0)
            .expect_err("eval_psi.f90:68 stop");
        assert!(err.to_string().contains("eval_psi.f90:68"), "{err}");
    });
}
