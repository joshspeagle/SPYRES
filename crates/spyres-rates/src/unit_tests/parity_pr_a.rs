// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted regression tests for PR-A `spyres-rates` parity fixes
//! (`#738`, `#739`, `#741`, `#744.1-3`, `#745.2`, `#772`, `#1169.2-3`).

use std::fmt::Write as _;

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_chem::NuclideCatalog;
use spyres_math::{with_numerics_mode, NumericsMode};

use crate::coulomb::{
    coulomb_set_context, do_mui_coulomb, do_vs_coulomb, eval_mui_coulomb,
    eval_mui_coulomb_with_derivs, eval_vs_coulomb, eval_vs_coulomb_with_derivs,
    pcr2009_fie, pcr2009_fii,
};
use crate::loader::{EcaptureTables, RatesCatalog, SuzukiTable, WeakTable};
use crate::ratelib::eval_analytic_rate;
use crate::raw_rates::eval_reaction_raw;
use crate::screen::{screen5_init_az_info, screen_extended, screen_pair};
use crate::screen_chugunov::screen_chugunov;
use crate::tfactors::{
    compute_rev_ratio_coeff1, eval_reaclib_inverse_ratio,
    eval_reaclib_inverse_term, eval_reaclib_terms_with_mode, TFactors,
};
use crate::types::{
    CoulombMuiOption, CoulombVsOption, RatesError, ReaclibTerm, ReactionInfo,
    ScreenEval, ScreeningMode, DEFAULT_REACLIB_MIN_T9,
};
use crate::weak::{
    eval_weak_reaction_pair, eval_weak_reaction_with_tables,
    try_bilinear_interp_2d, try_eval_suzuki_one,
    try_eval_weak_reaction_with_table, try_eval_weaklib_one,
};

#[test]
fn test_738_load_ecapture_comment_rule_limits_and_eager_lookup() {
    // `load_ecapture.f90:92,241`: `!` or blank lines skipped only before headers;
    // data rows are read raw and a failed read truncates the block (`:128,287`).
    // Here `!` truncates `na24` to 1 state, then `1.0 2.0` fails header integer
    // parse and stops the loop (`ierr = 0; exit` at `:104-106`), leaving `ne24` unread.
    let trunc_states = EcaptureTables::from_str_pair(
        "! file comment\n\nna24 2\n0.0 4.0\n! comment inside data block\n1.0 2.0\nne24 1\n0.0 0.0\n",
        "na24 ne24 2\n1 1 4.0\n! comment inside transitions block\n1 1 5.0\n",
    )
    .expect("non-integer header count after truncated block exits cleanly");
    assert_eq!(trunc_states.lookup_states("na24").unwrap().len(), 1);
    assert!(trunc_states.lookup_states("ne24").is_none());
    assert_eq!(
        trunc_states
            .lookup_transitions("na24", "ne24")
            .unwrap()
            .len(),
        1
    );

    // If the unskipped line after a truncated block has an integer second token (`1.0 2`),
    // it fails eager nuclide lookup as a malformed header (`unknown nuclide 1.0`).
    let bad_hdr_after_trunc = EcaptureTables::from_str_pair(
        "na24 2\n0.0 4.0\n! comment inside data block\n1.0 2\n",
        "na24 na24 1\n1 1 4.0\n",
    );
    assert!(bad_hdr_after_trunc.is_err());

    let truncated_clean = EcaptureTables::from_str_pair(
        "! leading comment\n\nna24 2\n0.0 4.0\n! inline data comment truncates na24 to 1 state\nne24 1\n0.0 0.0\n",
        "! leading comment\nna24 ne24 2\n1 1 4.0\n! inline comment truncates transitions to 1\n",
    )
    .expect("comment inside data block must truncate rather than skip");
    assert_eq!(truncated_clean.lookup_states("na24").unwrap().len(), 1);
    assert_eq!(truncated_clean.lookup_states("ne24").unwrap().len(), 1);
    assert_eq!(
        truncated_clean
            .lookup_transitions("na24", "ne24")
            .unwrap()
            .len(),
        1
    );

    let trunc_bad_hdr = EcaptureTables::from_str_pair(
        "na24 1\n0.0 4.0\nne24 bad_count\n",
        "na24 na24 1\n1 1 4.0\n",
    )
    .expect("bad count on later header truncates cleanly like upstream exit");
    assert!(trunc_bad_hdr.lookup_states("na24").is_some());
    assert!(trunc_bad_hdr.lookup_states("ne24").is_none());

    // Header containing `!` is skipped cleanly before reading header (`0.0` then fails unknown nuclide).
    let err = EcaptureTables::from_str_pair(
        "na24 1 ! ignored comment line\n0.0 4\nne24 1\n0.0 0\n",
        "na24 ne24 1\n1 1 4.0\n",
    )
    .expect_err("header line containing ! must be skipped");
    assert!(
        matches!(err, RatesError::InvalidTableData(_)),
        "unexpected error: {err}"
    );

    // Eager unknown-nuclide check applies to `from_str_pair`, rejecting `al-6`/`al*6` and unknown `zz99`.
    for bad_iso in ["zz99", "al-6", "al*6"] {
        let err = EcaptureTables::from_str_pair(
            &format!("{bad_iso} 1\n0.0 0\nne24 1\n0.0 0\n"),
            "ne24 ne24 1\n1 1 4.0\n",
        )
        .expect_err("unknown nuclide in states must error eagerly");
        assert!(err.to_string().contains("unknown nuclide"), "{err}");

        let err_tr = EcaptureTables::from_str_pair(
            "na24 1\n0.0 4\n",
            &format!("na24 {bad_iso} 1\n1 1 4.0\n"),
        )
        .expect_err("unknown nuclide in transitions must error eagerly");
        assert!(err_tr.to_string().contains("unknown nuclide"), "{err_tr}");
    }

    // State count > max_num_ecapture_states (25) must error.
    let mut too_many_states = String::from("na24 26\n");
    for _ in 0..26 {
        too_many_states.push_str("0.0 0.0\n");
    }
    let err_st = EcaptureTables::from_str_pair(
        &too_many_states,
        "na24 na24 1\n1 1 4.0\n",
    )
    .expect_err(">25 states must fail");
    assert!(err_st.to_string().contains("too many states"), "{err_st}");

    // 25 nuclei hits `num_ecapture_nuclei == max_num_ecapture_nuclei (25)`.
    let nuclides = NuclideCatalog::builtin_ref();
    let mut names_25 = Vec::new();
    for id in 1..=nuclides.len() {
        if let Some(n) = nuclides.get_by_id(id) {
            names_25.push(n.name.clone());
            if names_25.len() == 25 {
                break;
            }
        }
    }
    assert_eq!(names_25.len(), 25);
    let mut states_24 = String::new();
    for nm in &names_25[..24] {
        let _ = writeln!(states_24, "{nm} 1\n0.0 0.0");
    }
    let tr_valid = format!("{} {} 1\n1 1 4.0\n", names_25[0], names_25[1]);
    assert!(EcaptureTables::from_str_pair(&states_24, &tr_valid).is_ok());
    let mut states_25 = states_24;
    let _ = writeln!(states_25, "{} 1\n0.0 0.0", names_25[24]);
    let err_nuc = EcaptureTables::from_str_pair(&states_25, &tr_valid)
        .expect_err("25 nuclei must hit max_num_ecapture_nuclei=25");
    assert!(err_nuc.to_string().contains("too many nuclei"), "{err_nuc}");

    // 25 reactions hits `num_ecapture_reactions == max_num_ecapture_reactions (25)`.
    let mut trans_25 = String::new();
    for a in 0..5 {
        for b in 0..5 {
            let _ = writeln!(
                trans_25,
                "{} {} 1\n1 1 4.0",
                names_25[a],
                names_25[b + 5]
            );
        }
    }
    let mut states_10 = String::new();
    for nm in &names_25[..10] {
        let _ = writeln!(states_10, "{nm} 1\n0.0 0.0");
    }
    let err_rxn = EcaptureTables::from_str_pair(&states_10, &trans_25)
        .expect_err("25 reactions must hit max_num_ecapture_reactions=25");
    assert!(
        err_rxn.to_string().contains("too many reactions"),
        "{err_rxn}"
    );
}

#[test]
fn test_739_coulomb_chugunov_and_salpeter_guards() {
    with_numerics_mode(NumericsMode::Strict, || {
        // Coulomb removes un-upstream `z <= 0` return-zero guard.
        assert!(eval_mui_coulomb(
            CoulombMuiOption::Dcw1973,
            1e8,
            1e5,
            6.0,
            12.0,
            -1.0,
        )
        .is_nan());
        let slr_z0 = eval_mui_coulomb(
            CoulombMuiOption::Slr1982,
            1e8,
            1e5,
            6.0,
            12.0,
            0.0,
        );
        assert!(
            !slr_z0.is_finite(),
            "Slr1982 z=0 expected non-finite: {slr_z0}"
        );
        assert!(eval_mui_coulomb(
            CoulombMuiOption::Pcr2009,
            1e8,
            1e5,
            6.0,
            12.0,
            0.0,
        )
        .is_nan());
        let (mu_z0, _, _) = eval_mui_coulomb_with_derivs(
            CoulombMuiOption::Pcr2009,
            1e8,
            1e5,
            6.0,
            12.0,
            0.0,
        );
        assert!(mu_z0.is_nan());
    });

    let vs_neg =
        eval_vs_coulomb(CoulombVsOption::Throwe1983, 1e8, 1e5, 6.0, 12.0, -1.0);
    assert!(vs_neg < 0.0);
    let (vs_neg_d, _, _) = eval_vs_coulomb_with_derivs(
        CoulombVsOption::Throwe1983,
        1e8,
        1e5,
        6.0,
        12.0,
        -1.0,
    );
    assert_eq!(vs_neg.to_bits(), vs_neg_d.to_bits());

    // `coulomb.rs:137` NaN rs must propagate in Itoh2002 (no `.max(1e-5)` swallow).
    assert!(eval_vs_coulomb(
        CoulombVsOption::Itoh2002,
        1e8,
        f64::NAN,
        6.0,
        12.0,
        6.0,
    )
    .is_nan());

    // `screen_chugunov`: `temp <= 0` / `den <= 0` are not short-circuited to UNSCREENED;
    // negative `temp` hits the `tn <= TP1` quantum floor (`scor > 1.0`), `NaN` propagates,
    // and `z1 * z2` uses f64 rather than integer truncation.
    assert_ne!(
        screen_chugunov(1.0e8, 0.0, 6.0, 12.0, 12.0, 6.0, 12.0, 6.0),
        ScreenEval::UNSCREENED
    );
    let s_neg_t = screen_chugunov(-1.0, 1.0e5, 6.0, 12.0, 12.0, 6.0, 12.0, 6.0);
    assert!(s_neg_t != ScreenEval::UNSCREENED && s_neg_t.scor > 1.0);
    assert!(
        screen_chugunov(f64::NAN, 1.0e5, 6.0, 12.0, 12.0, 6.0, 12.0, 6.0)
            .scor
            .is_nan()
    );
    let s_frac = screen_chugunov(1.0e8, 1.0e5, 6.0, 12.0, 3.0, 1.5, 3.0, 1.5);
    let s_int = screen_chugunov(1.0e8, 1.0e5, 6.0, 12.0, 2.0, 1.0, 2.0, 1.0);
    assert!(s_frac.scor > s_int.scor);

    // `screen_pair` with `Salpeter` does not bypass `z1 <= 0` / `z2 <= 0`.
    let sal_neg = screen_pair(
        ScreeningMode::Salpeter,
        1.0e8,
        1.0e5,
        6.0,
        12.0,
        36.0,
        1.0,
        -1.0,
        12.0,
        6.0,
    );
    assert!(sal_neg.scor < 1.0);
    let ext_zero = screen_pair(
        ScreeningMode::Extended,
        1.0e8,
        1.0e5,
        6.0,
        12.0,
        36.0,
        1.0,
        0.0,
        12.0,
        6.0,
    );
    assert_eq!(ext_zero, ScreenEval::UNSCREENED);
}

#[test]
fn test_741_weak_non_finite_errors_and_suzuki_fallback() {
    for bad_yr in [0.0, -1.0, f64::NAN] {
        let err = eval_weak_reaction_pair("n14", "c14", 1.0, bad_yr, false)
            .expect_err("non-positive or NaN ye_rho must fail without clamp");
        assert!(err.to_string().contains("ye_rho"), "{err}");
    }

    // `weaklib_tables.f90:478`: non-finite grid entry -> Err
    let err_nan = try_bilinear_interp_2d(
        &[0.0, 1.0],
        &[0.0, 1.0],
        &[1.0, f64::NAN, 1.0, 1.0],
        0.5,
        0.5,
    )
    .expect_err("NaN interpolant must error");
    assert!(err_nan.to_string().contains("non-finite"), "{err_nan}");

    // `weaklib_tables.f90:418`: corrupted non-monotone axis causing x_alfa outside [0, 1] -> Err
    let err_xa = try_bilinear_interp_2d(
        &[1.0, 0.5, 0.8],
        &[0.0, 1.0],
        &[0.0; 6],
        0.9,
        0.5,
    )
    .expect_err("x_alfa outside [0, 1] must error");
    assert!(err_xa.to_string().contains("x_alfa"), "{err_xa}");

    // Suzuki fallback on `eval_weak.f90:258-267` out-of-bounds vs `try_eval_suzuki_one` bounds error
    let stab = RatesCatalog::builtin()
        .suzuki_by_pair("mg24", "na24")
        .expect("mg24->na24 Suzuki");
    assert!(try_eval_suzuki_one(stab, 1.0e-3, 0.0).is_err());
    let wtab = RatesCatalog::builtin()
        .weak_by_pair("mg24", "na24")
        .expect("mg24->na24 weak");
    let wk = try_eval_weaklib_one(wtab, wtab.t9s[0], wtab.lyerhos[0]).unwrap();
    let fb = try_eval_weak_reaction_with_table(
        wtab,
        "mg24",
        "na24",
        wtab.t9s[0],
        spyres_math::exp10(wtab.lyerhos[0]),
        true,
    )
    .unwrap();
    assert_eq!(wk.lambda.to_bits(), fb.lambda.to_bits());

    // `eval_weak.f90:289-293` Qneu zeroing when lambda < 1e-30 in weaklib
    let low_lam_tab = WeakTable {
        id: 999,
        lhs_name: String::from("x"),
        rhs_name: String::from("y"),
        lhs_id: 1,
        rhs_id: 2,
        q_tot: 1.0,
        t9s: vec![0.1, 1.0],
        lyerhos: vec![0.0, 1.0],
        lcapture: vec![-40.0; 4],
        ldecay: vec![-40.0; 4],
        lneutrino: vec![1.0; 4],
    };
    let ev_low = try_eval_weaklib_one(&low_lam_tab, 0.5, 0.5).unwrap();
    assert_eq!(ev_low.qneu, 0.0);
    assert_eq!(ev_low.dqneu_dln_t, 0.0);
    assert_eq!(ev_low.dqneu_dln_rho, 0.0);

    // Direct Suzuki NaN in final channel (`decay_nu`) fails via `try_eval_suzuki_one`,
    // whereas NaN only in an earlier channel (`decay_rate`) gets `ierr` overwritten
    // to `0` by the final `do_linear_interp` (`decay_nu`) per `suzuki_tables.f90:160-209`.
    let nan_last_stab = SuzukiTable {
        lhs_id: 1,
        rhs_id: 2,
        q_tot: 1.0,
        logts: vec![8.0, 9.0],
        lyerhos: vec![0.0, 1.0],
        has_decay: true,
        has_capture: false,
        decay_rate: vec![0.0; 4],
        decay_nu: vec![f64::NAN; 4],
        capture_rate: vec![],
        capture_nu: vec![],
    };
    assert!(try_eval_suzuki_one(&nan_last_stab, 0.5, 0.5).is_err());

    let nan_early_stab = SuzukiTable {
        decay_rate: vec![f64::NAN; 4],
        decay_nu: vec![0.0; 4],
        ..nan_last_stab.clone()
    };
    let early_ev = try_eval_suzuki_one(&nan_early_stab, 0.5, 0.5)
        .expect("final channel ierr=0 preserves upstream Suzuki outcome");
    assert!(early_ev.lambda.is_nan());

    // `suzuki_tables.f90:144-155` does NOT check `is_bad(logT)`/`is_bad(lYeRho)`
    // up front: NaN reaches `do_linear_interp` (`is_bad(fval)`), returning Err.
    assert!(try_eval_suzuki_one(&nan_early_stab, f64::NAN, 0.5).is_err());

    // Bad `Qneu` (`decay_nu = 400.0` -> `exp10(400) = +Inf` with finite grid)
    // chooses Suzuki (`ierr = 0`) and fails at `eval_weak.f90:295` WITHOUT falling
    // back to weaklib. Note `mg24 -> na24` exercises real `suzuki_by_pair`.
    let stab_bad_qneu = SuzukiTable {
        decay_rate: vec![0.0; 4],
        decay_nu: vec![400.0; 4],
        ..nan_last_stab
    };
    let qneu_ev = try_eval_suzuki_one(&stab_bad_qneu, 0.5, 0.5)
        .expect("suzuki_tables.f90 itself returns ierr=0 on overflowed Qneu");
    assert!(qneu_ev.qneu.is_infinite());

    // `weaklib_tables.f90` / `eval_weak.f90:295`: `lneutrino = 400.0` with finite
    // rates makes `Qneu = +Inf` -> Err in `try_eval_weak_reaction_with_table`.
    let inf_qneu_wtab = WeakTable {
        id: 998,
        lhs_name: String::from("mg24"),
        rhs_name: String::from("na24"),
        lhs_id: 1,
        rhs_id: 2,
        q_tot: 1.0,
        t9s: vec![0.1, 1.0],
        lyerhos: vec![0.0, 1.0],
        lcapture: vec![-2.0; 4],
        ldecay: vec![-2.0; 4],
        lneutrino: vec![400.0; 4],
    };
    let err_qneu = try_eval_weak_reaction_with_table(
        &inf_qneu_wtab,
        "mg24",
        "na24",
        0.5,
        1.0,
        false,
    )
    .expect_err("overflowed Qneu must error cleanly");
    assert!(err_qneu.to_string().contains("Qneu"), "{err_qneu}");

    // End-to-end `eval_weak_reaction_with_tables` control flow (`eval_weak.f90:255-297`):
    // 1. Earlier-channel NaN in Suzuki keeps `last_ierr=0`, choosing Suzuki instead of weaklib.
    let finite_wtab = WeakTable {
        lneutrino: vec![-2.0; 4],
        ..inf_qneu_wtab.clone()
    };
    let suz_early_nan = SuzukiTable {
        decay_rate: vec![f64::NAN; 4],
        decay_nu: vec![0.0; 4],
        ..stab_bad_qneu.clone()
    };
    let (chosen_early, early_ierr) = eval_weak_reaction_with_tables(
        &finite_wtab,
        Some(&suz_early_nan),
        "mg24",
        "na24",
        0.5,
        1.0,
        true,
    )
    .expect("last_ierr=0 selects Suzuki values rather than weaklib fallback");
    assert!(!early_ierr && chosen_early.lambda.is_nan());

    // 2. Overflowed Qneu in Suzuki chooses Suzuki (last_ierr=0) then errors at `eval_weak.f90:295`
    //    WITHOUT falling back to finite `weaklib` values.
    let err_suz_qneu = eval_weak_reaction_with_tables(
        &finite_wtab,
        Some(&stab_bad_qneu),
        "mg24",
        "na24",
        0.5,
        1.0,
        true,
    )
    .expect_err(
        "bad Suzuki Qneu must error instead of falling back to weaklib",
    );
    assert!(err_suz_qneu.to_string().contains("Qneu"), "{err_suz_qneu}");

    // 3. Final-channel NaN sets `last_ierr=-1`, so `if (ierr == 0)` skips Suzuki and keeps weaklib.
    let suz_last_nan = SuzukiTable {
        decay_rate: vec![0.0; 4],
        decay_nu: vec![f64::NAN; 4],
        ..stab_bad_qneu
    };
    let (chosen_fallback, fb_ierr) = eval_weak_reaction_with_tables(
        &finite_wtab,
        Some(&suz_last_nan),
        "mg24",
        "na24",
        0.5,
        1.0,
        true,
    )
    .expect("final-channel Suzuki ierr!=0 falls back to finite weaklib");
    assert!(
        !fb_ierr
            && chosen_fallback.lambda > 0.0
            && chosen_fallback.qneu.is_finite()
    );

    // 4. With `use_suzuki = false`, a weaklib table whose `lambda < 1e-30` zeros
    //    `Qneu = 0.0` while `lneutrino = NaN` returns `wk_last_ierr = true` as data
    //    from `eval_weak_reaction_with_tables` (`eval_weak.f90:237`), and raises
    //    `InvalidTableData` in the single-reaction (`n=1`) wrapper; with
    //    `use_suzuki = true` and a dict miss (`stab = None`), upstream resets
    //    `ierr = 0` (`:251`).
    let tiny_lam_nan_nu_wtab = WeakTable {
        lcapture: vec![-40.0; 4],
        ldecay: vec![-40.0; 4],
        lneutrino: vec![f64::NAN; 4],
        ..finite_wtab
    };
    let (ev_wk_ierr, wk_ierr) = eval_weak_reaction_with_tables(
        &tiny_lam_nan_nu_wtab,
        None,
        "mg24",
        "na24",
        0.5,
        1.0,
        false,
    )
    .expect("use_suzuki=false returns weaklib final-channel ierr flag");
    assert!(wk_ierr);
    assert_eq!(ev_wk_ierr.qneu, 0.0);
    let err_wk_n1 = try_eval_weak_reaction_with_table(
        &tiny_lam_nan_nu_wtab,
        "mg24",
        "na24",
        0.5,
        1.0,
        false,
    )
    .expect_err("n=1 wrapper raises weaklib final-channel ierr");
    assert!(
        matches!(err_wk_n1, RatesError::InvalidTableData(_)),
        "unexpected error: {err_wk_n1}"
    );
    let (ok_suz_miss, suz_miss_ierr) = eval_weak_reaction_with_tables(
        &tiny_lam_nan_nu_wtab,
        None,
        "mg24",
        "na24",
        0.5,
        1.0,
        true,
    )
    .expect(
        "use_suzuki=true dict miss resets weaklib ierr=0 per eval_weak.f90:251",
    );
    assert!(!suz_miss_ierr);
    assert_eq!(ok_suz_miss.qneu, 0.0);
}

#[test]
fn test_744_745_772_1169_raw_reaclib_options_ratelib_and_coulomb_split() {
    let cat = RatesCatalog::builtin();

    // `#745.2`: blank string maps to `NoScreening`.
    assert_eq!(ScreeningMode::from_name(""), Ok(ScreeningMode::NoScreening));
    assert_eq!(
        ScreeningMode::from_name("   "),
        Ok(ScreeningMode::NoScreening)
    );

    // `#744.2`: runtime `reaclib_support.f90` 0-ULP parity on `Ni - No = 2` (`neut+neut+he4 -> he6`)
    // via strict `spyres_math::*_strict` (`#161`, `strict=true` in `compute_rev_ratio_coeff1`).
    let chem = NuclideCatalog::builtin_ref();
    let n = chem.get_by_name("neut").unwrap();
    let he4 = chem.get_by_name("he4").unwrap();
    let he6 = chem.get_by_name("he6").unwrap();
    let got = compute_rev_ratio_coeff1(
        &[n.w, n.w, he4.w],
        &[n.spin, n.spin, he4.spin],
        &[he6.w],
        &[he6.spin],
    );
    let (_, terms) = cat.reaclib_terms("r_neut_neut_he4_to_he6").unwrap();
    assert_eq!(got.to_bits(), terms[0].inv_c1.to_bits());

    // `#744.1`: `eval_reaction_raw` rejects negative analytic `fr` / `rr` (`rate_png_fxt` at T9=1000).
    let tf_hot = TFactors::from_temp(1.0e12);
    let png_id = cat.reaction_id_by_name("r_h1_ng_h2").unwrap();
    let png_info: &ReactionInfo = cat.reaction_by_id(png_id).unwrap();
    let err_neg = eval_reaction_raw(cat, png_info, tf_hot.temp, &tf_hot)
        .expect_err("negative analytic rate must fail");
    assert!(
        matches!(err_neg, RatesError::InvalidTableData(_)),
        "unexpected error: {err_neg}"
    );

    // `#744.3` & `#772`: `forward_only`, no `inv_part[0] == 0` skip, no `p0 > 0 && p1 > 0` guard.
    let mut synthetic = ReaclibTerm {
        chapter: 1,
        rflag: b'-',
        inv_exp: 0,
        coeffs: [0.0; 7],
        inv_c1: 0.0,
        inv_c2: 0.0,
        inv_part: [1.0; 24],
    };
    synthetic.inv_part[0] = 0.0;
    let terms = [synthetic];
    let (lam_f, _, rlam_f, drlam_f) = eval_reaclib_terms_with_mode(
        &terms,
        1.0,
        DEFAULT_REACLIB_MIN_T9,
        false,
        true,
    );
    assert!(lam_f > 0.0);
    assert_eq!((rlam_f, drlam_f), (0.0, 0.0));

    let (_, _, rlam_0, _) = eval_reaclib_terms_with_mode(
        &terms,
        0.12,
        DEFAULT_REACLIB_MIN_T9,
        false,
        false,
    );
    assert!(rlam_0.is_nan() || rlam_0 == 0.0 || rlam_0.is_infinite());

    let inv_ratio = eval_reaclib_inverse_ratio(&terms[0], 0.12);
    assert!(inv_ratio.is_nan() || inv_ratio == 0.0 || inv_ratio.is_infinite());
    assert_ne!(inv_ratio, 1.0);

    // `#1169.2` + `#1244` (`#1148`): exact `gfortran` `maxsd`/`minsd`
    // operand order across `tfactors.rs` (`ratelib.o:0x3ef5, 0x3ee9`,
    // `reaclib_eval.o:0x7cf`) and `screen.rs` (`screen5.o:0x6a9/0x6bd, 0x9bc`).
    assert!(f_max_mesa(0.0, f64::NAN).is_nan());
    assert_eq!(f_max_mesa(f64::NAN, 1.0), 1.0);
    assert_eq!(f_max_mesa(0.0, -0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(f_max_mesa(f64::NAN, 1.0e-99), 1.0e-99);
    assert_eq!(f_max_mesa(f_min_mesa(f64::NAN, 300.0), 0.0), 300.0);
    assert_eq!(
        f_max_mesa(f_min_mesa(-0.0, 300.0), 0.0).to_bits(),
        0.0_f64.to_bits()
    );

    let tf_nzero_lt = TFactors::from_log_t(-0.0, 1.0e8);
    assert_eq!(tf_nzero_lt.log_t.to_bits(), (-0.0_f64).to_bits());
    let tf_nan_lt = TFactors::from_log_t(f64::NAN, 1.0e8);
    assert!(tf_nan_lt.log_t.is_nan());
    let tf_nan_t_rev = TFactors::from_log_t(1.0, f64::NAN);
    assert!(tf_nan_t_rev.t9.is_nan());
    let tf_nan = TFactors::from_temp(f64::NAN);
    assert!(tf_nan.t9.is_nan());
    let tf_ninf = TFactors::from_log_t(f64::NEG_INFINITY, -0.0);
    assert_eq!(tf_ninf.log_t.to_bits(), 0.0_f64.to_bits());
    assert_eq!(tf_ninf.temp, 1.0);

    // `reaclib_eval.o:0x7cf` (`maxsd 1e-99, lam`): `lam = NaN` clamps to `1e-99`
    // in `dln1` and bypasses `lam < 1e-99`, yielding finite nonzero `dinv_lam`.
    let (inv_nan, dinv_nan) =
        eval_reaclib_inverse_term(&terms[0], 2.5, 0.0, f64::NAN, 1.0);
    assert!(inv_nan.is_finite() && dinv_nan.is_finite() && dinv_nan > 0.0);
    let (_, dinv_nzero) =
        eval_reaclib_inverse_term(&terms[0], 2.5, 0.0, -0.0, 1.0);
    assert_eq!(dinv_nzero, 0.0);
    let (_, dinv_pinf) =
        eval_reaclib_inverse_term(&terms[0], 2.5, 0.0, f64::INFINITY, 1.0);
    assert!(dinv_pinf.is_finite());

    // `screen5.o:0x9bc` (`maxsd 1e-99, z1*z2/z12`): `NaN`/`Inf/Inf` clamps to `1e-99`.
    let (_, _, _, lzav_inf, _, _) =
        screen5_init_az_info(16.0, f64::INFINITY, 16.0, f64::INFINITY);
    let (_, _, _, lzav_nan, _, _) =
        screen5_init_az_info(16.0, f64::NAN, 16.0, 8.0);
    let exp_lzav = (5.0 / 3.0) * spyres_math::log(1.0e-99);
    assert_eq!(lzav_inf.to_bits(), exp_lzav.to_bits());
    assert_eq!(lzav_nan.to_bits(), exp_lzav.to_bits());

    // `screen5.o:0x6a9/0x6bd`: `h12` = `NaN`/`+Inf` -> `exp(300)`, `-Inf`/`±0.0` -> `1.0`.
    let sc_nan =
        screen_extended(f64::NAN, 1.0e5, 8.0, 16.0, 64.0, 16.0, 8.0, 16.0, 8.0);
    let sc_pinf = screen_extended(
        1.0e9,
        1.0e2,
        8.0,
        16.0,
        f64::INFINITY,
        16.0,
        8.0,
        16.0,
        8.0,
    );
    let sc_ninf = screen_extended(
        -1.0e-300, 1.0, 8.0, 16.0, -100.0, 16.0, 8.0, 16.0, 8.0,
    );
    let sc_nzero =
        screen_extended(1.0e8, -0.0, 8.0, 16.0, 64.0, 16.0, 8.0, 16.0, 8.0);
    let sc_pzero =
        screen_extended(1.0e8, 0.0, 8.0, 16.0, 64.0, 16.0, 8.0, 16.0, 8.0);
    let exp_300 = spyres_math::exp(300.0);
    assert_eq!(sc_nan.scor.to_bits(), exp_300.to_bits());
    assert_eq!(sc_pinf.scor.to_bits(), exp_300.to_bits());
    assert_eq!(sc_ninf.scor.to_bits(), 1.0_f64.to_bits());
    assert_eq!(sc_nzero.scor.to_bits(), 1.0_f64.to_bits());
    assert_eq!(sc_pzero.scor.to_bits(), 1.0_f64.to_bits());
    assert_eq!(sc_nzero.dscor_dd, f64::NEG_INFINITY);
    assert_eq!(sc_pzero.dscor_dd, f64::INFINITY);
    for op in [6, 10, 21, 25, 28] {
        let (fr, _) = eval_analytic_rate(op, &tf_nan);
        assert!(fr.is_nan(), "op_code={op} swallowed NaN: {fr}");
    }
    assert_eq!(eval_analytic_rate(8, &tf_nan), (0.0, 0.0));
    let mut tf_inf_low = TFactors::from_temp(0.05e9);
    tf_inf_low.t9i32 = f64::INFINITY;
    let (_, rr_1212) = eval_analytic_rate(7, &tf_inf_low);
    assert!(rr_1212.is_nan());

    // `#1169.3`: `CoulombInfo` preserves caller `(log_t, log_rho, z2bar)` verbatim
    // (no `log10` recomputation, no `z2bar = 0` default, no `ye` field `#1232`)
    // and split AD helpers match public API at 0 ULP.
    with_numerics_mode(NumericsMode::Strict, || {
        let custom_log_t = 8.123_456;
        let custom_log_rho = 10.654_321;
        let cc = coulomb_set_context(
            5.0e8,
            1.0e11,
            custom_log_t,
            custom_log_rho,
            12.0,
            24.0,
            144.0,
        );
        assert_eq!(cc.temp, 5.0e8);
        assert_eq!(cc.den, 1.0e11);
        assert_eq!(cc.log_t.to_bits(), custom_log_t.to_bits());
        assert_eq!(cc.log_rho.to_bits(), custom_log_rho.to_bits());
        assert_eq!(cc.abar, 24.0);
        assert_eq!(cc.z2bar, 144.0);
        let cc_alt =
            coulomb_set_context(5.0e8, 1.0e11, 0.0, 0.0, 12.0, 24.0, 0.0);
        assert_eq!(cc_alt.gamma_e.val.to_bits(), cc.gamma_e.val.to_bits());
        assert_eq!(cc_alt.rs.val.to_bits(), cc.rs.val.to_bits());

        let gam = cc.gamma_e * spyres_math::pow(12.0, 5.0 / 3.0);
        let split_pcr = pcr2009_fii(gam) + pcr2009_fie(cc.rs, cc.gamma_e, 12.0);
        let pub_pcr = do_mui_coulomb(CoulombMuiOption::Pcr2009, &cc, 12.0);
        assert_eq!(split_pcr.val.to_bits(), pub_pcr.val.to_bits());
        assert_eq!(split_pcr.d1[0].to_bits(), pub_pcr.d1[0].to_bits());
        assert_eq!(split_pcr.d1[1].to_bits(), pub_pcr.d1[1].to_bits());

        let (v, dt, dr) = eval_mui_coulomb_with_derivs(
            CoulombMuiOption::Pcr2009,
            5.0e8,
            1.0e11,
            12.0,
            24.0,
            12.0,
        );
        assert_eq!(
            (v.to_bits(), dt.to_bits(), dr.to_bits()),
            (
                pub_pcr.val.to_bits(),
                pub_pcr.d1[0].to_bits(),
                pub_pcr.d1[1].to_bits(),
            )
        );
        let vs_ad = do_vs_coulomb(CoulombVsOption::Itoh2002, &cc, 12.0);
        let (vv, vdt, vdr) = eval_vs_coulomb_with_derivs(
            CoulombVsOption::Itoh2002,
            5.0e8,
            1.0e11,
            12.0,
            24.0,
            12.0,
        );
        assert_eq!(
            (vv.to_bits(), vdt.to_bits(), vdr.to_bits()),
            (
                vs_ad.val.to_bits(),
                vs_ad.d1[0].to_bits(),
                vs_ad.d1[1].to_bits(),
            )
        );
    });
}

#[test]
fn test_744_all_317_catalog_reactions_and_reaclib_w_edge_parity() {
    use std::collections::HashMap;
    use std::sync::Arc;

    use spyres_const::MISSING_VALUE;

    use crate::raw_rates::{
        check_valid_rate_pair, eval_reaction_raw,
        eval_reaction_raw_with_table_policy, RateTable1D,
    };
    use crate::tfactors::{eval_reaclib_terms, TFactors};
    use crate::types::{DEFAULT_REACLIB_MIN_T9, NUM_BUNDLED_REACTIONS};

    let cat = RatesCatalog::builtin();
    assert_eq!(cat.reactions.len(), NUM_BUNDLED_REACTIONS);
    assert_eq!(NUM_BUNDLED_REACTIONS, 317);

    let temp = 1.0e9;
    let tf = TFactors::from_log_t(9.0, temp);
    let empty_overrides: HashMap<String, Arc<RateTable1D>> = HashMap::new();
    let mut table_op_count = 0usize;
    let mut no_rate: Vec<String> = Vec::new();

    for (idx, rxn) in cat.reactions.iter().enumerate() {
        assert_eq!(rxn.id, idx + 1);
        assert!(rxn.op_code <= 31, "unexpected op_code for {}", rxn.name);
        let val = match eval_reaction_raw(cat, rxn, temp, &tf) {
            Ok(v) => v,
            Err(e) => {
                // `r34` has no table, no `select case` arm and no REACLIB
                // handle: `do_default` returns the lookup's ierr = -1
                // (`rates/private/raw_rates.f90:748-771`, `1068-1078`).
                assert_eq!(rxn.name, "r34", "{} failed: {e}", rxn.name);
                no_rate.push(rxn.name.clone());
                continue;
            }
        };
        if rxn.op_code == 2 {
            assert_eq!(val, -1.0, "op_code 2 sentinel for {}", rxn.name);
        } else {
            assert!(
                val.is_finite() && val >= 0.0,
                "invalid rate {val} for {}",
                rxn.name
            );
        }
        if rxn.op_code == 29 {
            let (_, terms) = cat
                .reaclib_terms(&rxn.target_handle)
                .unwrap_or_else(|e| panic!("op_code 29 {}: {e}", rxn.name));
            assert!(!terms.is_empty());
        }
        if rxn.op_code == 1 {
            table_op_count += 1;
            let (rt, _) = cat
                .eval_rate_table(rxn.id, temp)
                .expect("op_code 1 rate_table present");
            assert_eq!(rt.to_bits(), val.to_bits());
            let err = eval_reaction_raw_with_table_policy(
                cat,
                rxn,
                temp,
                &tf,
                false,
                &empty_overrides,
                None,
            )
            .expect_err("omitted default rate table falls through to REACLIB");
            let msg = err.to_string();
            assert!(msg.contains("#169") && msg.contains("#896"));
        }
    }
    assert_eq!(table_op_count, 11);
    assert_eq!(no_rate, ["r34"]);

    let rxn_by_name = |name: &str| {
        let ir = cat
            .reaction_id_by_name(name)
            .unwrap_or_else(|| panic!("missing reaction {name}"));
        cat.reaction_by_id(ir)
            .unwrap_or_else(|e| panic!("reaction_by_id({ir}) {name}: {e}"))
    };
    let sample_rxn = rxn_by_name("r_c12_ag_o16");
    let raw_default = eval_reaction_raw(cat, sample_rxn, temp, &tf)
        .expect("default eval_reaction_raw");
    let raw_policy = eval_reaction_raw_with_table_policy(
        cat,
        sample_rxn,
        temp,
        &tf,
        false,
        &empty_overrides,
        None,
    )
    .expect("analytic op_code unaffected by local rate_list");
    assert_eq!(raw_policy.to_bits(), raw_default.to_bits());

    assert!(check_valid_rate_pair(sample_rxn, 0.0, 0.0).is_ok());
    assert!(check_valid_rate_pair(sample_rxn, -1.0e-12, 1.0).is_err());
    assert!(check_valid_rate_pair(sample_rxn, 1.0, -1.0e-12).is_err());
    assert!(check_valid_rate_pair(sample_rxn, MISSING_VALUE, 1.0).is_err());
    assert!(check_valid_rate_pair(sample_rxn, 1.0, MISSING_VALUE).is_err());

    // Exact MESA 26.4.1 `reaction_rates` hex parity on `'w'`/`'e'` REACLIB edge T9
    // (`mesa_26_4_1_rates_extended_oracles.tsv` rows 1363..1386, `reaclib_w_edge`).
    let (_, w_terms) = cat
        .reaclib_terms("r_c11_wk_b11")
        .expect("r_c11_wk_b11 REACLIB terms");
    assert!(w_terms.iter().all(|t| t.rflag == b'w'));
    // Rows 1363..1370 (`t0p01:r_c11_wk_b11`, `t1em4:r_c11_wk_b11`).
    for &t9 in &[0.01_f64, 1.0e-4_f64] {
        let (lam, dlam, rlam, drlam) =
            eval_reaclib_terms(w_terms, t9, DEFAULT_REACLIB_MIN_T9, false);
        assert_eq!(lam.to_bits(), 0x3F42_9E03_0B5E_9277);
        assert_eq!(dlam.to_bits(), 0);
        assert_eq!(rlam.to_bits(), 0);
        assert_eq!(drlam.to_bits(), 0);
    }
    // Rows 1383..1386 (`nzero:r_c11_wk_b11`).
    let (lam0, dlam0, rlam0, drlam0) =
        eval_reaclib_terms(w_terms, -0.0_f64, DEFAULT_REACLIB_MIN_T9, false);
    assert_eq!(lam0.to_bits(), 0xFFF8_0000_0000_0000);
    assert_eq!(dlam0.to_bits(), 0xFFF8_0000_0000_0000);
    assert_eq!(rlam0.to_bits(), 0x547D_42AE_A287_9F2E);
    assert_eq!(drlam0.to_bits(), 0);

    // Rows 1371..1378 (`nan:r_c11_wk_b11`, `pinf:r_c11_wk_b11`).
    for (bad_t9, nan_bits) in [
        (f64::NAN, 0x7FF8_0000_0000_0000_u64),
        (f64::INFINITY, 0xFFF8_0000_0000_0000_u64),
    ] {
        let (lam, dlam, rlam, drlam) =
            eval_reaclib_terms(w_terms, bad_t9, DEFAULT_REACLIB_MIN_T9, false);
        for out in [lam, dlam, rlam, drlam] {
            assert_eq!(out.to_bits(), nan_bits);
        }
    }
    // Rows 1379..1382 (`ninf:r_c11_wk_b11`).
    let (lam_ninf, dlam_ninf, rlam_ninf, drlam_ninf) = eval_reaclib_terms(
        w_terms,
        f64::NEG_INFINITY,
        DEFAULT_REACLIB_MIN_T9,
        false,
    );
    assert_eq!(lam_ninf.to_bits(), 0xFFF8_0000_0000_0000);
    assert_eq!(dlam_ninf.to_bits(), 0xFFF8_0000_0000_0000);
    assert_eq!(rlam_ninf.to_bits(), 0x547D_42AE_A287_9F2E);
    assert_eq!(drlam_ninf.to_bits(), 0);
}

#[test]
fn test_745_is_weak_reaction_and_screening_mesa_option_parity() {
    use crate::{is_weak_reaction, ScreeningMode};

    let cat = RatesCatalog::builtin();
    let rxn_by_name = |name: &str| {
        let ir = cat
            .reaction_id_by_name(name)
            .unwrap_or_else(|| panic!("missing reaction {name}"));
        cat.reaction_by_id(ir)
            .unwrap_or_else(|e| panic!("reaction_by_id({ir}) {name}: {e}"))
    };
    let ni56 = rxn_by_name("rni56ec_to_fe54");
    // `set_reaction_info` stores (iso_in, iso_out) = (0, fe54): the input
    // side is written `ni56 + 2 e-` with no single input isotope
    // (`rates/private/rates_initialize.f90:321-322`; reaction 200 of
    // `mesa_26_4_1_rates_state_oracle.tsv`).
    assert_eq!(ni56.weak_isos, [0, 735]);
    assert!(ni56.std_qneu > 0.0);
    assert!(ni56.is_weak_reaction());
    assert!(is_weak_reaction(ni56));

    let be7 = rxn_by_name("r_be7_wk_li7");
    assert!(be7.is_weak_reaction());

    let c12ag = rxn_by_name("r_c12_ag_o16");
    assert!(!c12ag.is_weak_reaction());

    let mut half_weak = c12ag.clone();
    half_weak.weak_isos = [be7.weak_isos[0], 0];
    half_weak.std_qneu = 0.0;
    assert!(!half_weak.is_weak_reaction());

    half_weak.weak_isos = [0, 0];
    half_weak.std_qneu = 0.25;
    assert!(half_weak.is_weak_reaction());

    let valid_opts = [
        ("", ScreeningMode::NoScreening, "no_screening"),
        ("no_screening", ScreeningMode::NoScreening, "no_screening"),
        ("No_Screening  ", ScreeningMode::NoScreening, "no_screening"),
        ("EXtended", ScreeningMode::Extended, "extended"),
        ("SALPETER", ScreeningMode::Salpeter, "salpeter"),
        ("chugunov  ", ScreeningMode::Chugunov, "chugunov"),
    ];
    for &(opt, expected, canonical) in &valid_opts {
        let mode = ScreeningMode::from_mesa_option(opt)
            .unwrap_or_else(|e| panic!("option '{opt}' failed: {e}"));
        assert_eq!(mode, expected);
        assert_eq!(mode.to_mesa_option(), canonical);
    }

    for &bad in &[
        "off",
        "  extended",
        "none",
        "extended_screening",
        "chugunov_2007",
        "unknown",
    ] {
        assert!(ScreeningMode::from_mesa_option(bad).is_err(), "{bad}");
    }
}

#[test]
fn test_897_local_weak_rate_list_omitting_be7_uses_weak_lowt_fallback() {
    use std::collections::HashMap;
    use std::sync::Arc;

    use crate::raw_rates::{eval_reaction_raw_with_table_policy, RateTable1D};
    use crate::ecapture::SpecialWeakRates;
    use crate::tfactors::TFactors;
    use crate::types::{CoulombMuiOption, CoulombVsOption, WeakRateEval};
    use crate::user_tables::ActiveWeakTables;
    use crate::weak::{
        eval_weak_reaction_info, eval_weak_reaction_info_n, WeakInfoState,
        WeaklibBlendControls,
    };

    let cat = RatesCatalog::builtin();
    let ir_be7 = cat
        .reaction_id_by_name("r_be7_wk_li7")
        .expect("r_be7_wk_li7 id exists");
    let rxn_be7 = cat.reaction_by_id(ir_be7).expect("r_be7_wk_li7 exists");
    assert_eq!(rxn_be7.id, 251);
    // Catalog constant `weak_lowT_rate` for `r_be7_wk_li7` (`rates_def.f90`).
    assert_eq!(rxn_be7.weak_lowt_rate.to_bits(), 0x3E84_34AE_CB5C_CB90);

    let default_tables = ActiveWeakTables::default_builtin();
    assert_eq!(default_tables.len(), 463);
    assert_eq!(default_tables.weak_id_by_pair("be7", "li7"), Some(463));

    let temp_dir = std::env::temp_dir().join(format!(
        "spyres_rates_897_{}_{}",
        std::process::id(),
        rxn_be7.id
    ));
    std::fs::create_dir_all(&temp_dir).expect("create temp dir");
    let list_path = temp_dir.join("weak_rate_list.txt");
    std::fs::write(&list_path, "! empty local weak_rate_list\n")
        .expect("write weak_rate_list.txt");

    let local_tables = ActiveWeakTables::from_local_list(&list_path, &temp_dir)
        .expect("load empty local weak_rate_list");
    let _ = std::fs::remove_file(&list_path);
    let _ = std::fs::remove_dir(&temp_dir);

    assert_eq!(local_tables.len(), 462);
    assert_eq!(local_tables.weak_id_by_pair("be7", "li7"), None);
    assert!(local_tables.weak_id_by_pair("n14", "c14").is_some());

    let default_blend = WeaklibBlendControls::default();
    // Matches `eval_weak.f90:106-109,188-199` when `be7->li7` is omitted from
    // the local `weak_rate_list.txt` (SPYRES local-list behavior check; no
    // Fortran oracle harness row loads a local list or sets `ids <= 0`).
    let ev = eval_weak_reaction_info(
        &local_tables,
        "be7",
        "li7",
        Some(rxn_be7),
        0.015,
        100.0,
        false,
        None,
        &default_blend,
    )
    .expect("eval_weak_reaction_info fallback");
    assert_eq!(ev.lambda.to_bits(), 0x3E84_34AE_CB5C_CB90);
    assert_eq!(ev.dlambda_dln_t.to_bits(), 0);
    assert_eq!(ev.dlambda_dln_rho.to_bits(), 0);
    assert_eq!(ev.q.to_bits(), 0);
    assert_eq!(ev.qneu.to_bits(), 0);

    // Raw rate path still uses `rate_be7em_fxt` at `T = 1.5e7 K`.
    let temp = 1.5e7;
    let tf = TFactors::from_log_t(spyres_math::log10(temp), temp);
    let empty_overrides: HashMap<String, Arc<RateTable1D>> = HashMap::new();
    let raw = eval_reaction_raw_with_table_policy(
        cat,
        rxn_be7,
        temp,
        &tf,
        false,
        &empty_overrides,
        None,
    )
    .expect("rate_be7em_fxt raw rate");
    // SPYRES regression snapshot (not backed by a Fortran oracle TSV row).
    assert_eq!(raw.to_bits(), 0x3E18_B89F_3256_0BE2);

    // Default catalog with `be7 -> li7` blends weaklib with `weak_lowT_rate` at T9=0.015.
    let blended = eval_weak_reaction_info(
        &default_tables,
        "be7",
        "li7",
        Some(rxn_be7),
        0.015,
        100.0,
        false,
        None,
        &default_blend,
    )
    .expect("default blended be7->li7");
    assert!(blended.q > 0.0 && blended.qneu > 0.0);

    // Non-default `WeaklibBlendControls`: shifting low-T full_off above T9=0.015
    // or lowering `weaklib_blend_hi_z` to Z(Be)=4 selects pure `weak_lowT_rate`.
    let shifted_blend = WeaklibBlendControls {
        t9_weaklib_full_off: 0.02,
        t9_weaklib_full_on: 0.03,
        ..default_blend
    };
    let ev_shifted = eval_weak_reaction_info(
        &default_tables,
        "be7",
        "li7",
        Some(rxn_be7),
        0.015,
        100.0,
        false,
        None,
        &shifted_blend,
    )
    .expect("shifted blend");
    assert_eq!(
        ev_shifted.lambda.to_bits(),
        rxn_be7.weak_lowt_rate.to_bits()
    );

    let low_hi_z_blend = WeaklibBlendControls {
        weaklib_blend_hi_z: 4,
        ..default_blend
    };
    let ev_hi_z = eval_weak_reaction_info(
        &default_tables,
        "be7",
        "li7",
        Some(rxn_be7),
        0.015,
        100.0,
        false,
        None,
        &low_hi_z_blend,
    )
    .expect("hi_z threshold lowered to Z=4");
    assert_eq!(ev_hi_z.lambda.to_bits(), rxn_be7.weak_lowt_rate.to_bits());

    // `#1790` (`A15`, `rates/public/rates_lib.f90:760-768`): single-pair
    // `eval_weak_reaction_info` supports `do_ecapture` bit-identically with `eval_weak_reaction_info_n`.
    let sw = SpecialWeakRates {
        tables: EcaptureTables::builtin().clone(),
        which_mui: CoulombMuiOption::None,
        which_vs: CoulombVsOption::None,
    };
    let cc = coulomb_set_context(1.0e8, 1.0e8, 8.0, 8.0, 12.0, 24.0, 144.0);
    let id_na24 = default_tables.weak_id_by_pair("na24", "ne24").unwrap() as i32;
    for (t9, ye_rho, eta, deta_t, deta_r) in [
        (0.1, 1.0e8, 40.0, 0.2, -0.3),
        (0.5, 1.0e4, 0.1, 0.0, 0.0),
    ] {
        let single = eval_weak_reaction_info(
            &default_tables,
            "na24",
            "ne24",
            None,
            t9,
            ye_rho,
            false,
            Some((&sw, &cc, eta, deta_t, deta_r)),
            &default_blend,
        )
        .expect("single-pair ecapture");
        let mut out_n = [WeakRateEval {
            lambda: 0.0,
            dlambda_dln_t: 0.0,
            dlambda_dln_rho: 0.0,
            q: 0.0,
            dq_dln_t: 0.0,
            dq_dln_rho: 0.0,
            qneu: 0.0,
            dqneu_dln_t: 0.0,
            dqneu_dln_rho: 0.0,
        }; 1];
        eval_weak_reaction_info_n(
            &default_tables,
            cat,
            &[id_na24],
            &[0],
            Some((&sw, &cc)),
            &WeakInfoState {
                t9,
                ye_rho,
                eta,
                d_eta_dln_t: deta_t,
                d_eta_dln_rho: deta_r,
            },
            false,
            &default_blend,
            &mut out_n,
        )
        .expect("array ecapture");
        assert_eq!(single.lambda.to_bits(), out_n[0].lambda.to_bits());
        assert_eq!(single.dlambda_dln_t.to_bits(), out_n[0].dlambda_dln_t.to_bits());
        assert_eq!(single.dlambda_dln_rho.to_bits(), out_n[0].dlambda_dln_rho.to_bits());
        assert_eq!(single.q.to_bits(), out_n[0].q.to_bits());
        assert_eq!(single.qneu.to_bits(), out_n[0].qneu.to_bits());
    }
    // `has_weaklib == false` (`ids(i) <= 0`) does not call `eval_ecapture_reaction_info`.
    let sw_be7 = SpecialWeakRates {
        tables: EcaptureTables::from_str_pair(
            "be7 1\n0.0 3.0\nli7 1\n0.0 3.0\n",
            "be7 li7 1\n1 1 3.0\n",
        )
        .unwrap(),
        which_mui: CoulombMuiOption::None,
        which_vs: CoulombVsOption::None,
    };
    let no_table_ecap = eval_weak_reaction_info(
        &local_tables,
        "be7",
        "li7",
        None,
        0.1,
        1.0e8,
        false,
        Some((&sw_be7, &cc, 40.0, 0.2, -0.3)),
        &default_blend,
    );
    assert!(no_table_ecap.is_ok());
    assert_eq!(no_table_ecap.expect("ok").lambda.to_bits(), 0);

    // Unknown nuclide catalog id in `weak_isos[0]` must error (`#169`).
    let mut bad_cid_rxn = rxn_be7.clone();
    bad_cid_rxn.weak_isos[0] = u16::MAX;
    let err_cid = eval_weak_reaction_info(
        &default_tables,
        "be7",
        "li7",
        Some(&bad_cid_rxn),
        0.015,
        100.0,
        false,
        None,
        &default_blend,
    )
    .expect_err("unknown weak_isos[0] id must error");
    assert!(matches!(err_cid, RatesError::InvalidTableData(_)));
    assert!(err_cid.to_string().contains("#169"));
}

#[test]
fn test_895_user_weak_tables_append_new_pairs_with_mass_excess_q() {
    use spyres_utils::require_mesa_test_input_path;

    use crate::user_tables::{load_user_weak_tables, ActiveWeakTables};
    use crate::weak::{eval_weak_reaction_info, WeaklibBlendControls};

    let Some(h5_src) = require_mesa_test_input_path(
        "star/test_suite/custom_rates/tables_hashimoto/GMP_r_n14_wk_c14.h5",
    ) else {
        return;
    };
    let Some(table_dir) = h5_src.parent() else {
        panic!("missing parent dir for test HDF5 file");
    };

    let temp_dir = std::env::temp_dir()
        .join(format!("spyres_rates_895_{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir).expect("create temp dir");
    let local_h5 = temp_dir.join("new_weak.h5");
    std::fs::copy(&h5_src, &local_h5).expect("copy HDF5 fixture");
    let list_path = temp_dir.join("weak_rate_list.txt");
    std::fs::write(
        &list_path,
        concat!(
            "r_c11_wk_b11 'new_weak.h5'\n",
            "r_b12_wk_c12 'new_weak.h5'\n",
            "r_c11_wk_b11 'new_weak.h5'\n",
            "r_f19_wk-minus_ne19 'new_weak.h5'\n",
        ),
    )
    .expect("write weak_rate_list.txt");

    let loaded = load_user_weak_tables(&list_path, &temp_dir)
        .expect("load_user_weak_tables appends new pairs");
    let active = ActiveWeakTables::from_local_list(&list_path, &temp_dir)
        .expect("ActiveWeakTables::from_local_list");

    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].id, 463);
    assert_eq!(loaded[0].lhs_name, "c11");
    assert_eq!(loaded[0].rhs_name, "b11");
    // SPYRES regression snapshot (not backed by a Fortran oracle TSV row; no
    // Fortran oracle harness exercises the local `weak_rate_list.txt` append path).
    assert_eq!(loaded[0].q_tot.to_bits(), 0x3FFF_B7F4_98C3_B0C8);

    assert_eq!(loaded[1].id, 464);
    assert_eq!(loaded[1].lhs_name, "b12");
    assert_eq!(loaded[1].rhs_name, "c12");
    // SPYRES regression snapshot (appended `b12->c12` `q_tot` without Fortran oracle TSV row).
    assert_eq!(loaded[1].q_tot.to_bits(), 0x402A_BCE0_5469_0DE1);

    let builtin_f19 = RatesCatalog::builtin()
        .weak_by_pair("f19", "ne19")
        .expect("f19->ne19 builtin exists");
    assert_eq!(loaded[2].id, builtin_f19.id);
    assert_eq!(loaded[2].q_tot.to_bits(), builtin_f19.q_tot.to_bits());

    assert_eq!(active.len(), 464);
    assert_eq!(active.weak_id_by_pair("be7", "li7"), None);
    assert_eq!(active.weak_id_by_pair("c11", "b11"), Some(463));
    assert_eq!(active.weak_id_by_pair("b12", "c12"), Some(464));

    // Appended pair evaluation check (no Fortran oracle TSV row covers
    // local-list weaklib appends or `ids <= 0` fallback).
    let ev_c11 = eval_weak_reaction_info(
        &active,
        "c11",
        "b11",
        None,
        0.1,
        1.0e4,
        false,
        None,
        &WeaklibBlendControls::default(),
    )
    .expect("eval appended c11->b11");
    assert!(ev_c11.lambda.is_finite() && ev_c11.lambda > 0.0);
    assert!(ev_c11.dlambda_dln_t.is_finite());
    assert!(ev_c11.dlambda_dln_rho.is_finite());
    // SPYRES regression snapshot matching mass-excess `Q_tot` of `c11 -> b11`.
    assert_eq!(ev_c11.q.to_bits(), 0x3FFF_B7F4_98C3_B0C8);
    assert_eq!(ev_c11.dq_dln_t.to_bits(), 0);
    assert_eq!(ev_c11.dq_dln_rho.to_bits(), 0);
    assert!(ev_c11.qneu.is_finite() && ev_c11.qneu >= 0.0);

    let bad_list = temp_dir.join("bad_weak_rate_list.txt");
    std::fs::write(&bad_list, "r_bogus99_wk_b11 'GMP_r_n14_wk_c14.h5'\n")
        .expect("write bad list");
    assert!(load_user_weak_tables(&bad_list, table_dir).is_err());

    let _ = std::fs::remove_file(&bad_list);
    let _ = std::fs::remove_file(&list_path);
    let _ = std::fs::remove_file(&local_h5);
    let _ = std::fs::remove_dir(&temp_dir);
}

#[test]
fn test_1234_ecapture_list_directed_and_1246_interp_unclamped() {
    use crate::raw_rates::eval_interp_rate_table;
    use spyres_interp1d::interp_pm;

    // `#1234`: commas, blank/wrapped lines, `1.0q0`, Fortran `,,` / `/` retaining
    // previous row's locals (`load_ecapture.f90:53,127-135,200,286-295`),
    // row-1 unset null error (`#1857`), and load-verbatim negative `Si`/`Sf`
    // failing at `eval_ecapture` (`eval_ecapture.f90:231,263-264; #1857`).
    let tables = EcaptureTables::from_str_pair(
        "na24 3\n0.0, 4.0\n1.0q0\n 2.0/\n, 6.0\nne24, 1\n/\n",
        "na24, ne24, 3\n1, 1, 4.5d0\n1, /\n2, , 5.5\n",
    )
    .expect("list-directed comma, null, and slash ecapture parse");
    assert_eq!(tables.lookup_states("na24").unwrap().len(), 3);
    assert_eq!(tables.lookup_states("na24").unwrap()[1], (1.0, 2.0));
    assert_eq!(tables.lookup_states("na24").unwrap()[2], (1.0, 6.0));
    // First row of `ne24` starts with `/` retaining `prev_ei=1.0`, `prev_ji=6.0`.
    assert_eq!(tables.lookup_states("ne24").unwrap(), &[(1.0, 6.0)]);
    assert_eq!(
        tables.lookup_transitions("na24", "ne24").unwrap(),
        &[(1, 1, 4.5), (1, 1, 4.5), (2, 1, 5.5)]
    );

    // Row-1 null/slash on `real(dp)` locals `Ei, Ji, logft` reproduces MESA
    // `-finit-real=snan` (`0x7FF4_0000_0000_0000` in `load_ecapture.o` `.LC5`),
    // while integer `Si`/`Sf` keep explicit unset-local `#1857` errors.
    let row1_ei_logft_snan = EcaptureTables::from_str_pair(
        "na24 1\n, 4.0\nne24 1\n0.0 0.0\n",
        "na24 ne24 1\n1, 1, /\n",
    )
    .expect("row-1 real(dp) Ei/logft null/slash must initialize from sNaN");
    let na24 = row1_ei_logft_snan.lookup_states("na24").unwrap();
    assert_eq!(na24[0].0.to_bits(), 0x7FF4_0000_0000_0000);
    assert_eq!(na24[0].1, 4.0);
    let tr0 = row1_ei_logft_snan
        .lookup_transitions("na24", "ne24")
        .unwrap()[0];
    assert_eq!((tr0.0, tr0.1), (1, 1));
    assert_eq!(tr0.2.to_bits(), 0x7FF4_0000_0000_0000);

    let row1_ji_snan = EcaptureTables::from_str_pair(
        "na24 1\n1.0 /\nne24 1\n0.0 0.0\n",
        "na24 ne24 1\n1, 1, 4.5\n",
    )
    .expect("row-1 real(dp) Ji slash must initialize from sNaN");
    let na24_ji = row1_ji_snan.lookup_states("na24").unwrap();
    assert_eq!(na24_ji[0].0, 1.0);
    assert_eq!(na24_ji[0].1.to_bits(), 0x7FF4_0000_0000_0000);

    let row1_si_err = EcaptureTables::from_str_pair(
        "na24 1\n0.0 4.0\nne24 1\n0.0 0.0\n",
        "na24 ne24 1\n, 1, 4.5\n",
    )
    .expect_err(
        "row-1 null on unset Si must raise explicit error citing #1857",
    );
    assert!(row1_si_err.to_string().contains("#1857"), "{row1_si_err}");

    let row1_slash = EcaptureTables::from_str_pair(
        "na24 1\n0.0 4.0\nne24 1\n0.0 0.0\n",
        "na24 ne24 1\n1, /\n",
    )
    .expect_err("row-1 early slash on unset Sf must cite #1857");
    assert!(row1_slash.to_string().contains("#1857"), "{row1_slash}");

    let neg_loaded = EcaptureTables::from_str_pair(
        "na24 1\n0.0 4.0\nne24 1\n0.0 0.0\n",
        "na24 ne24 1\n-1, 1, 4.5\n",
    )
    .expect("load_ecapture loads negative Si/Sf verbatim like Fortran");
    assert_eq!(
        neg_loaded.lookup_transitions("na24", "ne24").unwrap(),
        &[(-1, 1, 4.5)]
    );
    let eval_err = crate::ecapture::eval_ecapture_pair_with_tables(
        &neg_loaded,
        "na24",
        "ne24",
        0.5,
        1.0e9,
        40.0,
        0.0,
        0.0,
        CoulombMuiOption::None,
        CoulombVsOption::None,
        12.0,
        24.0,
    )
    .expect_err("negative Si must fail at eval_ecapture citing #1857");
    assert!(eval_err.to_string().contains("#1857"), "{eval_err}");

    // `#1246`: `eval_interp_rate_table` matches `interp_1d_misc` on decreasing grids, +-Inf, and NaN.
    let dec_t8 = [3.0_f64, 2.0, 1.0];
    let vals = [30.0_f64, 20.0, 10.0];
    let coeffs = interp_pm(&dec_t8, &vals).expect("decreasing interp_pm");
    assert_eq!(
        eval_interp_rate_table(&dec_t8, &coeffs, 5.0e8)
            .unwrap()
            .0
            .to_bits(),
        30.0_f64.to_bits()
    );
    assert_eq!(
        eval_interp_rate_table(&dec_t8, &coeffs, 0.0)
            .unwrap()
            .0
            .to_bits(),
        10.0_f64.to_bits()
    );
    let inc_t8 = [1.0_f64, 2.0, 3.0];
    let inc_coeffs = interp_pm(&inc_t8, &[10.0, 20.0, 30.0]).unwrap();
    assert_eq!(
        eval_interp_rate_table(&inc_t8, &inc_coeffs, f64::INFINITY)
            .unwrap()
            .0
            .to_bits(),
        30.0_f64.to_bits()
    );
    assert_eq!(
        eval_interp_rate_table(&inc_t8, &inc_coeffs, f64::NEG_INFINITY)
            .unwrap()
            .0
            .to_bits(),
        10.0_f64.to_bits()
    );
    assert!(
        eval_interp_rate_table(&inc_t8, &inc_coeffs, f64::NAN)
            .unwrap()
            .0
            .is_nan()
    );
}
