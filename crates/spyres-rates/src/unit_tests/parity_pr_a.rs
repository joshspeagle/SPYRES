// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted regression tests for PR-A `spyres-rates` parity fixes
//! (`#738`, `#739`, `#741`, `#744.1-3`, `#745.2`, `#772`, `#1169.2-3`).

use std::fmt::Write as _;

use spyres_chem::NuclideCatalog;
use spyres_math::{with_numerics_mode, NumericsMode};

use crate::coulomb::{
    coulomb_set_context, coulomb_set_context_full, do_mui_coulomb,
    do_vs_coulomb, eval_mui_coulomb, eval_mui_coulomb_with_derivs,
    eval_vs_coulomb, eval_vs_coulomb_with_derivs, pcr2009_fie, pcr2009_fii,
};
use crate::loader::{EcaptureTables, RatesCatalog, SuzukiTable, WeakTable};
use crate::ratelib::eval_analytic_rate;
use crate::raw_rates::eval_reaction_raw;
use crate::screen::screen_pair;
use crate::screen_chugunov::screen_chugunov;
use crate::tfactors::{
    compute_rev_ratio_coeff1, eval_reaclib_inverse_ratio,
    eval_reaclib_terms_with_mode, TFactors,
};
use crate::types::{
    CoulombMuiOption, CoulombVsOption, RatesError, ReaclibTerm, ReactionInfo,
    ScreenEval, ScreeningMode, DEFAULT_REACLIB_MIN_T9,
};
use crate::weak::{
    eval_weak_reaction_pair, try_bilinear_interp_2d, try_eval_suzuki_one,
    try_eval_weak_reaction_with_table, try_eval_weaklib_one,
};

#[test]
fn test_738_load_ecapture_comment_rule_limits_and_eager_lookup() {
    // Line with `!` anywhere is skipped entirely (`load_ecapture.f90:92,241`).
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

    // Direct Suzuki NaN table data fails via `try_eval_suzuki_one`.
    let nan_stab = SuzukiTable {
        lhs_id: 1,
        rhs_id: 2,
        q_tot: 1.0,
        logts: vec![8.0, 9.0],
        lyerhos: vec![0.0, 1.0],
        has_decay: true,
        has_capture: false,
        decay_rate: vec![f64::NAN; 4],
        decay_nu: vec![0.0; 4],
        capture_rate: vec![],
        capture_nu: vec![],
    };
    assert!(try_eval_suzuki_one(&nan_stab, 0.5, 0.5).is_err());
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

    // `#744.2`: runtime `reaclib_support.f90` 0-ULP parity on `Ni - No = 2` (`neut+neut+he4 -> he6`).
    with_numerics_mode(NumericsMode::Strict, || {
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
    });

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

    // `#1169.2`: `TFactors` and `ratelib` NaN propagation vs `c12o16_fxt` -> 0.
    let tf_nan_lt = TFactors::from_log_t(f64::NAN, 1.0e8);
    assert!(tf_nan_lt.log_t.is_nan());
    let tf_nan = TFactors::from_temp(f64::NAN);
    assert!(tf_nan.t9.is_nan());
    for op in [6, 10, 21, 25, 28] {
        let (fr, _) = eval_analytic_rate(op, &tf_nan);
        assert!(fr.is_nan(), "op_code={op} swallowed NaN: {fr}");
    }
    assert_eq!(eval_analytic_rate(8, &tf_nan), (0.0, 0.0));
    let mut tf_inf_low = TFactors::from_temp(0.05e9);
    tf_inf_low.t9i32 = f64::INFINITY;
    let (_, rr_1212) = eval_analytic_rate(7, &tf_inf_low);
    assert!(rr_1212.is_nan());

    // `#1169.3`: `CoulombInfo` full fields and split AD helpers match public API at 0 ULP.
    with_numerics_mode(NumericsMode::Strict, || {
        let cc = coulomb_set_context_full(
            5.0e8, 1.0e11, 8.698_97, 11.0, 12.0, 24.0, 144.0,
        );
        assert_eq!(cc.temp, 5.0e8);
        assert_eq!(cc.den, 1.0e11);
        assert_eq!(cc.log_t, 8.698_97);
        assert_eq!(cc.log_rho, 11.0);
        assert_eq!(cc.abar, 24.0);
        assert_eq!(cc.z2bar, 144.0);
        assert_eq!(cc.ye, 0.5);
        let cc4 = coulomb_set_context(5.0e8, 1.0e11, 12.0, 24.0);
        assert_eq!(cc4.gamma_e.val.to_bits(), cc.gamma_e.val.to_bits());
        assert_eq!(cc4.rs.val.to_bits(), cc.rs.val.to_bits());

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
