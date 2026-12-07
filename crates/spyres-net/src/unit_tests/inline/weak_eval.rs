// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `crate::weak_eval`.

use spyres_chem::NuclideCatalog;
use spyres_math::{exp10, with_numerics_mode, NumericsMode};

use super::*;
use crate::types::{RATTAB_TEMP_LO, RATTAB_TLO};

#[test]
fn test_weak_low_t_rate_matches_mesa_init_order() {
    let cat = RatesCatalog::builtin();
    let nuclides = NuclideCatalog::builtin_ref();
    let cid = |name: &str| nuclides.get_nuclide_index(name).unwrap() as u16;

    with_numerics_mode(NumericsMode::Strict, || {
        let be7_rate =
            weak_low_t_rate(cat, "r_be7_wk_li7", cid("be7"), cid("li7"), true);
        assert_eq!(be7_rate.to_bits(), 0x3E84_34AE_CB5C_CB90);

        let pp_rate =
            weak_low_t_rate(cat, "r_h1_h1_wk_h2", cid("h1"), cid("h2"), false);
        assert_eq!(pp_rate.to_bits(), (-1.0e-99_f64).to_bits());

        let b8_rate = weak_low_t_rate(
            cat,
            "r_b8_wk_he4_he4",
            cid("b8"),
            cid("he4"),
            false,
        );
        assert_eq!(b8_rate.to_bits(), (-1.0e-99_f64).to_bits());

        let n13_rate =
            weak_low_t_rate(cat, "r_n13_wk_c13", cid("n13"), cid("c13"), false);
        assert_eq!(n13_rate.to_bits(), 0x3F52_FDAC_61EF_833C);

        let o15_rate =
            weak_low_t_rate(cat, "r_o15_wk_n15", cid("o15"), cid("n15"), false);
        assert_eq!(o15_rate.to_bits(), 0x3F77_458B_4A11_2F36);

        let h1_neut_rate =
            weak_low_t_rate(cat, "r_h1_wk_neut", cid("h1"), cid("neut"), true);
        assert_eq!(h1_neut_rate.to_bits(), (-1.0_f64).to_bits());

        let neut_h1_rate = weak_low_t_rate(
            cat,
            "r_neut_wk-minus_h1",
            cid("neut"),
            cid("h1"),
            true,
        );
        assert_eq!(neut_h1_rate.to_bits(), (-1.0_f64).to_bits());

        let mn54_fe54_rate = weak_low_t_rate(
            cat,
            "r_mn54_wk-minus_fe54",
            cid("mn54"),
            cid("fe54"),
            true,
        );
        assert_eq!(mn54_fe54_rate.to_bits(), (-1.0_f64).to_bits());

        assert_eq!(RATTAB_TEMP_LO.to_bits(), 0x4108_69FF_FFFF_FFE9);
        assert_eq!(RATTAB_TEMP_LO.to_bits(), exp10(RATTAB_TLO).to_bits());
    });
}

#[test]
fn test_eval_weak_blended_no_special_propagates_bad_ye_rho_and_qneu() {
    let nuclides = NuclideCatalog::builtin_ref();
    let cid = |name: &str| nuclides.get_nuclide_index(name).unwrap() as u16;
    let weak_info = [cid("n14"), cid("c14")];

    for bad_yr in [0.0, -1.0, f64::NAN] {
        let err = eval_weak_blended_no_special(
            "r_n14_wk_c14",
            weak_info,
            true,
            None,
            1.0,
            bad_yr,
            false,
        )
        .expect_err("bad ye_rho must propagate error instead of silent zero");
        assert!(err.to_string().contains("ye_rho"), "{err}");
    }

    let bad_qneu_tab = WeakTable {
        id: 1,
        lhs_name: String::from("n14"),
        rhs_name: String::from("c14"),
        lhs_id: cid("n14"),
        rhs_id: cid("c14"),
        q_tot: 1.0,
        t9s: vec![0.1, 1.0],
        lyerhos: vec![0.0, 1.0],
        lcapture: vec![0.0; 4],
        ldecay: vec![0.0; 4],
        lneutrino: vec![400.0; 4],
    };
    let err_user = eval_weak_blended_no_special(
        "r_n14_wk_c14",
        weak_info,
        true,
        Some(&bad_qneu_tab),
        0.5,
        1.0,
        false,
    )
    .expect_err("user weak table non-finite Qneu must propagate error");
    assert!(err_user.to_string().contains("Qneu"), "{err_user}");
}

#[test]
fn test_get_weaklib_rates_weaklib_ierr_only_from_final_weaklib_reaction() {
    use std::sync::Arc;

    // `cno_extras.net` contains multiple weak reactions with `weaklib_ids > 0`
    // (plus `!has_weaklib` weak reactions). Upstream `do_eval_weaklib_reaction_info`
    // (`eval_weak.f90:199-304`) overwrites `ierr` on each `ir > 0` reaction and
    // checks weaklib `ierr` only after exiting the `do i = 1, n` loop (while
    // `is_bad(Qneu(i))` errors immediately per reaction at `:295`).
    let mut g = NetGeneralInfo::from_name("cno_extras.net")
        .expect("load cno_extras.net");
    let wk_indices: Vec<usize> = (0..g.num_wk_reactions)
        .filter(|&k| g.weaklib_ids[k] > 0)
        .collect();
    assert!(
        wk_indices.len() >= 2,
        "expected >= 2 weaklib reactions in cno_extras.net, got {}",
        wk_indices.len()
    );
    let k_first = wk_indices[0];
    let k_last = *wk_indices.last().unwrap();
    let isos_first = g.reactions[g.weak_reaction_num[k_first] - 1].weak_isos;
    let isos_last = g.reactions[g.weak_reaction_num[k_last] - 1].weak_isos;
    assert_ne!(isos_first, isos_last);

    let nuclides = NuclideCatalog::builtin_ref();
    let make_tab = |isos: [u16; 2], lneutrino: f64| {
        let e_lhs = nuclides.get_by_id(usize::from(isos[0])).unwrap();
        let e_rhs = nuclides.get_by_id(usize::from(isos[1])).unwrap();
        Arc::new(WeakTable {
            id: 1,
            lhs_name: e_lhs.name.clone(),
            rhs_name: e_rhs.name.clone(),
            lhs_id: isos[0],
            rhs_id: isos[1],
            q_tot: 1.0,
            t9s: vec![0.1, 1.0],
            lyerhos: vec![0.0, 1.0],
            lcapture: vec![-40.0; 4],
            ldecay: vec![-40.0; 4],
            lneutrino: vec![lneutrino; 4],
        })
    };

    let run_eval = |net: &NetGeneralInfo, use_suzuki: bool| {
        let mut w = NetWorkState::new(net);
        let temp = 5.0e8;
        let res = get_weaklib_rates(
            net,
            &mut w,
            temp,
            spyres_math::log10(temp),
            10.0,
            1.0,
            0.5,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            use_suzuki,
        );
        (res, w)
    };

    // Case A: non-last reaction has `lambda < 1e-30` (`Qneu = 0`) and
    // `lneutrino = NaN` with `use_suzuki = false`; later finite weaklib reaction
    // resets `ierr = 0`, so `get_weaklib_rates` must succeed.
    g.set_user_weak_tables(&[make_tab(isos_first, f64::NAN)]);
    let (res_a, w_a) = run_eval(&g, false);
    res_a.expect("non-last NaN-lneutrino weaklib reaction must not error");
    assert_eq!(w_a.wk_qneu[k_first], 0.0);
    assert!(w_a.wk_lambda[k_last].is_finite());

    // Case B: last `ir > 0` reaction has `lneutrino = NaN` with `use_suzuki = false`
    // (even if followed by `ir <= 0` reactions which `cycle` without touching `ierr`);
    // loop exit must return `Err(NetError::IntegrationError(_))`.
    g.set_user_weak_tables(&[make_tab(isos_last, f64::NAN)]);
    let (res_b, _) = run_eval(&g, false);
    let err_b = res_b.expect_err("last weaklib NaN-lneutrino must error");
    assert!(matches!(err_b, NetError::IntegrationError(_)), "{err_b}");

    // Case C: same last `ir > 0` NaN-lneutrino table with `use_suzuki = true`;
    // `eval_weak.f90:251,267` resets `ierr = 0`, so it must succeed.
    let (res_c, w_c) = run_eval(&g, true);
    res_c.expect("use_suzuki=true must reset weaklib ierr=0 on last reaction");
    assert_eq!(w_c.wk_qneu[k_last], 0.0);

    // Case D: non-last reaction with `is_bad(Qneu)` (`lambda >= 1e-30` and
    // overflowing `lneutrino = 400.0`) still fails immediately per reaction
    // (`eval_weak.f90:295`).
    let bad_qneu_first = Arc::new(WeakTable {
        lcapture: vec![0.0; 4],
        ldecay: vec![0.0; 4],
        ..(*make_tab(isos_first, 400.0)).clone()
    });
    g.set_user_weak_tables(&[bad_qneu_first]);
    let (res_d, _) = run_eval(&g, false);
    let err_d = res_d.expect_err("non-last is_bad(Qneu) must still error");
    assert!(err_d.to_string().contains("Qneu"), "{err_d}");
}

#[test]
fn test_eval1_weak_rate_zero_id_ni56_co56_and_unknown_nuclide() {
    let nuclides = NuclideCatalog::builtin_ref();
    let cid_ni56 = nuclides.get_nuclide_index("ni56").unwrap() as u16;
    let cid_co56 = nuclides.get_nuclide_index("co56").unwrap() as u16;

    // `id == 0` maps to upstream `ierr = -1` (`net_derivs.f90:1607`).
    let err_id0 = eval1_weak_rate(
        0,
        "rni56ec_to_fe56",
        [cid_ni56, cid_co56],
        3.0e9,
        0.5,
        1.0e7,
        1.0,
        26.0,
        1.0,
        false,
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err_id0, NetError::InvalidReactionOrIso(_)));

    // Unknown nuclide id returns explicit error instead of panicking.
    let err_cid = eval_weak_blended_no_special(
        "bad_rxn",
        [u16::MAX, cid_co56],
        true,
        None,
        3.0,
        5.0e6,
        false,
    )
    .unwrap_err();
    assert!(matches!(err_cid, NetError::InvalidReactionOrIso(_)));

    let ni_full =
        eval_ni56_ec_rate(3.0e9, 1.0e7, 0.5, 1.0, 26.0, 1.0, false, None)
            .expect("eval_ni56_ec_rate full");
    let ni_half =
        eval_ni56_ec_rate(3.0e9, 1.0e7, 0.5, 1.0, 26.0, 0.5, false, None)
            .expect("eval_ni56_ec_rate half");
    assert!(ni_full.rate > 0.0 && ni_full.rate.is_finite());
    assert_eq!(ni_half.rate.to_bits(), (ni_full.rate * 0.5).to_bits());
    assert_eq!(ni_half.q.to_bits(), ni_full.q.to_bits());
    assert_eq!(ni_half.qneu.to_bits(), ni_full.qneu.to_bits());

    let co_eval =
        eval_co56_ec_rate(3.0e9, 1.0e7, 0.5, 1.0, 26.0, 0.25, false, None)
            .expect("eval_co56_ec_rate");
    assert!(co_eval.rate > 0.0 && co_eval.rate.is_finite());
}
