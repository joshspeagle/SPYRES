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
