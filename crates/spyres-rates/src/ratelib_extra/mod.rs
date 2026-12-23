// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `rates/private/ratelib.f90` subroutines ported verbatim for
//! downstream parity wiring in subsequent PRs.
//!
//! Covers all 110 previously unmapped analytic (`fxt`/`reaclib`/`nacre`/`kunz`/
//! `wk82`/`cf88`/`c96`), JINA REACLIB wrapper, Mazurek (1973) `ni56`
//! electron-capture, N14 electron-capture, and `do_reaclib` helper routines.

pub mod heavy_fxt;
pub mod jina;
pub mod light_and_cno;
pub mod weak_and_utils;

pub use heavy_fxt::{
    rate_al27pg_c96, rate_ar36ag_fxt, rate_ar36ap_fxt, rate_ca40ag_fxt,
    rate_ca40ap_fxt, rate_cl35pg_fxt, rate_co55pg_fxt, rate_cr48ag_fxt,
    rate_cr48ap_fxt, rate_fe52ag_fxt, rate_fe52ap_fxt, rate_fe52ng_fxt,
    rate_fe53ng_fxt, rate_fe54pg_fxt, rate_k39pg_fxt, rate_mg24ag_fxt,
    rate_mg24ap_fxt, rate_mn51pg_fxt, rate_p31pg_fxt, rate_s32ag_fxt,
    rate_s32ap_fxt, rate_sc43pg_fxt, rate_si28ag_fxt, rate_si28ap_fxt,
    rate_ti44ag_fxt, rate_ti44ap_fxt, rate_v47pg_fxt,
};
pub use jina::{
    rate_ar36ag_jina, rate_b8_wk_he4_he4_jina, rate_be7em_jina,
    rate_be7pg_jina, rate_c12c12a_jina, rate_c12c12p_jina, rate_c12o16_jina,
    rate_c12pg_jina, rate_c13an_jina, rate_c13pg_jina, rate_ca40ag_jina,
    rate_co53pg_jina, rate_co54pg_jina, rate_cr48ag_jina, rate_dpg_jina,
    rate_f17ap_jina, rate_f18pa_jina, rate_f19ap_jina, rate_f19pa_jina,
    rate_fe52ag_jina, rate_fe56pg_jina, rate_ga62pg_jina, rate_ga63pg_jina,
    rate_he3he3_jina, rate_he3he4_jina, rate_hep_jina, rate_li7pa_jina,
    rate_mg24ag_jina, rate_n13ap_jina, rate_n13pg_jina, rate_n14pg_jina,
    rate_ne20ag_jina, rate_ne20pg_jina, rate_ne22ag_jina, rate_ne22pg_jina,
    rate_o14ag_jina, rate_o14ap_jina, rate_o15ag_jina, rate_o16ag_jina,
    rate_o16pg_jina, rate_o17pa_jina, rate_o18ag_jina, rate_o18pa_jina,
    rate_o18pg_jina, rate_pep_jina, rate_pp_jina, rate_s32ag_jina,
    rate_si28ag_jina, rate_ti44ag_jina, rate_v44pg_jina, rate_v45pg_jina,
};
pub use light_and_cno::{
    fowthrsh, rate_c12ag_fxt, rate_c12ag_kunz, rate_c12c12_fxt,
    rate_c12c12_fxt_basic, rate_c12c12a_fxt, rate_c12o16_to_mg24_fxt,
    rate_c12o16_to_si28_fxt, rate_c12o16n, rate_c12o16npa, rate_c12o16p,
    rate_c12o16p_fxt, rate_c13an_fxt, rate_f18pa_wk82, rate_f19ap_cf88,
    rate_n14pg_fxt, rate_ne18ap_fxt, rate_ne19pg_fxt, rate_o14ap_fxt,
    rate_o15ag_fxt, rate_o16o16a, rate_o16o16a_fxt, rate_o16o16npad,
    rate_o16o16p_fxt, rate_pp_fxt, rate_tripalf_fxt, rate_tripalf_nacre,
    rate_tripalf_reaclib,
};
pub use weak_and_utils::{
    do_reaclib, mazurek, mazurek_init, n14_electron_capture_rate, MazurekCoeffs,
};

pub(crate) use crate::ratelib::{rnacre, rnacre_rev};

pub(crate) const LOW_T9_CUTOFF: f64 = 1.0e-3;
pub(crate) const FIVE_SIXTHS: f64 = 5.0 / 6.0;

#[inline]
pub(crate) const fn f_neg_mesa(x: f64) -> f64 {
    f64::from_bits(x.to_bits() ^ 0x8000_0000_0000_0000)
}

#[inline]
pub(crate) fn rev_exp_mesa(
    term: f64,
    pre: f64,
    pos_arg: f64,
    t9_inv: f64,
) -> f64 {
    let exp_val =
        spyres_math::exp(f_neg_mesa(spyres_math::f_mul_mesa(pos_arg, t9_inv)));
    let rev = spyres_math::f_mul_mesa(exp_val, pre);
    spyres_math::f_mul_mesa(rev, term)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_rates::eval_reaclib_handle;
    use crate::tfactors::TFactors;
    use crate::types::RatesError;

    #[test]
    fn smoke_light_and_cno_families_respect_cutoffs_and_branches() {
        let tf_sub_pp = TFactors::from_log_t(3.5, 3.162_277_660_168_379_5e3);
        let tf_pp_only = TFactors::from_log_t(5.0, 1.0e5);
        let tf_low_nacre = TFactors::from_log_t(7.3, 1.995_262_314_968_879_6e7);
        let tf_mid = TFactors::from_log_t(9.3, 1.995_262_314_968_879_6e9);
        let tf_hi = TFactors::from_log_t(9.6, 3.981_071_705_534_969e9);

        assert_eq!(rate_pp_fxt(&tf_sub_pp), (0.0, 0.0));
        let (pp_lo, pp_lo_r) = rate_pp_fxt(&tf_pp_only);
        assert!(pp_lo > 0.0 && pp_lo.is_finite() && pp_lo_r == 0.0);
        let (pp_hi, _) = rate_pp_fxt(&tf_hi);
        assert!((pp_hi - 1.158_113_6e-15).abs() < 1e-30);

        assert_eq!(
            rate_tripalf_reaclib(&tf_pp_only, tf_pp_only.temp).unwrap(),
            (0.0, 0.0)
        );
        assert_eq!(rate_tripalf_nacre(&tf_pp_only), (0.0, 0.0));
        assert_eq!(rate_tripalf_fxt(&tf_pp_only), (0.0, 0.0));

        for tf in [&tf_low_nacre, &tf_mid, &tf_hi] {
            let (r_fr, r_rr) = rate_tripalf_reaclib(tf, tf.temp).unwrap();
            let (n_fr, n_rr) = rate_tripalf_nacre(tf);
            let (f_fr, f_rr) = rate_tripalf_fxt(tf);
            assert!(r_fr > 0.0 && r_rr >= 0.0 && r_fr.is_finite());
            assert!(n_fr > 0.0 && n_rr >= 0.0 && n_fr.is_finite());
            assert!(f_fr > 0.0 && f_rr >= 0.0 && f_fr.is_finite());
        }

        let (mg_fr, _) = rate_c12o16_to_mg24_fxt(&tf_mid);
        let (si_fr, _) = rate_c12o16_to_si28_fxt(&tf_mid);
        let (p_fr, _) = rate_c12o16p_fxt(&tf_mid);
        assert_eq!(mg_fr, si_fr);
        assert_eq!(mg_fr, p_fr);
        assert!(mg_fr > 0.0);

        let (n_c, p_c, a_c) = rate_c12o16npa(&tf_mid);
        assert_eq!(n_c, rate_c12o16n(&tf_mid));
        assert_eq!(p_c, rate_c12o16p(&tf_mid));
        assert!(a_c.0 > 0.0);

        let (oa_fxt, _) = rate_o16o16a_fxt(&tf_mid);
        let (op_fxt, _) = rate_o16o16p_fxt(&tf_mid);
        assert!(((oa_fxt / 0.56) - (op_fxt / 0.34)).abs() <= 1e-12 * oa_fxt);

        let (on, op, oa, od) = rate_o16o16npad(&tf_mid);
        assert_eq!(oa, rate_o16o16a(&tf_mid));
        assert!(on.0 > 0.0 && op.0 > 0.0 && od.0 >= 0.0);
        assert!((fowthrsh(0.0) - 0.5).abs() < 1e-15);
        assert!(fowthrsh(-5.0) > 0.999 && fowthrsh(5.0) < 1e-3);

        for f in [
            rate_c12ag_fxt,
            rate_c12ag_kunz,
            rate_c12c12_fxt,
            rate_c12c12_fxt_basic,
            rate_c12c12a_fxt,
            rate_c13an_fxt,
            rate_n14pg_fxt,
            rate_o14ap_fxt,
            rate_o15ag_fxt,
            rate_f18pa_wk82,
            rate_f19ap_cf88,
            rate_ne18ap_fxt,
            rate_ne19pg_fxt,
        ] {
            assert_eq!(f(&tf_pp_only), (0.0, 0.0));
            let (fr, rr) = f(&tf_hi);
            assert!(fr.is_finite() && fr > 0.0 && rr.is_finite() && rr >= 0.0);
        }
        assert_eq!(rate_c12c12_fxt(&tf_mid), rate_c12c12_fxt_basic(&tf_mid));
        assert!(rate_c12c12a_fxt(&tf_low_nacre).0 >= 0.0);
        assert!(rate_c12c12a_fxt(&tf_mid).0 > 0.0);
    }

    #[test]
    fn smoke_heavy_fxt_rates_positive_finite_and_cutoffs() {
        let tf_off = TFactors::from_log_t(5.0, 1.0e5);
        let tf_mid = TFactors::from_log_t(9.3, 1.995_262_314_968_879_6e9);
        let tf_hi = TFactors::from_log_t(10.1, 1.258_925_411_794_166_2e10);

        let all_heavy: &[fn(&TFactors) -> (f64, f64)] = &[
            rate_mg24ag_fxt,
            rate_mg24ap_fxt,
            rate_al27pg_c96,
            rate_si28ag_fxt,
            rate_si28ap_fxt,
            rate_p31pg_fxt,
            rate_s32ag_fxt,
            rate_s32ap_fxt,
            rate_cl35pg_fxt,
            rate_ar36ag_fxt,
            rate_ar36ap_fxt,
            rate_k39pg_fxt,
            rate_ca40ag_fxt,
            rate_ca40ap_fxt,
            rate_sc43pg_fxt,
            rate_ti44ag_fxt,
            rate_ti44ap_fxt,
            rate_v47pg_fxt,
            rate_cr48ag_fxt,
            rate_cr48ap_fxt,
            rate_mn51pg_fxt,
            rate_fe52ag_fxt,
            rate_fe52ap_fxt,
            rate_fe52ng_fxt,
            rate_fe53ng_fxt,
            rate_fe54pg_fxt,
            rate_co55pg_fxt,
        ];
        for f in all_heavy {
            assert_eq!(f(&tf_off), (0.0, 0.0));
            let (fr_m, rr_m) = f(&tf_mid);
            assert!(
                fr_m.is_finite()
                    && fr_m > 0.0
                    && rr_m.is_finite()
                    && rr_m >= 0.0
            );
            let (fr_h, rr_h) = f(&tf_hi);
            assert!(
                fr_h.is_finite()
                    && fr_h > 0.0
                    && rr_h.is_finite()
                    && rr_h >= 0.0
            );
        }
    }

    #[test]
    fn smoke_weak_mazurek_and_do_reaclib_invariants() {
        let tf_lo = TFactors::from_log_t(6.5, 3.162_277_660_168_379_5e6);
        let tf_ok = TFactors::from_log_t(9.0, 1.0e9);
        assert_eq!(
            do_reaclib(&tf_lo, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0).unwrap(),
            0.0
        );
        let val =
            do_reaclib(&tf_ok, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0).unwrap();
        assert!((val - spyres_math::exp(1.0)).abs() < 1e-14);
        assert!(matches!(
            do_reaclib(&tf_ok, f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            Err(RatesError::InvalidTableData(_))
        ));
        assert!(matches!(
            do_reaclib(&tf_ok, f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            Err(RatesError::InvalidTableData(_))
        ));

        let coeffs = mazurek_init();
        assert_eq!(mazurek(&coeffs, 1.0e9, 1.0e9, 1.0, 0.5), (0.0, 0.0));
        assert_eq!(mazurek(&coeffs, 4.0e9, 1.0e5, 1.0, 0.5), (0.0, 0.0));

        // Exact knot reproduction check across Mazurek's (1973) T9 and log10(rho*Ye) grids.
        let expected_log_r = [
            [-3.98, -2.84, -1.41, 0.20, 1.89, 3.63],
            [-3.45, -2.62, -1.32, 0.22, 1.89, 3.63],
            [-2.68, -2.30, -1.19, 0.27, 1.91, 3.62],
            [-2.04, -1.87, -1.01, 0.34, 1.94, 3.62],
            [-1.50, -1.41, -0.80, 0.45, 1.99, 3.60],
            [-1.00, -0.95, -0.54, 0.60, 2.06, 3.58],
            [-0.52, -0.49, -0.21, 0.79, 2.15, 3.55],
        ];
        for (j, &t9) in coeffs.tv.iter().enumerate() {
            for (k, &r_knot) in coeffs.rv.iter().enumerate() {
                let bden = spyres_math::exp10(r_knot) * 2.0;
                let (rn, sn) = mazurek(&coeffs, t9 * 1.0e9, bden, 1.0, 0.5);
                assert!(
                    (spyres_math::log10(rn) - expected_log_r[j][k]).abs()
                        < 1e-12
                );
                assert!(sn > 0.0 && sn.is_finite());
            }
        }

        let r_nondeg = n14_electron_capture_rate(1.0e9, 1.0e4, 2.0);
        let r_deg = n14_electron_capture_rate(1.0e8, 1.0e10, 2.0);
        assert!(r_nondeg > 0.0 && r_nondeg.is_finite());
        assert!(r_deg > r_nondeg && r_deg.is_finite());
    }

    #[test]
    fn smoke_all_51_jina_wrappers_resolve_cleanly() {
        let tf = TFactors::from_log_t(9.0, 1.0e9);
        let tf_lo = TFactors::from_log_t(6.0, 1.0e6);

        for f in [
            rate_pp_jina,
            rate_pep_jina,
            rate_hep_jina,
            rate_be7em_jina,
            rate_b8_wk_he4_he4_jina,
        ] {
            let (fr, rr) = f(&tf);
            assert!(fr.is_finite() && fr > 0.0 && rr.is_finite() && rr >= 0.0);
        }
        assert!(rate_pp_jina(&tf_lo).0 > 0.0);

        let strong_jina: &[(
            &str,
            fn(&TFactors) -> Result<(f64, f64), RatesError>,
        )] = &[
            ("dpg", rate_dpg_jina),
            ("he3he3", rate_he3he3_jina),
            ("he3he4", rate_he3he4_jina),
            ("li7pa", rate_li7pa_jina),
            ("be7pg", rate_be7pg_jina),
            ("c12pg", rate_c12pg_jina),
            ("c12c12p", rate_c12c12p_jina),
            ("c12c12a", rate_c12c12a_jina),
            ("c12o16", rate_c12o16_jina),
            ("c13pg", rate_c13pg_jina),
            ("c13an", rate_c13an_jina),
            ("n13pg", rate_n13pg_jina),
            ("n13ap", rate_n13ap_jina),
            ("n14pg", rate_n14pg_jina),
            ("o14ap", rate_o14ap_jina),
            ("o14ag", rate_o14ag_jina),
            ("o15ag", rate_o15ag_jina),
            ("o16pg", rate_o16pg_jina),
            ("o16ag", rate_o16ag_jina),
            ("o17pa", rate_o17pa_jina),
            ("o18pa", rate_o18pa_jina),
            ("o18pg", rate_o18pg_jina),
            ("o18ag", rate_o18ag_jina),
            ("f17ap", rate_f17ap_jina),
            ("f18pa", rate_f18pa_jina),
            ("f19pa", rate_f19pa_jina),
            ("f19ap", rate_f19ap_jina),
            ("ne20pg", rate_ne20pg_jina),
            ("ne20ag", rate_ne20ag_jina),
            ("ne22pg", rate_ne22pg_jina),
            ("ne22ag", rate_ne22ag_jina),
            ("mg24ag", rate_mg24ag_jina),
            ("si28ag", rate_si28ag_jina),
            ("s32ag", rate_s32ag_jina),
            ("ar36ag", rate_ar36ag_jina),
            ("ca40ag", rate_ca40ag_jina),
            ("ti44ag", rate_ti44ag_jina),
            ("cr48ag", rate_cr48ag_jina),
            ("v44pg", rate_v44pg_jina),
            ("v45pg", rate_v45pg_jina),
            ("co53pg", rate_co53pg_jina),
            ("co54pg", rate_co54pg_jina),
            ("ga62pg", rate_ga62pg_jina),
            ("ga63pg", rate_ga63pg_jina),
            ("fe52ag", rate_fe52ag_jina),
            ("fe56pg", rate_fe56pg_jina),
        ];
        for (name, f) in strong_jina {
            assert_eq!(f(&tf_lo).unwrap(), (0.0, 0.0), "{name} below min_T9");
            let (fr, rr) =
                f(&tf).unwrap_or_else(|e| panic!("{name} failed at T9=1: {e}"));
            assert!(
                fr.is_finite() && fr > 0.0 && rr.is_finite() && rr >= 0.0,
                "{name}: fr={fr}, rr={rr}"
            );
        }

        let (fa, _, ra, _) =
            eval_reaclib_handle("r_c12_o16_to_he4_mg24", tf.t9, true).unwrap();
        let (fp, _, rp, _) =
            eval_reaclib_handle("r_c12_o16_to_h1_al27", tf.t9, true).unwrap();
        assert_eq!(rate_c12o16_jina(&tf).unwrap(), (fa + fp, ra + rp));
    }

    #[test]
    fn cubic_fxt_and_mazurek_preserve_mesa_minsd_maxsd_nan_semantics() {
        // `ratelib.o`: `__ratelib_MOD_rate_si28ag_fxt` uses `minsd 10.0, %xmm0(tf.t9)`,
        // so `NaN` in `tf.t9` lowers `z = f_min_mesa(NaN, 10.0) = 10.0`, while all
        // remaining `tf.*` fields stay finite (or test `NaN` equality directly).
        let mut tf_nan_t9 = TFactors::from_log_t(9.0, 10.0e9);
        let mut tf_ten = tf_nan_t9;
        tf_nan_t9.t9 = f64::NAN;
        tf_ten.t9 = 10.0;
        let (fr_nan, rr_nan) = rate_si28ag_fxt(&tf_nan_t9);
        let (fr_ten, rr_ten) = rate_si28ag_fxt(&tf_ten);
        assert_eq!(fr_nan.to_bits(), fr_ten.to_bits());
        assert_eq!(rr_nan.to_bits(), rr_ten.to_bits());

        // `ratelib.o`: `__ratelib_MOD_mazurek` uses `minsd 1.4e10, %xmm0(btemp)` (`0xaa5`),
        // `minsd 11.0, %xmm0` (`0xada`), and `maxsd 6.0, %xmm0` (`0xae2`), so `NaN`
        // `btemp` / `bden` clamp to `(14.0, 11.0)` rather than propagating `NaN`.
        let coeffs = mazurek_init();
        let (rn_ref, sn_ref) = mazurek(&coeffs, 1.4e10, 2.0e11, 1.0, 0.5);
        let (rn_nan_t, sn_nan_t) = mazurek(&coeffs, f64::NAN, 2.0e11, 1.0, 0.5);
        assert_eq!(rn_nan_t.to_bits(), rn_ref.to_bits());
        assert_eq!(sn_nan_t.to_bits(), sn_ref.to_bits());
        let (rn_nan_rho, sn_nan_rho) =
            mazurek(&coeffs, 1.4e10, f64::NAN, 1.0, 0.5);
        assert_eq!(rn_nan_rho.to_bits(), rn_ref.to_bits());
        assert_eq!(sn_nan_rho.to_bits(), sn_ref.to_bits());
    }

    #[test]
    fn reaclib_handle_formatter_matches_reaclib_support_branches() {
        use jina::{format_reaclib_handle, get1_reaction_handle};

        // `one_one` (`reaclib_support.f90:584-597`)
        assert_eq!(
            format_reaclib_handle(&["be7"], &["li7"]).unwrap(),
            "r_be7_wk_li7"
        );
        assert_eq!(
            format_reaclib_handle(&["c14"], &["n14"]).unwrap(),
            "r_c14_wk-minus_n14"
        );
        assert_eq!(
            format_reaclib_handle(&["c12"], &["c13"]).unwrap(),
            "r_c12_to_c13"
        );

        // `one_two` (`_wk_h1`, `_wk_he4`, `out1 == out2` guard; `reaclib_support.f90:599-626`)
        assert_eq!(
            format_reaclib_handle(&["o13"], &["h1", "c12"]).unwrap(),
            "r_o13_wk_h1_c12"
        );
        assert_eq!(
            format_reaclib_handle(&["o15"], &["he4", "b11"]).unwrap(),
            "r_o15_wk_he4_b11"
        );
        assert_eq!(
            format_reaclib_handle(&["b8"], &["he4", "he4"]).unwrap(),
            "r_b8_to_he4_he4"
        );
        assert_eq!(
            format_reaclib_handle(&["n13"], &["h1", "c12"]).unwrap(),
            "r_n13_gp_c12"
        );

        // `ec_flag` / `wk_flag` / `reverse` (`reaclib_support.f90:430-509`)
        assert_eq!(
            get1_reaction_handle(&["h1", "h1"], &["h2"], false, 'e').unwrap(),
            "r_h1_h1_ec_h2"
        );
        assert_eq!(
            get1_reaction_handle(&["h1", "h1"], &["h2"], false, 'w').unwrap(),
            "r_h1_h1_wk_h2"
        );
        assert_eq!(
            get1_reaction_handle(&["h1", "he3"], &["he4"], false, 'w').unwrap(),
            "r_h1_he3_wk_he4"
        );
        assert_eq!(
            get1_reaction_handle(&["h1", "h1"], &["h2"], true, 'e').unwrap(),
            ""
        );
        assert_eq!(
            get1_reaction_handle(&["h1", "c12"], &["n13"], true, '-').unwrap(),
            "r_n13_gp_c12"
        );
        assert_eq!(
            get1_reaction_handle(&["o13"], &["h1", "c12"], true, '-').unwrap(),
            "r_h1_c12_to_o13"
        );
    }
}
