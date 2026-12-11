// SPDX-License-Identifier: GPL-3.0-or-later
//! The `select case(ir)` of `set_raw_rate` (`rates/private/raw_rates.f90:
//! 121-770`) and the `ratelib` routines it names
//! (`rates/private/ratelib.f90`).
//!
//! Upstream selects on the reaction id parameters of `rates_def`
//! (`ir_he4_he4_he4_to_c12`, `ir1212`, ...), each of which is the id of the
//! reaction named by the parameter without its leading `i`; the cases here
//! match on that name.

use crate::rates_api::reaction_handle;
use crate::types::RatesError;

/// One branch of `set_raw_rate`'s `select case(ir)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawRateCase {
    /// `call do1(rate_fcn)`: the forward rate `fr` of the named routine.
    Do1(&'static str),
    /// `call do1_reverse(rate_fcn)`: the reverse rate `rr`.
    Do1Reverse(&'static str),
    /// `raw_rate = -1`.
    Null,
    /// `case default`: `do_default`, the REACLIB rate of `reaction_Name(ir)`.
    Default,
}

/// A `ratelib` routine named by [`RawRateCase::Do1`] or
/// [`RawRateCase::Do1Reverse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateFcn {
    /// An analytic routine, evaluated by
    /// [`crate::ratelib::eval_analytic_rate`] with this code.
    Analytic(u8),
    /// A routine whose body is one `jina_reaclib_<n>_<m>(ins, outs, tf, fr,
    /// rr, str)` call, or `(..., tf, rr, fr, str)` when `swapped`.
    Jina {
        /// The `i*` isotopes, in argument order.
        ins: &'static [&'static str],
        /// The `o*` isotopes, in argument order.
        outs: &'static [&'static str],
        /// Whether the routine passes its `rr` as the callee's `fr`.
        swapped: bool,
    },
    /// `rate_fe54a_jina` (`ratelib.f90:3313-3323`): the sum of `rate_fe54ag_jina`,
    /// `rate_fe54an_jina` and `rate_fe54ap_jina`.
    Fe54aJina,
    /// `rate_o16o16_jina` (`ratelib.f90:1825-1834`): the sum of
    /// `rate_o16o16a_jina` and `rate_o16o16p_jina`.
    O16o16Jina,
}

/// The branch `set_raw_rate` takes for the reaction named `name`.
// One arm per `case` of upstream's `select case`, so that each cites its line.
#[allow(clippy::match_same_arms)]
#[must_use]
pub fn select_case(name: &str) -> RawRateCase {
    match name.trim_end() {
        // raw_rates.f90:123
        "r_he4_he4_he4_to_c12" => RawRateCase::Do1("rate_tripalf_jina"),
        // raw_rates.f90:126
        "r_c12_to_he4_he4_he4" => RawRateCase::Do1Reverse("rate_tripalf_jina"),
        // raw_rates.f90:129
        "r_c12_ag_o16" => RawRateCase::Do1("rate_c12ag_jina"),
        // raw_rates.f90:135
        "r1212" => RawRateCase::Do1("rate_c12c12_fxt_multi"),
        // raw_rates.f90:139
        "r1216" => RawRateCase::Do1("rate_c12o16_fxt"),
        // raw_rates.f90:142
        "r1616" => RawRateCase::Do1("rate_o16o16_jina"),
        // raw_rates.f90:145
        "r1216_to_mg24" => RawRateCase::Do1("rate_c12o16a_jina"),
        // raw_rates.f90:148
        "r1216_to_si28" => RawRateCase::Do1("rate_c12o16p_jina"),
        // raw_rates.f90:151
        "r1616a" => RawRateCase::Do1("rate_o16o16a_jina"),
        // raw_rates.f90:154
        "r1616g" => RawRateCase::Do1("rate_o16o16g_fxt"),
        // raw_rates.f90:158
        "r1616p_aux" => RawRateCase::Do1("rate_o16o16p_jina"),
        // raw_rates.f90:161
        "r1616ppa" => RawRateCase::Do1("rate_o16o16p_jina"),
        // raw_rates.f90:164
        "r1616ppg" => RawRateCase::Do1("rate_o16o16p_jina"),
        // raw_rates.f90:167
        "r_he3_ag_be7" => RawRateCase::Do1("rate_he3he4_nacre"),
        // raw_rates.f90:170
        "r34_pp2" => RawRateCase::Do1("rate_he3he4_nacre"),
        // raw_rates.f90:173
        "r34_pp3" => RawRateCase::Do1("rate_he3he4_nacre"),
        // raw_rates.f90:176
        "r_b8_gp_be7" => RawRateCase::Do1Reverse("rate_be7pg_nacre"),
        // raw_rates.f90:180
        "r_be7_wk_li7" => RawRateCase::Do1("rate_be7em_fxt"),
        // raw_rates.f90:184
        "r_c12_pg_n13" => RawRateCase::Do1("rate_c12pg_nacre"),
        // raw_rates.f90:187
        "r_c13_pg_n14" => RawRateCase::Do1("rate_c13pg_nacre"),
        // raw_rates.f90:190
        "r_f17_gp_o16" => RawRateCase::Do1Reverse("rate_o16pg_nacre"),
        // raw_rates.f90:193
        "r_f19_pa_o16" => RawRateCase::Do1("rate_f19pa_nacre"),
        // raw_rates.f90:196
        "r_h2_be7_to_h1_he4_he4" => RawRateCase::Do1("rate_be7dp_jina"),
        // raw_rates.f90:199
        "r_h2_h2_to_he4" => RawRateCase::Do1("rate_ddg_jina"),
        // raw_rates.f90:202
        "r_h2_he3_to_h1_he4" => RawRateCase::Do1("rate_he3d_jina"),
        // raw_rates.f90:205
        "r_h2_pg_he3" => RawRateCase::Do1("rate_dpg_nacre"),
        // raw_rates.f90:208
        "r_he3_be7_to_h1_h1_he4_he4" => RawRateCase::Do1("rate_be7he3_jina"),
        // raw_rates.f90:211
        "r_he3_he3_to_h1_h1_he4" => RawRateCase::Do1("rate_he3he3_nacre"),
        // raw_rates.f90:214
        "r_h1_h1_he4_to_he3_he3" => {
            RawRateCase::Do1Reverse("rate_he3he3_nacre")
        }
        // raw_rates.f90:217
        "r_li7_pa_he4" => RawRateCase::Do1("rate_li7pa_nacre"),
        // raw_rates.f90:220
        "r_he4_ap_li7" => RawRateCase::Do1Reverse("rate_li7pa_nacre"),
        // raw_rates.f90:223
        "r_n13_gp_c12" => RawRateCase::Do1Reverse("rate_c12pg_nacre"),
        // raw_rates.f90:226
        "r_n13_pg_o14" => RawRateCase::Do1("rate_n13pg_nacre"),
        // raw_rates.f90:229
        "r_n14_gp_c13" => RawRateCase::Do1Reverse("rate_c13pg_nacre"),
        // raw_rates.f90:232
        "r_n14_pg_o15" => RawRateCase::Do1("rate_n14pg_nacre"),
        // raw_rates.f90:235
        "r_n15_ap_o18" => RawRateCase::Do1Reverse("rate_o18pa_nacre"),
        // raw_rates.f90:238
        "r_ne20_ga_o16" => RawRateCase::Do1Reverse("rate_o16ag_nacre"),
        // raw_rates.f90:241
        "r_o14_gp_n13" => RawRateCase::Do1Reverse("rate_n13pg_nacre"),
        // raw_rates.f90:244
        "r_o15_gp_n14" => RawRateCase::Do1Reverse("rate_n14pg_nacre"),
        // raw_rates.f90:247
        "r_o16_ag_ne20" => RawRateCase::Do1("rate_o16ag_nacre"),
        // raw_rates.f90:250
        "r_o16_ap_f19" => RawRateCase::Do1Reverse("rate_f19pa_nacre"),
        // raw_rates.f90:253
        "r_o16_pg_f17" => RawRateCase::Do1("rate_o16pg_nacre"),
        // raw_rates.f90:256
        "r_o18_pa_n15" => RawRateCase::Do1("rate_o18pa_nacre"),
        // raw_rates.f90:259
        "ral27pa_aux" => RawRateCase::Do1Reverse("rate_mg24ap_jina"),
        // raw_rates.f90:262
        "ral27pg_aux" => RawRateCase::Do1("rate_al27pg_jina"),
        // raw_rates.f90:265
        "rar36ap_aux" => RawRateCase::Do1("rate_ar36ap_jina"),
        // raw_rates.f90:268
        "rar36ap_to_ca40" => RawRateCase::Do1("rate_ar36ap_jina"),
        // raw_rates.f90:271
        "rar36gp_aux" => RawRateCase::Do1Reverse("rate_cl35pg_jina"),
        // raw_rates.f90:274
        "rar36gp_to_s32" => RawRateCase::Do1Reverse("rate_cl35pg_jina"),
        // raw_rates.f90:277
        "rbe7ec_li7_aux" => RawRateCase::Do1("rate_be7em_fxt"),
        // raw_rates.f90:280
        "rbe7pg_b8_aux" => RawRateCase::Do1("rate_be7pg_nacre"),
        // raw_rates.f90:283
        "rc12_to_c13" => RawRateCase::Do1("rate_c12pg_nacre"),
        // raw_rates.f90:286
        "rc12_to_n14" => RawRateCase::Do1("rate_c12pg_nacre"),
        // raw_rates.f90:289
        "rc12ap_aux" => RawRateCase::Do1Reverse("rate_n15pa_jina"),
        // raw_rates.f90:292
        "rc12ap_to_o16" => RawRateCase::Do1Reverse("rate_n15pa_jina"),
        // raw_rates.f90:295
        "rca40ap_aux" => RawRateCase::Do1("rate_ca40ap_jina"),
        // raw_rates.f90:298
        "rca40ap_to_ti44" => RawRateCase::Do1("rate_ca40ap_jina"),
        // raw_rates.f90:301
        "rca40gp_aux" => RawRateCase::Do1Reverse("rate_k39pg_jina"),
        // raw_rates.f90:304
        "rca40gp_to_ar36" => RawRateCase::Do1Reverse("rate_k39pg_jina"),
        // raw_rates.f90:307
        "rcl35pa_aux" => RawRateCase::Do1Reverse("rate_s32ap_jina"),
        // raw_rates.f90:310
        "rcl35pg_aux" => RawRateCase::Do1("rate_cl35pg_jina"),
        // raw_rates.f90:313
        "rco55gprot_aux" => RawRateCase::Do1Reverse("rate_fe54pg_jina"),
        // raw_rates.f90:316
        "rco55pg_aux" => RawRateCase::Do1("rate_co55pg_jina"),
        // raw_rates.f90:319
        "rco55protg_aux" => RawRateCase::Do1("rate_co55pg_jina"),
        // raw_rates.f90:322
        "rcr48ap_aux" => RawRateCase::Do1("rate_cr48ap_jina"),
        // raw_rates.f90:325
        "rcr48ap_to_fe52" => RawRateCase::Do1("rate_cr48ap_jina"),
        // raw_rates.f90:328
        "rcr48gp_aux" => RawRateCase::Do1Reverse("rate_v47pg_jina"),
        // raw_rates.f90:331
        "rcr48gp_to_ti44" => RawRateCase::Do1Reverse("rate_v47pg_jina"),
        // raw_rates.f90:334
        "rf19pg_aux" => RawRateCase::Do1("rate_f19pg_jina"),
        // raw_rates.f90:337
        "rfe52ap_aux" => RawRateCase::Do1("rate_fe52ap_jina"),
        // raw_rates.f90:340
        "rfe52ap_to_ni56" => RawRateCase::Do1("rate_fe52ap_jina"),
        // raw_rates.f90:343
        "rfe52aprot_aux" => RawRateCase::Do1("rate_fe52ap_jina"),
        // raw_rates.f90:346
        "rfe52aprot_to_fe54" => RawRateCase::Do1("rate_fe52ap_jina"),
        // raw_rates.f90:349
        "rfe52aprot_to_ni56" => RawRateCase::Do1("rate_fe52ap_jina"),
        // raw_rates.f90:352
        "rfe52gp_aux" => RawRateCase::Do1Reverse("rate_mn51pg_jina"),
        // raw_rates.f90:355
        "rfe52gp_to_cr48" => RawRateCase::Do1Reverse("rate_mn51pg_jina"),
        // raw_rates.f90:358
        "rfe52neut_to_fe54" => RawRateCase::Null,
        // raw_rates.f90:361
        "rfe52ng_aux" => RawRateCase::Do1("rate_fe52ng_jina"),
        // raw_rates.f90:364
        "rfe53gn_aux" => RawRateCase::Do1Reverse("rate_fe52ng_jina"),
        // raw_rates.f90:367
        "rfe53ng_aux" => RawRateCase::Do1("rate_fe53ng_jina"),
        // raw_rates.f90:370
        "rfe54a_to_ni56" => RawRateCase::Do1("rate_fe54a_jina"),
        // raw_rates.f90:373
        "rfe54an_aux" => RawRateCase::Do1("rate_fe54an_jina"),
        // raw_rates.f90:376
        "rfe54an_to_ni56" => RawRateCase::Do1("rate_fe54an_jina"),
        // raw_rates.f90:379
        "rfe54aprot_to_fe56" => RawRateCase::Do1("rate_fe54ap_jina"),
        // raw_rates.f90:382
        "rfe54g_to_fe52" => RawRateCase::Do1Reverse("rate_fe53ng_jina"),
        // raw_rates.f90:385
        "rfe54ng_aux" => RawRateCase::Do1("rate_fe54ng_jina"),
        // raw_rates.f90:388
        "rfe54ng_to_fe56" => RawRateCase::Null,
        // raw_rates.f90:391
        "rfe54prot_to_fe52" => RawRateCase::Null,
        // raw_rates.f90:394
        "rfe54prot_to_ni56" => RawRateCase::Null,
        // raw_rates.f90:397
        "rfe54protg_aux" => RawRateCase::Do1("rate_fe54pg_jina"),
        // raw_rates.f90:400
        "rfe55gn_aux" => RawRateCase::Do1Reverse("rate_fe54ng_jina"),
        // raw_rates.f90:403
        "rfe55ng_aux" => RawRateCase::Do1("rate_fe55ng_jina"),
        // raw_rates.f90:406
        "rfe56ec_fake_to_mn56" => RawRateCase::Null,
        // raw_rates.f90:409
        "rfe56ec_fake_to_mn57" => RawRateCase::Null,
        // raw_rates.f90:412
        "rfe56ec_fake_to_cr56" => RawRateCase::Null,
        // raw_rates.f90:415
        "rfe56ec_fake_to_cr57" => RawRateCase::Null,
        // raw_rates.f90:418
        "rfe56ec_fake_to_cr58" => RawRateCase::Null,
        // raw_rates.f90:421
        "rfe56ec_fake_to_cr59" => RawRateCase::Null,
        // raw_rates.f90:424
        "rfe56ec_fake_to_cr60" => RawRateCase::Null,
        // raw_rates.f90:427
        "rfe56ec_fake_to_cr61" => RawRateCase::Null,
        // raw_rates.f90:430
        "rfe56ec_fake_to_cr62" => RawRateCase::Null,
        // raw_rates.f90:433
        "rfe56ec_fake_to_cr63" => RawRateCase::Null,
        // raw_rates.f90:436
        "rfe56ec_fake_to_cr64" => RawRateCase::Null,
        // raw_rates.f90:439
        "rfe56ec_fake_to_cr65" => RawRateCase::Null,
        // raw_rates.f90:442
        "rfe56ec_fake_to_cr66" => RawRateCase::Null,
        // raw_rates.f90:445
        "rfe56ee_to_ni56" => RawRateCase::Null,
        // raw_rates.f90:448
        "rfe56gn_aux" => RawRateCase::Do1Reverse("rate_fe55ng_jina"),
        // raw_rates.f90:451
        "rfe56gn_to_fe54" => RawRateCase::Null,
        // raw_rates.f90:454
        "rfe56prot_to_fe54" => RawRateCase::Null,
        // raw_rates.f90:457
        "rh2_protg_aux" => RawRateCase::Do1("rate_dpg_fxt"),
        // raw_rates.f90:460
        "rh2g_neut_aux" => RawRateCase::Do1Reverse("rate_png_fxt"),
        // raw_rates.f90:463
        "rhe3_neutg_aux" => RawRateCase::Do1("rate_he3ng_fxt"),
        // raw_rates.f90:466
        "rhe3gprot_aux" => RawRateCase::Do1Reverse("rate_dpg_fxt"),
        // raw_rates.f90:469
        "rhe4_breakup" => RawRateCase::Null,
        // raw_rates.f90:472
        "rhe4_rebuild" => RawRateCase::Null,
        // raw_rates.f90:475
        "rhe4g_neut_aux" => RawRateCase::Do1Reverse("rate_he3ng_fxt"),
        // raw_rates.f90:478
        "rk39pa_aux" => RawRateCase::Do1Reverse("rate_ar36ap_jina"),
        // raw_rates.f90:481
        "rk39pg_aux" => RawRateCase::Do1("rate_k39pg_jina"),
        // raw_rates.f90:484
        "rmg24ap_aux" => RawRateCase::Do1("rate_mg24ap_jina"),
        // raw_rates.f90:487
        "rmg24ap_to_si28" => RawRateCase::Do1("rate_mg24ap_jina"),
        // raw_rates.f90:490
        "rmg24gp_aux" => RawRateCase::Do1Reverse("rate_na23pg_jina"),
        // raw_rates.f90:493
        "rmg24gp_to_ne20" => RawRateCase::Do1Reverse("rate_na23pg_jina"),
        // raw_rates.f90:496
        "rmn51pg_aux" => RawRateCase::Do1("rate_mn51pg_jina"),
        // raw_rates.f90:499
        "rn14_to_c12" => RawRateCase::Do1("rate_n14pg_nacre"),
        // raw_rates.f90:502
        "rn14_to_n15" => RawRateCase::Do1("rate_n14pg_nacre"),
        // raw_rates.f90:505
        "rn14_to_o16" => RawRateCase::Do1("rate_n14pg_nacre"),
        // raw_rates.f90:508
        "rn14ag_lite" => RawRateCase::Do1("rate_n14ag_jina"),
        // raw_rates.f90:511
        "rn14ag_to_o18" => RawRateCase::Do1("rate_n14ag_jina"),
        // raw_rates.f90:514
        "rn14gc12" => RawRateCase::Do1Reverse("rate_c13pg_nacre"),
        // raw_rates.f90:517
        "rn14pg_aux" => RawRateCase::Do1("rate_n14pg_nacre"),
        // raw_rates.f90:520
        "rn15pa_aux" => RawRateCase::Do1("rate_n15pa_jina"),
        // raw_rates.f90:523
        "rn15pg_aux" => RawRateCase::Do1("rate_n15pg_jina"),
        // raw_rates.f90:526
        "rna23pa_aux" => RawRateCase::Do1("rate_na23pa_jina"),
        // raw_rates.f90:529
        "rna23pg_aux" => RawRateCase::Do1("rate_na23pg_jina"),
        // raw_rates.f90:532
        "rne18ag_to_mg24" => RawRateCase::Do1("rate_ne18ag_jina"),
        // raw_rates.f90:535
        "rne18ap_to_mg22" => RawRateCase::Do1("rate_ne18ap_jina"),
        // raw_rates.f90:538
        "rne18ap_to_mg24" => RawRateCase::Do1("rate_ne18ap_jina"),
        // raw_rates.f90:541
        "rne19pg_to_mg22" => RawRateCase::Do1("rate_ne19pg_jina"),
        // raw_rates.f90:544
        "rne19pg_to_mg24" => RawRateCase::Do1("rate_ne19pg_jina"),
        // raw_rates.f90:547
        "rne20ap_aux" => RawRateCase::Do1("rate_ne20ap_jina"),
        // raw_rates.f90:550
        "rne20ap_to_mg24" => RawRateCase::Do1("rate_ne20ap_jina"),
        // raw_rates.f90:553
        "rne20gp_aux" => RawRateCase::Do1Reverse("rate_f19pg_jina"),
        // raw_rates.f90:556
        "rne20gp_to_o16" => RawRateCase::Do1Reverse("rate_f19pg_jina"),
        // raw_rates.f90:559
        "rne20pg_to_mg22" => RawRateCase::Do1("rate_ne20pg_nacre"),
        // raw_rates.f90:562
        "rne20pg_to_mg24" => RawRateCase::Do1("rate_ne20pg_nacre"),
        // raw_rates.f90:565
        "rneut_to_prot" => RawRateCase::Null,
        // raw_rates.f90:568
        "rni56ec_to_fe54" => RawRateCase::Null,
        // raw_rates.f90:571
        "rni56ec_to_fe56" => RawRateCase::Null,
        // raw_rates.f90:574
        "rni56ec_to_co56" => RawRateCase::Null,
        // raw_rates.f90:577
        "rco56ec_to_fe56" => RawRateCase::Null,
        // raw_rates.f90:580
        "rni56gp_aux" => RawRateCase::Do1Reverse("rate_co55pg_jina"),
        // raw_rates.f90:583
        "rni56gp_to_fe52" => RawRateCase::Null,
        // raw_rates.f90:586
        "rni56gprot_aux" => RawRateCase::Do1Reverse("rate_co55pg_jina"),
        // raw_rates.f90:589
        "rni56gprot_to_fe52" => RawRateCase::Null,
        // raw_rates.f90:592
        "rni56gprot_to_fe54" => RawRateCase::Null,
        // raw_rates.f90:595
        "rni56ng_to_fe54" => RawRateCase::Null,
        // raw_rates.f90:598
        "rni57na_aux" => RawRateCase::Do1Reverse("rate_fe54an_jina"),
        // raw_rates.f90:601
        "ro16_to_n14" => RawRateCase::Do1("rate_o16pg_nacre"),
        // raw_rates.f90:604
        "ro16_to_o17" => RawRateCase::Do1("rate_o16pg_nacre"),
        // raw_rates.f90:607
        "ro16ap_aux" => RawRateCase::Do1Reverse("rate_f19pa_nacre"),
        // raw_rates.f90:610
        "ro16ap_to_ne20" => RawRateCase::Do1Reverse("rate_f19pa_nacre"),
        // raw_rates.f90:613
        "ro16gp_aux" => RawRateCase::Do1Reverse("rate_n15pg_jina"),
        // raw_rates.f90:616
        "ro16gp_to_c12" => RawRateCase::Do1Reverse("rate_n15pg_jina"),
        // raw_rates.f90:619
        "ro17_to_o18" => RawRateCase::Do1("rate_o17pg_jina"),
        // raw_rates.f90:622
        "rp31pa_aux" => RawRateCase::Do1Reverse("rate_si28ap_jina"),
        // raw_rates.f90:625
        "rp31pg_aux" => RawRateCase::Do1("rate_p31pg_jina"),
        // raw_rates.f90:628
        "rpep_to_he3" => RawRateCase::Do1("rate_pep_fxt"),
        // raw_rates.f90:631
        "rpp_to_he3" => RawRateCase::Do1("rate_pp_nacre"),
        // raw_rates.f90:634
        "rprot_neutg_aux" => RawRateCase::Do1("rate_png_fxt"),
        // raw_rates.f90:637
        "rprot_to_neut" => RawRateCase::Null,
        // raw_rates.f90:640
        "rs32ap_aux" => RawRateCase::Do1("rate_s32ap_jina"),
        // raw_rates.f90:643
        "rs32ap_to_ar36" => RawRateCase::Do1("rate_s32ap_jina"),
        // raw_rates.f90:646
        "rs32gp_aux" => RawRateCase::Do1Reverse("rate_p31pg_jina"),
        // raw_rates.f90:649
        "rs32gp_to_si28" => RawRateCase::Do1Reverse("rate_p31pg_jina"),
        // raw_rates.f90:652
        "rsc43pa_aux" => RawRateCase::Do1Reverse("rate_ca40ap_jina"),
        // raw_rates.f90:655
        "rsc43pg_aux" => RawRateCase::Do1("rate_sc43pg_jina"),
        // raw_rates.f90:658
        "rsi28ap_aux" => RawRateCase::Do1("rate_si28ap_jina"),
        // raw_rates.f90:661
        "rsi28ap_to_s32" => RawRateCase::Do1("rate_si28ap_jina"),
        // raw_rates.f90:664
        "rsi28gp_aux" => RawRateCase::Do1Reverse("rate_al27pg_jina"),
        // raw_rates.f90:667
        "rsi28gp_to_mg24" => RawRateCase::Do1Reverse("rate_al27pg_jina"),
        // raw_rates.f90:670
        "rti44ap_aux" => RawRateCase::Do1("rate_ti44ap_jina"),
        // raw_rates.f90:673
        "rti44ap_to_cr48" => RawRateCase::Do1("rate_ti44ap_jina"),
        // raw_rates.f90:676
        "rti44gp_aux" => RawRateCase::Do1Reverse("rate_sc43pg_jina"),
        // raw_rates.f90:679
        "rti44gp_to_ca40" => RawRateCase::Do1Reverse("rate_sc43pg_jina"),
        // raw_rates.f90:682
        "rv47pa_aux" => RawRateCase::Do1Reverse("rate_ti44ap_jina"),
        // raw_rates.f90:685
        "rv47pg_aux" => RawRateCase::Do1("rate_v47pg_jina"),
        // raw_rates.f90:688
        "r_h1_h1_wk_h2" => RawRateCase::Do1("rate_pp_nacre"),
        // raw_rates.f90:691
        "r_h1_h1_ec_h2" => RawRateCase::Do1("rate_pep_fxt"),
        // raw_rates.f90:694
        "rn14ag_to_ne22" => RawRateCase::Do1("rate_n14ag_jina"),
        // raw_rates.f90:697
        "rf19pa_aux" => RawRateCase::Do1("rate_f19pa_nacre"),
        // raw_rates.f90:700
        "r_be7_pg_b8" => RawRateCase::Do1("rate_be7pg_nacre"),
        // raw_rates.f90:703
        "r_b8_wk_he4_he4" => RawRateCase::Do1("rate_b8ep"),
        // raw_rates.f90:706
        "rmn51pa_aux" => RawRateCase::Do1Reverse("rate_cr48ap_jina"),
        // raw_rates.f90:709
        "rfe54gn_aux" => RawRateCase::Do1Reverse("rate_fe53ng_jina"),
        // raw_rates.f90:712
        "rco55pa_aux" => RawRateCase::Do1Reverse("rate_fe52ap_jina"),
        // raw_rates.f90:715
        "rco55prota_aux" => RawRateCase::Do1Reverse("rate_fe52ap_jina"),
        // raw_rates.f90:718
        "r_h1_he3_wk_he4" => RawRateCase::Do1("rate_hep_fxt"),
        // raw_rates.f90:721
        "r_he3_ng_he4" => RawRateCase::Do1("rate_he3ng_fxt"),
        // raw_rates.f90:724
        "r_he4_gn_he3" => RawRateCase::Do1Reverse("rate_he3ng_fxt"),
        // raw_rates.f90:727
        "r_h1_ng_h2" => RawRateCase::Do1("rate_png_fxt"),
        // raw_rates.f90:730
        "r_h2_gn_h1" => RawRateCase::Do1Reverse("rate_png_fxt"),
        // raw_rates.f90:733
        "r_he3_gp_h2" => RawRateCase::Do1Reverse("rate_dpg_nacre"),
        // raw_rates.f90:736
        "r_c12_c12_to_h1_na23" => {
            RawRateCase::Do1("rate_c12_c12_to_h1_na23_jina")
        }
        // raw_rates.f90:739
        "r_he4_ne20_to_c12_c12" => {
            RawRateCase::Do1("rate_he4_ne20_to_c12_c12_jina")
        }
        // raw_rates.f90:742
        "r_c12_c12_to_he4_ne20" => {
            RawRateCase::Do1Reverse("rate_he4_ne20_to_c12_c12_jina")
        }
        // raw_rates.f90:745
        "r_he4_mg24_to_c12_o16" => {
            RawRateCase::Do1("rate_he4_mg24_to_c12_o16_jina")
        }
        // raw_rates.f90:767-768
        _ => RawRateCase::Default,
    }
}

/// The `ratelib` routine `name` as [`set_raw_rate`] calls it.
///
/// [`set_raw_rate`]: crate::raw_rates::set_raw_rate
///
/// # Errors
/// [`RatesError::UnknownReaction`] for a name no case of [`select_case`]
/// uses.
pub fn rate_fcn(name: &str) -> Result<RateFcn, RatesError> {
    Ok(match name {
        // ratelib.f90:2500
        "rate_al27pg_jina" => RateFcn::Jina {
            ins: &["h1", "al27"],
            outs: &["si28"],
            swapped: false,
        },
        // ratelib.f90:2794
        "rate_ar36ap_jina" => RateFcn::Jina {
            ins: &["h1", "k39"],
            outs: &["he4", "ar36"],
            swapped: true,
        },
        // ratelib.f90:788
        "rate_b8ep" => RateFcn::Analytic(3),
        // ratelib.f90:756
        "rate_be7dp_jina" => RateFcn::Jina {
            ins: &["h2", "be7"],
            outs: &["h1", "he4", "he4"],
            swapped: false,
        },
        // ratelib.f90:677
        "rate_be7em_fxt" => RateFcn::Analytic(4),
        // ratelib.f90:770
        "rate_be7he3_jina" => RateFcn::Jina {
            ins: &["he3", "be7"],
            outs: &["h1", "h1", "he4", "he4"],
            swapped: false,
        },
        // ratelib.f90:715
        "rate_be7pg_nacre" => RateFcn::Analytic(5),
        // ratelib.f90:3494
        "rate_c12_c12_to_h1_na23_jina" => RateFcn::Jina {
            ins: &["c12", "c12"],
            outs: &["h1", "na23"],
            swapped: false,
        },
        // ratelib.f90:959
        "rate_c12ag_jina" => RateFcn::Jina {
            ins: &["he4", "c12"],
            outs: &["o16"],
            swapped: false,
        },
        // ratelib.f90:904
        "rate_c12ag_nacre" => RateFcn::Analytic(6),
        // ratelib.f90:1026
        "rate_c12c12_fxt_multi" => RateFcn::Analytic(7),
        // ratelib.f90:1174
        "rate_c12o16_fxt" => RateFcn::Analytic(8),
        // ratelib.f90:1251
        "rate_c12o16a_jina" => RateFcn::Jina {
            ins: &["c12", "o16"],
            outs: &["he4", "mg24"],
            swapped: false,
        },
        // ratelib.f90:1243
        "rate_c12o16p_jina" => RateFcn::Jina {
            ins: &["c12", "o16"],
            outs: &["h1", "al27"],
            swapped: false,
        },
        // ratelib.f90:821
        "rate_c12pg_nacre" => RateFcn::Analytic(9),
        // ratelib.f90:1337
        "rate_c13pg_nacre" => RateFcn::Analytic(10),
        // ratelib.f90:2903
        "rate_ca40ap_jina" => RateFcn::Jina {
            ins: &["h1", "sc43"],
            outs: &["he4", "ca40"],
            swapped: true,
        },
        // ratelib.f90:2723
        "rate_cl35pg_jina" => RateFcn::Jina {
            ins: &["h1", "cl35"],
            outs: &["ar36"],
            swapped: false,
        },
        // ratelib.f90:3454
        "rate_co55pg_jina" => RateFcn::Jina {
            ins: &["h1", "co55"],
            outs: &["ni56"],
            swapped: false,
        },
        // ratelib.f90:3129
        "rate_cr48ap_jina" => RateFcn::Jina {
            ins: &["he4", "cr48"],
            outs: &["h1", "mn51"],
            swapped: false,
        },
        // ratelib.f90:286
        "rate_ddg_jina" => RateFcn::Jina {
            ins: &["h2", "h2"],
            outs: &["he4"],
            swapped: false,
        },
        // ratelib.f90:177
        "rate_dpg_fxt" => RateFcn::Analytic(11),
        // ratelib.f90:198
        "rate_dpg_nacre" => RateFcn::Analytic(12),
        // ratelib.f90:2101
        "rate_f19pa_nacre" => RateFcn::Analytic(13),
        // ratelib.f90:2090
        "rate_f19pg_jina" => RateFcn::Jina {
            ins: &["h1", "f19"],
            outs: &["ne20"],
            swapped: false,
        },
        // ratelib.f90:3446
        "rate_fe52ap_jina" => RateFcn::Jina {
            ins: &["he4", "fe52"],
            outs: &["h1", "co55"],
            swapped: false,
        },
        // ratelib.f90:3233
        "rate_fe52ng_jina" => RateFcn::Jina {
            ins: &["neut", "fe52"],
            outs: &["fe53"],
            swapped: false,
        },
        // ratelib.f90:3282
        "rate_fe53ng_jina" => RateFcn::Jina {
            ins: &["neut", "fe53"],
            outs: &["fe54"],
            swapped: false,
        },
        // ratelib.f90:3313
        "rate_fe54a_jina" => RateFcn::Fe54aJina,
        // ratelib.f90:3325
        "rate_fe54an_jina" => RateFcn::Jina {
            ins: &["neut", "ni57"],
            outs: &["he4", "fe54"],
            swapped: true,
        },
        // ratelib.f90:3479
        "rate_fe54ap_jina" => RateFcn::Jina {
            ins: &["he4", "fe54"],
            outs: &["h1", "co57"],
            swapped: false,
        },
        // ratelib.f90:3333
        "rate_fe54ng_jina" => RateFcn::Jina {
            ins: &["neut", "fe54"],
            outs: &["fe55"],
            swapped: false,
        },
        // ratelib.f90:3462
        "rate_fe54pg_jina" => RateFcn::Jina {
            ins: &["h1", "fe54"],
            outs: &["co55"],
            swapped: false,
        },
        // ratelib.f90:3341
        "rate_fe55ng_jina" => RateFcn::Jina {
            ins: &["neut", "fe55"],
            outs: &["fe56"],
            swapped: false,
        },
        // ratelib.f90:338
        "rate_he3d_jina" => RateFcn::Jina {
            ins: &["h2", "he3"],
            outs: &["h1", "he4"],
            swapped: false,
        },
        // ratelib.f90:349
        "rate_he3he3_nacre" => RateFcn::Analytic(14),
        // ratelib.f90:399
        "rate_he3he4_nacre" => RateFcn::Analytic(15),
        // ratelib.f90:606
        "rate_he3ng_fxt" => RateFcn::Analytic(16),
        // ratelib.f90:3512
        "rate_he4_mg24_to_c12_o16_jina" => RateFcn::Jina {
            ins: &["he4", "mg24"],
            outs: &["c12", "o16"],
            swapped: false,
        },
        // ratelib.f90:3503
        "rate_he4_ne20_to_c12_c12_jina" => RateFcn::Jina {
            ins: &["he4", "ne20"],
            outs: &["c12", "c12"],
            swapped: false,
        },
        // ratelib.f90:315
        "rate_hep_fxt" => RateFcn::Analytic(17),
        // ratelib.f90:2830
        "rate_k39pg_jina" => RateFcn::Jina {
            ins: &["h1", "k39"],
            outs: &["ca40"],
            swapped: false,
        },
        // ratelib.f90:632
        "rate_li7pa_nacre" => RateFcn::Analytic(18),
        // ratelib.f90:2464
        "rate_mg24ap_jina" => RateFcn::Jina {
            ins: &["h1", "al27"],
            outs: &["he4", "mg24"],
            swapped: true,
        },
        // ratelib.f90:3167
        "rate_mn51pg_jina" => RateFcn::Jina {
            ins: &["h1", "mn51"],
            outs: &["fe52"],
            swapped: false,
        },
        // ratelib.f90:1419
        "rate_n13pg_nacre" => RateFcn::Analytic(19),
        // ratelib.f90:1544
        "rate_n14ag_jina" => RateFcn::Jina {
            ins: &["he4", "n14"],
            outs: &["f18"],
            swapped: false,
        },
        // ratelib.f90:1506
        "rate_n14pg_nacre" => RateFcn::Analytic(20),
        // ratelib.f90:861
        "rate_n15pa_jina" => RateFcn::Jina {
            ins: &["h1", "n15"],
            outs: &["he4", "c12"],
            swapped: false,
        },
        // ratelib.f90:1555
        "rate_n15pg_jina" => RateFcn::Jina {
            ins: &["h1", "n15"],
            outs: &["o16"],
            swapped: false,
        },
        // ratelib.f90:2370
        "rate_na23pa_jina" => RateFcn::Jina {
            ins: &["h1", "na23"],
            outs: &["he4", "ne20"],
            swapped: false,
        },
        // ratelib.f90:2378
        "rate_na23pg_jina" => RateFcn::Jina {
            ins: &["h1", "na23"],
            outs: &["mg24"],
            swapped: false,
        },
        // ratelib.f90:2226
        "rate_ne18ag_jina" => RateFcn::Jina {
            ins: &["he4", "ne18"],
            outs: &["mg22"],
            swapped: false,
        },
        // ratelib.f90:2216
        "rate_ne18ap_jina" => RateFcn::Jina {
            ins: &["he4", "ne18"],
            outs: &["h1", "na21"],
            swapped: false,
        },
        // ratelib.f90:2268
        "rate_ne19pg_jina" => RateFcn::Jina {
            ins: &["h1", "ne19"],
            outs: &["na20"],
            swapped: false,
        },
        // ratelib.f90:2324
        "rate_ne20ap_jina" => RateFcn::Jina {
            ins: &["h1", "na23"],
            outs: &["he4", "ne20"],
            swapped: true,
        },
        // ratelib.f90:2285
        "rate_ne20pg_nacre" => RateFcn::Analytic(21),
        // ratelib.f90:1705
        "rate_o16ag_nacre" => RateFcn::Analytic(22),
        // ratelib.f90:1825
        "rate_o16o16_jina" => RateFcn::O16o16Jina,
        // ratelib.f90:1791
        "rate_o16o16a_jina" => RateFcn::Jina {
            ins: &["o16", "o16"],
            outs: &["he4", "si28"],
            swapped: false,
        },
        // ratelib.f90:1768
        "rate_o16o16g_fxt" => RateFcn::Analytic(23),
        // ratelib.f90:1781
        "rate_o16o16p_jina" => RateFcn::Jina {
            ins: &["o16", "o16"],
            outs: &["h1", "p31"],
            swapped: false,
        },
        // ratelib.f90:1670
        "rate_o16pg_nacre" => RateFcn::Analytic(24),
        // ratelib.f90:1955
        "rate_o17pg_jina" => RateFcn::Jina {
            ins: &["h1", "o17"],
            outs: &["f18"],
            swapped: false,
        },
        // ratelib.f90:1965
        "rate_o18pa_nacre" => RateFcn::Analytic(25),
        // ratelib.f90:2615
        "rate_p31pg_jina" => RateFcn::Jina {
            ins: &["h1", "p31"],
            outs: &["s32"],
            swapped: false,
        },
        // ratelib.f90:137
        "rate_pep_fxt" => RateFcn::Analytic(26),
        // ratelib.f90:252
        "rate_png_fxt" => RateFcn::Analytic(27),
        // ratelib.f90:92
        "rate_pp_nacre" => RateFcn::Analytic(28),
        // ratelib.f90:2689
        "rate_s32ap_jina" => RateFcn::Jina {
            ins: &["h1", "cl35"],
            outs: &["he4", "s32"],
            swapped: true,
        },
        // ratelib.f90:2943
        "rate_sc43pg_jina" => RateFcn::Jina {
            ins: &["h1", "sc43"],
            outs: &["ti44"],
            swapped: false,
        },
        // ratelib.f90:2577
        "rate_si28ap_jina" => RateFcn::Jina {
            ins: &["h1", "p31"],
            outs: &["he4", "si28"],
            swapped: true,
        },
        // ratelib.f90:3017
        "rate_ti44ap_jina" => RateFcn::Jina {
            ins: &["he4", "ti44"],
            outs: &["h1", "v47"],
            swapped: false,
        },
        // ratelib.f90:432
        "rate_tripalf_jina" => RateFcn::Jina {
            ins: &["he4", "he4", "he4"],
            outs: &["c12"],
            swapped: false,
        },
        // ratelib.f90:3055
        "rate_v47pg_jina" => RateFcn::Jina {
            ins: &["h1", "v47"],
            outs: &["cr48"],
            swapped: false,
        },
        other => {
            return Err(RatesError::UnknownReaction(format!(
                "{other} is not a set_raw_rate routine"
            )))
        }
    })
}

/// The two `try1_reaclib_*` handles `jina_reaclib_<n>_<m>` tries in turn
/// (`ratelib.f90:3733-3849`): `ins -> outs`, then its fallback with the
/// rates exchanged. The fallback of `jina_reaclib_3_1` is
/// `try1_reaclib_3_1(o1, i1, i2, i3, ...)` (`ratelib.f90:3810`), which
/// keeps three inputs; every other fallback is `outs -> ins`.
///
/// # Errors
/// As [`reaction_handle`].
pub fn jina_handles(
    ins: &[&str],
    outs: &[&str],
) -> Result<(String, String), RatesError> {
    let first = reaction_handle(ins, outs, '-')?;
    let second = if ins.len() == 3 && outs.len() == 1 {
        reaction_handle(&[outs[0], ins[0], ins[1]], &[ins[2]], '-')?
    } else {
        reaction_handle(outs, ins, '-')?
    };
    Ok((first, second))
}
