// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for network initialization, reverse pairing, and rate overrides.

use spyres_chem::{
    category_id, get_composition_info, NuclideCatalog, CATEGORY_NAME,
};
use spyres_math::exp10;
use spyres_rates::{RatesCatalog, ScreeningMode};

use crate::net_get;
use crate::reverse_pairs::{
    reactions_are_stoichiometric_reverses, HARDWIRED_REVERSE_PAIRS,
};
use crate::types::{NetGeneralInfo, ReaclibKind};

fn lookup_builtin_reaction<'a>(
    cat: &'a RatesCatalog,
    name: &str,
) -> &'a spyres_rates::ReactionInfo {
    let id = cat
        .reaction_id_by_name(name)
        .unwrap_or_else(|| panic!("missing built-in reaction {name}"));
    cat.reaction_by_id(id).unwrap_or_else(|_| {
        panic!("missing built-in reaction id {id} ({name})")
    })
}

#[test]
fn test_hardwired_reverse_pairs_exist_and_have_exact_reverse_stoichiometry() {
    let cat = RatesCatalog::builtin();
    assert_eq!(HARDWIRED_REVERSE_PAIRS.len(), 29);
    for &(fwd, rev) in HARDWIRED_REVERSE_PAIRS {
        let r_fwd = lookup_builtin_reaction(cat, fwd);
        let r_rev = lookup_builtin_reaction(cat, rev);
        assert!(
            reactions_are_stoichiometric_reverses(r_fwd, r_rev),
            "hardwired pair ({fwd}, {rev}) must be exact stoichiometric reverses"
        );
    }
}

#[test]
fn test_cno_extras_excludes_rates_reverses_typos_and_preserves_f17_jacobian() {
    let g = NetGeneralInfo::from_name("cno_extras.net")
        .expect("load cno_extras.net");
    assert_eq!(g.num_reactions, 72);
    // Upstream `net/private/net_initialize.f90:1358-1390` does not hardwire
    // any pair whose both directions appear in `cno_extras.net`, so all 72
    // reactions stay in alphabetical order with `ReaclibKind::Other`.
    assert!(
        g.reaction_reaclib_kind
            .iter()
            .all(|&k| k == ReaclibKind::Other),
        "cno_extras.net should not pair non-hardwired reactions"
    );
    for win in g.reactions.windows(2) {
        assert!(
            win[0].name < win[1].name,
            "cno_extras.net reactions out of alphabetical order: {} >= {}",
            win[0].name,
            win[1].name
        );
    }

    let nuclides = NuclideCatalog::builtin_ref();
    let mut x = vec![1.0e-99_f64; g.num_isos];
    let slot = |name: &str| -> usize {
        let cid = nuclides.get_nuclide_index(name).expect(name);
        g.net_iso[cid] - 1
    };
    x[slot("h1")] = 0.173_891_680_788e-1;
    x[slot("he4")] = 0.963_245_225_401;
    x[slot("c12")] = 0.238_935_745_993e-3;
    x[slot("n14")] = 0.134_050_688_300e-1;
    x[slot("o16")] = 0.268_791_618_452e-3;
    x[slot("ne20")] = 0.180_001_692_845e-2;
    x[slot("mg24")] = 0.353_667_702_698e-2;
    x[slot("c13")] = 0.717_642_727_071e-4;
    x[slot("n13")] = 0.370_732_258_156e-9;
    x[slot("n15")] = 0.450_484_708_137e-6;
    x[slot("o14")] = 1.0e-50;
    x[slot("o15")] = 0.874_815_374_966e-10;
    x[slot("f17")] = 1.0e-50;
    x[slot("f18")] = 1.0e-50;
    x[slot("ne18")] = 1.0e-50;
    x[slot("ne19")] = 1.0e-50;
    x[slot("mg22")] = 0.439_011_547_696e-4;
    let xsum: f64 = x.iter().sum();
    let img24 = slot("mg24");
    x[img24] += 1.0 - xsum;

    let comp =
        get_composition_info(nuclides, &g.chem_id, &x, false).expect("comp");
    let log_t = 7.833;
    let log_rho = 2.0;
    let rf = vec![1.0_f64; g.num_reactions];
    let res = net_get(
        &g,
        false,
        &x,
        exp10(log_t),
        log_t,
        exp10(log_rho),
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.0,
        0.0,
        0.0,
        &rf,
        1.0,
        ScreeningMode::Extended,
    )
    .expect("net_get cno_extras");

    let ni = g.num_isos;
    let if17 = slot("f17");
    let ine20 = slot("ne20");
    let io16 = slot("o16");
    let io14 = slot("o14");
    let ihe4 = slot("he4");

    // Regression against the `rates_reverses.f90` typos that dropped
    // `r_f17_ap_ne20` (giving `jac[ne20, f17] = 0`) and substituted its
    // rate into `r_f17_gp_o16` (giving `jac[o16, f17] ~ 2.39e-26`).
    let jac_ne20_f17 = res.d_dxdt_dx[ine20 * ni + if17];
    let jac_o16_f17 = res.d_dxdt_dx[io16 * ni + if17];
    let jac_o14_f17 = res.d_dxdt_dx[io14 * ni + if17];
    let jac_he4_f17 = res.d_dxdt_dx[ihe4 * ni + if17];
    assert!(
        ((jac_ne20_f17 - 7.192_645_595_359_527e-27)
            / 7.192_645_595_359_527e-27)
            .abs()
            < 1.0e-12,
        "jac[ne20, f17]={jac_ne20_f17:.6e}"
    );
    assert!(
        ((jac_o16_f17 - 2.150_575_007_631_161e-46) / 2.150_575_007_631_161e-46)
            .abs()
            < 1.0e-12,
        "jac[o16, f17]={jac_o16_f17:.6e}"
    );
    assert!(
        ((jac_o14_f17 - 1.240_421_980_607_668e-114)
            / 1.240_421_980_607_668e-114)
            .abs()
            < 1.0e-12,
        "jac[o14, f17]={jac_o14_f17:.6e}"
    );
    assert!(
        ((jac_he4_f17 - (-1.438_529_119_071_906e-27))
            / 1.438_529_119_071_906e-27)
            .abs()
            < 1.0e-12,
        "jac[he4, f17]={jac_he4_f17:.6e}"
    );
    // Photodisintegration belongs in slot 20 (`iphoto = 21` in `chem_def.f90:439`).
    assert!(
        ((res.eps_nuc_categories[20] - (-7.784_687e-80)) / 7.784_687e-80).abs()
            < 1.0e-5,
        "cno_extras photo slot[20]={:.6e}",
        res.eps_nuc_categories[20]
    );
    assert_eq!(res.eps_nuc_categories[19], 0.0);
}

#[test]
fn test_approx21_hardwired_pairs_and_ipnhe4_iphoto_category_slots() {
    let g =
        NetGeneralInfo::from_name("approx21.net").expect("load approx21.net");
    assert_eq!(g.num_reactions, 93);
    // Exactly 11 `Ag` pairs + 1 `GeneralOneOne` triple-alpha pair in 0..24.
    let paired_count = g
        .reaction_reaclib_kind
        .iter()
        .filter(|&&k| k != ReaclibKind::Other)
        .count();
    assert_eq!(paired_count, 12);
    assert_eq!(g.reactions[22].name, "r_c12_to_he4_he4_he4");
    assert_eq!(g.reactions[23].name, "r_he4_he4_he4_to_c12");
    assert_eq!(g.reaction_reaclib_kind[22], ReaclibKind::GeneralOneOne);
    assert_eq!(g.reaction_reaclib_kind[23], ReaclibKind::Other);
    // `r_al27_pa_mg24` / `r_mg24_ap_al27` is not in `check_for_hardwired_pairs`.
    let i_al27 = g.net_reaction_by_name["r_al27_pa_mg24"] - 1;
    let i_mg24 = g.net_reaction_by_name["r_mg24_ap_al27"] - 1;
    assert_eq!(g.reaction_reaclib_kind[i_al27], ReaclibKind::Other);
    assert_eq!(g.reaction_reaclib_kind[i_mg24], ReaclibKind::Other);

    // Verify slot 19 (`ipnhe4 = 20`) and slot 20 (`iphoto = 21`) match
    // `chem/public/chem_def.f90:437-439` directly by array index.
    assert_eq!(CATEGORY_NAME[19], "pnhe4");
    assert_eq!(CATEGORY_NAME[20], "photo");
    assert_eq!(category_id("pnhe4"), 20);
    assert_eq!(category_id("photo"), 21);

    let nuclides = NuclideCatalog::builtin_ref();
    let mut x = vec![1.0e-99_f64; g.num_isos];
    let slot = |name: &str| -> usize {
        let cid = nuclides.get_nuclide_index(name).expect(name);
        g.net_iso[cid] - 1
    };
    x[slot("fe56")] = 8.038_702_148_431_816_6e-1;
    x[slot("fe54")] = 1.609_664_873_676_083_2e-1;
    x[slot("cr56")] = 2.948_094_553_592_052_5e-2;
    x[slot("he4")] = 4.862_463_716_132_056_5e-3;
    x[slot("ni56")] = 2.837_627_073_189_036_0e-4;
    x[slot("si28")] = 1.501_862_890_613_573_9e-4;
    x[slot("s32")] = 1.161_327_163_557_345_7e-4;
    x[slot("prot")] = 1.113_943_163_367_365_3e-4;
    x[slot("ca40")] = 5.368_837_747_349_418_5e-5;
    x[slot("ar36")] = 5.270_283_182_256_706_2e-5;
    x[slot("fe52")] = 3.786_650_413_193_518_5e-5;
    x[slot("cr48")] = 5.840_112_303_766_797_4e-6;
    x[slot("neut")] = 4.914_122_770_311_839_7e-6;
    x[slot("ti44")] = 1.508_503_856_115_474_6e-6;
    x[slot("o16")] = 9.538_401_960_904_925_5e-7;
    x[slot("mg24")] = 6.380_820_771_772_558_0e-7;
    x[slot("c12")] = 2.904_865_667_399_186_8e-7;
    x[slot("ne20")] = 9.646_886_502_360_942_7e-9;
    x[slot("he3")] = 4.620_360_386_226_309_6e-80;
    x[slot("n14")] = 7.586_747_222_584_123_5e-99;
    let xsum: f64 = x.iter().sum();
    let img24 = slot("mg24");
    x[img24] += 1.0 - xsum;

    let comp =
        get_composition_info(nuclides, &g.chem_id, &x, false).expect("comp");
    let log_t = 9.6;
    let log_rho = 6.0;
    let rf = vec![1.0_f64; g.num_reactions];
    let res = net_get(
        &g,
        false,
        &x,
        exp10(log_t),
        log_t,
        exp10(log_rho),
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.0,
        0.0,
        0.0,
        &rf,
        1.0,
        ScreeningMode::Extended,
    )
    .expect("net_get approx21");

    assert!(
        ((res.eps_nuc_categories[19] - 0.237_411e12) / 0.237_411e12).abs()
            < 1.0e-5,
        "approx21 slot 19 (ipnhe4=20) got {:.6e}",
        res.eps_nuc_categories[19]
    );
    assert!(
        ((res.eps_nuc_categories[20] - 0.145_046e21) / 0.145_046e21).abs()
            < 1.0e-5,
        "approx21 slot 20 (iphoto=21) got {:.6e}",
        res.eps_nuc_categories[20]
    );
}

#[test]
fn test_pp_extras_unpaired_and_add_isos_and_reactions_dynamic_pairs() {
    let g_pp =
        NetGeneralInfo::from_name("pp_extras.net").expect("load pp_extras.net");
    assert!(g_pp
        .reaction_reaclib_kind
        .iter()
        .all(|&k| k == ReaclibKind::Other));
    assert_eq!(g_pp.reactions[0].name, "r_b8_gp_be7");
    assert_eq!(g_pp.reactions[2].name, "r_be7_pg_b8");

    // Dynamic pairs from `add_isos_and_reactions` remain paired and
    // stoichiometrically valid.
    let g_hb =
        NetGeneralInfo::from_name("h_burn.net").expect("load h_burn.net");
    let mut paired = 0_usize;
    for i in 0..g_hb.num_reactions {
        if g_hb.reaction_reaclib_kind[i] != ReaclibKind::Other {
            paired += 1;
            assert!(
                reactions_are_stoichiometric_reverses(
                    &g_hb.reactions[i],
                    &g_hb.reactions[i + 1],
                ),
                "paired reactions ({}, {}) must be exact reverses",
                g_hb.reactions[i].name,
                g_hb.reactions[i + 1].name
            );
        }
    }
    assert!(
        paired > 0,
        "h_burn.net (add_isos_and_reactions) should pair forward/reverse reactions"
    );
}

#[test]
fn test_net_rate_overrides_update_forward_and_reverse_without_polluting_cache()
{
    use spyres_rates::RateTable1D;
    use std::sync::Arc;

    let g_default =
        NetGeneralInfo::from_name("co_burn.net").expect("default co_burn");
    let c12_tbl = Arc::new(
        RateTable1D::resolve_and_load(
            "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
            None,
        )
        .expect("deboer c12ag"),
    );
    let a3_tbl = Arc::new(
        RateTable1D::resolve_and_load("r_he4_he4_he4_to_c12_cf88.txt", None)
            .expect("cf88 3a"),
    );
    let g_override = NetGeneralInfo::from_name_or_dir_with_rate_overrides(
        "co_burn.net",
        None,
        &[
            (String::from("r_c12_ag_o16"), Arc::clone(&c12_tbl)),
            (String::from("r_he4_he4_he4_to_c12"), Arc::clone(&a3_tbl)),
        ],
    )
    .expect("overridden co_burn");
    assert_ne!(g_default.identity_id, g_override.identity_id);

    let log_t = 8.4_f64;
    let temp = exp10(log_t);
    let rho = 1.0e4_f64;
    let eval_raw = |g: &NetGeneralInfo| -> Vec<f64> {
        let rf = vec![1.0; g.num_reactions];
        let mut r = vec![0.0; g.num_reactions];
        let mut dt = vec![0.0; g.num_reactions];
        let mut dr = vec![0.0; g.num_reactions];
        g.eval_raw_rates_from_tables(
            0.5, log_t, temp, rho, &rf, &mut r, &mut dt, &mut dr,
        )
        .expect("eval_raw");
        r
    };

    let raw_def = eval_raw(&g_default);
    let raw_ov = eval_raw(&g_override);

    let ic12 = g_override.reaction_index_by_name("r_c12_ag_o16").unwrap() - 1;
    let io16 = g_override.reaction_index_by_name("r_o16_ga_c12").unwrap() - 1;
    let i3a = g_override
        .reaction_index_by_name("r_he4_he4_he4_to_c12")
        .unwrap()
        - 1;
    let ir3a = g_override
        .reaction_index_by_name("r_c12_to_he4_he4_he4")
        .unwrap()
        - 1;

    assert!(
        ((raw_ov[ic12] - raw_def[ic12]) / raw_def[ic12]).abs() > 1.0e-2,
        "r_c12_ag_o16 should reflect deboer override"
    );
    assert!(
        ((raw_ov[io16] - raw_def[io16]) / raw_def[io16]).abs() > 1.0e-2,
        "r_o16_ga_c12 reverse should reflect detailed balance of deboer override"
    );
    assert!(
        ((raw_ov[i3a] - raw_def[i3a]) / raw_def[i3a]).abs() > 1.0e-3,
        "r_he4_he4_he4_to_c12 should reflect cf88 override"
    );
    assert!(
        ((raw_ov[ir3a] - raw_def[ir3a]) / raw_def[ir3a]).abs() > 1.0e-3,
        "r_c12_to_he4_he4_he4 reverse should reflect detailed balance of cf88 override"
    );

    // Reloading default co_burn.net must still match exact original rates
    let g_after = NetGeneralInfo::from_name("co_burn.net")
        .expect("reload default co_burn");
    let raw_after = eval_raw(&g_after);
    for (a, b) in raw_def.iter().zip(&raw_after) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn test_is_weak_reaction_classifies_rni56ec_to_fe54_and_skips_lowt_cutoff() {
    use crate::parser::ParsedNetDef;
    use crate::screen::screen_net;
    use crate::types::{ReactionKind, IFE54, INI56};
    use spyres_rates::ScreeningMode;

    let mut def =
        ParsedNetDef::parse_from_name("basic.net").expect("basic.net");
    def.active_isos.insert(IFE54);
    def.active_isos.insert(INI56);
    def.add_reaction_by_name("rni56ec_to_fe54")
        .expect("rni56ec_to_fe54");
    let g = NetGeneralInfo::from_parsed(def).expect("net init");
    let idx = g
        .reaction_index_by_name("rni56ec_to_fe54")
        .expect("reaction index")
        - 1;
    let rxn = &g.reactions[idx];
    // `set_reaction_info` stores (iso_in, iso_out) = (0, fe54): the input
    // side is written `ni56 + 2 e-` with no single input isotope
    // (`rates/private/rates_initialize.f90:321-322`; reaction 200 of
    // `mesa_26_4_1_rates_state_oracle.tsv`).
    assert_eq!(rxn.weak_isos, [0, IFE54 as u16]);
    assert!(rxn.std_qneu > 0.0);
    assert_eq!(g.reaction_kind[idx], ReactionKind::Weak);
    let wk_idx = g.weak_reaction_index[idx];
    assert!(wk_idx > 0, "rni56ec_to_fe54 must register as weak");
    assert_eq!(
        g.weaklib_ids[wk_idx - 1],
        0,
        "non-weaklib weak reaction must have weaklib_id == 0"
    );

    let y = vec![0.1; g.num_isos];
    let raw = vec![1.0; g.num_reactions];
    let raw_dt = vec![0.1; g.num_reactions];
    let raw_dr = vec![0.2; g.num_reactions];
    let mut scr = vec![0.0; g.num_reactions];
    let mut scr_dt = vec![0.0; g.num_reactions];
    let mut scr_dr = vec![0.0; g.num_reactions];
    let temp = exp10(g.log_tcut_lo - 0.1);
    screen_net(
        &g,
        &y,
        temp,
        1.0e3,
        g.log_tcut_lo - 0.1,
        3.0,
        &raw,
        &raw_dt,
        &raw_dr,
        &mut scr,
        &mut scr_dt,
        &mut scr_dr,
        ScreeningMode::NoScreening,
        2.0,
        4.0,
        4.0,
    )
    .expect("screen_net");
    assert_eq!(scr[idx], 1.0, "weak reaction must bypass low-T cutoff");
    let non_weak = (0..g.num_reactions)
        .find(|&k| g.weak_reaction_index[k] == 0)
        .expect("strong reaction");
    assert_eq!(
        scr[non_weak], 0.0,
        "strong reaction must zero below log_tcut_lo"
    );
}

#[test]
fn test_pp_and_cno_classifiers_and_synth_ignore_trailing_ascii_spaces() {
    use crate::reaction_synth::{
        is_cno_reaction, is_pp_reaction, synthesize_reaction_info,
    };

    assert!(is_cno_reaction("r_ne18_wk_f18"));
    assert!(is_cno_reaction("r_ne18_wk_f18   "));
    assert!(!is_cno_reaction("   r_ne18_wk_f18"));
    assert!(is_pp_reaction("r_be7_wk_li7   "));
    assert!(!is_pp_reaction("   r_be7_wk_li7"));

    let info_cno = synthesize_reaction_info("r_ne18_wk_f18   ", 0)
        .expect("cno reaction with trailing spaces");
    assert_eq!(info_cno.category, 2);
    let info_pp = synthesize_reaction_info("r_h1_h1_wk_h2   ", 0)
        .expect("pp reaction with trailing spaces");
    assert_eq!(info_pp.category, 1);
}

#[test]
fn test_rate_cache_safe_factor_single_temp_branch_and_is_bad_spline() {
    use crate::rate_cache::{
        eval_raw_rates_with_grid, spline_reaction_rate_table,
        MAX_SAFE_RATE_FOR_ANY_TEMP,
    };
    use spyres_interp1d::CubicCoeffs;
    use std::sync::Arc;

    let mut g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let mut rf = vec![1.0; g.num_reactions];
    rf[0] = MAX_SAFE_RATE_FOR_ANY_TEMP * 2.0;
    let mut r = vec![0.0; g.num_reactions];
    let mut dt = vec![0.0; g.num_reactions];
    let mut dr = vec![0.0; g.num_reactions];
    let err = g
        .eval_raw_rates_from_tables(
            0.5, 8.0, 1.0e8, 1.0e2, &rf, &mut r, &mut dt, &mut dr,
        )
        .unwrap_err();
    assert!(err.to_string().contains("max_safe_rate_for_any_temp"));

    let single_splines: Vec<Arc<Vec<CubicCoeffs>>> = (0..g.num_reactions)
        .map(|i| Arc::new(vec![[10.0 + i as f64, 99.0, 99.0, 99.0]]))
        .collect();
    let rf_ok = vec![2.0; g.num_reactions];
    eval_raw_rates_with_grid(
        &g.reactions,
        &single_splines,
        g.max_safe_logt_for_rates,
        &[8.0],
        0.5,
        8.0,
        1.0e8,
        10.0,
        &rf_ok,
        &mut r,
        &mut dt,
        &mut dr,
    )
    .expect("single-temperature rate table");
    assert!(dt.iter().all(|&v| v == 0.0));
    assert_ne!(r[0], 0.0);

    // D3b (#1236): single-temperature rate_raw_dt computes `0.0 * fac`
    // (`rates_support.f90:114,128`), preserving -0.0 and NaN.
    let rf_neg = vec![-1.0; g.num_reactions];
    eval_raw_rates_with_grid(
        &g.reactions,
        &single_splines,
        g.max_safe_logt_for_rates,
        &[8.0],
        0.5,
        8.0,
        1.0e8,
        10.0,
        &rf_neg,
        &mut r,
        &mut dt,
        &mut dr,
    )
    .expect("single-temperature negative factor");
    assert!(dt.iter().all(|&v| v.to_bits() == (-0.0_f64).to_bits()));

    let rf_nan = vec![f64::NAN; g.num_reactions];
    eval_raw_rates_with_grid(
        &g.reactions,
        &single_splines,
        g.max_safe_logt_for_rates,
        &[8.0],
        0.5,
        8.0,
        1.0e8,
        10.0,
        &rf_nan,
        &mut r,
        &mut dt,
        &mut dr,
    )
    .expect("single-temperature NaN factor");
    assert!(dt.iter().all(|&v| v.is_nan()));

    let logttab = crate::global_logttab();
    let ttab = crate::global_ttab();
    let rxn = g.reactions[0].clone();
    let bad_err = spline_reaction_rate_table::<&str, _>(
        &rxn,
        logttab,
        ttab,
        "test",
        |_, _| Ok(f64::NAN),
    )
    .unwrap_err();
    assert!(bad_err.to_string().contains("non-finite rate"));

    // Coverage for try_init_screening_tables invalid ID / nuclide and screen_net errors
    let saved_id = g.reactions[0].id;
    g.reactions[0].id = 0;
    assert!(crate::screen::try_init_screening_tables(&mut g).is_err());
    g.reactions[0].id = saved_id;

    let mut bad_scr =
        NetGeneralInfo::from_name("basic.net").expect("basic.net");
    bad_scr.reactions[0].screening_isos = [1, 1, 7]; // n + n + he4
    let y = vec![0.1; bad_scr.num_isos];
    let raw = vec![1.0; bad_scr.num_reactions];
    let mut scr = vec![0.0; bad_scr.num_reactions];
    let mut scr_dt = vec![0.0; bad_scr.num_reactions];
    let mut scr_dr = vec![0.0; bad_scr.num_reactions];
    let nn_err = crate::screen::screen_net(
        &bad_scr,
        &y,
        1.0e8,
        1.0e2,
        8.0,
        2.0,
        &raw,
        &raw,
        &raw,
        &mut scr,
        &mut scr_dt,
        &mut scr_dr,
        spyres_rates::ScreeningMode::Extended,
        2.0,
        4.0,
        4.0,
    )
    .unwrap_err();
    assert!(nn_err.to_string().contains("1228"));

    let combo_err = crate::screen_combo::rate_for_pg_pa_branches(
        0,
        1,
        1,
        1,
        0,
        &raw,
        &raw,
        &raw,
        &mut scr,
        &mut scr_dt,
        &mut scr_dr,
    )
    .unwrap_err();
    assert!(combo_err.to_string().contains("ir_start == 0"));
}

#[test]
fn test_try_get_qs_rfe56ec_with_tables_and_fallback() {
    let g_cr60 =
        NetGeneralInfo::from_name("approx21_cr60_plus_co56.net").expect("net");
    assert!(g_cr60
        .reaction_index_by_name("rfe56ec_fake_to_cr60")
        .is_none());

    let (mut qs, mut neu_qs) = crate::std_reaction_qs_tables();
    let cat = spyres_rates::RatesCatalog::builtin();
    let ir_cr60 = cat
        .reaction_id_by_name("rfe56ec_fake_to_cr60")
        .expect("cr60 reaction id");

    assert_eq!(
        crate::approx21_special::try_get_qs_rfe56ec_with_tables(
            &g_cr60,
            &[],
            &[],
        )
        .expect("std lookup"),
        (qs[ir_cr60 - 1], neu_qs[ir_cr60 - 1])
    );
    assert_eq!(
        crate::approx21_special::get_qs_rfe56ec(&g_cr60).expect("get_qs"),
        (qs[ir_cr60 - 1], neu_qs[ir_cr60 - 1])
    );

    qs[ir_cr60 - 1] = 12.34;
    neu_qs[ir_cr60 - 1] = 4.56;
    assert_eq!(
        crate::approx21_special::try_get_qs_rfe56ec_with_tables(
            &g_cr60, &qs, &neu_qs,
        )
        .expect("caller lookup"),
        (12.34, 4.56)
    );

    let short_err = crate::approx21_special::try_get_qs_rfe56ec_with_tables(
        &g_cr60,
        &[1.0],
        &[],
    )
    .unwrap_err();
    assert!(short_err.to_string().contains("caller Q table length"));

    let mut g_base =
        NetGeneralInfo::from_name("approx21.net").expect("base net");
    let ir_cr56 = cat
        .reaction_id_by_name("rfe56ec_fake_to_cr56")
        .expect("cr56 reaction id");
    assert_eq!(
        crate::approx21_special::try_get_qs_rfe56ec_with_tables(
            &g_base,
            &[],
            &[],
        )
        .expect("approx21(cr56) lookup"),
        (qs[ir_cr56 - 1], neu_qs[ir_cr56 - 1])
    );

    g_base.approx21_ye_iso = 0;
    let ir_co56 = cat
        .reaction_id_by_name("rco56ec_to_fe56")
        .expect("co56 reaction id");
    assert_eq!(
        crate::approx21_special::try_get_qs_rfe56ec_with_tables(
            &g_base,
            &[],
            &[],
        )
        .expect("fallback co56 lookup"),
        (qs[ir_co56 - 1], neu_qs[ir_co56 - 1])
    );
}

#[test]
fn test_rate_override_pairs_reverse_through_lazily_filled_reverse_id_not_stoichiometry(
) {
    use spyres_rates::RateTable1D;
    use std::sync::Arc;

    // `r_al27_pa_mg24` and `r_mg24_ap_al27` are added by hand, so neither is
    // in `HARDWIRED_REVERSE_PAIRS` nor in `reverse_writes`, and no
    // stoichiometric pairing is made (#773). `r_al27_pa_mg24` is overridden
    // by a rate table. Creating the table of `r_mg24_ap_al27` at the first
    // temperature evaluates its reverse REACLIB entry, which stores
    // `reverse_reaction_id(r_mg24_ap_al27) = r_al27_pa_mg24`
    // (`rates/private/raw_rates.f90:1112-1120`). From the second temperature
    // on, `set_raw_rate` finds that reverse in a rate table and takes
    // `r_mg24_ap_al27` from it by detailed balance (`raw_rates.f90:85-104`),
    // so its rate changes too (#1656).
    let mut def = crate::parser::ParsedNetDef::parse_from_name("basic.net")
        .expect("basic.net");
    let nuclides = NuclideCatalog::builtin_ref();
    for iso in ["mg24", "al27"] {
        def.active_isos
            .insert(nuclides.get_nuclide_index(iso).expect(iso));
    }
    def.add_reaction_by_name("r_al27_pa_mg24")
        .expect("add r_al27_pa_mg24");
    def.add_reaction_by_name("r_mg24_ap_al27")
        .expect("add r_mg24_ap_al27");
    assert_eq!(def.reverse_writes, []);

    let g_def = NetGeneralInfo::from_parsed(def.clone()).expect("default");
    let tbl = Arc::new(
        RateTable1D::resolve_and_load(
            "c12ag_deboer_sigma_0p0_2000_Tgrid.dat",
            None,
        )
        .expect("load override table"),
    );
    let run = crate::run_state::RatesRun::uncached();
    let g_ov = NetGeneralInfo::from_parsed_in_run(
        def,
        &[(String::from("r_al27_pa_mg24"), tbl)],
        &run,
    )
    .expect("override");
    assert_eq!(
        run.lock().expect("run").reverse_of("r_mg24_ap_al27"),
        Some("r_al27_pa_mg24")
    );

    let eval_raw = |g: &NetGeneralInfo| -> Vec<f64> {
        let log_t = 8.4_f64;
        let temp = exp10(log_t);
        let rho = 1.0e4_f64;
        let rf = vec![1.0; g.num_reactions];
        let mut r = vec![0.0; g.num_reactions];
        let mut dt = vec![0.0; g.num_reactions];
        let mut dr = vec![0.0; g.num_reactions];
        g.eval_raw_rates_from_tables(
            0.5, log_t, temp, rho, &rf, &mut r, &mut dt, &mut dr,
        )
        .expect("eval_raw");
        r
    };

    let raw_def = eval_raw(&g_def);
    let raw_ov = eval_raw(&g_ov);
    let i_fwd = g_ov
        .reaction_index_by_name("r_mg24_ap_al27")
        .expect("r_mg24_ap_al27")
        - 1;
    let i_rev = g_ov
        .reaction_index_by_name("r_al27_pa_mg24")
        .expect("r_al27_pa_mg24")
        - 1;
    assert_ne!(raw_ov[i_rev].to_bits(), raw_def[i_rev].to_bits());
    assert_ne!(
        raw_ov[i_fwd].to_bits(),
        raw_def[i_fwd].to_bits(),
        "r_mg24_ap_al27 follows the table by detailed balance (#1656)"
    );
}

#[test]
fn test_parser_remove_isos_range_and_unknown_remove_reaction_match_mesa() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_net_b3_parser_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tempdir");

    // Range `remove_isos(fe 54 54)` in MESA `net_initialize.f90:545` (#1229) is gated on
    // `g% net_iso(id) == 0`, so an already-active isotope remains present.
    let net_range = dir.join("range_remove.net");
    std::fs::write(
        &net_range,
        "add_isos(neut, h1, he4, fe54)\nremove_isos(fe 54 54)\n",
    )
    .expect("write range_remove.net");
    let def = crate::parser::ParsedNetDef::parse_from_name_or_dir(
        "range_remove.net",
        Some(&dir),
    )
    .expect("parse range_remove.net");
    let fe54 = NuclideCatalog::builtin_ref()
        .get_nuclide_index("fe54")
        .expect("fe54");
    assert!(
        def.active_isos.contains(&fe54),
        "range remove_isos must match upstream net_initialize.f90:545 (#1229)"
    );

    // Unknown reaction in `remove_reaction(...)` must fail loudly (`net_initialize.f90:608`).
    let bad_rxn = dir.join("bad_remove_rxn.net");
    std::fs::write(
        &bad_rxn,
        "add_isos(h1, he4)\nremove_reaction(r_totally_unknown_reaction_xyz)\n",
    )
    .expect("write bad_remove_rxn.net");
    let res = crate::parser::ParsedNetDef::parse_from_name_or_dir(
        "bad_remove_rxn.net",
        Some(&dir),
    );
    let _ = std::fs::remove_dir_all(&dir);
    assert!(res.is_err());
}

#[test]
fn test_m1_net_764_740_734_896_897_unit_parity() {
    // `#764`: invalid chem_id in `compute_post_burn_energetics` returns Err, not Q = 0.0.
    let nuclides = NuclideCatalog::builtin_ref();
    let err_764 = crate::burn::compute_post_burn_energetics(
        nuclides,
        &[usize::MAX],
        &[1.0],
        &[0.5],
        &[0.4],
        1.0,
        0.0,
    )
    .expect_err("invalid chem_id must fail loudly");
    assert!(err_764.to_string().contains("compute_post_burn_energetics"));

    // `#740`: `simpr` uses `my_getf2`/`my_getrs1`: singular Jacobian returns Err,
    // while `NaN` in `dens_dfdy` propagates through LU solve (`mtx_solve_routines.inc`).
    let mut dydx_s = [1.0_f64, 1.0];
    let mut yout_s = [0.0_f64; 2];
    let mut dmat_s = [0.0_f64; 4];
    let mut ipiv_s = [0_usize; 2];
    let mut del_s = [0.0_f64; 2];
    let mut yt_s = [0.0_f64; 2];
    let mut noop_derivs = |_x: f64,
                           _y: &mut [f64],
                           dy: &mut [f64],
                           _w: &mut ()|
     -> Result<(), crate::types::NetError> {
        dy.fill(0.0);
        Ok(())
    };
    let singular_err = crate::burn_stepper::simpr(
        &[0.5, 0.5],
        &dydx_s,
        2,
        0.0,
        2.0,
        // h = 1.0 => I - h*J = diag(1, 0) puts zero pivot in final col j=2
        // so `my_getf2` (which resets `*info = 0` per col, #1227/#1342) fails
        // with info=2.
        2,
        &mut yout_s,
        &[0.0, 0.0, 0.0, 1.0],
        &mut dmat_s,
        &mut ipiv_s,
        &mut del_s,
        &mut yt_s,
        &mut (),
        &mut noop_derivs,
    )
    .expect_err("singular Jacobian must fail my_getf2");
    let singular_msg = singular_err.to_string();
    assert!(singular_msg.contains("my_getf2"), "{singular_msg}");
    assert!(singular_msg.contains("info=2"), "{singular_msg}");

    let mut yout_nan = [0.0_f64; 2];
    crate::burn_stepper::simpr(
        &[0.5, 0.5],
        &dydx_s,
        2,
        0.0,
        2.0,
        2,
        &mut yout_nan,
        &[f64::NAN, 0.0, 0.0, 0.0],
        &mut dmat_s,
        &mut ipiv_s,
        &mut del_s,
        &mut yt_s,
        &mut (),
        &mut noop_derivs,
    )
    .expect("my_getf2/my_getrs1 propagates NaN instead of NonFiniteInput");
    assert!(yout_nan[0].is_nan());
    let _ = &mut dydx_s;

    // `#734`: approx21 net with an extra reaction beyond the 93 MESA reactions fails.
    let mut a21_extra =
        crate::parser::ParsedNetDef::parse_from_name("approx21.net")
            .expect("parse approx21.net");
    a21_extra
        .add_reaction_by_name("r_c13_an_o16")
        .expect("add extra reaction");
    let extra_err = NetGeneralInfo::from_parsed(a21_extra)
        .expect_err("approx21 net with 94 reactions without co56 must fail");
    assert!(extra_err
        .to_string()
        .contains("set_approx21_reactions found bad num_reactions"));

    // `#896`: `use_default_rate_tables = false` routes unlisted `op_code == 1`
    // (`r_al26-1_to_al26-2`) to `default_reaclib_entries`, hitting `#896` when absent.
    let dir = std::env::temp_dir()
        .join(format!("spyres_net_m1_896_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tempdir");
    let al_net = dir.join("al26_local.net");
    std::fs::write(&al_net, "add_isos_and_reactions(al26-1 al26-2)\n")
        .expect("write al26_local.net");
    let err_896 = NetGeneralInfo::from_name_or_dir_in_run_with_policy(
        "al26_local.net",
        Some(&dir),
        &[],
        false,
        &crate::RatesRun::uncached(),
    )
    .expect_err("unlisted op_code == 1 with local rate_list policy must error");
    assert!(err_896.to_string().contains("#896"));
    let _ = std::fs::remove_dir_all(&dir);

    // `#897`: `set_local_weak_tables(&[])` clears `be7 -> li7` `weaklib_ids`.
    let mut g_be7 = NetGeneralInfo::from_name("pp_extras.net")
        .or_else(|_| NetGeneralInfo::from_name("basic.net"))
        .expect("load net with r_be7_wk_li7");
    let be7_rxn_idx = g_be7
        .reaction_index_by_name("r_be7_wk_li7")
        .expect("r_be7_wk_li7 in pp_extras.net")
        - 1;
    let be7_wk = g_be7.weak_reaction_index[be7_rxn_idx] - 1;
    assert!(g_be7.weaklib_ids[be7_wk] > 0);
    g_be7.set_local_weak_tables(&[]);
    assert_eq!(g_be7.weaklib_ids[be7_wk], 0);
}
