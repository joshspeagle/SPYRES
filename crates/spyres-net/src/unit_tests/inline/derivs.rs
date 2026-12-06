// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `crate::derivs`.

use super::*;
use crate::parser::ParsedNetDef;

#[test]
fn test_thread_local_work_isolates_same_size_distinct_networks() {
    let p1 = ParsedNetDef::parse_from_name("basic.net").expect("basic.net");
    let mut p2 = p1.clone();
    p2.net_filename = String::from("basic_distinct_variant.net");
    let g1 = NetGeneralInfo::from_parsed(p1).expect("g1");
    let g2 = NetGeneralInfo::from_parsed(p2).expect("g2");

    assert_eq!(g1.num_isos, g2.num_isos);
    assert_eq!(g1.num_reactions, g2.num_reactions);
    assert_eq!(g1.num_wk_reactions, g2.num_wk_reactions);
    assert_ne!(g1.identity_id, g2.identity_id);

    with_thread_local_work(&g1, |w| {
        w.y[0] = 42.25;
    });
    with_thread_local_work(&g2, |w| {
        assert_eq!(w.y[0], 0.0);
        w.y[0] = 99.5;
    });
    with_thread_local_work(&g1, |w| {
        assert_eq!(w.y[0], 42.25);
    });
    with_thread_local_work(&g2, |w| {
        assert_eq!(w.y[0], 99.5);
    });
}

/// Runs `get1_derivs` on reaction `i` of `g` with unit abundances.
fn run_get1(g: &NetGeneralInfo, i: usize) -> Result<(), NetError> {
    let mut w = NetWorkState::new(g);
    w.y.fill(0.1);
    let mut dydt = vec![[Quad::default(); NUM_RVS]; g.num_isos];
    let mut eps = [Quad::default(); NUM_RVS];
    get1_derivs(
        g, &mut w, &mut dydt, &mut eps, i, 1.0e8, 1.0e2, false, false, false,
    )
}

/// The first two-input, one-output `other` reaction of `basic.net`.
fn basic_two_in_one_out() -> (NetGeneralInfo, usize) {
    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let i = (0..g.num_reactions)
        .find(|&i| {
            let r = &g.reactions[i];
            g.reaction_reaclib_kind[i] == ReaclibKind::Other
                && r.num_in == 2
                && r.num_out == 1
                && r.out_num[0] != 0
                && r.name != "rn14ag_lite"
        })
        .expect("a 2 -> 1 reaction");
    (g, i)
}

/// Each upstream `mesa_error` stop in `get1_derivs`
/// (`net/private/net_derivs.f90:1185-1496`) is an explicit error naming
/// the reaction, not a clamp, a silent zero or an index panic (#661).
#[test]
fn get1_derivs_upstream_stops_are_errors() {
    let (g, i) = basic_two_in_one_out();
    assert!(run_get1(&g, i).is_ok());
    let msg =
        |g: &NetGeneralInfo| run_get1(g, i).expect_err("error").to_string();

    let mut bad = g.clone();
    bad.reactions[i].num_out = 4;
    bad.reactions[i].out_iso = [bad.reactions[i].out_iso[0]; 3];
    bad.reactions[i].out_num = [1; 3];
    assert!(msg(&bad).contains("num_reaction_outputs >= 4"));

    let mut bad = g.clone();
    bad.reactions[i].num_in = 4;
    assert!(msg(&bad).contains("invalid specification"));

    let mut bad = g.clone();
    bad.reactions[i].in_num = [3, 3, 0];
    bad.reactions[i].rho_exp = 2;
    assert!(msg(&bad).contains("invalid coefficient"));

    let mut bad = g.clone();
    bad.reactions[i].num_in = 3;
    bad.reactions[i].in_num[2] = 1;
    bad.reactions[i].in_iso[2] = 0;
    assert!(msg(&bad).contains("itab(in3) = 0"));

    let mut bad = g.clone();
    bad.reactions[i].num_out = 3;
    bad.reactions[i].out_num = [1; 3];
    bad.reactions[i].out_iso[1] = bad.reactions[i].out_iso[0];
    bad.reactions[i].out_iso[2] = 0;
    assert!(msg(&bad).contains("itab(out3) = 0"));
}

#[test]
fn test_derivs_support_balance_category_and_idr_early_return() {
    let mut g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let mut w = NetWorkState::new(&g);
    w.y.fill(0.2);
    w.rate_raw.fill(1.5);
    w.rate_screened.fill(1.5);
    w.rate_screened_dt.fill(0.1);
    w.rate_screened_drho.fill(0.2);
    let mut dydt = vec![[Quad::ZERO; NUM_RVS]; g.num_isos];
    let mut eps = [Quad::ZERO; NUM_RVS];

    // 1. Nucleon imbalance >= 1e-6 fails check_balance (#732)
    let err = do_in_out_neu(
        &g,
        &mut w,
        &mut dydt,
        &mut eps,
        0,
        1.0,
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        1,
        [2, 0, 0],
        [3.0, 0.0, 0.0],
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        1.0,
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap_err();
    assert!(err.to_string().contains("non-conservation of nucleons"));

    // 2. Category out of range (no clamp to NUM_CATEGORIES - 1)
    let saved_cat = g.reactions[0].category;
    g.reactions[0].category = 99;
    let cat_err = do_in_out_neu(
        &g,
        &mut w,
        &mut dydt,
        &mut eps,
        0,
        1.0,
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        1.0,
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap_err();
    assert!(cat_err.to_string().contains("invalid category 99"));
    g.reactions[0].category = saved_cat;

    // 3. idr = [i1, 0, i3]: stops at first 0 in both value and symbolic modes
    w.reset(&g);
    w.rate_raw.fill(1.0);
    w.rate_screened.fill(2.0);
    do_in_out_neu(
        &g,
        &mut w,
        &mut dydt,
        &mut eps,
        0,
        1.0,
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        [1, 0, 3],
        [1.0, 2.0, 5.0],
        1.0,
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .expect("balanced self reaction");
    assert_eq!(
        w.d_dydt_dy[2], 0.0,
        "idr[2]=3 must stay untouched past idr[1]=0"
    );

    w.reset(&g);
    w.rate_raw.fill(1.0);
    w.rate_screened.fill(2.0);
    do_in_out_neu(
        &g,
        &mut w,
        &mut dydt,
        &mut eps,
        0,
        1.0,
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        [1, 0, 3],
        [1.0, 2.0, 5.0],
        1.0,
        0.0,
        0.0,
        0.0,
        true,
        false,
    )
    .expect("balanced self reaction symbolic");
    assert_eq!(w.d_dydt_dy[2], 0.0, "symbolic must also stop at idr[1]=0");
}

#[test]
fn test_net_get_with_qs_matches_default_and_honors_perturbed_qs() {
    use crate::{net_get, net_get_with_qs, std_reaction_qs_tables};
    use spyres_chem::get_composition_info;
    use spyres_rates::ScreeningMode;

    let mut g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let x = vec![1.0 / (g.num_isos as f64); g.num_isos];
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &g.chem_id,
        &x,
        false,
    )
    .expect("comp");
    let rf = vec![1.0; g.num_reactions];
    let log_t = 8.4;
    let temp = spyres_math::exp10(log_t);
    let log_rho = 4.0;
    let rho = spyres_math::exp10(log_rho);

    let base = net_get(
        &g,
        false,
        &x,
        temp,
        log_t,
        rho,
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.5,
        0.0,
        0.0,
        &rf,
        1.0,
        ScreeningMode::Extended,
    )
    .expect("base net_get");

    let (mut qs, mut neu_qs) = std_reaction_qs_tables();
    let with_std = net_get_with_qs(
        &g,
        false,
        &x,
        temp,
        log_t,
        rho,
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.5,
        0.0,
        0.0,
        &rf,
        1.0,
        &qs,
        &neu_qs,
        ScreeningMode::Extended,
    )
    .expect("net_get_with_qs std");

    assert_eq!(base.eps_nuc.to_bits(), with_std.eval.eps_nuc.to_bits());
    assert_eq!(
        base.eps_neu_total.to_bits(),
        with_std.eval.eps_neu_total.to_bits()
    );
    assert_eq!(with_std.actual_qs.len(), g.num_reactions);
    assert_eq!(with_std.actual_neu_qs.len(), g.num_reactions);
    assert_eq!(with_std.from_weaklib.len(), g.num_reactions);

    let i_3a = g.reaction_index_by_name("r_he4_he4_he4_to_c12").unwrap() - 1;
    let i_cag = g.reaction_index_by_name("r_c12_ag_o16").unwrap() - 1;
    qs[g.reactions[i_3a].id - 1] *= 2.0;
    qs[g.reactions[i_cag].id - 1] *= 3.0;
    neu_qs[g.reactions[i_cag].id - 1] = 0.0;

    let perturbed = net_get_with_qs(
        &g,
        false,
        &x,
        temp,
        log_t,
        rho,
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.5,
        0.0,
        0.0,
        &rf,
        1.0,
        &qs,
        &neu_qs,
        ScreeningMode::Extended,
    )
    .expect("perturbed Qs");
    assert_ne!(
        perturbed.eval.eps_nuc.to_bits(),
        with_std.eval.eps_nuc.to_bits()
    );
    assert_eq!(perturbed.actual_qs[i_3a], qs[g.reactions[i_3a].id - 1]);
    assert_eq!(perturbed.actual_qs[i_cag], qs[g.reactions[i_cag].id - 1]);

    // Verify use_3a_fl87 honors caller reaction_Qs (net_derivs.f90:1806)
    g.use_3a_fl87 = true;
    let base_fl = net_get(
        &g,
        false,
        &x,
        temp,
        log_t,
        rho,
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.5,
        0.0,
        0.0,
        &rf,
        1.0,
        ScreeningMode::Extended,
    )
    .expect("base fl87");
    let pert_fl = net_get_with_qs(
        &g,
        false,
        &x,
        temp,
        log_t,
        rho,
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.5,
        0.0,
        0.0,
        &rf,
        1.0,
        &qs,
        &neu_qs,
        ScreeningMode::Extended,
    )
    .expect("pert fl87");
    assert_ne!(base_fl.eps_nuc.to_bits(), pert_fl.eval.eps_nuc.to_bits());

    // Short slice returns explicit error
    let short_err = net_get_with_qs(
        &g,
        false,
        &x,
        temp,
        log_t,
        rho,
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        0.5,
        0.0,
        0.0,
        &rf,
        1.0,
        &[1.0],
        &[],
        ScreeningMode::Extended,
    )
    .unwrap_err();
    assert!(short_err.to_string().contains("caller Q table length"));
}
