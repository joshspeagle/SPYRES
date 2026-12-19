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

    assert_eq!(
        base.eps_nuc.unwrap().to_bits(),
        with_std.eval.eps_nuc.unwrap().to_bits()
    );
    assert_eq!(
        base.eps_neu_total.unwrap().to_bits(),
        with_std.eval.eps_neu_total.unwrap().to_bits()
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
        perturbed.eval.eps_nuc.unwrap().to_bits(),
        with_std.eval.eps_nuc.unwrap().to_bits()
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
    assert_ne!(
        base_fl.eps_nuc.unwrap().to_bits(),
        pert_fl.eval.eps_nuc.unwrap().to_bits()
    );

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

#[test]
fn test_do_signed_iso_just_dydt_with_zero_idr1_succeeds_and_jacobian_errors() {
    use crate::derivs_support::do_in_out_neu;
    use crate::types::NUM_RVS;
    use spyres_math::Quad;

    let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let mut w = NetWorkState::new(&g);
    w.rate_screened[0] = 2.0;
    let mut dydt = vec![[Quad::ZERO; NUM_RVS]; g.num_isos];
    let mut eps_nuc_mev = [Quad::ZERO; NUM_RVS];

    // D2 (#1236): `just_dydt = true` updates `dydt` and returns before touching
    // `idr[0]`, matching `net_derivs_support.f90:295-321`.
    do_in_out_neu(
        &g,
        &mut w,
        &mut dydt,
        &mut eps_nuc_mev,
        0,
        1.0,
        1,
        [1, 0, 0],
        [3.0, 0.0, 0.0],
        1,
        [2, 0, 0],
        [1.0, 0.0, 0.0],
        [0, 0, 0],
        [0.0; 3],
        0.0,
        0.0,
        0.0,
        0.0,
        false,
        true,
    )
    .expect("just_dydt = true with idr[0] == 0 succeeds");
    assert_eq!(dydt[0][0].to_f64(), -6.0);
    assert_eq!(dydt[1][0].to_f64(), 2.0);

    // Non-just_dydt and symbolic paths reach `d_dydt_dy(:, idr(1))` and fail cleanly.
    let jac_err = do_in_out_neu(
        &g,
        &mut w,
        &mut dydt,
        &mut eps_nuc_mev,
        0,
        1.0,
        1,
        [1, 0, 0],
        [3.0, 0.0, 0.0],
        1,
        [2, 0, 0],
        [1.0, 0.0, 0.0],
        [0, 0, 0],
        [0.0; 3],
        0.0,
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap_err();
    assert!(jac_err.to_string().contains("idr(1) == 0"));

    let sym_err = do_in_out_neu(
        &g,
        &mut w,
        &mut dydt,
        &mut eps_nuc_mev,
        0,
        1.0,
        1,
        [1, 0, 0],
        [3.0, 0.0, 0.0],
        1,
        [2, 0, 0],
        [1.0, 0.0, 0.0],
        [0, 0, 0],
        [0.0; 3],
        0.0,
        0.0,
        0.0,
        0.0,
        true,
        false,
    )
    .unwrap_err();
    assert!(sym_err.to_string().contains("idr(1) == 0"));
}

#[test]
fn test_derivs_paired_rejects_out_of_bounds_category_with_1239() {
    use crate::types::{ReaclibKind, NUM_CATEGORIES};
    use spyres_rates::ScreeningMode;

    let mut g = NetGeneralInfo::from_name("h_burn.net").expect("h_burn.net");
    let paired_idx = g
        .reaction_reaclib_kind
        .iter()
        .position(|&k| k != ReaclibKind::Other)
        .expect("h_burn.net has paired reactions");
    let x = vec![1.0 / (g.num_isos as f64); g.num_isos];
    let comp = spyres_chem::get_composition_info(
        spyres_chem::NuclideCatalog::builtin_ref(),
        &g.chem_id,
        &x,
        false,
    )
    .expect("comp");
    let rf = vec![1.0_f64; g.num_reactions];
    let log_t = 7.8;
    let temp = spyres_math::exp10(log_t);
    let log_rho = 2.0;
    let rho = spyres_math::exp10(log_rho);

    for bad_cat in [0_u8, (NUM_CATEGORIES as u8) + 1] {
        g.reactions[paired_idx].category = bad_cat;
        let mut w = NetWorkState::new(&g);
        let mut run = |just_dxdt: bool| {
            eval_net_result_with_work_and_qs(
                &g,
                &mut w,
                false,
                just_dxdt,
                &x,
                temp,
                log_t,
                rho,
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
                &[],
                &[],
                ScreeningMode::Extended.into(),
                false,
                false,
                false,
            )
        };
        // `just_dxdt = true` returns before indexing `eps_nuc_categories`.
        run(true).expect("just_dxdt skips eps_nuc_categories");
        let err = run(false).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("1239"), "{msg}");
        assert!(msg.contains("#169"), "{msg}");
    }
}

#[test]
fn test_screen_nan_branches_and_bounds_guards() {
    use crate::screen::screen_net;
    use crate::screen_combo::set_combo_screen_rates;
    use crate::types::IH1;
    use spyres_rates::ScreeningMode;

    // 1. `screen_net`: `NaN` temperature flows through `f_max_mesa(f_min_mesa(h12, 300.0), 0.0)`
    // -> `300.0` (`scor = exp(300.0)`), matching `rates/private/screen5.f90:268`.
    let mut g_basic =
        NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let y = vec![0.1_f64; g_basic.num_isos];
    let nr = g_basic.num_reactions;
    let r_raw = vec![1.0_f64; nr];
    let r_raw_dt = vec![0.0_f64; nr];
    let r_raw_drho = vec![0.0_f64; nr];
    let mut r_scr = vec![0.0_f64; nr];
    let mut r_scr_dt = vec![0.0_f64; nr];
    let mut r_scr_drho = vec![0.0_f64; nr];
    screen_net(
        &g_basic,
        &y,
        f64::NAN,
        1.0e3,
        f64::NAN,
        3.0,
        &r_raw,
        &r_raw_dt,
        &r_raw_drho,
        &mut r_scr,
        &mut r_scr_dt,
        &mut r_scr_drho,
        ScreeningMode::Extended,
        1.5,
        2.0,
        3.0,
    )
    .expect("NaN temp resolves via MESA f_min/f_max order");
    let c12_ag = g_basic
        .reaction_index_by_name("r_c12_ag_o16")
        .expect("c12(a,g)o16")
        - 1;
    assert_eq!(r_scr[c12_ag].to_bits(), spyres_math::exp(300.0).to_bits());
    assert_eq!(r_scr_dt[c12_ag], 0.0);

    // 2. Out-of-range nuclide ID in `screening_pair` returns `Err` instead of panicking.
    let saved_net_iso = g_basic.net_iso.clone();
    g_basic.net_iso.truncate(2);
    let err_cid = screen_net(
        &g_basic,
        &y,
        1.0e8,
        1.0e3,
        8.0,
        3.0,
        &r_raw,
        &r_raw_dt,
        &r_raw_drho,
        &mut r_scr,
        &mut r_scr_dt,
        &mut r_scr_drho,
        ScreeningMode::Extended,
        1.5,
        2.0,
        3.0,
    )
    .unwrap_err();
    assert!(matches!(err_cid, NetError::InvalidReactionOrIso(_)));
    g_basic.net_iso = saved_net_iso;

    // 3. `set_combo_screen_rates`: `NaN` pp2/pp3 mismatch returns `Err` (`!=`, not `.abs() > 0`).
    let mut g_pp = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let nr_pp = g_pp.num_reactions;
    let i_pp2 = g_pp.reaction_index_by_name("r34_pp2").expect("r34_pp2") - 1;
    let i_pp3 = g_pp.reaction_index_by_name("r34_pp3").expect("r34_pp3") - 1;
    let y_pp = vec![0.1_f64; g_pp.num_isos];
    let z_pp = vec![0.0_f64; nr_pp];
    let mut rs = vec![1.0_f64; nr_pp];
    let mut rs_dt = vec![0.0_f64; nr_pp];
    let mut rs_dd = vec![0.0_f64; nr_pp];
    rs[i_pp2] = f64::NAN;
    rs[i_pp3] = 1.0;
    let err_nan = set_combo_screen_rates(
        &g_pp, &y_pp, &z_pp, &z_pp, &z_pp, &mut rs, &mut rs_dt, &mut rs_dd,
    )
    .unwrap_err();
    assert!(matches!(err_nan, NetError::IntegrationError(_)));

    // 4. `set_combo_screen_rates`: missing `ih1` returns `Err` instead of underflowing.
    rs[i_pp2] = 1.0;
    g_pp.net_iso[IH1] = 0;
    let err_ih1 = set_combo_screen_rates(
        &g_pp, &y_pp, &z_pp, &z_pp, &z_pp, &mut rs, &mut rs_dt, &mut rs_dd,
    )
    .unwrap_err();
    assert!(matches!(err_ih1, NetError::InvalidReactionOrIso(_)));
}

#[test]
fn test_derivs_paired_zero_slot_errors_and_quad_eps_nuc_rate() {
    use crate::derivs_paired::{
        get_basic_2_to_1_derivs, get_general_1_to_1_derivs,
    };
    use crate::types::ReaclibKind;
    use spyres_const::QCONV;

    let mut g = NetGeneralInfo::from_name("h_burn.net").expect("h_burn.net");
    let paired_basic = g
        .reaction_reaclib_kind
        .iter()
        .position(|&k| {
            matches!(k, ReaclibKind::Pg | ReaclibKind::Ng | ReaclibKind::Ag)
        })
        .expect("basic 2->1 reaction");
    let mut w = NetWorkState::new(&g);
    w.y.fill(0.1);
    w.rate_screened.fill(1.23e4);
    w.eps_neu_rate.fill(99.0);
    let mut dydt = vec![[Quad::ZERO; NUM_RVS]; g.num_isos];
    let mut eps_nuc_mev = [Quad::ZERO; NUM_RVS];

    get_basic_2_to_1_derivs(
        &g,
        &mut w,
        &mut dydt,
        &mut eps_nuc_mev,
        paired_basic,
        false,
        false,
    )
    .expect("basic 2->1");
    assert_eq!(w.eps_neu_rate[paired_basic], 0.0);
    assert_eq!(w.eps_neu_rate[paired_basic + 1], 0.0);

    // Quad `* QCONV` before `.to_f64()` matches upstream `real(qp)`.
    let gen_1_to_1 = g
        .reaction_reaclib_kind
        .iter()
        .position(|&k| k == ReaclibKind::GeneralOneOne);
    if let Some(idx1) = gen_1_to_1 {
        w.eps_neu_rate[idx1] = 42.0;
        w.eps_neu_rate[idx1 + 1] = 42.0;
        get_general_1_to_1_derivs(
            &g,
            &mut w,
            &mut dydt,
            &mut eps_nuc_mev,
            idx1,
            false,
            false,
        )
        .expect("general 1->1");
        assert_eq!(w.eps_neu_rate[idx1], 0.0);
        assert_eq!(w.eps_neu_rate[idx1 + 1], 0.0);
        let q = w.reaction_q(&g, idx1).unwrap();
        let i1 = g.net_iso[g.reactions[idx1].in_iso[0] as usize] - 1;
        let y1 = w.y[i1];
        let d_f = match g.reactions[idx1].in_num[0] {
            1 => y1,
            2 => y1 * y1 / 2.0,
            3 => y1 * y1 * y1 / 6.0,
            _ => unreachable!("unsupported stoichiometric count"),
        };
        let b_f = Quad::from_f64(w.rate_screened[idx1]) * d_f;
        let expected = ((b_f * q) * QCONV).to_f64();
        assert_eq!(w.eps_nuc_rate[idx1].to_bits(), expected.to_bits());
    }

    // Zero slot / invalid cid triggers explicit `#169` error rather than panic.
    let bad_cid = g.reactions[paired_basic].in_iso[0];
    g.net_iso[bad_cid as usize] = 0;
    let err = get_basic_2_to_1_derivs(
        &g,
        &mut w,
        &mut dydt,
        &mut eps_nuc_mev,
        paired_basic,
        false,
        false,
    )
    .unwrap_err();
    assert!(err.to_string().contains("#169"), "{err}");
}

#[test]
fn test_derivs_support_bounds_guards_reject_oob_slots() {
    use crate::derivs_support::{do_in_out_neu, update_special_rates};
    use crate::types::{IHE4, IN14};

    let mut g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    let mut w = NetWorkState::new(&g);
    let mut dydt = vec![[Quad::ZERO; NUM_RVS]; g.num_isos];
    let mut eps_nuc_mev = [Quad::ZERO; NUM_RVS];
    w.y.fill(0.1);
    w.rate_screened.fill(1.0);

    // Out-of-bounds `idr` in `do_in_out_neu` hits `#169` / `#1239` error guard.
    let err_idr = do_in_out_neu(
        &g,
        &mut w,
        &mut dydt,
        &mut eps_nuc_mev,
        0,
        1.0,
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        1,
        [1, 0, 0],
        [1.0, 0.0, 0.0],
        [g.num_isos + 1, 0, 0],
        [1.0, 0.0, 0.0],
        1.0,
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap_err();
    assert!(err_idr.to_string().contains("#1239"), "{err_idr}");

    // `update_special_rates` rejects missing `he4`/`n14` cleanly instead of panicking.
    let i_3a = g
        .reaction_index_by_name("r_he4_he4_he4_to_c12")
        .expect("3a")
        - 1;
    let rf = vec![1.0_f64; g.num_reactions];
    let saved_he4 = g.net_iso[IHE4];
    g.net_iso[IHE4] = 0;
    let err_3a = update_special_rates(
        &g,
        &mut w,
        &mut dydt,
        &mut eps_nuc_mev,
        i_3a,
        2.0e8,
        1.0e4,
        4.0,
        2.0,
        &rf,
        true,
        false,
        false,
    )
    .unwrap_err();
    assert!(err_3a.to_string().contains("#169"), "{err_3a}");
    g.net_iso[IHE4] = saved_he4;

    if let Some(i_n14ag) = g.reaction_index_by_name("rn14ag_lite") {
        g.net_iso[IN14] = 0;
        let err_n14 = update_special_rates(
            &g,
            &mut w,
            &mut dydt,
            &mut eps_nuc_mev,
            i_n14ag - 1,
            2.0e8,
            1.0e4,
            4.0,
            2.0,
            &rf,
            false,
            false,
            false,
        )
        .unwrap_err();
        assert!(err_n14.to_string().contains("#169"), "{err_n14}");
    }
}

/// `eval_net` leaves its `intent(out)` outputs undefined under `rates_only`
/// (`net/private/net_eval.f90:204`), and leaves the partials undefined under
/// `just_dxdt` (`:277` for general nets, `:384` for `approx21`). Those
/// fields are `None` and read as [`NetError::UndefinedOutput`]; the rates and
/// the outputs upstream sets are still returned (#1993).
#[test]
fn test_eval_net_undefined_outputs_are_none() {
    use crate::types::require_defined;
    use spyres_chem::get_composition_info;
    use spyres_rates::ScreeningMode;

    for name in ["basic.net", "approx21.net"] {
        let g = NetGeneralInfo::from_name(name).expect(name);
        let a21 = g.doing_approx21;
        let x = vec![1.0 / (g.num_isos as f64); g.num_isos];
        let comp = get_composition_info(
            NuclideCatalog::builtin_ref(),
            &g.chem_id,
            &x,
            false,
        )
        .expect("comp");
        let rf = vec![1.0; g.num_reactions];
        let (log_t, log_rho) = (8.9, 5.5);
        let eval = |rates_only: bool, just_dxdt: bool| {
            eval_net(
                &g,
                rates_only,
                just_dxdt,
                &x,
                spyres_math::exp10(log_t),
                log_t,
                spyres_math::exp10(log_rho),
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
                g.use_3a_fl87,
                g.use_suzuki_weak_rates,
                false,
            )
            .expect("eval_net")
        };

        let full = eval(false, false);
        let ro = eval(true, false);
        // The rates are returned; their values are checked against MESA by
        // the `_ro` rows of `tests/net/net_r2_oracles.rs`.
        assert_eq!(ro.rate_raw.len(), full.rate_raw.len(), "{name}");
        assert_eq!(ro.rate_screened.len(), full.rate_screened.len(), "{name}");
        assert!(ro.eps_nuc.is_none() && ro.dxdt.is_none(), "{name}");
        assert!(ro.eps_nuc_categories.is_none(), "{name}");
        assert!(
            ro.eps_neu_total.is_none() && ro.d_dxdt_dx.is_none(),
            "{name}"
        );
        assert!(matches!(
            require_defined(ro.eps_nuc, "eps_nuc"),
            Err(NetError::UndefinedOutput(_))
        ));

        let jd = eval(false, true);
        require_defined(jd.eps_nuc, "eps_nuc").expect(name);
        let dxdt = require_defined(jd.dxdt.as_deref(), "dxdt").expect(name);
        assert_eq!(dxdt.len(), g.num_isos, "{name}");
        assert!(jd.eps_nuc_categories.is_some() && jd.eps_neu_total.is_some());
        assert!(
            jd.d_eps_nuc_dx.is_none() && jd.d_dxdt_dx.is_none(),
            "{name}"
        );
        assert!(jd.d_dxdt_dt.is_none() && jd.d_dxdt_drho.is_none(), "{name}");
        // approx21 returns before setting d_eps_nuc_dT/dRho (`:384`); the
        // general path sets them from `eps_nuc_MeV` (`:279-283`).
        assert_eq!(jd.d_eps_nuc_dt.is_none(), a21, "{name}");
        assert_eq!(jd.d_eps_nuc_drho.is_none(), a21, "{name}");
    }
}
