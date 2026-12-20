// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-level checks of `approx21` against upstream's statement order (`#735`).
//!
//! Expected `dfdy` bits come from evaluating upstream's expressions in
//! `net/private/net_approx21.f90` (`approx21_dfdy`, lines 2601-2650) with IEEE
//! `binary64` arithmetic, left to right, with no fused multiply-add (MESA
//! builds with `-ffp-contract=off`); the Rust code under test did not produce
//! them. Every vector is one where the earlier hoisted form (`yn2`, `yp2`,
//! `d_alf_dn`, `d_alf_dp`) gives different bits, quoted next to each value.

use spyres_net::approx21::Approx21Indices;
use spyres_net::approx21_dfdy::approx21_dfdy;
use spyres_net::approx21_special::approx21_special_reactions;
use spyres_net::{approx21_pa_pg_fractions, NetError, NetGeneralInfo};
use spyres_rates::RatesCatalog;

/// Length of the synthetic rate arrays; covers every `approx21` rate index
/// (`116` for `approx21.net`, `117` for `approx21_plus_co56.net`).
const NRAT: usize = 128;

fn indices(net: &str) -> (Approx21Indices, usize) {
    let _ = RatesCatalog::builtin();
    let g = NetGeneralInfo::from_name(net).unwrap();
    (Approx21Indices::from_net(&g), g.num_isos)
}

fn f(bits: u64) -> f64 {
    f64::from_bits(bits)
}

/// Selects one species or rate index from [`Approx21Indices`].
type Field = fn(&Approx21Indices) -> usize;

/// Inputs of one `dfdy` vector; every entry not set here is `0.0`.
struct DfdyInput {
    /// `(species field, y)`.
    y: Vec<(Field, u64)>,
    /// `(rate field, ratdum, dratdumdy1, dratdumdy2)`.
    rates: Vec<(Field, u64, u64, u64)>,
}

fn eval_dfdy(
    net: &str,
    input: &DfdyInput,
) -> (Approx21Indices, usize, Vec<f64>) {
    let (idx, species) = indices(net);
    let mut y = vec![0.0; species];
    let mut ratdum = vec![0.0; NRAT];
    let mut d1 = vec![0.0; NRAT];
    let mut d2 = vec![0.0; NRAT];
    for (field, v) in &input.y {
        y[field(&idx)] = f(*v);
    }
    for (field, r, a, b) in &input.rates {
        let i = field(&idx);
        ratdum[i] = f(*r);
        d1[i] = f(*a);
        d2[i] = f(*b);
    }
    let mut dfdy = vec![0.0; species * species];
    approx21_dfdy(
        &idx, species, &y, &ratdum, &d1, &d2, 0.0, 1.0, 0, 2.0, &mut dfdy,
    );
    (idx, species, dfdy)
}

/// A vector on which all four `ineut`/`iprot` cross entries of the hoisted
/// form differ from upstream (seed `735`).
fn neut_prot_block_input() -> DfdyInput {
    DfdyInput {
        y: vec![
            (|i| i.ife52, 0x3f8e_5645_e531_ad80),
            (|i| i.ife54, 0x3fc0_cd1f_33f3_e8a6),
            (|i| i.ife56, 0x3fdf_da63_c53e_6ea2),
            (|i| i.ini56, 0x3fc8_0837_f69a_b16e),
            (|i| i.ihe4, 0x3f90_97d4_16a1_b815),
            (|i| i.ineut, 0x3ff4_5c19_ba11_0160),
            (|i| i.iprot, 0x3fea_fcfe_3b04_bf46),
        ],
        rates: vec![
            (
                |i| i.ir1f54,
                0x409b_4308_c63b_fb4d,
                0xc076_44a5_79e2_5a2d,
                0x3f69_35bd_5fff_c662,
            ),
            (
                |i| i.ir2f54,
                0x3fc4_8e87_4d23_3738,
                0x4040_334f_f81c_f508,
                0xc02e_d553_b64b_0976,
            ),
            (
                |i| i.ir3f54,
                0x3faf_3ec0_d723_71fc,
                0xbff0_678e_8884_8f3a,
                0x3fb3_f01f_3074_aff6,
            ),
            (
                |i| i.ir4f54,
                0x3fea_2b57_3423_6aae,
                0x3f84_78fe_f48b_c520,
                0xc09e_768a_cc27_0728,
            ),
            (
                |i| i.ir5f54,
                0x4070_3a3f_0780_1d35,
                0x409f_142d_ef44_e150,
                0x4046_3803_ff3e_2e6e,
            ),
            (
                |i| i.ir6f54,
                0x4003_d0f0_9e31_c165,
                0xbfdc_6178_8db5_6bc4,
                0x4019_c8bb_c099_602e,
            ),
            (
                |i| i.iralf1,
                0x3fb5_5087_b763_1de4,
                0x3ff6_1c9d_5ab6_c886,
                0x3fd9_8926_111d_a153,
            ),
            (
                |i| i.iralf2,
                0x404c_2fe3_0203_0d76,
                0xbfc2_ef06_3234_680a,
                0x4093_b920_7c30_c2ec,
            ),
            (
                |i| i.irnep,
                0x3f5a_b298_48a6_5892,
                0xc055_95cb_6288_3ba3,
                0xc00d_3bcc_1c90_0ec9,
            ),
            (
                |i| i.irpen,
                0x4013_70a1_50b0_60a0,
                0xbfba_09d0_5bb3_3ea2,
                0xbfd8_c0a6_55d3_843c,
            ),
            (
                |i| i.irfe56_aux1,
                0x3fbb_3c19_6f37_aeb5,
                0x3f8c_cf62_4de5_a068,
                0xbfb5_ed63_f88e_c3c0,
            ),
            (
                |i| i.irfe56_aux2,
                0x3ff8_22cd_25b5_3687,
                0xbfb8_52af_1127_355f,
                0xbf79_9c40_808b_7609,
            ),
            (
                |i| i.irfe56_aux3,
                0x4023_97db_d045_c732,
                0xc052_d480_a514_c322,
                0x4095_24d4_5977_6faa,
            ),
            (
                |i| i.irfe56_aux4,
                0x4077_9f64_be69_3a3c,
                0xc09e_b111_5c49_26cf,
                0xbf5a_1722_6191_0106,
            ),
        ],
    }
}

#[test]
fn test_approx21_dfdy_neut_prot_block_matches_upstream_left_to_right_bits() {
    let input = neut_prot_block_input();
    for net in ["approx21.net", "approx21_plus_co56.net"] {
        let (idx, n, dfdy) = eval_dfdy(net, &input);
        let at = |i: usize, j: usize| dfdy[i * n + j].to_bits();
        // Upstream bits; the hoisted form gave the value in the comment.
        // `net_approx21.f90:2601-2611` (hoisted: 0xc072bc4d0ecd2a9d)
        assert_eq!(at(idx.ineut, idx.ineut), 0xc072_bc4d_0ecd_2a9c, "{net}");
        // `net_approx21.f90:2613-2616` (hoisted: 0xc0a9156ec56899d9)
        assert_eq!(at(idx.ineut, idx.iprot), 0xc0a9_156e_c568_99d8, "{net}");
        // `net_approx21.f90:2633-2636` (hoisted: 0xc06976cc8f2f0418)
        assert_eq!(at(idx.iprot, idx.ineut), 0xc069_76cc_8f2f_0416, "{net}");
        // `net_approx21.f90:2638-2650` (hoisted: 0xc0acbc41143e2953)
        assert_eq!(at(idx.iprot, idx.iprot), 0xc0ac_bc41_143e_2952, "{net}");
    }
}

#[test]
fn test_approx21_dfdy_prot_fe_entries_keep_upstream_order_for_subnormal_yp2() {
    // With normal operands `(2*yp)*yp` and `2*(yp*yp)` round alike; with a
    // subnormal `y(iprot)**2` they do not, so this vector pins the product
    // order of `net_approx21.f90:2625-2627` and `:2629`.
    let input = DfdyInput {
        y: vec![(|i| i.iprot, 0x1e82_f842_c25a_c4fe)],
        rates: vec![
            (|i| i.ir3f54, 0x3fe8_6c0a_1391_9307, 0, 0),
            (|i| i.ir5f54, 0x4038_8190_29f0_7a02, 0, 0),
            (|i| i.irfe56_aux3, 0x4035_56c6_acb3_7eb0, 0, 0),
        ],
    };
    for net in ["approx21.net", "approx21_plus_co56.net"] {
        let (idx, n, dfdy) = eval_dfdy(net, &input);
        let at = |i: usize, j: usize| dfdy[i * n + j].to_bits();
        // (hoisted: 0x8000000000000458)
        assert_eq!(at(idx.iprot, idx.ife54), 0x8000_0000_0000_0471, "{net}");
        // (hoisted: 0x80000000000003ab)
        assert_eq!(at(idx.iprot, idx.ife56), 0x8000_0000_0000_03c0, "{net}");
    }
}

#[test]
fn test_approx21_pa_pg_fractions_zero_total_gives_negative_zero_fg_derivatives()
{
    // `net_approx21.f90:233-237`, branch `tot <= 1d-30` of `set1`:
    // `dratrawdt(ifg) = -dratrawdt(ifa) = -0d0`.
    let (idx, _) = indices("approx21.net");
    let mut ratraw = vec![0.0; NRAT];
    let mut dt = vec![0.0; NRAT];
    let mut dd = vec![0.0; NRAT];
    dt[idx.irn15pg] = 3.0;
    dd[idx.irn15pa] = -5.0;
    approx21_pa_pg_fractions(&idx, &mut ratraw, &mut dt, &mut dd);
    assert_eq!(ratraw[idx.ifa].to_bits(), 0.0_f64.to_bits());
    assert_eq!(ratraw[idx.ifg].to_bits(), 1.0_f64.to_bits());
    assert_eq!(dt[idx.ifg].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(dd[idx.ifg].to_bits(), (-0.0_f64).to_bits());
}

fn run_special(
    idx: &Approx21Indices,
    species: usize,
    ratdum: &mut [f64],
    btemp: f64,
) -> Result<Vec<f64>, NetError> {
    let mut y = vec![0.0; species];
    y[idx.ineut] = 0.5;
    y[idx.iprot] = 0.25;
    let mut dt = vec![0.0; NRAT];
    let mut dd = vec![0.0; NRAT];
    let mut d1 = vec![0.0; NRAT];
    let mut d2 = vec![0.0; NRAT];
    approx21_special_reactions(
        idx, btemp, 1.0e7, 4.0, 2.0, &y, false, 1.0, ratdum, &mut dt, &mut dd,
        &mut d1, &mut d2,
    )?;
    Ok(d1)
}

#[test]
fn test_approx21_special_reactions_negative_mesa_rate_returns_error() {
    // `net_approx21.f90:393-402`: `ratdum(i) < 0` for `i <= num_mesa_reactions`
    // ends in `mesa_error`.
    for net in ["approx21.net", "approx21_plus_co56.net"] {
        let (idx, species) = indices(net);
        // 0-based slot of reaction `num_mesa_reactions` (`93` or `94`,
        // `net_approx21.f90:67-68`); the auxiliary rates start after it.
        let last_mesa = if idx.plus_co56 { 93 } else { 92 };
        assert_eq!(idx.ifa, last_mesa + 1, "{net}");
        let mut ratdum = vec![0.0; NRAT];
        ratdum[last_mesa] = -1.0e-3;
        let err = run_special(&idx, species, &mut ratdum, 1.0e9).unwrap_err();
        assert!(
            matches!(&err, NetError::IntegrationError(m)
                if m.contains("missing rate")),
            "{net}: {err}"
        );
        // A negative auxiliary rate past `num_mesa_reactions` is not checked.
        let mut ratdum = vec![0.0; NRAT];
        ratdum[last_mesa + 1] = -1.0e-3;
        assert!(
            run_special(&idx, species, &mut ratdum, 1.0e9).is_ok(),
            "{net}"
        );
    }
}

#[test]
fn test_approx21_special_reactions_nan_dratdumdy1_iralf2_returns_error() {
    // `net_approx21.f90:835-849`: `is_bad(dratdumdy1(iralf2))` ends in `stop`.
    let (idx, species) = indices("approx21.net");
    let mut ratdum = vec![0.0; NRAT];
    ratdum[idx.irhegp] = 1.0;
    ratdum[idx.irdgn] = 1.0;
    ratdum[idx.irheng] = 1.0;
    ratdum[idx.irdpg] = 1.0;
    let ok = run_special(&idx, species, &mut ratdum.clone(), 2.0e9).unwrap();
    assert!(ok[idx.iralf2].is_finite());
    ratdum[idx.irhng] = f64::NAN;
    let err = run_special(&idx, species, &mut ratdum, 2.0e9).unwrap_err();
    assert!(
        matches!(&err, NetError::IntegrationError(m) if m.contains("iralf2")),
        "{err}"
    );
}

#[test]
fn test_approx21_rfe56ec_lookup_independent_of_net_and_errors_on_short_slice() {
    use spyres_chem::{get_composition_info, NuclideCatalog};
    use spyres_net::approx21_qs::Approx21ReactionQs;
    use spyres_net::{
        net_get_with_qs, std_reaction_qs_tables, try_global_approx21_qs,
    };
    use spyres_rates::ScreeningMode;

    let qs = try_global_approx21_qs().expect("approx21 global qs");
    assert!(qs.qtotal_rpp > 0.0 && qs.qr3alf > 0.0);

    // Every net using approx21(cr60) / approx21(mn56) / approx21(cr56) gets standard
    // Qs matching std_reaction_qs_tables regardless of whether rfe56ec_fake_* is in g.reactions
    let mut g =
        NetGeneralInfo::from_name("approx21_cr60_plus_co56.net").expect("net");
    assert!(
        g.reaction_index_by_name("rfe56ec_fake_to_cr60").is_none(),
        "fake ec reaction is outside g.reactions"
    );
    let (mut std_qs, mut std_neu_qs) = std_reaction_qs_tables();
    let ir_cr60 = RatesCatalog::builtin()
        .reaction_id_by_name("rfe56ec_fake_to_cr60")
        .expect("id");
    std_qs[ir_cr60 - 1] += 25.0;
    std_neu_qs[ir_cr60 - 1] += 10.0;

    let idx = Approx21Indices::from_net(&g);
    let mut x = vec![0.0_f64; g.num_isos];
    x[idx.ih1] = 0.25;
    x[idx.ihe4] = 0.25;
    x[idx.ife56] = 0.25;
    x[idx.ico56] = 0.25;
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &g.chem_id,
        &x,
        false,
    )
    .expect("comp");
    let rf = vec![1.0_f64; g.num_reactions];
    let log_t = 9.6;
    let temp = spyres_math::exp10(log_t);
    let log_rho = 8.0;
    let rho = spyres_math::exp10(log_rho);

    let out_std = net_get_with_qs(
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
        &[],
        &[],
        ScreeningMode::Extended,
    )
    .expect("std");
    let out_pert = net_get_with_qs(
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
        &std_qs,
        &std_neu_qs,
        ScreeningMode::Extended,
    )
    .expect("pert");
    assert_ne!(
        out_std.eval.eps_nuc.unwrap().to_bits(),
        out_pert.eval.eps_nuc.unwrap().to_bits()
    );
    assert_ne!(
        out_std.eval.eps_neu_total.unwrap().to_bits(),
        out_pert.eval.eps_neu_total.unwrap().to_bits()
    );

    let err =
        Approx21ReactionQs::from_caller_tables(&g, &[1.0], &[]).unwrap_err();
    assert!(err.to_string().contains("caller Q table length"));

    // Perturbed reaction_neuqs_factor applies when caller slice is empty
    g.reaction_neuqs_factor = 0.5;
    let scaled =
        Approx21ReactionQs::from_caller_tables(&g, &[], &[]).expect("scaled");
    assert_eq!(scaled.qneu_rpp, qs.qneu_rpp * 0.5);
}

fn approx21_he_burn_inputs(
    net_name: &str,
) -> (
    NetGeneralInfo,
    Approx21Indices,
    Vec<f64>,
    spyres_chem::CompositionResult,
    Vec<f64>,
) {
    use spyres_chem::{get_composition_info, NuclideCatalog};

    let g = NetGeneralInfo::from_name(net_name).expect("net");
    let idx = Approx21Indices::from_net(&g);
    let mut x = vec![0.0_f64; g.num_isos];
    x[idx.ih1] = 0.35;
    x[idx.ihe4] = 0.35;
    x[idx.ic12] = 0.10;
    x[idx.io16] = 0.10;
    x[idx.ini56] = 0.05;
    x[idx.ife56] = 0.05;
    if idx.plus_co56 {
        x[idx.ico56] = 0.01;
        x[idx.ih1] -= 0.01;
    }
    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &g.chem_id,
        &x,
        false,
    )
    .expect("comp");
    let rf = vec![1.0_f64; g.num_reactions];
    (g, idx, x, comp, rf)
}

#[test]
fn test_approx21_populates_per_reaction_rates() {
    use spyres_net::{
        eval_net_with_work_and_qs, NetWorkState, APPROX21_CO56_NUM_REACTIONS,
        APPROX21_NUM_REACTIONS, NUM_RVS,
    };
    use spyres_rates::ScreeningMode;

    let log_t = 8.8;
    let temp = spyres_math::exp10(log_t);
    let log_rho = 5.0;
    let rho = spyres_math::exp10(log_rho);

    for (net_name, expected_total_r) in [
        ("approx21.net", APPROX21_NUM_REACTIONS),
        ("approx21_plus_co56.net", APPROX21_CO56_NUM_REACTIONS),
    ] {
        let (g, idx, x, comp, rf) = approx21_he_burn_inputs(net_name);
        let mut w = NetWorkState::new(&g);
        let mut dydt = vec![[spyres_net::Quad::default(); NUM_RVS]; g.num_isos];
        let (_enuc, _dt, _dr, eneu) = eval_net_with_work_and_qs(
            &g,
            &mut w,
            &mut dydt,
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
            &[],
            &[],
            ScreeningMode::Extended,
            false,
            false,
        )
        .expect("eval_net_with_work_and_qs");

        assert!(w.raw_rate.len() >= expected_total_r);
        assert!(w.raw_rate[..idx.ifa].iter().any(|&v| v > 0.0));
        assert!(w.screened_rate[..idx.ifa].iter().any(|&v| v > 0.0));
        assert!(w.eps_nuc_rate[..idx.ifa].iter().any(|&v| v != 0.0));
        let sum_neu_rate: f64 = w.eps_neu_rate[..expected_total_r].iter().sum();
        assert!(
            (sum_neu_rate - eneu).abs() <= 1.0e-12 * eneu.abs().max(1.0),
            "{net_name}: sum eps_neu_rate {sum_neu_rate} vs eps_neu_total {eneu}"
        );
        for k in idx.ifa..expected_total_r {
            assert_eq!(w.raw_rate[k], 0.0);
            assert_eq!(w.screened_rate[k], 0.0);
            assert_eq!(w.eps_nuc_rate[k], 0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_approx21_with_qs(
    g: &NetGeneralInfo,
    x: &[f64],
    log_t: f64,
    log_rho: f64,
    eta: f64,
    rf: &[f64],
    qs: &[f64],
    neu_qs: &[f64],
) -> spyres_net::NetEvalWithQsResult {
    use spyres_chem::{get_composition_info, NuclideCatalog};
    use spyres_net::net_get_with_qs;
    use spyres_rates::ScreeningMode;

    let comp = get_composition_info(
        NuclideCatalog::builtin_ref(),
        &g.chem_id,
        x,
        false,
    )
    .expect("comp");
    net_get_with_qs(
        g,
        false,
        x,
        spyres_math::exp10(log_t),
        log_t,
        spyres_math::exp10(log_rho),
        log_rho,
        comp.abar,
        comp.zbar,
        comp.z2bar,
        comp.ye,
        eta,
        0.0,
        0.0,
        rf,
        1.0,
        qs,
        neu_qs,
        ScreeningMode::Extended,
    )
    .expect("net_get_with_qs")
}

#[test]
fn test_approx21_caller_qs_affect_categories_neutrinos_and_pp() {
    use spyres_net::std_reaction_qs_tables;

    let (mut qs, mut neu_qs) = std_reaction_qs_tables();
    let ir_pp = RatesCatalog::builtin()
        .reaction_id_by_name("rpp_to_he3")
        .unwrap();
    let ir_c12 = RatesCatalog::builtin()
        .reaction_id_by_name("r_c12_ag_o16")
        .unwrap();
    let ir_cpg = RatesCatalog::builtin()
        .reaction_id_by_name("rc12_to_n14")
        .unwrap();
    qs[ir_pp - 1] *= 2.0;
    qs[ir_c12 - 1] *= 3.0;
    neu_qs[ir_pp - 1] *= 4.0;
    neu_qs[ir_cpg - 1] *= 4.0;

    for net_name in ["approx21.net", "approx21_plus_co56.net"] {
        let (g, idx, x, _comp, rf) = approx21_he_burn_inputs(net_name);
        let out_std =
            eval_approx21_with_qs(&g, &x, 8.8, 5.0, 0.5, &rf, &[], &[]);
        let out_pert =
            eval_approx21_with_qs(&g, &x, 8.8, 5.0, 0.5, &rf, &qs, &neu_qs);
        assert_ne!(
            out_std.eval.eps_neu_total.unwrap().to_bits(),
            out_pert.eval.eps_neu_total.unwrap().to_bits()
        );
        assert!(out_std
            .eval
            .eps_nuc_categories
            .expect("categories")
            .iter()
            .zip(&out_pert.eval.eps_nuc_categories.expect("categories"))
            .any(|(a, b)| a.to_bits() != b.to_bits()));

        let mut x_pp = vec![0.0_f64; g.num_isos];
        x_pp[idx.ih1] = 0.70;
        x_pp[idx.ihe4] = 0.28;
        x_pp[idx.ic12] = 0.02;
        let pp_std =
            eval_approx21_with_qs(&g, &x_pp, 7.3, 2.0, 0.0, &rf, &[], &[]);
        let pp_pert =
            eval_approx21_with_qs(&g, &x_pp, 7.3, 2.0, 0.0, &rf, &qs, &neu_qs);
        assert_ne!(
            pp_std.eval.eps_nuc.unwrap().to_bits(),
            pp_pert.eval.eps_nuc.unwrap().to_bits()
        );
        assert_ne!(
            pp_std.eval.eps_neu_total.unwrap().to_bits(),
            pp_pert.eval.eps_neu_total.unwrap().to_bits()
        );
        assert_ne!(
            pp_std.eval.d_eps_nuc_dx.as_ref().unwrap()[idx.ih1].to_bits(),
            pp_pert.eval.d_eps_nuc_dx.as_ref().unwrap()[idx.ih1].to_bits()
        );
    }
}

#[test]
fn test_approx21_symbolic_d_dxdt_dx_matches_numeric() {
    use spyres_net::{net_get, net_get_symbolic_d_dxdt_dx};
    use spyres_rates::ScreeningMode;

    let log_t = 8.8;
    let temp = spyres_math::exp10(log_t);
    let log_rho = 5.0;
    let rho = spyres_math::exp10(log_rho);

    for net_name in ["approx21.net", "approx21_plus_co56.net"] {
        let (g, _idx, x, comp, rf) = approx21_he_burn_inputs(net_name);
        // #1170.1 non-departure: net_get_symbolic_d_dxdt_dx matches numeric approx21 Jacobian
        let full = net_get(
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
        .expect("full");
        let sym = net_get_symbolic_d_dxdt_dx(
            &g,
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
        .expect("sym");
        let full_jac = full.d_dxdt_dx.as_deref().expect("full d_dxdt_dx");
        assert_eq!(sym.len(), full_jac.len());
        for (a, b) in sym.iter().zip(full_jac) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
