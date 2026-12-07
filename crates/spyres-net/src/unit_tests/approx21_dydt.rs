// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `crate::approx21_dydt`.

use spyres_math::Quad;

use crate::approx21::Approx21Indices;
use crate::approx21_dydt::approx21_dydt;
use crate::approx21_eval::approx21_dfdt_dfdrho;
use crate::types::{NetError, NetGeneralInfo};

fn load_approx21(name: &str) -> (NetGeneralInfo, Approx21Indices) {
    let g = NetGeneralInfo::from_name(name).expect("load builtin net");
    let idx = Approx21Indices::from_net(&g);
    (g, idx)
}

#[test]
fn approx21_dydt_quad_accumulation_is_left_to_right() {
    let (g, idx) = load_approx21("approx21.net");
    let species = g.num_isos;
    let nrat = g.num_reactions + 23;
    let big = spyres_math::powi(2.0, 113);

    // Witness 1 (he4, !deriva): block 2 adds onto block 1's Quad sum.
    let mut y = vec![0.0_f64; species];
    let mut rat = vec![0.0_f64; nrat];
    y[idx.ic12] = 1.0;
    rat[idx.ir1212] = 2.0 * big; // 0.5 * 1 * 1 * 2*big = big
    y[idx.io16] = 1.0;
    rat[idx.iroga] = 1.25;
    y[idx.ine20] = 1.0;
    rat[idx.irnega] = 1.25;
    y[idx.img24] = 1.0;
    rat[idx.irmgga] = -big;

    let mut dydt = vec![0.0_f64; species];
    approx21_dydt(
        &idx, &y, &rat, &rat, false, 0.0, 1.0e10, 0, 1.0e9, 1.0e7, &mut dydt,
    )
    .expect("finite he4 dydt");

    let seq_he4 = ((Quad::from_f64(big) + Quad::from_f64(1.25))
        + Quad::from_f64(1.25))
        + Quad::from_f64(-big);
    let grp_he4 = Quad::from_f64(big)
        + ((Quad::from_f64(1.25) + Quad::from_f64(1.25))
            + Quad::from_f64(-big));
    assert_ne!(
        seq_he4.to_f64().to_bits(),
        grp_he4.to_f64().to_bits(),
        "test witness must distinguish sequential vs grouped Quad sums",
    );
    assert_eq!(
        dydt[idx.ihe4].to_bits(),
        seq_he4.to_f64().to_bits(),
        "he4 must accumulate left-to-right sequentially in Quad",
    );

    // Witness 2 (ni56 in approx21_dfdy_heavy.rs): block 2 adds onto block 1
    y.fill(0.0);
    rat.fill(0.0);
    y[idx.ini56] = 1.0;
    rat[idx.irniga] = -big; // block 1: -y(ni56) * irniga = +big
    y[idx.ife54] = 1.0;
    y[idx.iprot] = 1.0;
    rat[idx.ir3f54] = 1.25; // block 2 t1
    y[idx.ife52] = 1.0;
    y[idx.ihe4] = 1.0;
    rat[idx.ir7f54] = 1.25; // block 2 t3
    rat[idx.ir8f54] = big; // block 2 t4 = -big

    dydt.fill(0.0);
    approx21_dydt(
        &idx, &y, &rat, &rat, true, 0.0, 1.0e10, 0, 1.0e9, 1.0e7, &mut dydt,
    )
    .expect("finite ni56 dydt");
    assert_eq!(
        dydt[idx.ini56].to_bits(),
        seq_he4.to_f64().to_bits(),
        "ni56 must accumulate left-to-right sequentially in Quad",
    );
}

#[test]
fn approx21_dydt_ar36_ca40_operand_and_deriva_pair_order() {
    let (g, idx) = load_approx21("approx21.net");
    let species = g.num_isos;
    let nrat = g.num_reactions + 23;

    // Distinct non-associative IEEE-754 product witness:
    // ((y * rgp) * r1) != ((y * r1) * rgp) in f64.
    let y_val = 1.1_f64;
    let r1_val = 2.3_f64;
    let rgp_val = 1.1_f64;
    let y_rgp_r1 = (y_val * rgp_val) * r1_val;
    let y_r1_rgp = (y_val * r1_val) * rgp_val;
    assert_ne!(y_rgp_r1.to_bits(), y_r1_rgp.to_bits());

    // !deriva checks across ar36, ca40, ti44, cr48:
    // ar36 a2 = -y*r1*rgp, a4 = +y*rgp*r1
    // ca40 a2 = -y*rgp*r1, a4 = +y*rgp*r1
    // ti44/cr48 a2 = -y*r1*rgp, a4 = +y*r1*rgp
    let mut y = vec![0.0_f64; species];
    let mut rat = vec![0.0_f64; nrat];
    y[idx.ica40] = y_val;
    rat[idx.ircagp] = rgp_val;
    rat[idx.iru1] = r1_val;
    y[idx.iti44] = y_val;
    rat[idx.irtigp] = rgp_val;
    rat[idx.irv1] = r1_val;
    y[idx.icr48] = y_val;
    rat[idx.ircrgp] = rgp_val;
    rat[idx.irw1] = r1_val;
    y[idx.ife52] = y_val;
    rat[idx.irfegp] = rgp_val;
    rat[idx.irx1] = r1_val;
    let mut dydt = vec![0.0_f64; species];
    approx21_dydt(
        &idx, &y, &rat, &rat, false, 0.0, 1.0e10, 0, 1.0e9, 1.0e7, &mut dydt,
    )
    .expect("finite ar36..cr48 !deriva");

    // ar36 receives a4 = y(ca40)*ircagp*iru1 (y*rgp*r1).
    assert_eq!(dydt[idx.iar36].to_bits(), y_rgp_r1.to_bits());
    // ca40 receives a2 = -y(ca40)*ircagp*iru1 and a4 = y(ti44)*irtigp*irv1.
    let exp_ca40 = (Quad::from_f64((-y_val * rgp_val) * r1_val)
        + Quad::from_f64(y_rgp_r1))
    .to_f64();
    assert_eq!(dydt[idx.ica40].to_bits(), exp_ca40.to_bits());
    // ti44 receives a2 = -y(ti44)*irv1*irtigp and a4 = y(cr48)*irw1*ircrgp.
    let exp_ti44 = (Quad::from_f64((-y_val * r1_val) * rgp_val)
        + Quad::from_f64(y_r1_rgp))
    .to_f64();
    assert_eq!(dydt[idx.iti44].to_bits(), exp_ti44.to_bits());
    // cr48 receives a2 = -y(cr48)*irw1*ircrgp and a4 = y(fe52)*irx1*irfegp.
    assert_eq!(dydt[idx.icr48].to_bits(), exp_ti44.to_bits());

    // Check ar36 a2 (-y*r1*rgp) and ca40 a2 (-y*rgp*r1) individually.
    y.fill(0.0);
    rat.fill(0.0);
    y[idx.iar36] = y_val;
    rat[idx.irt1] = r1_val;
    rat[idx.irargp] = rgp_val;
    approx21_dydt(
        &idx, &y, &rat, &rat, false, 0.0, 1.0e10, 0, 1.0e9, 1.0e7, &mut dydt,
    )
    .expect("ar36 a2");
    assert_eq!(
        dydt[idx.iar36].to_bits(),
        ((-y_val * r1_val) * rgp_val).to_bits(),
    );

    y.fill(0.0);
    rat.fill(0.0);
    y[idx.ica40] = y_val;
    rat[idx.iru1] = r1_val;
    rat[idx.ircagp] = rgp_val;
    approx21_dydt(
        &idx, &y, &rat, &rat, false, 0.0, 1.0e10, 0, 1.0e9, 1.0e7, &mut dydt,
    )
    .expect("ca40 a2");
    assert_eq!(
        dydt[idx.ica40].to_bits(),
        ((-y_val * rgp_val) * r1_val).to_bits(),
    );

    // deriva pair-order witness on ar36 (a3..a4 then a7..a8):
    // ((big + 1.25) - big) = 2.0 whereas ((big - big) + 1.25) = 1.25.
    let big = spyres_math::powi(2.0, 113);
    let mut rat0 = vec![0.0_f64; nrat];
    let mut ratd = vec![0.0_f64; nrat];
    y.fill(0.0);
    y[idx.iar36] = 1.0;
    rat0[idx.irt1] = -big;
    ratd[idx.irargp] = 1.0; // a3 = +big; rat0[irargp] = 0 => a4 = 0
    y[idx.ica40] = 1.0;
    rat0[idx.ircagp] = 1.25;
    ratd[idx.iru1] = 1.0; // a7 = y*rat0[ircagp]*ratd[iru1] = 1.25
    ratd[idx.ircagp] = -big;
    rat0[idx.iru1] = 1.0; // a8 = y*ratd[ircagp]*rat0[iru1] = -big
    approx21_dydt(
        &idx, &y, &rat0, &ratd, true, 0.0, 1.0e10, 0, 1.0e9, 1.0e7, &mut dydt,
    )
    .expect("ar36 deriva pair order");
    assert_eq!(dydt[idx.iar36], 2.0);
    assert_ne!(dydt[idx.iar36], 1.25);

    // deriva pair-order witness on ti44 (a3 + a7 then a8):
    // a7 = y(cr48)*rat0[irw1]*ratd[ircrgp],
    // a8 = y(cr48)*ratd[irw1]*rat0[ircrgp].
    y.fill(0.0);
    rat0.fill(0.0);
    ratd.fill(0.0);
    y[idx.iti44] = 1.0;
    rat0[idx.irv1] = -big;
    ratd[idx.irtigp] = 1.0; // a3 = +big
    y[idx.icr48] = 1.0;
    rat0[idx.irw1] = 1.25;
    ratd[idx.ircrgp] = 1.0; // a7 = 1.25
    ratd[idx.irw1] = -big;
    rat0[idx.ircrgp] = 1.0; // a8 = -big
    approx21_dydt(
        &idx, &y, &rat0, &ratd, true, 0.0, 1.0e10, 0, 1.0e9, 1.0e7, &mut dydt,
    )
    .expect("ti44 deriva pair order");
    assert_eq!(dydt[idx.iti44], 2.0);
    assert_ne!(dydt[idx.iti44], 1.25);
}

#[test]
fn approx21_dydt_is_bad_reports_diagnostics_and_zeroes_only_species() {
    for (net_name, exp_species, ec_name) in [
        ("approx21.net", 21_usize, "rni56ec_to_fe56"),
        ("approx21_plus_co56.net", 22_usize, "r_ni56_wk_co56"),
    ] {
        let (g, idx) = load_approx21(net_name);
        let nrat = g.num_reactions + 23;
        let y = vec![1.0e-3_f64; exp_species];
        let mut rat = vec![1.0_f64; nrat];
        let mut dydt = vec![42.0_f64; exp_species + 1];

        // Finite call zeroes only 0..species and preserves sentinel.
        approx21_dydt(
            &idx, &y, &rat, &rat, false, 0.0, 1.0e10, 0, 1.0e9, 1.0e6,
            &mut dydt,
        )
        .expect("finite call succeeds");
        assert_eq!(dydt[exp_species].to_bits(), 42.0_f64.to_bits());

        // NaN and Inf both return IntegrationError with full diagnostics.
        for bad_val in [f64::NAN, f64::INFINITY] {
            rat[idx.ir3a] = bad_val;
            let err = approx21_dydt(
                &idx, &y, &rat, &rat, false, 0.0, 1.0e10, 0, 1.0e9, 1.0e6,
                &mut dydt,
            )
            .expect_err("non-finite dydt must error");
            let msg = err.to_string();
            assert!(matches!(err, NetError::IntegrationError(_)));
            assert!(msg.contains("dydt(i) "), "missing species in: {msg}");
            assert!(msg.contains("log10(temp) = 9"), "missing T: {msg}");
            assert!(msg.contains("log10(rho) = 6"), "missing rho: {msg}");
            assert!(msg.contains("r_he4_he4_he4_to_c12"));
            assert!(msg.contains(ec_name));
            assert!(msg.contains("rfe56aux4"));
            if idx.plus_co56 {
                assert!(msg.contains("r_co56_wk_fe56"));
            }
        }
    }
}

#[test]
fn approx21_dfdt_dfdrho_propagates_bad_dydt_error() {
    let (g, idx) = load_approx21("approx21.net");
    let species = g.num_isos;
    let nrat = g.num_reactions + 23;
    let y = vec![1.0e-3_f64; species];
    let rat0 = vec![1.0_f64; nrat];
    let mut dratdt = vec![0.0_f64; nrat];
    let mut dratdd = vec![0.0_f64; nrat];
    let mion = vec![1.0_f64; species];
    let dfdy = vec![0.0_f64; species * species];
    let mut dfdt = vec![0.0_f64; species];
    let mut dfdrho = vec![42.0_f64; species];
    let mut d_epstotal_dy = vec![42.0_f64; species];

    dratdt[idx.ir3a] = f64::NAN;
    let err_dt = approx21_dfdt_dfdrho(
        &idx,
        species,
        &y,
        &rat0,
        &dratdt,
        &dratdd,
        &mion,
        0.0,
        1.0e10,
        0,
        1.0e9,
        1.0e6,
        &dfdy,
        &mut dfdt,
        &mut dfdrho,
        &mut d_epstotal_dy,
    )
    .expect_err("NaN dratdumdt must abort");
    assert!(matches!(err_dt, NetError::IntegrationError(_)));
    assert_eq!(dfdrho[0].to_bits(), 42.0_f64.to_bits());
    assert_eq!(d_epstotal_dy[0].to_bits(), 42.0_f64.to_bits());

    dratdt[idx.ir3a] = 0.0;
    dratdd[idx.ir3a] = f64::INFINITY;
    let err_dd = approx21_dfdt_dfdrho(
        &idx,
        species,
        &y,
        &rat0,
        &dratdt,
        &dratdd,
        &mion,
        0.0,
        1.0e10,
        0,
        1.0e9,
        1.0e6,
        &dfdy,
        &mut dfdt,
        &mut dfdrho,
        &mut d_epstotal_dy,
    )
    .expect_err("Inf dratdumdd must abort");
    assert!(matches!(err_dd, NetError::IntegrationError(_)));
    assert_eq!(d_epstotal_dy[0].to_bits(), 42.0_f64.to_bits());
}

#[test]
fn approx21_indices_try_from_net_and_beta_cap_nan_parity() {
    let basic = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    assert!(
        Approx21Indices::try_from_net(&basic).is_err(),
        "non-approx21 net must fail instead of silently aliasing slot 0"
    );

    let (g, idx) = load_approx21("approx21.net");
    let total_r = g.num_reactions + 23;
    let mut y = vec![1.0e-4_f64; g.num_isos];
    y[idx.ihe4] = 0.2;
    y[idx.ih1] = 0.2;
    let mut rat = vec![1.0_f64; total_r];
    let mut dt = vec![1.25_f64; total_r];
    let mut dd = vec![2.5_f64; total_r];
    let mut dy1 = vec![0.0_f64; total_r];
    let mut dy2 = vec![0.0_f64; total_r];
    rat[idx.irhe3ag] = f64::NAN;

    crate::approx21_special::approx21_special_reactions(
        &idx, 1.0e8, 1.0e3, 4.0, 2.0, &y, false, 1.0, &mut rat, &mut dt,
        &mut dd, &mut dy1, &mut dy2,
    )
    .expect("special reactions with NaN irhe3ag");
    // `minsd %xmm0(=xx), %xmm3(=NaN)` returns `xx` and zeroes derivatives (`net_approx21.o:10868`).
    let expected_cap = 0.896 / y[idx.ihe4];
    assert_eq!(rat[idx.irhe3ag].to_bits(), expected_cap.to_bits());
    assert_eq!(dy1[idx.irhe3ag], -expected_cap / y[idx.ihe4]);
    assert_eq!(dt[idx.irhe3ag], 0.0);
    assert_eq!(dd[idx.irhe3ag], 0.0);
}
