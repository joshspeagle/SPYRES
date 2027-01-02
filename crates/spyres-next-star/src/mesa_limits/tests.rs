// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests of the MESA timestep limits. Expected values are worked out by
//! hand from the `timestep.f90` formulas cited at each check.

use super::*;
use crate::species::Species;
use spyres_next_engine::state::SpeciesMajor;

/// Species indices of `basic.net` in [`basic`], the network of these
/// tests.
const H1: usize = 0;
const HE4: usize = 2;
const C12: usize = 3;
const O16: usize = 5;
const NE20: usize = 6;

/// The `basic.net` species table.
fn basic() -> Arc<Species> {
    let names = ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
    Arc::new(
        Species::new(
            names.iter().map(|s| (*s).to_owned()).collect(),
            vec![1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0],
            vec![1.0, 2.0, 2.0, 6.0, 7.0, 8.0, 10.0, 12.0],
        )
        .expect("basic.net species"),
    )
}

#[test]
fn test_species_constants_are_the_basic_table_indices() {
    let sp = basic();
    for (i, n) in [
        (H1, "h1"),
        (HE4, "he4"),
        (C12, "c12"),
        (O16, "o16"),
        (NE20, "ne20"),
    ] {
        assert_eq!(sp.index(n), Some(i), "{n}");
    }
}

#[test]
fn basic_net_skips_only_the_silicon_centre_limits() {
    // basic.net has no si28 (`check_lg_XSi_cntr`, `check_XSi_cntr`).
    let got = skipped_for_species(&basic());
    assert_eq!(
        got,
        vec![
            ("delta_lg_XSi_cntr", vec!["si28"]),
            ("delta_XSi_cntr", vec!["si28"]),
        ]
    );
}

#[test]
fn without_oxygen_the_oxygen_centre_limits_are_skipped_and_carbon_kept() {
    // `check_lg_XC_cntr` returns when h1, he4 or c12 is absent
    // (`timestep.f90:1591-1594`), `check_lg_XO_cntr` also without o16 and
    // `check_XO_cntr` only without o16 (`timestep.f90:1841-1842`).
    let sp = Species::new(
        vec!["h1".into(), "he4".into(), "c12".into()],
        vec![1.0, 4.0, 12.0],
        vec![1.0, 2.0, 6.0],
    )
    .expect("species");
    let names: Vec<&str> =
        skipped_for_species(&sp).iter().map(|s| s.0).collect();
    assert!(!names.contains(&"delta_lg_XC_cntr"));
    assert!(!names.contains(&"delta_XC_cntr"));
    assert!(names.contains(&"delta_lg_XO_cntr"));
    assert!(names.contains(&"delta_XO_cntr"));
}

#[test]
fn centre_carbon_and_oxygen_limits_are_skipped_without_those_species() {
    // `check_XC_cntr` and friends return when `net_iso` is 0
    // (`timestep.f90:1789-1790`).
    let sp = Species::new(
        vec!["h1".into(), "he4".into()],
        vec![1.0, 4.0],
        vec![1.0, 2.0],
    )
    .expect("species");
    let lim =
        MesaLimits::new(true, MesaLimitControls::default(), None, Arc::new(sp));
    assert_eq!(lim.iso("c12"), None);
    assert_eq!(lim.iso("o16"), None);
    assert_eq!(lim.iso("he4"), Some(1));
}

fn state(ln_rho: &[f64], ln_t: &[f64], ln_r: &[f64]) -> State {
    let nz = ln_rho.len();
    State {
        dm: vec![1e30; nz],
        ln_rho: ln_rho.to_vec(),
        ln_t: ln_t.to_vec(),
        ln_r: ln_r.to_vec(),
        lum: vec![1e33; nz],
        x: SpeciesMajor::zeros(8, nz),
        ..State::default()
    }
}

/// A six-cell main-sequence-like pair: centre X 0.5 -> 0.4, Y 0.48 ->
/// 0.58, everything else unchanged.
fn pair() -> (State, State) {
    let v = [1.0; 6];
    let mut a = state(&v, &v, &v);
    for k in 0..6 {
        a.x.set(H1, k, 0.7);
        a.x.set(HE4, k, 0.28);
    }
    let mut b = a.clone();
    a.x.set(H1, 5, 0.5);
    b.x.set(H1, 5, 0.4);
    a.x.set(HE4, 5, 0.48);
    b.x.set(HE4, 5, 0.58);
    (a, b)
}

/// A rule with `L_nuc / L = 1` passed in (past the near-ZAMS gate).
fn mk(c: MesaLimitControls) -> MesaLimits {
    mk_lnuc(c, 1.0)
}

/// Six cells, so seven faces, none mixed.
fn faces() -> Arc<Mutex<Vec<bool>>> {
    Arc::new(Mutex::new(vec![false; 7]))
}

/// No burning: every power zero, so no `check_lgL` applies.
const NO_BURN: BurnPowers = BurnPowers {
    nuc: 0.0,
    h: 0.0,
    he: 0.0,
    z: 0.0,
    photo: 0.0,
};

fn mk_lnuc(c: MesaLimitControls, lnuc_div_l: f64) -> MesaLimits {
    let slot = Arc::new(AtomicU64::new(lnuc_div_l.to_bits()));
    MesaLimits::new(true, c, Some(faces()), basic())
        .with_lnuc_div_l(Some(slot))
        .with_burn_powers(Some(Arc::new(Mutex::new(NO_BURN))))
}

/// A rule whose try has the burning powers `new`, after an accepted try
/// with `old`.
fn mk_powers(
    c: MesaLimitControls,
    new: BurnPowers,
    old: Option<BurnPowers>,
) -> MesaLimits {
    let mut lim = mk(c).with_burn_powers(Some(Arc::new(Mutex::new(new))));
    lim.powers_old = old;
    lim
}

/// Powers with only the given ones burning (`h`, `he`, `nuc`), log10 Lsun.
fn burning(h: Option<f64>, he: Option<f64>, nuc: Option<f64>) -> BurnPowers {
    let p = |v: Option<f64>| v.map_or(0.0, |l| Exact::pow(10.0, l));
    BurnPowers {
        nuc: p(nuc),
        h: p(h),
        he: p(he),
        z: 0.0,
        photo: 0.0,
    }
}

/// The step of the tests' tries (s).
const DT: f64 = 1e10;

/// `lim` with the face coefficients `sig` (`nz + 1`) and given
/// `dxdt_nuc` (`dxdt[k * 8 + j]`, s^-1) for `dX_nuc_drop`; weights are the
/// mass numbers.
fn with_rates(lim: MesaLimits, sig: Vec<f64>, dxdt: Vec<f64>) -> MesaLimits {
    let mut lim = lim.with_nuc_drop(Some(Arc::new(Mutex::new(sig))), None);
    lim.nuc = Some(NucRates::Given {
        w: basic().a().to_vec(),
        dxdt,
    });
    lim
}

fn ratios(lim: &MesaLimits, a: &State, b: &State) -> Vec<f64> {
    match lim.evaluate(a, b, DT, false, false) {
        Outcome::Ratios(r) => r,
        other => panic!("{other:?}"),
    }
}

#[test]
fn change_is_zero_up_to_the_limit_and_the_ratio_above() {
    assert_eq!(change(0.01, 0.01, 1.0), 0.0);
    assert_eq!(change(-0.03, 0.01, 1.0), 3.0);
    // time_delta_coeff 2 doubles the limit.
    assert_eq!(change(0.03, 0.01, 2.0), 1.5);
    assert_eq!(change(5.0, -1.0, 1.0), 0.0);
}

#[test]
fn check_change_retries_above_the_hard_limit_unless_skipped() {
    assert_eq!(
        check_change(0.75, 0.25, 0.5, 1.0, false, "x"),
        Ck::Retry("x hard limit".into())
    );
    assert_eq!(check_change(0.75, 0.25, 0.5, 1.0, true, "x"), Ck::Set(3.0));
    // The hard limit scales with time_delta_coeff too.
    assert_eq!(check_change(0.75, 0.25, 0.5, 2.0, false, "x"), Ck::Set(1.5));
    assert!(matches!(
        check_change(f64::NAN, 0.25, 0.5, 1.0, false, "x"),
        Ck::Stop(_)
    ));
}

#[test]
fn slots_follow_mesa_including_the_two_collisions() {
    assert_eq!(tlim::NUM, 58);
    assert_eq!(tlim::LG_XSI_CNTR, tlim::LG_XNE_CNTR);
    assert_eq!(tlim::XH_CNTR, tlim::LG_XO_CNTR);
    assert_eq!(why_str(tlim::LG_XNE_CNTR), "lg_XSi_cntr");
    assert_eq!(why_str(tlim::LG_XO_CNTR), "XH_cntr");
    assert_eq!(why_str(1), "varcontrol");
    assert_eq!(why_str(tlim::NUM), "other_limit");
    // Every slot has a label.
    assert!((1..=tlim::NUM).all(|i| !why_str(i).is_empty()));
}

#[test]
fn varcontrol_matches_the_upstream_sum_on_six_cells() {
    // Only ln T changes, by 0.1 in cell 2 (0-based, surface first).
    // Interior windows k = 2, 3 (0-based) both contain cell 2: 2 x 0.1/5;
    // the surface 3-cell term contains it: 0.1/3; the (2x0 + x1) and
    // centre terms do not. sumterm(lnT) = 0.04 + 0.0333...; sumscales =
    // max(1,|lnrho_0|=2) + max(1,|lnT_0|=10) + max(1,|lnR_0|=25) = 37;
    // nterms = 18.
    let r = [2.0; 6];
    let t0 = [10.0; 6];
    let mut t1 = t0;
    t1[2] += 0.1;
    let lr = [25.0; 6];
    let a = state(&r, &t0, &lr);
    let b = state(&r, &t1, &lr);
    let want = (0.04 + 0.1 / 3.0) / 37.0 / 18.0;
    assert!((varcontrol(&a, &b) - want).abs() < 1e-15 * want.max(1.0));
}

#[test]
fn varcontrol_divides_the_density_term_by_three() {
    let t = [10.0; 6];
    let lr = [25.0; 6];
    let r0 = [2.0; 6];
    let mut r1 = r0;
    r1[2] += 0.1;
    let want = (0.04 + 0.1 / 3.0) / 3.0 / 37.0 / 18.0;
    let got = varcontrol(&state(&r0, &t, &lr), &state(&r1, &t, &lr));
    assert!((got - want).abs() < 1e-15);
}

#[test]
fn filter_is_first_order_without_history_and_low_pass_with_it() {
    assert_eq!(filter_dt_next(10.0, 2.0, None), 5.0);
    // ratio 1 now and before, equal steps: limiter(1) = 1 three times.
    assert!(
        (filter_dt_next(10.0, 1.0, Some((10.0, 1.0))) - 10.0).abs() < 1e-14
    );
    // ratio 2, previous ratio 1, equal steps: limiter(0.5) =
    // 1 + 10 atan(-0.05) = 0.500416..., to the 1/4 power = 0.841064...,
    // then limiter of that.
    let a = 1.0 + 10.0 * spyres_math::atan(-0.05_f64);
    let inner = Exact::pow(a, 0.25);
    let want = 10.0 * (1.0 + 10.0 * spyres_math::atan((inner - 1.0) / 10.0));
    let got = filter_dt_next(10.0, 2.0, Some((10.0, 1.0)));
    assert!((got - want).abs() < 1e-12, "{got} {want}");
}

#[test]
fn centre_abundance_limits_fire_on_a_large_drop() {
    let (a, b) = pair();
    let lim = mk(MesaLimitControls::default());
    let r = ratios(&lim, &a, &b);
    // log10(0.4/0.5) = -0.096_910_013_008_056_4: ratio / 0.05.
    let want = 0.096_910_013_008_056_4 / 0.05;
    assert!((r[tlim::LG_XH_CNTR] - want).abs() < 1e-12);
    // XH and XHe change by 0.1: ratio 10. XH_cntr writes the slot that
    // upstream shares with lg_XO_cntr.
    assert!((r[tlim::XH_CNTR] - 10.0).abs() < 1e-12);
    assert!((r[tlim::XHE_CNTR] - 10.0).abs() < 1e-12);
    // XHe >= XH: lg_XHe applies, log10(0.58/0.48) = 0.0822 < 0.1.
    assert_eq!(r[tlim::LG_XHE_CNTR], 0.0);
    // Centre dX/X: upstream compares X itself with _min = -5 and _max = 0
    // (timestep.f90:1497-1498), so every X > 0 is skipped: no ratio.
    assert_eq!(r[tlim::DX_DIV_X_CNTR], 0.0);
    // check_dX on h1: the largest relative drop over unmixed cells with
    // X >= 1d-3 is the centre's 0.25 < 0.9: ratio 0.
    assert_eq!(r[tlim::DX_DIV_X], 0.0);
}

#[test]
fn a_later_check_replaces_the_ratio_in_a_shared_slot() {
    // lg_XO_cntr on (O16 dominant at the centre, limit set low), then
    // XH_cntr writes the same slot (upstream collision): XH's ratio wins.
    let v = [1.0; 6];
    let mut a = state(&v, &v, &v);
    for k in 0..6 {
        a.x.set(O16, k, 0.6);
        a.x.set(C12, k, 0.3);
        a.x.set(HE4, k, 0.1);
    }
    let mut b = a.clone();
    b.x.set(O16, 5, 0.45);
    b.x.set(C12, 5, 0.29);
    b.x.set(HE4, 5, 0.26);
    let mut c = MesaLimitControls::default();
    c.set_text("delta_lg_XO_cntr_limit", "0.01").unwrap();
    // The O16 drop of 0.15 would stop the run at dX_nuc_drop_limit.
    c.set_text("dX_nuc_drop_limit", "-1").unwrap();
    let lim = mk(c);
    let r = ratios(&lim, &a, &b);
    // XH: centre h1 is 0 before and after: ratio 0 replaces lg_XO's 12.5.
    assert_eq!(r[tlim::LG_XO_CNTR], 0.0);
    // With XH_cntr dropping only on a fall, it returns early (0 >= 0) and
    // lg_XO's ratio |log10(0.45/0.6)| / 0.01 survives.
    let mut c = lim.controls.clone();
    c.set_text("delta_XH_drop_only", ".true.").unwrap();
    let lim = mk(c);
    let r = ratios(&lim, &a, &b);
    let want = 0.124_938_736_608_299_95 / 0.01;
    assert!((r[tlim::LG_XO_CNTR] - want).abs() < 1e-9);
    assert_eq!(why_str(tlim::LG_XO_CNTR), "XH_cntr");
}

#[test]
fn teff_luminosity_and_mass_limits_follow_their_formulas() {
    let (a, mut b) = pair();
    // L x 2 at the surface: lgL change log10(2) = 0.30103 > 0.1; Teff ~
    // L^(1/4): lgTeff change 0.0752575 > 0.01.
    b.lum[0] = 2e33;
    let lim = mk(MesaLimitControls::default());
    let r = ratios(&lim, &a, &b);
    assert!((r[tlim::LGL] - 3.010_299_956_639_812).abs() < 1e-12);
    assert!((r[tlim::DLGTEFF] - 7.525_749_891_599_53).abs() < 1e-9);
    // Mass: one cell gains 10%: log10(6.1/6) / 5e-3.
    let mut c = b.clone();
    c.lum[0] = 1e33;
    c.dm[2] *= 1.1;
    let r = ratios(&lim, &a, &c);
    let want = Exact::log10(6.1 / 6.0) / 5e-3;
    assert!((r[tlim::DMSTAR] - want).abs() < 1e-9, "{}", r[tlim::DMSTAR]);
}

#[test]
fn whole_star_limits_need_their_gate() {
    let (a, mut b) = pair();
    for v in &mut b.ln_rho {
        *v += 0.5 * LN10;
    }
    let lim = mk(MesaLimitControls::default());
    // Gate 1d99: no cell checked, slot untouched.
    assert_eq!(ratios(&lim, &a, &b)[tlim::DLGRHO], 0.0);
    let mut c = MesaLimitControls::default();
    c.set_text("delta_lgRho_limit_min_lgRho", "-10").unwrap();
    c.set_text("delta_lgRho_limit", "0.1").unwrap();
    let lim = mk(c.clone());
    assert!((ratios(&lim, &a, &b)[tlim::DLGRHO] - 5.0).abs() < 1e-12);
    c.set_text("delta_lgRho_hard_limit", "0.3").unwrap();
    let lim = mk(c);
    assert_eq!(
        lim.evaluate(&a, &b, DT, false, false),
        Outcome::Retry("delta_lgRho hard limit".into())
    );
    assert!(matches!(
        lim.evaluate(&a, &b, DT, true, false),
        Outcome::Ratios(_)
    ));
}

#[test]
fn first_model_evaluates_varcontrol_only() {
    let (a, b) = pair();
    let lim = mk(MesaLimitControls::default());
    let Outcome::Ratios(r) = lim.evaluate(&a, &b, DT, false, true) else {
        panic!()
    };
    assert!(r.iter().skip(2).all(|v| *v == 0.0));
}

#[test]
fn dx_limit_species_z_and_upstream_x_quirk() {
    let (a, mut b) = pair();
    let mut a = a;
    for k in 0..6 {
        a.x.set(NE20, k, 0.02);
        b.x.set(NE20, k, 0.02);
    }
    b.x.set(NE20, 3, 0.01);
    let mut c = MesaLimitControls::default();
    c.set_text("dX_limit_species(3)", "'Z'").unwrap();
    c.set_text("dX_div_X_limit(3)", "0.5").unwrap();
    c.set_text("dX_div_X_limit_min_X(3)", "1d-3").unwrap();
    let lim = mk(c.clone());
    // ne20 halves in cell 3: (0.02-0.01)/0.01 = 1 over 0.5.
    assert!((ratios(&lim, &a, &b)[tlim::DX_DIV_X] - 2.0).abs() < 1e-12);
    // 'X' matches no species upstream (timestep.f90:563-564).
    c.set_text("dX_limit_species(3)", "'X'").unwrap();
    let lim = mk(c);
    assert_eq!(ratios(&lim, &a, &b)[tlim::DX_DIV_X], 0.0);
}

/// `check_dX` returns at once when neither mixing nor burning changes the
/// composition (`mix_factor = dxdt_nuc_factor = 0`, `timestep.f90:501`),
/// as in the relaxes that turn both off; with only one of them zero it
/// still limits.
#[test]
fn dx_limits_skip_when_neither_mixing_nor_burning_changes_the_composition() {
    let (a, mut b) = pair();
    let mut a = a;
    for k in 0..6 {
        a.x.set(NE20, k, 0.02);
        b.x.set(NE20, k, 0.02);
    }
    b.x.set(NE20, 3, 0.01);
    let mut c = MesaLimitControls::default();
    c.set_text("dX_limit_species(3)", "'Z'").unwrap();
    c.set_text("dX_div_X_limit(3)", "0.5").unwrap();
    c.set_text("dX_div_X_limit_min_X(3)", "1d-3").unwrap();
    c.dxdt_nuc_factor = 0.0;
    let one_off = ratios(&mk(c.clone()), &a, &b)[tlim::DX_DIV_X];
    assert!((one_off - 2.0).abs() < 1e-12, "{one_off}");
    c.mix_factor = 0.0;
    assert_eq!(ratios(&mk(c), &a, &b)[tlim::DX_DIV_X], 0.0);
}

#[test]
fn centre_abundance_limits_skip_when_neither_mixing_nor_burning() {
    // The centre drops of `centre_abundance_limits_fire_on_a_large_drop`
    // give no ratio once both factors are 0 (timestep.f90:1492-1866).
    let (a, b) = pair();
    let mut c = MesaLimitControls::default();
    c.dxdt_nuc_factor = 0.0;
    let r = ratios(&mk(c.clone()), &a, &b);
    assert!(r[tlim::LG_XH_CNTR] > 0.0 && r[tlim::XH_CNTR] > 0.0);
    c.mix_factor = 0.0;
    let r = ratios(&mk(c), &a, &b);
    for slot in [tlim::LG_XH_CNTR, tlim::XH_CNTR, tlim::XHE_CNTR] {
        assert_eq!(r[slot], 0.0, "slot {slot}");
    }
}

#[test]
fn set_min_d_mix_checks_cells_held_at_the_floor_and_skips_those_above_it() {
    // ne20 halves in cell 3 (ratio 2 against dX_div_X_limit 0.5), whose
    // faces 3 and 4 are mixed.
    let (mut a, mut b) = pair();
    for k in 0..6 {
        a.x.set(NE20, k, 0.02);
        b.x.set(NE20, k, 0.02);
    }
    b.x.set(NE20, 3, 0.01);
    let mut c = MesaLimitControls::default();
    c.set_text("dX_limit_species(3)", "'Z'").unwrap();
    c.set_text("dX_div_X_limit(3)", "0.5").unwrap();
    c.set_text("dX_div_X_limit_min_X(3)", "1d-3").unwrap();
    let mut mixed = vec![false; 7];
    mixed[3] = true;
    mixed[4] = true;
    let floor = crate::glitches::MinDMix::default();
    let mk_d = |c: &MesaLimitControls,
                d4: f64,
                f: Option<crate::glitches::MinDMix>| {
        let mut d = vec![0.0; 6];
        d[3] = 1e3;
        d[4] = d4;
        let floor_only = vec![false, false, false, true, true, false];
        let mut lim = mk(c.clone()).with_d_mix(
            Some((Arc::new(Mutex::new(d)), Arc::new(Mutex::new(floor_only)))),
            f,
        );
        lim.mixed = Some(Arc::new(Mutex::new(mixed.clone())));
        lim
    };
    let div = |lim: &MesaLimits| ratios(lim, &a, &b)[tlim::DX_DIV_X];
    // Without the floor a cell beside a mixed face is skipped.
    assert_eq!(div(&mk_d(&c, 1e3, Some(floor))), 0.0);
    c.set_text("set_min_D_mix", ".true.").unwrap();
    // Both faces at the floor (D_mix = min_D_mix, not above it): checked.
    assert!((div(&mk_d(&c, 1e3, Some(floor))) - 2.0).abs() < 1e-12);
    // One face above the floor: skipped (timestep.f90:541-548).
    assert_eq!(div(&mk_d(&c, 1e5, Some(floor))), 0.0);
    // Central Ye (0.69) below min_center_Ye_for_min_D_mix: cut-off 0.
    let high_ye = crate::glitches::MinDMix {
        min_center_ye: 0.9,
        ..floor
    };
    assert_eq!(div(&mk_d(&c, 1e3, Some(high_ye))), 0.0);
    // The floor's settings or D_mix not passed in: a stop.
    let Outcome::Stop(m) =
        mk_d(&c, 1e3, None).evaluate(&a, &b, DT, false, false)
    else {
        panic!()
    };
    assert!(m.contains("set_min_D_mix"), "{m}");
    let mut lim = mk_d(&c, 1e3, Some(floor));
    lim.face_d = None;
    let Outcome::Stop(m) = lim.evaluate(&a, &b, DT, false, false) else {
        panic!()
    };
    assert!(m.contains("0 and 6 entries for 6 cells"), "{m}");
}

#[test]
fn dx_nuc_drop_below_every_limit_needs_no_rates_and_stops_without_them() {
    let (mut a, mut b) = pair();
    for k in 0..6 {
        a.x.set(C12, k, 0.02);
        b.x.set(C12, k, 0.02);
    }
    b.x.set(C12, 4, 0.01);
    let lim = mk(MesaLimitControls::default());
    // Actual drop 0.01 <= 0.05 bounds MESA's drop: slot 0, no rates read.
    assert_eq!(ratios(&lim, &a, &b)[tlim::DX_NUC_DROP], 0.0);
    let mut c = MesaLimitControls::default();
    c.set_text("dX_nuc_drop_limit", "5d-3").unwrap();
    let lim = mk(c);
    let Outcome::Stop(m) = lim.evaluate(&a, &b, DT, false, false) else {
        panic!()
    };
    assert!(m.contains("dX_nuc_drop_limit"), "{m}");
    assert!(m.contains("mixing coefficients"), "{m}");
}

#[test]
fn dx_nuc_drop_is_burning_less_inflow_capped_by_the_actual_drop() {
    // timestep.f90:2200-2236 on six cells of 1e30 g over DT: c12 0.02 ->
    // 0.01 in cell 4 (actual drop 0.01), limit 5e-3.
    let (mut a, mut b) = pair();
    for k in 0..6 {
        a.x.set(C12, k, 0.02);
        b.x.set(C12, k, 0.02);
    }
    b.x.set(C12, 4, 0.01);
    let mut c = MesaLimitControls::default();
    c.set_text("dX_nuc_drop_limit", "5d-3").unwrap();
    let sp = 8;
    let burning = |d: f64| {
        let mut v = vec![0.0; 6 * sp];
        v[4 * sp + C12] = d / DT;
        v
    };
    let run = |sig: Vec<f64>, dxdt: Vec<f64>| {
        let lim = with_rates(mk(c.clone()), sig, dxdt);
        ratios(&lim, &a, &b)[tlim::DX_NUC_DROP]
    };
    let none = vec![0.0; 7];
    // Burning alone, 6e-3 over DT, below the actual drop.
    let want = -(-6e-3 / DT * DT) / 5e-3;
    assert_eq!(run(none.clone(), burning(-6e-3)).to_bits(), want.to_bits());
    // Inflow from below (face 5) replaces 2e-3 of a 9e-3 burning drop.
    let mut sig = none.clone();
    sig[5] = 2e-3 * 1e30 / (0.01 * DT);
    let inflow = 0.0_f64.max(-sig[5] * (0.01 - 0.02)) * (DT / 1e30);
    let want = -(-9e-3 / DT * DT + inflow) / 5e-3;
    assert!((want - 1.4).abs() < 1e-12, "{want}");
    assert_eq!(run(sig, burning(-9e-3)).to_bits(), want.to_bits());
    // Burning beyond the actual drop is capped by it.
    assert_eq!(
        run(none.clone(), burning(-0.03)).to_bits(),
        (0.01_f64 / 5e-3).to_bits()
    );
    // Inflow from above (face 4) replaces nearly all of it: below the limit.
    let mut sig = none.clone();
    sig[4] = 8e-3 * 1e30 / (0.01 * DT);
    assert_eq!(run(sig, burning(-9e-3)), 0.0);
    // A species that does not burn is passed over, whatever it drops.
    assert_eq!(run(none, burning(1e-20)), 0.0);
}

#[test]
fn dx_nuc_drop_takes_a_split_cell_burn_mean_rate_not_its_mixing() {
    // In a cell burned alone MESA's dxdt_nuc is the burn's mean rate
    // (xa - xa_start) / dt (struct_burn_mix.f90:1132-1134), which the
    // solve leaves alone (net.f90:159-163). Cell 4: mixing takes c12 from
    // 0.2 to about 0.054 (-0.146), the burn by -6e-5; limit 5e-5.
    let (mut a, mut b) = pair();
    for k in 0..6 {
        a.x.set(C12, k, 0.2);
        b.x.set(C12, k, 0.2);
    }
    b.x.set(C12, 4, 0.2 - 0.146 - 6e-5);
    let mut c = MesaLimitControls::default();
    c.set_text("dX_nuc_drop_limit", "5d-5").unwrap();
    // A network rate at the new model larger than the whole drop, so that
    // reading it gives the actual drop.
    let sp = 8;
    let mut dxdt = vec![0.0; 6 * sp];
    dxdt[4 * sp + C12] = -0.2 / DT;
    let mut x_burned = a.x.clone();
    x_burned.set(C12, 4, 0.2 - 6e-5);
    let record = crate::opsplit::SplitTry {
        key: Some((a.age, DT)),
        cells: vec![false, false, false, false, true, false],
        x_burned,
        x_start: a.x.clone(),
        ..Default::default()
    };
    let run = |r: Option<crate::opsplit::SplitTry>| {
        let mut lim = with_rates(mk(c.clone()), vec![0.0; 7], dxdt.clone());
        lim.split_given = r;
        ratios(&lim, &a, &b)[tlim::DX_NUC_DROP]
    };
    let burn = -(((0.2 - 6e-5) - 0.2) / DT * DT);
    assert!(burn <= 6e-5 * (1.0 + 1e-9), "{burn}");
    assert_eq!(run(Some(record.clone())).to_bits(), (burn / 5e-5).to_bits());
    // Without the record the network's rate counts, capped by the actual
    // drop.
    let actual = 0.2 - b.x.get(C12, 4);
    assert_eq!(run(None).to_bits(), (actual / 5e-5).to_bits());
    // A record of another try (another step) is not this try's.
    let mut other = record.clone();
    other.key = Some((a.age, 2.0 * DT));
    assert_eq!(run(Some(other)).to_bits(), (actual / 5e-5).to_bits());
    // A cell the split did not burn keeps the network's rate.
    let mut cold = record;
    cold.cells[4] = false;
    assert_eq!(run(Some(cold)).to_bits(), (actual / 5e-5).to_bits());
}

#[test]
fn helium_luminosity_limit_honours_lg_l_he_burn_min_of_c13_pocket() {
    // check_lgL (timestep.f90:989-1095): lgL_He from 2.1 to 2.2 against
    // delta_lgL_He_limit 0.025: relative excess 3, ratio 1 / 0.9^3.
    let (a, b) = pair();
    let he = |l| burning(None, Some(l), None);
    let at = |c: MesaLimitControls, new, old| {
        ratios(&mk_powers(c, new, Some(old)), &a, &b)[tlim::DLGL_HE]
    };
    let expected = 1.0 / (0.9 * 0.9 * 0.9);
    // The default lgL_He_burn_min 2.5 ignores lgL_He = 2.2.
    let c = MesaLimitControls::default();
    assert_eq!(at(c.clone(), he(2.2), he(2.1)), 0.0);
    // c13_pocket's 2.0 does not.
    let mut c = c;
    c.set_text("lgL_He_burn_min", "2.0").unwrap();
    let r = at(c.clone(), he(2.2), he(2.1));
    assert!((r - expected).abs() < 1e-9, "{r}");
    // Below 2.0 it is ignored again.
    assert_eq!(at(c.clone(), he(1.95), he(1.85)), 0.0);
    // A drop with lgL_He_drop_factor 2: limit 0.05, excess 1.
    let mut d = c.clone();
    d.set_text("lgL_He_drop_factor", "2").unwrap();
    let r = at(d, he(2.1), he(2.2));
    assert!((r - 1.0 / 0.9).abs() < 1e-9, "{r}");
    // H burning more than lgL_He_burn_relative_limit = 3 above it: ignored.
    let with_h = |h| burning(Some(h), Some(2.2), None);
    assert_eq!(at(c.clone(), with_h(5.3), he(2.1)), 0.0);
    let r = at(c.clone(), with_h(5.1), he(2.1));
    assert!((r - expected).abs() < 1e-9, "{r}");
    // The hard limit retries.
    let mut h = c.clone();
    h.set_text("delta_lgL_He_hard_limit", "0.05").unwrap();
    let lim = mk_powers(h, he(2.2), Some(he(2.1)));
    let Outcome::Retry(m) = lim.evaluate(&a, &b, DT, false, false) else {
        panic!()
    };
    assert_eq!(m, "check_lgL_He_change hard limit");
}

#[test]
fn luminosity_limits_stop_while_a_split_burn_cell_is_hot() {
    // With op_split_burn MESA's powers of cells with T_start >=
    // op_split_burn_min_T come from the split burn (net.f90:160-162,
    // hydro_vars.f90:157-162). The test cells are at T = e K.
    let (a, b) = pair();
    let he = |l| burning(None, Some(l), None);
    let mut c = MesaLimitControls::default();
    c.set_text("lgL_He_burn_min", "2.0").unwrap();
    let lim = |min_t| {
        mk_powers(c.clone(), he(2.2), Some(he(2.1))).with_split_burn(min_t)
    };
    let Outcome::Stop(m) = lim(Some(2.0)).evaluate(&a, &b, DT, false, false)
    else {
        panic!()
    };
    assert!(
        m.contains("check_lgL_He") && m.contains("split burn"),
        "{m}"
    );
    // Every cell below op_split_burn_min_T: the limit as without it.
    let r = ratios(&lim(Some(3.0)), &a, &b)[tlim::DLGL_HE];
    assert_eq!(
        r.to_bits(),
        ratios(&lim(None), &a, &b)[tlim::DLGL_HE].to_bits()
    );
    assert!(r > 1.0, "{r}");
    // A limit that is off does not stop.
    let mut off = MesaLimitControls::default();
    off.set_text("delta_lgL_He_limit", "-1").unwrap();
    let quiet =
        mk_powers(off, he(2.2), Some(he(2.1))).with_split_burn(Some(2.0));
    assert!(matches!(
        quiet.evaluate(&a, &b, DT, false, false),
        Outcome::Ratios(_)
    ));
}

#[test]
fn luminosity_limits_need_the_powers_only_while_on() {
    let (a, b) = pair();
    let c = MesaLimitControls::default();
    // No old powers yet (MESA's -1): nothing to compare.
    let new = burning(None, Some(3.0), None);
    let r = ratios(&mk_powers(c.clone(), new, None), &a, &b);
    assert_eq!(r[tlim::DLGL_HE], 0.0);
    // The try's powers not passed in while delta_lgL_He_limit is on: a
    // stop, not a guess.
    let mut none = mk(c.clone());
    none.burn_powers = None;
    let Outcome::Stop(m) = none.evaluate(&a, &b, DT, false, false) else {
        panic!()
    };
    assert!(m.contains("check_lgL_He_change"), "{m}");
    let mut off = c;
    off.set_text("delta_lgL_He_limit", "-1").unwrap();
    let mut lim = mk(off);
    lim.burn_powers = None;
    let out = lim.evaluate(&a, &b, DT, false, false);
    assert!(matches!(out, Outcome::Ratios(_)));
}

#[test]
fn hydrogen_and_nuclear_luminosity_limits_honour_their_burn_minimum() {
    let (a, b) = pair();
    let expected = 1.0 / 0.9;
    // delta_lgL_H_limit 0.05, lgL_H 1.1 -> 1.2: excess 1, unless below
    // lgL_H_burn_min (default 1.5).
    let mut c = MesaLimitControls::default();
    c.set_text("delta_lgL_H_limit", "0.05").unwrap();
    let h = |l| burning(Some(l), None, None);
    let r = |c: &MesaLimitControls, slot| {
        ratios(&mk_powers(c.clone(), h(1.2), Some(h(1.1))), &a, &b)[slot]
    };
    assert_eq!(r(&c, tlim::DLGL_H), 0.0);
    c.set_text("lgL_H_burn_min", "1.0").unwrap();
    assert!((r(&c, tlim::DLGL_H) - expected).abs() < 1e-9);
    // delta_lgL_nuc_limit 0.05 on power_nuc_burn, gated by lgL_nuc_burn_min.
    let mut c = MesaLimitControls::default();
    c.set_text("delta_lgL_nuc_limit", "0.05").unwrap();
    let n = |l| burning(None, None, Some(l));
    let nuc = |c: &MesaLimitControls| {
        ratios(&mk_powers(c.clone(), n(1.2), Some(n(1.1))), &a, &b)
            [tlim::DLGL_NUC]
    };
    assert!((nuc(&c) - expected).abs() < 1e-9, "{}", nuc(&c));
    c.set_text("lgL_nuc_burn_min", "1.5").unwrap();
    assert_eq!(nuc(&c), 0.0);
}

#[test]
fn the_accepted_try_and_not_a_rejected_one_gives_the_old_powers() {
    let (a, _) = pair();
    let b = a.clone();
    let p1 = burning(None, Some(2.0), None);
    let p2 = burning(None, Some(3.0), None);
    let mut lim = mk_powers(MesaLimitControls::default(), p1, None);
    lim.started = true;
    let mut caps = Vec::new();
    TimestepLimits::<Exact>::limits(&mut lim, &a, &b, 7.0, &mut caps);
    Component::on_reject(&mut lim);
    *lim.burn_powers.as_ref().unwrap().lock().unwrap() = p2;
    TimestepLimits::<Exact>::limits(&mut lim, &a, &b, 3.0, &mut caps);
    assert_eq!(lim.powers_old, None);
    Component::on_accept(&mut lim, &b);
    assert_eq!(lim.powers_old, Some(p2));
    let mut back = mk(MesaLimitControls::default());
    Component::restore(&mut back, &Component::snapshot(&lim)).unwrap();
    assert_eq!(back.powers_old, Some(p2));
}

#[test]
fn burn_powers_sum_the_categories_as_set_power_info_does() {
    use spyres_next_engine::micro::NUM_EPS_CATEGORIES as N;
    // Two cells of mass L_SUN g: powers are sums of eps in Lsun.
    let dm = [L_SUN, L_SUN];
    let mut cats = vec![0.0; 2 * N];
    cats[IPP] = 1.0;
    cats[N + ICNO] = 2.0;
    cats[I3ALF] = 4.0;
    cats[N + IPHOTO] = -8.0;
    let p = BurnPowers::of(&dm, &[3.0, 13.0], &cats).unwrap();
    assert_eq!(
        p,
        BurnPowers {
            nuc: 16.0,
            h: 3.0,
            he: 4.0,
            z: 9.0,
            photo: -8.0,
        }
    );
    assert_eq!(BurnPowers::of(&dm, &[1.0], &cats), None);
}

fn judge(
    lim: &mut MesaLimits,
    a: &State,
    b: &State,
    dt: f64,
) -> (f64, &'static str) {
    let mut caps = Vec::new();
    TimestepLimits::<Exact>::limits(lim, a, b, dt, &mut caps);
    let v = TimestepLimits::<Exact>::verdict(lim);
    assert_eq!(v, LimitVerdict::Keep);
    let (why, next) = lim.last_why().unwrap();
    assert_eq!(caps[0].max_dt, next);
    (next, why)
}

#[test]
fn controller_caps_growth_then_largest_step_then_hold_after_a_retry() {
    let (a, _) = pair();
    let b = a.clone();
    let mut c = MesaLimitControls::default();
    c.set_text("max_years_for_timestep", "1d3").unwrap();
    let mut lim = mk(c);
    lim.started = true;
    // Nothing changes: varcontrol 0, ratio 1e-10, the step grows to the
    // factor 1.2 and the label becomes "max increase".
    let dt = 1e9;
    assert_eq!(judge(&mut lim, &a, &b, dt), (1.2 * dt, "max increase"));
    // Larger than 1e3 yr: max_dt.
    let dt = 1e3 * YEAR;
    assert_eq!(judge(&mut lim, &a, &b, dt).1, "max_dt");
    // After a retry, the step may not grow (retry_hold = 1).
    let mut lim = mk(MesaLimitControls::default());
    lim.started = true;
    Component::on_reject(&mut lim);
    assert_eq!(judge(&mut lim, &a, &b, 1e9), (1e9, "hold"));
    // The next model is free again.
    let mut a2 = a.clone();
    a2.model_number += 1;
    a2.age += 1e9;
    assert_eq!(judge(&mut lim, &a2, &b, 1e9).1, "max increase");
}

#[test]
fn hard_limit_retry_uses_timestep_factor_for_retries() {
    let (a, b) = pair();
    let mut c = MesaLimitControls::default();
    c.set_text("delta_XH_cntr_hard_limit", "0.05").unwrap();
    c.set_text("timestep_factor_for_retries", "0.25").unwrap();
    let mut lim = mk(c);
    lim.started = true;
    let mut caps = Vec::new();
    TimestepLimits::<Exact>::limits(&mut lim, &a, &b, 1e9, &mut caps);
    assert_eq!(caps.len(), 0);
    assert_eq!(
        TimestepLimits::<Exact>::verdict(&mut lim),
        LimitVerdict::Retry {
            control: "mesa_timestep_limits",
            dt_factor: 0.25
        }
    );
    // The verdict is taken once.
    assert_eq!(
        TimestepLimits::<Exact>::verdict(&mut lim),
        LimitVerdict::Keep
    );
}

#[test]
fn snapshot_restores_the_controller_history() {
    let mut lim = mk(MesaLimitControls::default());
    lim.old = Some((3.0, 0.5));
    lim.retry_state.lock().unwrap().hold = 7;
    lim.started = true;
    let s = Component::snapshot(&lim);
    let mut back = mk(MesaLimitControls::default());
    assert_eq!(back.old, None);
    Component::restore(&mut back, &s).unwrap();
    assert_eq!(
        (
            back.old,
            back.retry_state.lock().unwrap().hold,
            back.started
        ),
        (Some((3.0, 0.5)), 7, true)
    );
    assert!(Component::restore(&mut back, &[1.0]).is_err());
}

#[test]
fn mixed_faces_that_are_missing_or_of_the_wrong_length_stop_the_run() {
    let (a, b) = pair();
    let c = MesaLimitControls::default();
    let slot = || Some(Arc::new(AtomicU64::new(1.0_f64.to_bits())));
    let none =
        MesaLimits::new(true, c.clone(), None, basic()).with_lnuc_div_l(slot());
    assert!(matches!(
        none.evaluate(&a, &b, DT, false, false),
        Outcome::Stop(_)
    ));
    let short = Some(Arc::new(Mutex::new(vec![false; 6])));
    let lim = MesaLimits::new(true, c, short, basic()).with_lnuc_div_l(slot());
    let Outcome::Stop(m) = lim.evaluate(&a, &b, DT, false, false) else {
        panic!()
    };
    assert!(m.contains("6 entries for 6 cells"), "{m}");
    // The first model needs varcontrol only.
    assert!(matches!(
        lim.evaluate(&a, &b, DT, false, true),
        Outcome::Ratios(_)
    ));
}

#[test]
fn near_zams_gate_reads_lnuc_div_l_of_the_try_and_stops_without_it() {
    // Centre log T up by 0.02 against delta_lgT_cntr_limit 0.01: ratio
    // 2, while X_c = 0.4 > 0.1.
    let (a, mut b) = pair();
    b.ln_t[5] += 0.02 * LN10;
    let c = MesaLimitControls::default();
    let r = ratios(&mk_lnuc(c.clone(), 1.0), &a, &b);
    assert!(
        (r[tlim::DLGT_CNTR] - 2.0).abs() < 1e-9,
        "{}",
        r[tlim::DLGT_CNTR]
    );
    // L_nuc / L = 0.5 < Lnuc_div_L_zams_limit 0.9: before ZAMS, ratio 0.
    let r = ratios(&mk_lnuc(c.clone(), 0.5), &a, &b);
    assert_eq!(r[tlim::DLGT_CNTR], 0.0);
    // Not passed in (or not yet written, NaN): a stop, not a guess.
    let none = MesaLimits::new(true, c.clone(), Some(faces()), basic());
    assert!(matches!(
        none.evaluate(&a, &b, DT, false, false),
        Outcome::Stop(_)
    ));
    let nan = mk_lnuc(c, f64::NAN);
    assert!(matches!(
        nan.evaluate(&a, &b, DT, false, false),
        Outcome::Stop(_)
    ));
}

#[test]
fn the_accepted_try_and_not_a_rejected_one_feeds_the_low_pass_filter() {
    let (a, _) = pair();
    let b = a.clone();
    let mut c = MesaLimitControls::default();
    c.set_text("max_timestep_factor", "0").unwrap();
    c.set_text("min_timestep_factor", "0").unwrap();
    let mut lim = mk(c);
    lim.started = true;
    let mut caps = Vec::new();
    TimestepLimits::<Exact>::limits(&mut lim, &a, &b, 7.0, &mut caps);
    // Rejected: its (dt, ratio) must not become dt_old.
    Component::on_reject(&mut lim);
    TimestepLimits::<Exact>::limits(&mut lim, &a, &b, 3.0, &mut caps);
    assert_eq!(lim.old, None);
    Component::on_accept(&mut lim, &b);
    assert_eq!(lim.old, Some((3.0, 1e-10)));
    // The snapshot after acceptance carries it.
    let mut back = mk(MesaLimitControls::default());
    Component::restore(&mut back, &Component::snapshot(&lim)).unwrap();
    assert_eq!(back.old, lim.old);
}

/// The frozen engine's fixture for the oracle tests below: its ZAMS model
/// after a step that changed nothing, with the limits that read the
/// composition or the helium power off.
mod frozen {
    use spyres_star::state::star_lib_namelist::set_control;
    use spyres_star::{
        load_zams_model, set_hydro_vars, StarControls, StarJobControls,
        StarModel,
    };

    /// Limits that read the composition, off on both sides, so that only
    /// `dX_nuc_drop` sees the metals change.
    pub(super) const QUIET: &[&str] = &[
        "delta_dX_div_X_cntr_limit",
        "delta_lg_XH_cntr_limit",
        "delta_lg_XHe_cntr_limit",
        "delta_lg_XC_cntr_limit",
        "delta_lg_XNe_cntr_limit",
        "delta_lg_XO_cntr_limit",
        "delta_lg_XSi_cntr_limit",
        "delta_XH_cntr_limit",
        "delta_XHe_cntr_limit",
        "delta_XC_cntr_limit",
        "delta_XNe_cntr_limit",
        "delta_XO_cntr_limit",
        "delta_XSi_cntr_limit",
        "delta_lgL_He_limit",
    ];

    /// The frozen ZAMS model after a step that changed nothing.
    pub(super) fn frozen_base() -> StarModel {
        let controls = StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        };
        let mut m = load_zams_model(controls, StarJobControls::default())
            .expect("zams");
        set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
        spyres_star::io::report::set_phot_info(&mut m);
        m.save_start_values().expect("save_start_values");
        m.save_old_values();
        m.aux.step_hist.total_energy_end = -1.0e48;
        m.doing_first_model_of_run = false;
        m.dt = m.dt_next;
        for n in QUIET {
            set_control(&mut m, n, "-1").expect(n);
        }
        m
    }
}

/// `check_dX_nuc_drop` against the frozen engine's own port
/// (`spyres_star::timestep_controller`, `check_dx_nuc_drop_full`) on the
/// same cells, rates and coefficients: the frozen engine is the oracle,
/// so a misreading of `timestep.f90` shared by tests worked out by hand
/// does not pass unseen.
mod frozen_nuc_drop {
    use super::frozen::{frozen_base, QUIET};
    use super::*;
    use spyres_star::state::star_lib_namelist::set_control;
    use spyres_star::{timestep_controller, StarModel, TimestepAction};

    /// The try: cells `(k, species, X_old, X)`, rates `(k, species,
    /// dxdt_nuc dt)` and faces `(face, sig dt / dm_k)` (MESA's face `k`
    /// is this crate's face `k - 1`; faces given with this crate's
    /// numbering), with the controls of both sides.
    struct Case {
        what: &'static str,
        set: &'static [(&'static str, &'static str)],
        x: &'static [(usize, usize, f64, f64)],
        burn: &'static [(usize, usize, f64)],
        sig: &'static [(usize, f64)],
    }

    /// Fills the frozen model's `xa`, `xa_old`, `dxdt_nuc` and `sig`.
    fn apply(m: &mut StarModel, case: &Case) {
        let (nz, sp, dt) = (m.nz, m.species, m.dt);
        assert_eq!(m.xa_old.len(), nz * sp);
        assert_eq!(m.dxdt_nuc.len(), nz * sp);
        for v in &mut m.dxdt_nuc[..nz * sp] {
            *v = 0.0;
        }
        for v in &mut m.sig[..nz] {
            *v = 0.0;
        }
        for &(k, j, x0, x) in case.x {
            m.xa_old[k * sp + j] = x0;
            m.xa[k * sp + j] = x;
        }
        for &(k, j, d) in case.burn {
            m.dxdt_nuc[k * sp + j] = d / dt;
        }
        for &(f, s) in case.sig {
            m.sig[f] = s * m.dm[f] / dt;
        }
    }

    /// The frozen verdict: `Ok(ratio)` (zero unless `dX_nuc_drop` limits
    /// the step) or `Err(retry)`, with the model it judged.
    fn frozen(case: &Case) -> (Result<f64, String>, StarModel) {
        let mut m = frozen_base();
        for (n, v) in case.set {
            set_control(&mut m, n, v).expect(n);
        }
        apply(&mut m, case);
        let (act, rep) = timestep_controller(&mut m);
        let v = match act {
            TimestepAction::KeepGoing => {
                if rep.dt_limit_ratio > 0.0 {
                    assert_eq!(
                        rep.why_tlim,
                        tlim::DX_NUC_DROP,
                        "{}",
                        case.what
                    );
                }
                Ok(rep.dt_limit_ratio)
            }
            TimestepAction::Retry(msg) => Err(msg),
            other => panic!("{}: {other:?}", case.what),
        };
        (v, m)
    }

    /// The rule's verdict on the frozen model's cells.
    fn ours(case: &Case, m: &StarModel) -> Result<f64, String> {
        let (nz, sp) = (m.nz, m.species);
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        let iso: Vec<_> = m.chem_id[..sp]
            .iter()
            .map(|c| cat.get_by_id(*c).expect("chem id"))
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let species = Arc::new(
            Species::new(
                iso.iter().map(|n| n.name.trim_end().to_owned()).collect(),
                iso.iter().map(|n| n.z_plus_n as f64).collect(),
                iso.iter().map(|n| n.z as f64).collect(),
            )
            .expect("species"),
        );
        let mut x0 = SpeciesMajor::zeros(sp, nz);
        let mut x1 = SpeciesMajor::zeros(sp, nz);
        for k in 0..nz {
            for j in 0..sp {
                x0.set(j, k, m.xa_old[k * sp + j]);
                x1.set(j, k, m.xa[k * sp + j]);
            }
        }
        let a = State {
            dm: m.dm[..nz].to_vec(),
            ln_rho: m.lnd[..nz].to_vec(),
            ln_t: m.ln_t[..nz].to_vec(),
            ln_r: m.ln_r[..nz].to_vec(),
            lum: m.lum[..nz].to_vec(),
            x: x0,
            ..State::default()
        };
        let b = State { x: x1, ..a.clone() };
        let mut c = MesaLimitControls::default();
        for n in QUIET {
            c.set_text(n, "-1").expect(n);
        }
        for (n, v) in case.set {
            c.set_text(n, v).expect(n);
        }
        let mut sig = m.sig[..nz].to_vec();
        sig.push(0.0);
        let lim = MesaLimits::new(
            true,
            c,
            Some(Arc::new(Mutex::new(vec![false; nz + 1]))),
            species,
        )
        .with_lnuc_div_l(Some(Arc::new(AtomicU64::new(1.0_f64.to_bits()))))
        .with_burn_powers(Some(Arc::new(Mutex::new(NO_BURN))));
        let mut lim = lim.with_nuc_drop(Some(Arc::new(Mutex::new(sig))), None);
        lim.nuc = Some(NucRates::Given {
            w: iso.iter().map(|n| n.w).collect(),
            dxdt: m.dxdt_nuc[..nz * sp].to_vec(),
        });
        match lim.evaluate(&a, &b, m.dt, false, false) {
            Outcome::Ratios(r) => Ok(r[tlim::DX_NUC_DROP]),
            Outcome::Retry(msg) => Err(msg),
            Outcome::Stop(msg) => panic!("{}: {msg}", case.what),
        }
    }

    const C: usize = 3;
    const N: usize = 4;
    const HE: usize = 2;

    #[allow(clippy::too_many_lines)]
    fn cases(nz: usize) -> Vec<Case> {
        let (s, e) = (0, nz - 1);
        // Leaked so the cell numbers of the centre can be static.
        let leak =
            |v: Vec<(usize, usize, f64, f64)>| -> &'static [_] { Vec::leak(v) };
        let leak_b =
            |v: Vec<(usize, usize, f64)>| -> &'static [_] { Vec::leak(v) };
        let x_c = leak(vec![(400, C, 0.004, 0.0028)]);
        vec![
            Case {
                what: "nothing changes",
                set: &[],
                x: &[],
                burn: &[],
                sig: &[],
            },
            Case {
                what: "actual drop below the limit",
                set: &[],
                x: leak(vec![(400, C, 0.004, 0.003)]),
                burn: &[(400, C, -1e-3)],
                sig: &[],
            },
            Case {
                what: "burning sets the drop",
                set: &[("dX_nuc_drop_limit", "5d-4")],
                x: x_c,
                burn: &[(400, C, -9e-4)],
                sig: &[],
            },
            Case {
                what: "the actual drop caps the burning",
                set: &[("dX_nuc_drop_limit", "5d-4")],
                x: x_c,
                burn: &[(400, C, -3e-3)],
                sig: &[],
            },
            Case {
                what: "inflow from below offsets burning",
                set: &[("dX_nuc_drop_limit", "5d-4")],
                x: leak(vec![(400, C, 0.004, 0.0028), (401, C, 0.004, 0.0035)]),
                burn: &[(400, C, -1.1e-3)],
                sig: &[(401, 0.4)],
            },
            Case {
                what: "inflow from above offsets burning",
                set: &[("dX_nuc_drop_limit", "5d-4")],
                x: leak(vec![(399, C, 0.004, 0.0036), (400, C, 0.004, 0.0028)]),
                burn: &[(400, C, -1.1e-3)],
                sig: &[(400, 0.3), (401, 0.2)],
            },
            Case {
                what: "a species that does not burn is passed over",
                set: &[("dX_nuc_drop_limit", "5d-4")],
                x: x_c,
                burn: &[(400, C, 1e-6)],
                sig: &[],
            },
            Case {
                what: "below dX_nuc_drop_min_X_limit",
                set: &[
                    ("dX_nuc_drop_limit", "5d-4"),
                    ("dX_nuc_drop_min_X_limit", "3d-3"),
                ],
                x: x_c,
                burn: &[(400, C, -9e-4)],
                sig: &[],
            },
            Case {
                what: "helium (Z = 2) is passed over",
                set: &[("dX_nuc_drop_limit", "5d-4")],
                x: leak(vec![(400, HE, 0.3, 0.29)]),
                burn: &[(400, HE, -0.01)],
                sig: &[],
            },
            Case {
                what: "n14 has W 14.003 above a limit of 14",
                set: &[
                    ("dX_nuc_drop_limit", "5d-4"),
                    ("dX_nuc_drop_max_A_limit", "14"),
                ],
                x: leak(vec![(400, N, 0.002, 0.001)]),
                burn: &[(400, N, -9e-4)],
                sig: &[],
            },
            Case {
                what: "c12 has W 12 at a limit of 12",
                set: &[
                    ("dX_nuc_drop_limit", "5d-4"),
                    ("dX_nuc_drop_max_A_limit", "12"),
                ],
                x: x_c,
                burn: &[(400, C, -9e-4)],
                sig: &[],
            },
            Case {
                what: "hard limit retries",
                set: &[("dX_nuc_drop_hard_limit", "8d-4")],
                x: x_c,
                burn: &[(400, C, -9e-4)],
                sig: &[],
            },
            Case {
                what: "time_delta_coeff scales both limits",
                set: &[
                    ("dX_nuc_drop_limit", "5d-4"),
                    ("dX_nuc_drop_hard_limit", "8d-4"),
                    ("time_delta_coeff", "2"),
                ],
                x: x_c,
                burn: &[(400, C, -9e-4)],
                sig: &[],
            },
            Case {
                what: "the step is below dX_nuc_drop_min_yrs_for_dt",
                set: &[
                    ("dX_nuc_drop_limit", "5d-4"),
                    ("dX_nuc_drop_min_yrs_for_dt", "1d30"),
                ],
                x: x_c,
                burn: &[(400, C, -9e-4)],
                sig: &[],
            },
            Case {
                what: "the largest drop in two cells, surface and centre",
                set: &[("dX_nuc_drop_limit", "5d-4")],
                x: leak(vec![(s, C, 0.004, 0.003), (e, C, 0.004, 0.0029)]),
                burn: leak_b(vec![(s, C, -8e-4), (e, C, -7e-4)]),
                sig: &[],
            },
        ]
    }

    #[test]
    fn dx_nuc_drop_matches_the_frozen_engine_on_every_branch() {
        let nz = frozen_base().nz;
        let mut decided = 0;
        for case in cases(nz) {
            let (want, m) = frozen(&case);
            let got = ours(&case, &m);
            match (&want, &got) {
                (Ok(w), Ok(g)) => {
                    assert_eq!(w.to_bits(), g.to_bits(), "{}", case.what);
                    decided += usize::from(*w > 0.0);
                }
                (Err(w), Err(g)) => {
                    assert_eq!(w, g, "{}", case.what);
                    decided += 1;
                }
                _ => panic!("{}: frozen {want:?}, rule {got:?}", case.what),
            }
        }
        // The cases are not all quiet: several set a ratio or a retry.
        assert_eq!(decided, 7);
    }
}

mod frozen_lgl {
    use super::frozen::frozen_base;
    use super::*;
    use spyres_star::state::star_lib_namelist::set_control;
    use spyres_star::{
        compute_power_categories, timestep_controller, StarModel,
        TimestepAction,
    };

    /// `log10 T_max` of the frozen model, as `check_lgL` reads it.
    fn frozen_lg_t(m: &StarModel) -> f64 {
        m.ln_t[..m.nz].iter().fold(f64::MIN, |a, v| a.max(*v)) / LN10
    }

    /// One case: controls `(name, value)` for both engines (a value of
    /// `"GATE+x"` is the engine's own `log10 T_max + x`), the try's powers
    /// (Lsun, in the order `nuc, h, he, z, photo`) and the old powers.
    struct Case {
        what: &'static str,
        set: &'static [(&'static str, &'static str)],
        new: [f64; 5],
        old: [f64; 5],
        slot: usize,
    }

    fn value(v: &str, lg_t: f64) -> String {
        v.strip_prefix("GATE").map_or_else(
            || v.to_owned(),
            |x| format!("{:e}", lg_t + x.parse::<f64>().expect("offset")),
        )
    }

    /// The frozen engine's verdict: `Ok(largest ratio)` or `Err(retry)`.
    fn frozen(case: &Case) -> (Result<f64, String>, BurnPowers) {
        let mut m = frozen_base();
        let lg_t = frozen_lg_t(&m);
        for (n, v) in case.set {
            set_control(&mut m, n, &value(v, lg_t)).expect(n);
        }
        let dm0 = m.dm[0];
        for e in &mut m.eps_nuc[..m.nz] {
            *e = 0.0;
        }
        for c in &mut m.aux.eps_nuc_categories[..m.nz] {
            *c = [0.0; spyres_chem::NUM_CATEGORIES];
        }
        let [nuc, h, he, _, photo] = case.new;
        m.eps_nuc[0] = nuc * L_SUN / dm0;
        m.aux.eps_nuc_categories[0][IPP] = h * L_SUN / dm0;
        m.aux.eps_nuc_categories[0][I3ALF] = he * L_SUN / dm0;
        m.aux.eps_nuc_categories[0][IPHOTO] = photo * L_SUN / dm0;
        let p = compute_power_categories(&m).expect("powers");
        let sh = &mut m.aux.step_hist;
        [
            sh.power_nuc_burn_old,
            sh.power_h_burn_old,
            sh.power_he_burn_old,
            sh.power_z_burn_old,
            sh.power_photo_old,
        ] = case.old;
        let (act, rep) = timestep_controller(&mut m);
        let verdict = match act {
            TimestepAction::KeepGoing => Ok(rep.dt_limit_ratio),
            TimestepAction::Retry(msg) => Err(msg),
            other => panic!("{}: {other:?}", case.what),
        };
        let powers = BurnPowers {
            nuc: p.power_nuc_burn,
            h: p.power_h_burn,
            he: p.power_he_burn,
            z: p.power_z_burn,
            photo: p.power_photo,
        };
        (verdict, powers)
    }

    /// The rule's verdict on the same powers: `Ok(slot ratio)` or
    /// `Err(retry)`.
    fn ours(case: &Case, new: BurnPowers) -> Result<f64, String> {
        let (a, mut b) = pair();
        // No composition change: only the luminosity limits move.
        b.x = a.x.clone();
        let lg_t = lg_t_max(&b);
        let mut c = MesaLimitControls::default();
        c.set_text("delta_lgL_He_limit", "-1").unwrap();
        for (n, v) in case.set {
            c.set_text(n, &value(v, lg_t)).expect(n);
        }
        let [nuc, h, he, z, photo] = case.old;
        let old = BurnPowers {
            nuc,
            h,
            he,
            z,
            photo,
        };
        let mut lim = mk_powers(c, new, Some(old));
        // MESA's `-1` (no power yet) is an old power below zero.
        lim.powers_old = Some(old);
        // MESA's `log10` (`math_lib_crmath.f90`), where the engine's own
        // rounds to nearest: with it the rule must match bit for bit.
        lim.log10 = spyres_math::crlibm::log10_rz;
        match lim.evaluate(&a, &b, DT, false, false) {
            Outcome::Ratios(r) => Ok(r[case.slot]),
            Outcome::Retry(m) => Err(m),
            Outcome::Stop(m) => panic!("{}: {m}", case.what),
        }
    }

    const fn p(nuc: f64, h: f64, he: f64, photo: f64) -> [f64; 5] {
        // `z` is formed from the others by both engines.
        [nuc, h, he, 0.0, photo]
    }

    fn old(nuc: f64, h: f64, he: f64, z: f64, photo: f64) -> [f64; 5] {
        [nuc, h, he, z, photo]
    }

    /// Every early return of `check_lgL` and the cases where it acts.
    #[allow(clippy::too_many_lines)] // one entry per case
    fn cases() -> Vec<Case> {
        use tlim::{DLGL_H, DLGL_HE, DLGL_NUC, DLGL_POWER_PHOTO, DLGL_Z};
        let he_on: &[(&str, &str)] = &[("delta_lgL_He_limit", "0.025")];
        vec![
            Case {
                what: "He: no old power yet (-1)",
                set: he_on,
                new: p(0.0, 0.0, 400.0, 0.0),
                old: old(-1.0, -1.0, -1.0, -1.0, -1.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: no new power",
                set: he_on,
                new: p(0.0, 0.0, 0.0, 0.0),
                old: old(0.0, 0.0, 300.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: below lgL_He_burn_min 2.5",
                set: he_on,
                new: p(0.0, 0.0, 200.0, 0.0),
                old: old(0.0, 0.0, 150.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: c13_pocket's lgL_He_burn_min 2.0",
                set: &[
                    ("delta_lgL_He_limit", "0.025"),
                    ("lgL_He_burn_min", "2.0"),
                ],
                new: p(0.0, 0.0, 200.0, 0.0),
                old: old(0.0, 0.0, 150.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: H stronger by more than the relative limit",
                set: he_on,
                new: p(0.0, 5e6, 400.0, 0.0),
                old: old(0.0, 5e6, 300.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: H stronger, within the relative limit",
                set: he_on,
                new: p(0.0, 2e5, 400.0, 0.0),
                old: old(0.0, 2e5, 300.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: a drop under lgL_He_drop_factor 3",
                set: &[
                    ("delta_lgL_He_limit", "0.025"),
                    ("lgL_He_drop_factor", "3"),
                ],
                new: p(0.0, 0.0, 300.0, 0.0),
                old: old(0.0, 0.0, 400.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: within the limit (ratio <= 1 is 0)",
                set: he_on,
                new: p(0.0, 0.0, 400.0, 0.0),
                old: old(0.0, 0.0, 390.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: the hard limit",
                set: &[
                    ("delta_lgL_He_limit", "0.025"),
                    ("delta_lgL_He_hard_limit", "0.1"),
                ],
                new: p(0.0, 0.0, 400.0, 0.0),
                old: old(0.0, 0.0, 300.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: hard limit only, not exceeded",
                set: &[
                    ("delta_lgL_He_limit", "-1"),
                    ("delta_lgL_He_hard_limit", "0.5"),
                ],
                new: p(0.0, 0.0, 400.0, 0.0),
                old: old(0.0, 0.0, 300.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "He: time_delta_coeff and timestep_dt_factor",
                set: &[
                    ("delta_lgL_He_limit", "0.025"),
                    ("time_delta_coeff", "2"),
                    ("timestep_dt_factor", "0.75"),
                ],
                new: p(0.0, 0.0, 400.0, 0.0),
                old: old(0.0, 0.0, 300.0, 0.0, 0.0),
                slot: DLGL_HE,
            },
            Case {
                what: "H: above lgL_H_burn_min, He the other",
                set: &[("delta_lgL_H_limit", "0.05")],
                new: p(0.0, 100.0, 1.0, 0.0),
                old: old(0.0, 80.0, 1.0, 0.0, 0.0),
                slot: DLGL_H,
            },
            Case {
                what: "H: below lgL_H_burn_min",
                set: &[("delta_lgL_H_limit", "0.05")],
                new: p(0.0, 20.0, 0.0, 0.0),
                old: old(0.0, 10.0, 0.0, 0.0, 0.0),
                slot: DLGL_H,
            },
            Case {
                what: "Z: nuc minus H and He",
                set: &[("delta_lgL_z_limit", "0.05")],
                new: p(2000.0, 100.0, 100.0, 0.0),
                old: old(0.0, 0.0, 0.0, 1500.0, 0.0),
                slot: DLGL_Z,
            },
            Case {
                what: "photo: below min_lgT_for_lgL_power_photo_limit",
                set: &[
                    ("delta_lgL_power_photo_limit", "0.05"),
                    ("min_lgT_for_lgL_power_photo_limit", "GATE+0.1"),
                    ("lgL_power_photo_burn_min", "1"),
                ],
                new: p(0.0, 0.0, 0.0, -400.0),
                old: old(0.0, 0.0, 0.0, 0.0, -300.0),
                slot: DLGL_POWER_PHOTO,
            },
            Case {
                what: "photo: above the gate, |power|",
                set: &[
                    ("delta_lgL_power_photo_limit", "0.05"),
                    ("min_lgT_for_lgL_power_photo_limit", "GATE-0.1"),
                    ("lgL_power_photo_burn_min", "1"),
                ],
                new: p(0.0, 0.0, 0.0, -400.0),
                old: old(0.0, 0.0, 0.0, 0.0, -300.0),
                slot: DLGL_POWER_PHOTO,
            },
            Case {
                what: "nuc: low-T limit",
                set: &[("delta_lgL_nuc_limit", "0.05")],
                new: p(100.0, 0.0, 0.0, 0.0),
                old: old(80.0, 0.0, 0.0, 0.0, 0.0),
                slot: DLGL_NUC,
            },
            Case {
                what: "nuc: above max_lgT_for_lgL_nuc_limit",
                set: &[
                    ("delta_lgL_nuc_limit", "0.05"),
                    ("max_lgT_for_lgL_nuc_limit", "GATE-0.1"),
                ],
                new: p(100.0, 0.0, 0.0, 0.0),
                old: old(80.0, 0.0, 0.0, 0.0, 0.0),
                slot: DLGL_NUC,
            },
            Case {
                what: "nuc: the high-T limit above its lgT_min",
                set: &[
                    ("delta_lgL_nuc_limit", "0.05"),
                    ("delta_lgL_nuc_at_high_T_limit", "0.02"),
                    ("delta_lgL_nuc_at_high_T_limit_lgT_min", "GATE-0.1"),
                ],
                new: p(100.0, 0.0, 0.0, 0.0),
                old: old(80.0, 0.0, 0.0, 0.0, 0.0),
                slot: DLGL_NUC,
            },
            Case {
                what: "nuc: a drop under lgL_nuc_drop_factor 10",
                set: &[("delta_lgL_nuc_limit", "0.01")],
                new: p(80.0, 0.0, 0.0, 0.0),
                old: old(100.0, 0.0, 0.0, 0.0, 0.0),
                slot: DLGL_NUC,
            },
        ]
    }

    #[test]
    fn check_lgl_matches_the_frozen_engine_on_every_early_return() {
        let (base, _) = frozen(&Case {
            what: "nothing limits",
            set: &[],
            new: p(0.0, 0.0, 0.0, 0.0),
            old: old(-1.0, -1.0, -1.0, -1.0, -1.0),
            slot: tlim::DLGL_HE,
        });
        assert_eq!(base, Ok(0.0), "the frozen fixture limits by itself");
        let mut applied = 0;
        for case in &cases() {
            let (want, powers) = frozen(case);
            let got = ours(case, powers);
            eprintln!("{}: frozen {want:?}, ours {got:?}", case.what);
            let bits = |r: &Result<f64, String>| r.clone().map(f64::to_bits);
            assert_eq!(bits(&got), bits(&want), "{}", case.what);
            if matches!(want, Ok(r) if r > 0.0) || want.is_err() {
                applied += 1;
            }
        }
        // The cases where the limit acts, not only the early returns.
        assert!(applied >= 9, "{applied}");
    }

    #[test]
    fn burn_powers_match_the_frozen_set_power_info() {
        use spyres_next_engine::micro::NUM_EPS_CATEGORIES as N;
        let mut m = frozen_base();
        let nz = m.nz;
        let mut cats = vec![0.0; nz * N];
        let parts = [(IPP, 1.1), (ICNO, 0.7), (I3ALF, 0.3), (IPHOTO, -0.2)];
        for k in 0..nz {
            let f = f64::from(u32::try_from(k).unwrap() + 1);
            m.eps_nuc[k] = 3.1 * f;
            m.aux.eps_nuc_categories[k] = [0.0; spyres_chem::NUM_CATEGORIES];
            for (j, v) in parts {
                m.aux.eps_nuc_categories[k][j] = v * f;
                cats[k * N + j] = v * f;
            }
        }
        let p = compute_power_categories(&m).expect("powers");
        let ours = BurnPowers::of(&m.dm[..nz], &m.eps_nuc[..nz], &cats)
            .expect("lengths");
        assert_eq!(
            ours,
            BurnPowers {
                nuc: p.power_nuc_burn,
                h: p.power_h_burn,
                he: p.power_he_burn,
                z: p.power_z_burn,
                photo: p.power_photo,
            }
        );
    }
}

/// `set_min_D_mix` in `check_dX` against the frozen engine on the same
/// model: the frozen `set_mixing_info` gives `D_mix` and the mixing types
/// with the floor off (this crate's input) and on (the oracle's `D_mix`),
/// and the frozen `timestep_controller` the verdict. The floor
/// (`mix_info.f90:241-249`), the cut-off and the boundary distance
/// (`timestep.f90:530-559`) act together.
mod frozen_min_d_mix {
    use super::frozen::{frozen_base, QUIET};
    use super::*;
    use crate::glitches::MinDMix;
    use crate::mixinfo::MixTable;
    use crate::mlt::MixClass;
    use spyres_const::MixingType;
    use spyres_star::state::star_lib_namelist::set_control;
    use spyres_star::{
        set_mixing_info, timestep_controller, StarModel, TimestepAction,
    };

    const HE: usize = 2;

    /// One try: the floor's settings (`None`: `set_min_D_mix` off), the
    /// boundary distance (Msun) and the cell whose he4 drops by `1e-3`
    /// against `dX_limit = 5e-4`; ratios below 1 report as 0.
    #[derive(Clone, Copy)]
    struct Case {
        what: &'static str,
        floor: Option<MinDMix>,
        dist: f64,
        cell: usize,
        /// Whether the drop is checked (a ratio of 2), not skipped.
        checked: bool,
    }

    /// The frozen model with the try's controls, and its mixing: pre-floor
    /// `(D_mix, types)`, then the model after `set_mixing_info` with the
    /// floor (its `xa_old`/`xa` set).
    fn frozen(case: &Case) -> (Vec<f64>, Vec<MixingType>, StarModel) {
        let mut m = frozen_base();
        let set = |m: &mut StarModel, n: &str, v: &str| {
            set_control(m, n, v).expect(n);
        };
        set(&mut m, "dX_limit_species(1)", "'he4'");
        set(&mut m, "dX_limit(1)", "5d-4");
        set(&mut m, "dX_limit_min_X(1)", "1d-3");
        set(&mut m, "dX_mix_dist_limit", &format!("{:e}", case.dist));
        set_mixing_info(&mut m).expect("mixing without the floor");
        let (d0, t0) =
            (m.d_mix[..m.nz].to_vec(), m.mixing_type[..m.nz].to_vec());
        if let Some(f) = case.floor {
            set(&mut m, "set_min_D_mix", ".true.");
            set(&mut m, "min_D_mix", &format!("{:e}", f.min_d_mix));
            set(
                &mut m,
                "mass_lower_limit_for_min_D_mix",
                &format!("{:e}", f.mass_lower_msun),
            );
            set(
                &mut m,
                "mass_upper_limit_for_min_D_mix",
                &format!("{:e}", f.mass_upper_msun),
            );
            set(
                &mut m,
                "min_center_Ye_for_min_D_mix",
                &format!("{:e}", f.min_center_ye),
            );
            set_mixing_info(&mut m).expect("mixing with the floor");
        }
        let sp = m.species;
        let (k, x) = (case.cell, m.xa[case.cell * sp + HE]);
        m.xa_old[k * sp + HE] = x;
        m.xa[k * sp + HE] = x - 1e-3;
        (d0, t0, m)
    }

    fn verdict(m: &mut StarModel, what: &str) -> Result<f64, String> {
        let (act, rep) = timestep_controller(m);
        match act {
            TimestepAction::KeepGoing => {
                if rep.dt_limit_ratio > 0.0 {
                    assert_eq!(rep.why_tlim, tlim::DX, "{what}");
                }
                Ok(rep.dt_limit_ratio)
            }
            TimestepAction::Retry(msg) => Err(msg),
            other => panic!("{what}: {other:?}"),
        }
    }

    fn class(t: MixingType) -> MixClass {
        match t {
            MixingType::NoMixing => MixClass::None,
            MixingType::ConvectiveMixing => MixClass::Convective,
            other => panic!("unexpected mixing type {other:?}"),
        }
    }

    /// This crate's floor on the pre-floor mixing, then its `check_dX`
    /// on the frozen model's cells: `(D_mix, floor_only, verdict)`.
    fn ours(
        case: &Case,
        d0: &[f64],
        t0: &[MixingType],
        m: &StarModel,
    ) -> (Vec<f64>, Vec<bool>, Result<f64, String>) {
        let (nz, sp) = (m.nz, m.species);
        let mut tab = MixTable {
            d: d0.to_vec(),
            class: t0.iter().map(|t| class(*t)).collect(),
            m: m.m[..nz].to_vec(),
            dq: m.dq[..nz].to_vec(),
            ..MixTable::default()
        };
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        let iso: Vec<_> = m.chem_id[..sp]
            .iter()
            .map(|c| cat.get_by_id(*c).expect("chem id"))
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let species = Arc::new(
            Species::new(
                iso.iter().map(|n| n.name.trim_end().to_owned()).collect(),
                iso.iter().map(|n| n.z_plus_n as f64).collect(),
                iso.iter().map(|n| n.z as f64).collect(),
            )
            .expect("species"),
        );
        let mut x0 = SpeciesMajor::zeros(sp, nz);
        let mut x1 = SpeciesMajor::zeros(sp, nz);
        for k in 0..nz {
            for j in 0..sp {
                x0.set(j, k, m.xa_old[k * sp + j]);
                x1.set(j, k, m.xa[k * sp + j]);
            }
        }
        if let Some(f) = &case.floor {
            let az: Vec<(f64, f64)> =
                (0..sp).map(|j| (species.a()[j], species.z()[j])).collect();
            let xc: Vec<f64> = (0..sp).map(|j| x1.get(j, nz - 1)).collect();
            tab.apply_min_d_mix(f, crate::glitches::ye(&xc, &az), M_SUN);
        }
        let floor_only = if tab.floor_only.is_empty() {
            vec![false; nz]
        } else {
            tab.floor_only.clone()
        };
        let a = State {
            dm: m.dm[..nz].to_vec(),
            ln_rho: m.lnd[..nz].to_vec(),
            ln_t: m.ln_t[..nz].to_vec(),
            ln_r: m.ln_r[..nz].to_vec(),
            lum: m.lum[..nz].to_vec(),
            x: x0,
            ..State::default()
        };
        let b = State { x: x1, ..a.clone() };
        let mut c = MesaLimitControls::default();
        for n in QUIET {
            c.set_text(n, "-1").expect(n);
        }
        c.set_text("dX_limit_species(1)", "'he4'").expect("species");
        c.set_text("dX_limit(1)", "5d-4").expect("limit");
        c.set_text("dX_limit_min_X(1)", "1d-3").expect("min X");
        c.set_text("dX_mix_dist_limit", &format!("{:e}", case.dist))
            .expect("dist");
        if case.floor.is_some() {
            c.set_text("set_min_D_mix", ".true.").expect("floor");
        }
        let mut mixed: Vec<bool> = tab.d.iter().map(|d| *d > 0.0).collect();
        mixed.push(false);
        let lim = MesaLimits::new(
            true,
            c,
            Some(Arc::new(Mutex::new(mixed))),
            species,
        )
        .with_lnuc_div_l(Some(Arc::new(AtomicU64::new(1.0_f64.to_bits()))))
        .with_burn_powers(Some(Arc::new(Mutex::new(NO_BURN))))
        .with_d_mix(
            Some((
                Arc::new(Mutex::new(tab.d.clone())),
                Arc::new(Mutex::new(floor_only.clone())),
            )),
            Some(case.floor.unwrap_or_default()),
        );
        let v = match lim.evaluate(&a, &b, m.dt, false, false) {
            Outcome::Ratios(r) => Ok(r[tlim::DX]),
            Outcome::Retry(msg) => Err(msg),
            Outcome::Stop(msg) => panic!("{}: {msg}", case.what),
        };
        (tab.d, floor_only, v)
    }

    #[test]
    fn set_min_d_mix_in_check_dx_matches_the_frozen_engine() {
        let probe = frozen(&Case {
            what: "probe",
            floor: None,
            dist: 0.0,
            cell: 0,
            checked: false,
        });
        let (d0, t0, m0) = probe;
        let nz = m0.nz;
        // The convective core's top face: the outermost face of the
        // centre's mixed region.
        let top = (1..nz)
            .rev()
            .find(|&k| {
                t0[k - 1] == MixingType::NoMixing
                    && t0[k] != MixingType::NoMixing
            })
            .expect("core top");
        let ye_c = m0.ye[nz - 1];
        let msun = |k: usize| m0.m[k] / M_SUN;
        let base = MinDMix::default();
        let at_top = MinDMix {
            min_d_mix: d0[top],
            ..base
        };
        // A cell 0.02 Msun above the core's top (cells outwards from it).
        let mut above = top;
        while above > 0 && m0.m[above] < m0.m[top] + 0.02 * M_SUN {
            above -= 1;
        }
        let cases = [
            Case {
                what: "floor off, cell outside the distance",
                floor: None,
                dist: 1e-2,
                cell: above,
                checked: true,
            },
            Case {
                what: "floor off, cell inside the distance",
                floor: None,
                dist: 3e-2,
                cell: above,
                checked: false,
            },
            Case {
                what: "floor beside the core, cell outside the distance",
                floor: Some(base),
                dist: 1e-2,
                cell: above,
                checked: true,
            },
            Case {
                what: "floor beside the core, cell inside the distance",
                floor: Some(base),
                dist: 3e-2,
                cell: above,
                checked: false,
            },
            Case {
                what: "cell under a face at exactly min_D_mix",
                floor: Some(at_top),
                dist: 0.0,
                cell: top - 1,
                checked: true,
            },
            Case {
                what: "cell under a face just above min_D_mix",
                floor: Some(MinDMix {
                    min_d_mix: d0[top] * (1.0 - f64::EPSILON),
                    ..base
                }),
                dist: 0.0,
                cell: top - 1,
                checked: false,
            },
            Case {
                what: "central Ye at min_center_Ye",
                floor: Some(MinDMix {
                    min_center_ye: ye_c,
                    ..at_top
                }),
                dist: 0.0,
                cell: top - 1,
                checked: true,
            },
            Case {
                what: "central Ye just below min_center_Ye",
                floor: Some(MinDMix {
                    min_center_ye: ye_c + f64::EPSILON * ye_c,
                    ..at_top
                }),
                dist: 0.0,
                cell: top - 1,
                checked: false,
            },
            Case {
                what: "the floor between its mass limits, on cells",
                floor: Some(MinDMix {
                    mass_lower_msun: msun(top - 200),
                    mass_upper_msun: msun(top - 600),
                    ..base
                }),
                dist: 1e-2,
                cell: top - 400,
                checked: true,
            },
            Case {
                what: "the floor between its mass limits, cell below it",
                floor: Some(MinDMix {
                    mass_lower_msun: msun(top - 200),
                    mass_upper_msun: msun(top - 600),
                    ..base
                }),
                dist: 0.0,
                cell: top - 100,
                checked: true,
            },
        ];
        let mut checked = 0;
        for case in cases {
            let (d0, t0, mut m) = frozen(&case);
            let (d, floor_only, got) = ours(&case, &d0, &t0, &m);
            let want_d: Vec<u64> =
                m.d_mix[..nz].iter().map(|v| v.to_bits()).collect();
            let got_d: Vec<u64> = d.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_d, want_d, "{}: D_mix", case.what);
            let want_floor: Vec<bool> = (0..nz)
                .map(|k| {
                    t0[k] == MixingType::NoMixing
                        && m.mixing_type[k] == MixingType::MinimumMixing
                })
                .collect();
            assert_eq!(floor_only, want_floor, "{}: floor_only", case.what);
            let want = verdict(&mut m, case.what);
            match (&want, &got) {
                (Ok(w), Ok(g)) => {
                    assert_eq!(
                        w.to_bits(),
                        g.to_bits(),
                        "{}: frozen {w}, rule {g}",
                        case.what
                    );
                    assert_eq!(*w > 0.0, case.checked, "{}", case.what);
                    checked += usize::from(case.checked);
                }
                _ => panic!("{}: frozen {want:?}, rule {got:?}", case.what),
            }
        }
        // Cases on both sides of every edge.
        assert_eq!(checked, 6);
    }
}

/// `check_adjust_J_q` (`timestep.f90:1941-1958`): `1 - adjust_J_q`
/// against `1 - 0.99` and the hard `1 - 0.98`, the hard limit never
/// skipped; read only for a rotating try that lost mass, and a value of
/// another try or a missing hook is refused (`#2225`).
#[test]
fn adjust_j_q_limit_reads_the_tries_own_value_and_never_skips_its_hard_limit() {
    let (mut a, mut b) = pair();
    a.j_rot = Some(vec![1e15; 6]);
    b.j_rot = Some(vec![1e15; 6]);
    b.age = 1.0;
    b.dt = DT;
    let cell = crate::rotation::TryAdjustJq::default();
    let mut lim = mk(MesaLimitControls::default());
    lim.adjust_j_q = Some(cell.clone());
    // No mass change in the try: no ratio.
    assert_eq!(ratios(&lim, &a, &b)[tlim::ADJUST_J_Q], 0.0);
    // q = 0.985: (1 - 0.985) / 0.01 = 1.5 (to rounding of 1 - q).
    cell.set(&b, -1e25, Some(0.985));
    let r = ratios(&lim, &a, &b)[tlim::ADJUST_J_Q];
    assert_eq!(r, (1.0 - 0.985) / (1.0 - 0.99));
    // A gain, or do_adjust_J_lost off (None): no ratio.
    cell.set(&b, 1e25, Some(0.985));
    assert_eq!(ratios(&lim, &a, &b)[tlim::ADJUST_J_Q], 0.0);
    cell.set(&b, -1e25, None);
    assert_eq!(ratios(&lim, &a, &b)[tlim::ADJUST_J_Q], 0.0);
    // Past the hard limit (q < 0.98): a retry, even with skip_hard.
    cell.set(&b, -1e25, Some(0.975));
    for skip in [false, true] {
        let Outcome::Retry(m) = lim.evaluate(&a, &b, DT, skip, false) else {
            panic!("retry expected");
        };
        assert!(m.contains("check_adjust_J_q hard limit"), "{m}");
    }
    // While a relaxation evolves the model: no limit (`timestep.f90:1949`).
    lim.doing_relax = true;
    assert_eq!(ratios(&lim, &a, &b)[tlim::ADJUST_J_Q], 0.0);
    lim.doing_relax = false;
    // A value of another try is refused.
    let mut c = b.clone();
    c.dt = 0.5 * DT;
    let Outcome::Stop(m) = lim.evaluate(&a, &c, DT, false, false) else {
        panic!("stop expected");
    };
    assert!(m.contains("another try"), "{m}");
    // Cleared: no ratio.
    cell.clear();
    assert_eq!(ratios(&lim, &a, &c)[tlim::ADJUST_J_Q], 0.0);
    // Rotating without the hook: refused.
    lim.adjust_j_q = None;
    let Outcome::Stop(m) = lim.evaluate(&a, &b, DT, false, false) else {
        panic!("stop expected");
    };
    assert!(m.contains("no adjust_J_q"), "{m}");
}

#[test]
fn doing_relax_skips_all_mesa_guarded_limits_even_at_small_dt_coeff() {
    let mut c = MesaLimitControls::default();
    c.time_delta_coeff = 0.25;
    c.delta_lgteff_limit = 0.01;
    c.delta_lgrho_cntr_limit = 0.05;
    c.delta_lgt_cntr_limit = 0.01;
    c.delta_lgt_cntr_limit_only_after_near_zams = false;
    c.delta_lgt_max_limit = 0.01;
    c.delta_lgt_max_limit_lgt_min = 0.0;
    c.delta_lgt_max_at_high_t_limit = 0.01;
    c.delta_lgt_max_at_high_t_limit_lgt_min = 0.0;
    c.delta_ye_hight_limit = 0.001;
    c.mint_for_hight_ye_limit = 1.0;
    c.delta_lgl_limit = 0.1;

    let (a, mut b) = pair();
    b.lum = vec![2.0 * a.lum[0]; b.lum.len()];
    b.ln_r = a.ln_r.iter().map(|v| v + 0.2).collect();
    b.ln_rho = a.ln_rho.iter().map(|v| v + 0.5).collect();
    b.ln_t = a.ln_t.iter().map(|v| v + 0.5).collect();
    // Perturb Ye in the second state.
    for k in 0..b.n_zones() {
        b.x.set(H1, k, 0.5);
        b.x.set(HE4, k, 0.48);
    }

    let mut lim = mk(c);
    lim.doing_relax = false;
    let active = ratios(&lim, &a, &b);
    for slot in [
        tlim::DLGTEFF,
        tlim::DLGRHO_CNTR,
        tlim::DLGT_CNTR,
        tlim::DLGT_MAX,
        tlim::DLGT_MAX_AT_HIGH_T,
        tlim::DELTA_YE_HIGHT,
        tlim::LGL,
    ] {
        assert!(active[slot] > 1.0, "slot {slot} should fire: {active:?}");
    }

    lim.doing_relax = true;
    let relaxed = ratios(&lim, &a, &b);
    for slot in [
        tlim::DLGTEFF,
        tlim::DLGRHO_CNTR,
        tlim::DLGT_CNTR,
        tlim::DLGT_MAX,
        tlim::DLGT_MAX_AT_HIGH_T,
        tlim::DELTA_YE_HIGHT,
        tlim::LGL,
    ] {
        assert_eq!(relaxed[slot], 0.0, "slot {slot} must be skipped in relax");
    }
}

fn with_dlog_eps_nuc(
    mut lim: MesaLimits,
    eps_start: Vec<f64>,
    eps_end: Vec<f64>,
    scale_height: Vec<f64>,
    convective: Vec<bool>,
    bdy_loc: Vec<usize>,
) -> MesaLimits {
    let nz = eps_end.len();
    let slot = eps_nuc_slot(true);
    if let Some(s) = &slot {
        *s.lock().unwrap() = Some(EpsNucSnapshot {
            eps_nuc: eps_end,
            scale_height,
        });
    }
    let faces = Arc::new(Mutex::new(
        convective.into_iter().map(|c| [c, false]).collect(),
    ));
    let bdys = Arc::new(Mutex::new(Some(crate::remesh::StepBoundaries {
        dt: DT,
        nz,
        loc: bdy_loc,
        top: Vec::new(),
    })));
    lim = lim.with_eps_nuc_limit(slot, Some(faces), Some(bdys));
    lim.eps_nuc_start_given = Some(eps_start);
    lim
}

#[test]
fn dlog_eps_nuc_controls_are_honoured_and_default_skips() {
    let mut c = MesaLimitControls::default();
    assert!(c.dlog_eps_nuc_off());
    c.delta_log_eps_nuc_limit = 0.5;
    assert!(!c.dlog_eps_nuc_off());
    c.finish().unwrap();
    let entries = c.entries();
    let class = entries
        .iter()
        .find(|e| e.name == "delta_log_eps_nuc_limit")
        .unwrap()
        .class;
    assert_eq!(class, LimitClass::Honoured);

    let (a, b) = pair();
    let lim = mk(MesaLimitControls::default());
    assert_eq!(ratios(&lim, &a, &b)[tlim::DLOG_EPS_NUC], 0.0);
}

#[test]
fn dlog_eps_nuc_skips_convective_near_boundary_and_low_start() {
    let mut c = MesaLimitControls::default();
    c.delta_log_eps_nuc_limit = 0.5;
    let (a, mut b) = pair();
    let nz = b.n_zones();
    // Place cells 1 cm apart so |r[b] - r[k]| = |b - k|.
    b.ln_r = (0..nz).map(|k| Exact::ln((100 + k) as f64)).collect();

    // Cell 0: eps_nuc_start < 1.0 -> skipped even with 1000x jump.
    // Cell 1: convective[k+1] is true (cell 2 is convective) -> skipped.
    // Cell 2: convective[k] is true -> skipped.
    // Cell 3: |r[5] - r[3]| = 2 <= H_P = 2.5 -> skipped (near boundary 5).
    // Cell 4: |r[5] - r[4]| = 1 <= H_P = 2.5 -> skipped.
    // Cell 5: |r[5] - r[5]| = 0 <= H_P = 2.5 -> skipped.
    let mut eps_start = vec![10.0; nz];
    eps_start[0] = 0.5;
    let mut eps_end = vec![1e4; nz];
    eps_end[0] = 500.0;
    let mut convective = vec![false; nz];
    convective[2] = true;
    let scale_height = vec![2.5; nz];
    // Include an out-of-range index to verify `loc < nz` filtering.
    let lim = with_dlog_eps_nuc(
        mk(c),
        eps_start,
        eps_end,
        scale_height,
        convective,
        vec![5, nz + 3],
    );
    assert_eq!(ratios(&lim, &a, &b)[tlim::DLOG_EPS_NUC], 0.0);
}

#[test]
fn dlog_eps_nuc_reports_soft_ratio_and_retries_above_hard_limit() {
    let mut c = MesaLimitControls::default();
    c.delta_log_eps_nuc_limit = 0.5;
    c.delta_log_eps_nuc_hard_limit = 1.5;
    let (a, mut b) = pair();
    let nz = b.n_zones();
    b.ln_r = (0..nz).map(|k| Exact::ln((100 + k) as f64)).collect();

    // Soft limit: 10^1.0 = 10x jump -> delta_eps = 1.0, ratio = 1.0 / 0.5 = 2.0.
    let eps_start = vec![10.0; nz];
    let mut eps_end = vec![10.0; nz];
    eps_end[1] = 100.0;
    let lim = with_dlog_eps_nuc(
        mk(c.clone()),
        eps_start.clone(),
        eps_end,
        vec![0.5; nz],
        vec![false; nz],
        vec![5],
    );
    let r = ratios(&lim, &a, &b);
    assert!((r[tlim::DLOG_EPS_NUC] - 2.0).abs() < 1e-12, "{r:?}");

    // Hard limit: 10^2.0 = 100x jump -> retry unless skip_hard.
    let mut eps_hard = vec![10.0; nz];
    eps_hard[1] = 1000.0;
    let lim_hard = with_dlog_eps_nuc(
        mk(c),
        eps_start,
        eps_hard,
        vec![0.5; nz],
        vec![false; nz],
        vec![5],
    );
    assert!(matches!(
        lim_hard.evaluate(&a, &b, DT, false, false),
        Outcome::Retry(ref m) if m.contains("delta_log_eps_nuc")
    ));
    let Outcome::Ratios(r_skip) = lim_hard.evaluate(&a, &b, DT, true, false)
    else {
        panic!("ratios expected when skip_hard is true");
    };
    assert!(
        (r_skip[tlim::DLOG_EPS_NUC] - 4.0).abs() < 1e-12,
        "{r_skip:?}"
    );
}

#[test]
fn dlog_eps_nuc_accepts_empty_boundaries_and_stops_on_missing_or_mismatch() {
    let mut c = MesaLimitControls::default();
    c.delta_log_eps_nuc_limit = 0.5;
    let (a, mut b) = pair();
    let nz = b.n_zones();
    b.ln_r = (0..nz).map(|k| Exact::ln((100 + k) as f64)).collect();

    let eps_start = vec![10.0; nz];
    let mut eps_end = vec![10.0; nz];
    eps_end[1] = 100.0;
    let mut lim = with_dlog_eps_nuc(
        mk(c),
        eps_start,
        eps_end,
        vec![0.5; nz],
        vec![false; nz],
        vec![],
    );
    let r = ratios(&lim, &a, &b);
    assert!((r[tlim::DLOG_EPS_NUC] - 2.0).abs() < 1e-12, "{r:?}");

    lim.conv_bdys = None;
    assert!(matches!(
        lim.evaluate(&a, &b, DT, false, false),
        Outcome::Stop(ref m) if m.contains("convective boundaries")
    ));

    lim.conv_bdys = Some(Arc::new(Mutex::new(None)));
    assert!(matches!(
        lim.evaluate(&a, &b, DT, false, false),
        Outcome::Stop(ref m) if m.contains("convective boundaries")
    ));

    lim.conv_bdys =
        Some(Arc::new(Mutex::new(Some(crate::remesh::StepBoundaries {
            dt: DT,
            nz: nz + 1,
            loc: Vec::new(),
            top: Vec::new(),
        }))));
    assert!(matches!(
        lim.evaluate(&a, &b, DT, false, false),
        Outcome::Stop(ref m) if m.contains("conv_bdys holds nz")
    ));
}

/// Departure from MESA (#2409): `time_delta_coeff` does not scale the
/// `adjust_J_q` limits. At `0.5`, MESA's scaled limit `0.005` equals the
/// floor `1 - min_q_for_adjust_J_lost` of `1 - adjust_J_q`, so a try at
/// the floor (`q = 0.995`) would always cut the step; here it passes, and
/// `q = 0.985` gives the ratio of `time_delta_coeff = 1`.
#[test]
fn adjust_j_q_limit_is_not_scaled_by_time_delta_coeff() {
    let (mut a, mut b) = pair();
    a.j_rot = Some(vec![1e15; 6]);
    b.j_rot = Some(vec![1e15; 6]);
    b.age = 1.0;
    b.dt = DT;
    let cell = crate::rotation::TryAdjustJq::default();
    let mut lim = mk(MesaLimitControls {
        time_delta_coeff: 0.5,
        ..MesaLimitControls::default()
    });
    lim.adjust_j_q = Some(cell.clone());
    cell.set(&b, -1e25, Some(0.995));
    assert_eq!(ratios(&lim, &a, &b)[tlim::ADJUST_J_Q], 0.0);
    cell.set(&b, -1e25, Some(0.985));
    let r = ratios(&lim, &a, &b)[tlim::ADJUST_J_Q];
    assert_eq!(r, (1.0 - 0.985) / (1.0 - 0.99));
    // 1 - 0.979 = 0.021 > 0.02 (unscaled hard limit): a retry; MESA's
    // scaled hard limit 0.01 retries already at q = 0.985.
    cell.set(&b, -1e25, Some(0.979));
    assert!(matches!(
        lim.evaluate(&a, &b, DT, false, false),
        Outcome::Retry(_)
    ));
}

#[test]
fn neg_mass_fraction_hold_applies_only_on_negative_xa_rejection() {
    let (mut a, b) = pair();
    let flag = Arc::new(AtomicBool::new(false));
    let mut c = MesaLimitControls::default();
    c.retry_hold = 1.0;
    c.neg_mass_fraction_hold = 3.0;
    c.never_skip_hard_limits = false;
    let mut lim = mk(c).with_neg_xa_retry(Some(Arc::clone(&flag)));
    lim.started = true;

    // Generic / sum rejection (flag false) holds only retry_hold = 1 model.
    a.model_number = 9; // try_model = 10
    Component::on_reject(&mut lim);
    let _ = judge(&mut lim, &a, &b, DT);
    assert_eq!(lim.retry_state.lock().unwrap().hold, 11);

    // Negative mass fraction rejection (flag true) holds max(1, 3) = 3 models
    // and consumes the flag.
    a.model_number = 19; // try_model = 20
    flag.store(true, Ordering::Relaxed);
    Component::on_reject(&mut lim);
    assert!(!flag.load(Ordering::Relaxed));
    let _ = judge(&mut lim, &a, &b, DT);
    assert_eq!(lim.retry_state.lock().unwrap().hold, 23);

    // Following generic rejection holds retry_hold = 1 model (no stale leak).
    a.model_number = 29; // try_model = 30
    Component::on_reject(&mut lim);
    let _ = judge(&mut lim, &a, &b, DT);
    assert_eq!(lim.retry_state.lock().unwrap().hold, 31);

    // Redo clears a pending negative-X flag without triggering a retry hold.
    a.model_number = 39; // try_model = 40
    flag.store(true, Ordering::Relaxed);
    Component::on_redo(&mut lim);
    assert!(!flag.load(Ordering::Relaxed));
    let _ = judge(&mut lim, &a, &b, DT);
    assert_eq!(lim.retry_state.lock().unwrap().hold, 31);
}

#[test]
fn retry_hold_skip_hard_limits_matches_mesa_rule() {
    use super::RetryHold;
    let mut c = MesaLimitControls {
        never_skip_hard_limits: false,
        relax_hard_limits_after_retry: false,
        retry_hold: 1.0,
        ..MesaLimitControls::default()
    };
    let mut rs = RetryHold::INITIAL;
    assert!(!rs.skip_hard_limits(&c, 42));
    rs.record_retry(42, c.retry_hold);
    assert_eq!(rs.hold, 43);
    assert_eq!(rs.last_retry_model, 42);
    // Skips hard limits on retry of model 42 and next model 43 even when
    // relax_hard_limits_after_retry is false (`timestep.f90:107-113`).
    assert!(rs.skip_hard_limits(&c, 42));
    assert!(rs.skip_hard_limits(&c, 43));
    assert!(!rs.skip_hard_limits(&c, 44));
    // never_skip_hard_limits always disables skipping.
    c.never_skip_hard_limits = true;
    assert!(!rs.skip_hard_limits(&c, 42));
    // Verify next_step holds dt when hold > model (`timestep.f90:63`).
    let (a, b) = pair();
    let lim = mk(MesaLimitControls::default());
    lim.retry_state.lock().unwrap().hold = 43;
    let r = vec![0.0; ratios(&lim, &a, &b).len()];
    let (next, why, _) = lim.next_step(&r, 1.0e5, &b, 42);
    assert_eq!(next, 1.0e5);
    assert_eq!(why, tlim::TIMESTEP_HOLD);
}

#[test]
fn check_rel_error_in_energy_handles_soft_hard_relax_and_non_finite() {
    use super::{check_rel_error_in_energy, RelEnergyVerdict};
    assert_eq!(
        check_rel_error_in_energy(5.0e-5, 1.0e-4, 1.0e-3, false, false),
        RelEnergyVerdict::WithinLimit
    );
    assert_eq!(
        check_rel_error_in_energy(1.0e-4, 1.0e-4, 1.0e-3, false, false),
        RelEnergyVerdict::WithinLimit
    );
    match check_rel_error_in_energy(4.0e-4, 1.0e-4, 1.0e-3, false, false) {
        RelEnergyVerdict::LimitRatio(r) => {
            assert!((r - 4.0).abs() < 1.0e-12, "got {r}");
        }
        other => panic!("expected LimitRatio(4.0), got {other:?}"),
    }
    assert_eq!(
        check_rel_error_in_energy(2.0e-3, 1.0e-4, 1.0e-3, false, false),
        RelEnergyVerdict::Retry(
            "hard_limit_for_rel_error_in_energy_conservation"
        )
    );
    // skip_hard_limit falls through to the soft-limit ratio.
    match check_rel_error_in_energy(2.0e-3, 1.0e-4, 1.0e-3, false, true) {
        RelEnergyVerdict::LimitRatio(r) => {
            assert!((r - 20.0).abs() < 1.0e-12, "got {r}");
        }
        other => panic!("expected LimitRatio(20.0), got {other:?}"),
    }
    // doing_relax skips both limits (timestep.f90:2031).
    assert_eq!(
        check_rel_error_in_energy(1.0, 1.0e-4, 1.0e-3, true, false),
        RelEnergyVerdict::Skip
    );
    // Non-finite error stops.
    assert!(matches!(
        check_rel_error_in_energy(f64::NAN, 1.0e-4, 1.0e-3, false, false),
        RelEnergyVerdict::Stop(_)
    ));
}

#[test]
#[allow(clippy::float_cmp)] // exact by construction
fn abs_du_div_cs_of_a_uniform_shear_is_its_ratio_everywhere() {
    // u_k = k (cm s^-1), cs = 4: |du| = 1 at every cell, so
    // abs_du_plus_cs = 5 and abs_du_div_cs = 1/4, which the smoothing keeps
    // (`star_utils.f90:1290-1317`).
    let u: Vec<f64> = (0..8).map(f64::from).collect();
    let cs = vec![4.0; 8];
    let (plus, div) = abs_du_div_cs(&u, &cs, &cs);
    assert!(plus.iter().all(|v| *v == 5.0), "{plus:?}");
    assert!(div.iter().all(|v| *v == 0.25), "{div:?}");
}

#[test]
#[allow(clippy::float_cmp)] // exact by construction
fn abs_dv_div_cs_takes_the_jump_to_the_face_above_and_the_largest_sound_speed()
{
    let v: Vec<f64> = (0..8).map(f64::from).collect();
    let (plus, div) = abs_dv_div_cs(&v, &[4.0; 8]);
    assert!(plus.iter().all(|x| *x == 5.0), "{plus:?}");
    assert!(div.iter().all(|x| *x == 0.25), "{div:?}");
    let v = vec![0.0; 20];
    let mut cs = vec![4.0; 20];
    cs[10] = 9.0;
    let (plus, _) = abs_dv_div_cs(&v, &cs);
    for (k, p) in plus.iter().enumerate() {
        let want = if (5..=15).contains(&k) { 9.0 } else { 4.0 };
        assert_eq!(*p, want, "face {k}");
    }
}

/// [`mk`] for thirty cells.
fn mk30(c: MesaLimitControls) -> MesaLimits {
    let slot = Arc::new(AtomicU64::new(1.0_f64.to_bits()));
    MesaLimits::new(
        true,
        c,
        Some(Arc::new(Mutex::new(vec![false; 31]))),
        basic(),
    )
    .with_lnuc_div_l(Some(slot))
    .with_burn_powers(Some(Arc::new(Mutex::new(NO_BURN))))
}

/// Thirty cells of equal mass, radii `(30 - k) 1e9` cm, start velocities
/// `u_k = base + 2e4 k` (cm s^-1), sound speed `1e6` everywhere.
fn sound_pair(base: f64) -> (State, State, SoundSlot) {
    let nz: u32 = 30;
    let n = nz as usize;
    let ln_r: Vec<f64> = (0..nz)
        .map(|k| Exact::ln(f64::from(30 - k) * 1e9))
        .collect();
    let v = vec![1.0; n];
    let mut a = state(&v, &v, &ln_r);
    a.u = Some((0..nz).map(|k| base + 2e4 * f64::from(k)).collect());
    let b = a.clone();
    let slot = Arc::new(Mutex::new(Sound {
        cs: vec![1e6; n],
        cs_start: vec![1e6; n],
        gamma1: vec![5.0 / 3.0; n],
    }));
    (a, b, slot)
}

#[test]
fn dr_div_cs_limit_takes_the_shortest_crossing_of_the_moving_cells() {
    let c = MesaLimitControls {
        dt_div_min_dr_div_cs_limit: 5e3,
        ..MesaLimitControls::default()
    };
    // |u| / cs >= 0.9 > 0.8 and |du| / cs = 0.02 > 0.01 at every cell from
    // k = 20 (1-based): dt_x = dr / (|du| + cs) = 1e9 / 1.02e6 s.
    let (a, b, slot) = sound_pair(9e5);
    let lim = mk30(c.clone()).with_sound(Some(slot));
    let r = ratios(&lim, &a, &b);
    let dt_x = (Exact::exp(a.ln_r[19]) - Exact::exp(a.ln_r[20])) / 1.02e6;
    let want = DT / dt_x / 5e3;
    let got = r[tlim::DT_DIV_MIN_DR_DIV_CS];
    assert!((got - want).abs() <= 1e-12 * want, "{got} vs {want}");
    // Slower than 0.8 cs: no cell counts, MESA's 1d99, no limit.
    let (a, b, slot) = sound_pair(1e5);
    let lim = mk30(c.clone()).with_sound(Some(slot));
    assert_eq!(ratios(&lim, &a, &b)[tlim::DT_DIV_MIN_DR_DIV_CS], 0.0);
    // Without cell or face velocities MESA's min_dr_div_cs is 1d99.
    let (mut a, mut b, _) = sound_pair(9e5);
    a.u = None;
    b.u = None;
    assert_eq!(
        ratios(&mk30(c.clone()), &a, &b)[tlim::DT_DIV_MIN_DR_DIV_CS],
        0.0
    );
    // The same velocities at the faces: the time is dr / cs = 1e9 / 1e6 s
    // (`star_utils.f90:1510-1527`).
    let (mut a, mut b, slot) = sound_pair(9e5);
    a.vel = a.u.take();
    b.vel = b.u.take();
    let lim = mk30(c).with_sound(Some(slot));
    let got = ratios(&lim, &a, &b)[tlim::DT_DIV_MIN_DR_DIV_CS];
    let want = DT / 1e3 / 5e3;
    assert!((got - want).abs() <= 1e-12 * want, "{got} vs {want}");
}

#[test]
fn dynamical_state_of_a_uniform_sphere_is_the_closed_form() {
    let (nz, rho) = (40_u32, 1e6_f64);
    let n = nz as usize;
    let dm = vec![1e30_f64; n];
    let ln_r: Vec<f64> = (0..nz)
        .map(|k| {
            let m = f64::from(nz - k) * 1e30;
            Exact::ln(m / (4.0 / 3.0 * std::f64::consts::PI * rho)) / 3.0
        })
        .collect();
    let gamma1: Vec<f64> =
        (0..n).map(|k| if k < n / 2 { 1.4 } else { 1.3 }).collect();
    let cs: Vec<f64> = gamma1.iter().map(|g| (g * 1e17).sqrt()).collect();
    let (mean, t) = dynamical_state(&dm, &ln_r, &cs, &gamma1, 0.0).unwrap();
    let want = 1.0 / (crate::consts::G * rho).sqrt();
    assert!((mean - (1.35 - 4.0 / 3.0)).abs() <= 1e-14, "{mean}");
    assert!((t / want - 1.0).abs() <= 1e-12, "{t} vs {want}");
    assert!(dynamical_state(&dm, &ln_r, &cs[1..], &gamma1, 0.0).is_err());
}

#[test]
fn dynamical_cap_acts_only_below_its_threshold() {
    let (_, mut b, slot) = sound_pair(1e5);
    b.vel = b.u.take();
    let cap = |g| {
        Some(DynamicalCap {
            factor: 3.0,
            gamma_threshold: g,
        })
    };
    let c = MesaLimitControls::default();
    let lim = |k| {
        mk30(c.clone())
            .with_sound(Some(slot.clone()))
            .with_dynamical_cap(k)
    };
    assert_eq!(lim(cap(0.3)).dynamical_cap(&b).unwrap(), None);
    assert!(lim(cap(0.4)).dynamical_cap(&b).unwrap().unwrap() > 0.0);
    assert_eq!(lim(None).dynamical_cap(&b).unwrap(), None);
    assert!(mk30(c.clone())
        .with_dynamical_cap(cap(0.4))
        .dynamical_cap(&b)
        .is_err());
}

#[test]
fn dynamical_cap_acts_with_v_or_u_velocity() {
    let (_, base, slot) = sound_pair(1e5);
    let lim = mk30(MesaLimitControls::default())
        .with_sound(Some(slot))
        .with_dynamical_cap(Some(DynamicalCap {
            factor: 3.0,
            gamma_threshold: 0.4,
        }));
    let mut with_u = base.clone();
    with_u.vel = None;
    let mut with_v = base.clone();
    with_v.vel = with_v.u.take();
    let mut with_both = base;
    with_both.vel = with_both.u.clone();
    let du = lim.dynamical_cap(&with_u).unwrap().unwrap();
    let dv = lim.dynamical_cap(&with_v).unwrap().unwrap();
    let db = lim.dynamical_cap(&with_both).unwrap().unwrap();
    assert!(du > 0.0);
    assert_eq!(du, dv);
    assert_eq!(du, db);
}

#[test]
fn dynamical_cap_inactive_without_velocity() {
    let (_, mut b, slot) = sound_pair(1e5);
    b.u = None;
    b.vel = None;
    let lim = mk30(MesaLimitControls::default())
        .with_sound(Some(slot))
        .with_dynamical_cap(Some(DynamicalCap {
            factor: 3.0,
            gamma_threshold: 0.4,
        }));
    assert_eq!(lim.dynamical_cap(&b).unwrap(), None);
    // Even without sound speeds, a hydrostatic star skips the cap cleanly.
    let no_sound = mk30(MesaLimitControls::default()).with_dynamical_cap(Some(
        DynamicalCap {
            factor: 3.0,
            gamma_threshold: 0.4,
        },
    ));
    assert_eq!(no_sound.dynamical_cap(&b).unwrap(), None);
}

#[test]
fn dynamical_cap_follows_velocity_toggled_on_off_on() {
    let (_, mut b, slot) = sound_pair(1e5);
    let saved_v = b.u.take();
    let lim = mk30(MesaLimitControls::default())
        .with_sound(Some(slot))
        .with_dynamical_cap(Some(DynamicalCap {
            factor: 3.0,
            gamma_threshold: 0.4,
        }));
    b.vel = saved_v.clone();
    let first = lim.dynamical_cap(&b).unwrap();
    assert!(first.is_some());
    b.vel = None;
    assert_eq!(lim.dynamical_cap(&b).unwrap(), None);
    b.u = saved_v;
    assert_eq!(lim.dynamical_cap(&b).unwrap(), first);
}

#[test]
fn dynamical_cap_default_matches_promoted_values() {
    assert_eq!(
        DynamicalCap::default(),
        DynamicalCap {
            factor: 3.0,
            gamma_threshold: 1e-3,
        }
    );
}

#[test]
fn dynamical_cap_stats_track_accept_redo_and_restore() {
    let (mut a, mut b, slot) = sound_pair(1e5);
    a.model_number = 199;
    b.model_number = 199;
    b.vel = b.u.take();
    // `gamma1 = 1.3 < 4/3` so the default threshold `1e-3` fires.
    slot.lock().unwrap().gamma1.fill(1.3);
    let mut lim = mk30(MesaLimitControls {
        max_timestep_factor: 10.0,
        ..MesaLimitControls::default()
    })
    .with_sound(Some(slot))
    .with_dynamical_cap(Some(DynamicalCap::default()));
    lim.pending_dynamical_model = Some(200);
    lim.on_redo();
    lim.on_accept(&b);
    assert_eq!(
        *lim.dynamical_stats.lock().unwrap(),
        DynamicalCapStats::default()
    );
    lim.pending_dynamical_model = Some(200);
    lim.restore(&lim.snapshot()).unwrap();
    lim.on_accept(&b);
    assert_eq!(
        *lim.dynamical_stats.lock().unwrap(),
        DynamicalCapStats::default()
    );
    // `limits` records `try_model(start) = start.model_number + 1` (200, not 199).
    let mut caps = Vec::new();
    TimestepLimits::<Exact>::limits(&mut lim, &a, &b, 1e6, &mut caps);
    assert_eq!(lim.pending_dynamical_model, Some(200));
    lim.on_accept(&b);
    a.model_number = 210;
    b.model_number = 210;
    TimestepLimits::<Exact>::limits(&mut lim, &a, &b, 1e6, &mut caps);
    assert_eq!(lim.pending_dynamical_model, Some(211));
    lim.on_accept(&b);
    assert_eq!(
        *lim.dynamical_stats.lock().unwrap(),
        DynamicalCapStats {
            count: 2,
            first_model: Some(200),
            last_model: Some(211),
        }
    );
}

#[test]
fn delta_lgp_cntr_limit_tracks_old_and_retries_on_hard_limit() {
    let (a, b) = pair();
    let mut c = MesaLimitControls::default();
    c.delta_lgp_cntr_limit = 0.1;
    c.delta_lgp_cntr_hard_limit = 0.25;
    let slot = Arc::new(AtomicU64::new((10.0 * LN10).to_bits()));
    let mut lim = mk(c).with_ln_p_cntr(Some(Arc::clone(&slot)));
    lim.pending_ln_p_cntr = Some(10.0 * LN10);
    lim.on_accept(&a);

    // 0.15 dex change exceeds soft limit (0.1) -> ratio = 1.5.
    slot.store((10.15 * LN10).to_bits(), Ordering::Relaxed);
    match lim.evaluate(&a, &b, 1.0, false, false) {
        Outcome::Ratios(r) => {
            assert!((r[tlim::DLGP_CNTR] - 1.5).abs() < 1.0e-12);
        }
        other => panic!("expected Ratios, got {other:?}"),
    }

    // 0.30 dex change exceeds hard limit (0.25) -> retry.
    slot.store((10.30 * LN10).to_bits(), Ordering::Relaxed);
    assert!(matches!(
        lim.evaluate(&a, &b, 1.0, false, false),
        Outcome::Retry(_)
    ));

    // Snapshot/restore preserves ln_p_cntr_old.
    let snap = Component::snapshot(&lim);
    let mut back = mk(MesaLimitControls::default());
    Component::restore(&mut back, &snap).unwrap();
    assert_eq!(back.ln_p_cntr_old, Some(10.0 * LN10));
}

#[test]
fn delta_mdot_uses_trial_dt_not_state_dt() {
    let mut c = MesaLimitControls::default();
    c.delta_mdot_atol = 1.0e-6;
    c.delta_mdot_rtol = 0.1;
    c.delta_mdot_limit = 1.0;
    c.delta_mdot_hard_limit = 5.0;
    let lim = mk(c);

    let mdot_true = -1.387e21_f64; // g/s
    let dt1 = 1.0e10_f64;
    let mut s0 = state(&[1.0; 6], &[1.0; 6], &[1.0; 6]);
    s0.model_number = 1;
    s0.dm = vec![1.0e35; 6];
    s0.dt = dt1;
    let mut s1 = s0.clone();
    s1.dm[0] += mdot_true * dt1;
    s1.dt = dt1;
    // Step 1 establishes prev_mdot = mdot_true.
    match lim.evaluate(&s0, &s1, dt1, false, false) {
        Outcome::Ratios(r) => assert_eq!(r[tlim::DEL_MDOT], 0.0),
        other => panic!("expected Ratios on step 1, got {other:?}"),
    }

    // Step 2 runs at dt_try = dt1 / 5 (e.g. after auto_extend_net cuts the
    // companion's dt_next by 5), while s2.dt still holds dt1. Using s2.dt
    // would underestimate |mdot| by 5x and trip delta_mdot_hard_limit = 5.
    let dt_try = dt1 / 5.0;
    let mut s2 = s1.clone();
    s2.model_number = 2;
    s2.dm[0] += mdot_true * dt_try;
    s2.dt = dt1;
    match lim.evaluate(&s1, &s2, dt_try, false, false) {
        Outcome::Ratios(r) => assert!(
            r[tlim::DEL_MDOT] < 1.0e-6,
            "unexpected DEL_MDOT ratio {} when mdot is constant",
            r[tlim::DEL_MDOT]
        ),
        other => panic!(
            "expected Ratios when trial dt differs from s.dt, got {other:?}"
        ),
    }
}

/// A rule on `dX/X` alone that reads the burning's end rate from a tally.
fn mk_burn_end() -> (MesaLimits, crate::safeguards::Safeguards) {
    let tally = crate::safeguards::Safeguards::default();
    let lim =
        mk(MesaLimitControls::default()).with_burn_end(Some(tally.clone()));
    (lim, tally)
}

#[test]
fn dx_div_x_reads_the_end_rate_of_a_two_step_cell_and_no_other_record() {
    // Centre hydrogen .5 -> .4 (limit .9 of the end value). An end rate
    // times the step of .2 is .1 more than the change, so the ratio is
    // .2 / .4 / .9; MESA's own, .1 / .4 / .9, is under 1 and becomes 0.
    let (a, b) = pair();
    let slot = tlim::DX_DIV_X;
    let dt = DT;
    assert_eq!(ratios(&mk(MesaLimitControls::default()), &a, &b)[slot], 0.0);
    let (lim, tally) = mk_burn_end();
    let plain = 0.1 / 0.4 / 0.9;
    let got = ratios(&lim, &a, &b)[slot];
    assert!((got - plain).abs() < 1e-14, "without a record: {got}");
    let mut excess = vec![0.0; 6 * 8];
    excess[5 * 8 + H1] = 0.1;
    let mut set = |age: f64, step: f64| {
        let excess = Arc::new(excess.clone());
        tally.record(|t| {
            t.burn_end_last = crate::safeguards::BurnEnd {
                age,
                dt: step,
                excess,
            };
        });
    };
    set(a.age, dt);
    let got = ratios(&lim, &a, &b)[slot];
    assert!((got - 2.0 * plain).abs() < 1e-14, "end rate: {got}");
    for (age, step) in [(a.age, 0.5 * dt), (a.age + 1.0, dt)] {
        set(age, step);
        let got = ratios(&lim, &a, &b)[slot];
        assert!((got - plain).abs() < 1e-14, "another try's record: {got}");
    }
    // Every try counted, and those without their own record by reason.
    tally.record(|t| {
        let b = &mut t.burn_end_last;
        (b.age, b.dt, b.excess) = (a.age, dt, Arc::new(vec![0.0; 7]));
    });
    let got = ratios(&lim, &a, &b)[slot];
    assert!((got - plain).abs() < 1e-14, "another mesh's record: {got}");
    let t = tally.tally();
    assert_eq!((t.burn_end_judged, t.burn_end_missed), (5, [1, 2, 1]));
    assert_eq!(t.burn_end_missed_models, vec![a.model_number; 4]);
}

#[test]
fn with_the_end_rate_the_next_step_grows_by_no_more_than_the_two_step_ratio() {
    // All ratios tiny, so only the growth factor holds the step; a factor
    // of 0 is MESA's `no limit`.
    let (a, b) = pair();
    let max = crate::physics::BDF2_MAX_RATIO;
    for (factor, one_grows, two_grows) in
        [(1.2, 1.2, 1.2), (4.3, 4.3, max), (0.0, f64::INFINITY, max)]
    {
        let c = MesaLimitControls {
            max_timestep_factor: factor,
            max_timestep_factor_at_high_t: factor,
            ..MesaLimitControls::default()
        };
        let one = mk(c.clone());
        let two =
            mk(c).with_burn_end(Some(crate::safeguards::Safeguards::default()));
        let r = vec![1e-9; ratios(&one, &a, &b).len()];
        let grow = |l: &MesaLimits| l.next_step(&r, 1e10, &b, 2).0 / 1e10;
        let (g1, g2) = (grow(&one), grow(&two));
        assert!((g2 - two_grows).abs() < 1e-12, "{factor}: {g2}");
        if one_grows.is_finite() {
            assert!((g1 - one_grows).abs() < 1e-12, "{factor}: {g1}");
        } else {
            assert!(g1 > 100.0, "{factor}: {g1}");
        }
    }
}

#[test]
fn a_step_over_a_limit_is_followed_by_one_that_keeps_it_only_with_the_end_rate()
{
    // Ratio 2 after an equal step with ratio 1: MESA's filter asks for .8416
    // of the step (worked out in the filter's own test), the limit for half.
    let (a, b) = pair();
    let (mut two, _) = mk_burn_end();
    let mut one = mk(MesaLimitControls::default());
    let mut r = vec![0.0; ratios(&one, &a, &b).len()];
    r[tlim::DX_DIV_X] = 2.0;
    for lim in [&mut one, &mut two] {
        lim.controls.use_dt_low_pass_controller = true;
        lim.old = Some((1e10, 1.0));
    }
    let mesa = one.next_step(&r, 1e10, &b, 2).0 / 1e10;
    assert!((mesa - 0.8416).abs() < 1e-3, "{mesa}");
    assert_eq!(two.next_step(&r, 1e10, &b, 2).0, 0.5e10);
    // Under the limit both are MESA's filter.
    r[tlim::DX_DIV_X] = 0.95;
    assert_eq!(
        one.next_step(&r, 1e10, &b, 2).0,
        two.next_step(&r, 1e10, &b, 2).0
    );
}
