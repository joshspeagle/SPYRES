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

fn mk_lnuc(c: MesaLimitControls, lnuc_div_l: f64) -> MesaLimits {
    let slot = Arc::new(AtomicU64::new(lnuc_div_l.to_bits()));
    MesaLimits::new(true, c, Some(faces()), basic()).with_lnuc_div_l(Some(slot))
}

fn ratios(lim: &MesaLimits, a: &State, b: &State) -> Vec<f64> {
    match lim.evaluate(a, b, false, false) {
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
#[allow(clippy::disallowed_methods)] // reference values only
fn filter_is_first_order_without_history_and_low_pass_with_it() {
    assert_eq!(filter_dt_next(10.0, 2.0, None), 5.0);
    // ratio 1 now and before, equal steps: limiter(1) = 1 three times.
    assert!(
        (filter_dt_next(10.0, 1.0, Some((10.0, 1.0))) - 10.0).abs() < 1e-14
    );
    // ratio 2, previous ratio 1, equal steps: limiter(0.5) =
    // 1 + 10 atan(-0.05) = 0.500416..., to the 1/4 power = 0.841064...,
    // then limiter of that.
    let a = 1.0 + 10.0 * (-0.05_f64).atan();
    let inner = a.powf(0.25);
    let want = 10.0 * (1.0 + 10.0 * ((inner - 1.0) / 10.0).atan());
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
        lim.evaluate(&a, &b, false, false),
        Outcome::Retry("delta_lgRho hard limit".into())
    );
    assert!(matches!(
        lim.evaluate(&a, &b, true, false),
        Outcome::Ratios(_)
    ));
}

#[test]
fn first_model_evaluates_varcontrol_only() {
    let (a, b) = pair();
    let lim = mk(MesaLimitControls::default());
    let Outcome::Ratios(r) = lim.evaluate(&a, &b, false, true) else {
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

#[test]
fn dx_nuc_drop_is_exact_below_the_limit_and_stops_above() {
    let (mut a, mut b) = pair();
    for k in 0..6 {
        a.x.set(C12, k, 0.02);
        b.x.set(C12, k, 0.02);
    }
    b.x.set(C12, 4, 0.01);
    let lim = mk(MesaLimitControls::default());
    // Drop 0.01 <= 0.05: decided, slot 0.
    assert_eq!(ratios(&lim, &a, &b)[tlim::DX_NUC_DROP], 0.0);
    let mut c = MesaLimitControls::default();
    c.set_text("dX_nuc_drop_limit", "5d-3").unwrap();
    let lim = mk(c);
    let Outcome::Stop(m) = lim.evaluate(&a, &b, false, false) else {
        panic!()
    };
    assert!(m.contains("dX_nuc_drop_limit") && m.contains("c12"), "{m}");
}

#[test]
fn helium_luminosity_limit_stops_only_when_helium_can_burn() {
    let (a, mut b) = pair();
    let lim = mk(MesaLimitControls::default());
    assert!(matches!(
        lim.evaluate(&a, &b, false, false),
        Outcome::Ratios(_)
    ));
    // Just below and just above the guard at log T_max = 7.9.
    b.ln_t[5] = 7.89 * LN10;
    assert!(matches!(lim.evaluate(&a, &b, false, false), Outcome::Ratios(_)));
    b.ln_t[5] = 7.91 * LN10;
    let Outcome::Stop(m) = lim.evaluate(&a, &b, false, false) else {
        panic!()
    };
    assert!(m.contains("delta_lgL_He_limit"), "{m}");
    let mut c = MesaLimitControls::default();
    c.set_text("delta_lgL_He_limit", "-1").unwrap();
    let lim = mk(c);
    assert!(matches!(
        lim.evaluate(&a, &b, false, false),
        Outcome::Ratios(_)
    ));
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
    lim.hold = 7;
    lim.started = true;
    let s = Component::snapshot(&lim);
    let mut back = mk(MesaLimitControls::default());
    assert_eq!(back.old, None);
    Component::restore(&mut back, &s).unwrap();
    assert_eq!(
        (back.old, back.hold, back.started),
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
    assert!(matches!(none.evaluate(&a, &b, false, false), Outcome::Stop(_)));
    let short = Some(Arc::new(Mutex::new(vec![false; 6])));
    let lim = MesaLimits::new(true, c, short, basic()).with_lnuc_div_l(slot());
    let Outcome::Stop(m) = lim.evaluate(&a, &b, false, false) else {
        panic!()
    };
    assert!(m.contains("6 entries for 6 cells"), "{m}");
    // The first model needs varcontrol only.
    assert!(matches!(lim.evaluate(&a, &b, false, true), Outcome::Ratios(_)));
}

#[test]
fn near_zams_gate_reads_lnuc_div_l_of_the_try_and_stops_without_it() {
    // Centre log T up by 0.02 against delta_lgT_cntr_limit 0.01: ratio
    // 2, while X_c = 0.4 > 0.1.
    let (a, mut b) = pair();
    b.ln_t[5] += 0.02 * LN10;
    let c = MesaLimitControls::default();
    let r = ratios(&mk_lnuc(c.clone(), 1.0), &a, &b);
    assert!((r[tlim::DLGT_CNTR] - 2.0).abs() < 1e-9, "{}", r[tlim::DLGT_CNTR]);
    // L_nuc / L = 0.5 < Lnuc_div_L_zams_limit 0.9: before ZAMS, ratio 0.
    let r = ratios(&mk_lnuc(c.clone(), 0.5), &a, &b);
    assert_eq!(r[tlim::DLGT_CNTR], 0.0);
    // Not passed in (or not yet written, NaN): a stop, not a guess.
    let none = MesaLimits::new(true, c.clone(), Some(faces()), basic());
    assert!(matches!(none.evaluate(&a, &b, false, false), Outcome::Stop(_)));
    let nan = mk_lnuc(c, f64::NAN);
    assert!(matches!(nan.evaluate(&a, &b, false, false), Outcome::Stop(_)));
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
