//! The new EOS against the frozen `eosDT` blend at identical inputs, on a
//! grid of states and compositions that needs no captures (#2225). The
//! comparisons across freezing use [`SkyePhaseMode::Standard`], MESA's form;
//! the default smooth form departs from it there on purpose (#2341).

use spyres_eos::{
    get_skye_alfa, EosConfig, HelmTable, I_FRAC_SKYE, I_LATENT_DDLNT, I_PHASE,
};
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, EosOut, Field, Provider, ThermoBatch,
};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_eos::oracle::frozen_eos_out;
use spyres_next_eos::{FastEos, Route, SkyePhaseMode};
use spyres_next_num::CostCounters;

/// h1, he3, he4, c12, n14, o16, ne20, mg24 by frozen chemical id.
fn chem_ids() -> Vec<usize> {
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
        .iter()
        .map(|n| cat.get_nuclide_index(n).unwrap())
        .collect()
}

/// Mass fractions: hydrogen-rich, helium-rich and metal-rich mixtures.
fn mixtures() -> Vec<[f64; 8]> {
    vec![
        [0.70, 3e-5, 0.28, 3e-3, 1e-3, 1e-2, 2e-3, 3.97e-3],
        [0.0, 0.0, 0.98, 5e-3, 5e-3, 5e-3, 3e-3, 2e-3],
        [0.30, 0.0, 0.50, 0.05, 0.02, 0.10, 0.02, 0.01],
        [0.0, 0.0, 0.10, 0.40, 0.0, 0.45, 0.04, 0.01],
    ]
}

fn grid_batch() -> ThermoBatch {
    let mut ln_rho = Vec::new();
    let mut ln_t = Vec::new();
    let mut xs = Vec::new();
    let ln10 = core::f64::consts::LN_10;
    for x in mixtures() {
        for i in 0..60 {
            for j in 0..45 {
                let log_t = 3.6 + 0.131 * f64::from(j);
                let log_rho = -9.0 + 0.237 * f64::from(i);
                ln_t.push(log_t * ln10);
                ln_rho.push(log_rho * ln10);
                xs.push(x);
            }
        }
    }
    let n = ln_t.len();
    let mut x = SpeciesMajor::zeros(8, n);
    for (k, m) in xs.iter().enumerate() {
        for (s, v) in m.iter().enumerate() {
            x.set(s, k, *v);
        }
    }
    ThermoBatch {
        first_zone: 0,
        ln_rho,
        ln_t,
        abar: vec![1.0; n],
        zbar: vec![1.0; n],
        x,
        eta: Vec::new(),
    }
}

fn fields_non_e(o: &EosOut) -> [&Field; 8] {
    [
        &o.ln_p, &o.s, &o.grad_ad, &o.cp, &o.gamma1, &o.chi_rho, &o.chi_t,
        &o.delta,
    ]
}

fn fields_e_check(
    ids: &[usize],
    b: &ThermoBatch,
    eos: &FastEos,
    n_out: &EosOut,
    routes: &[spyres_next_eos::ZoneEos],
) {
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let zs: Vec<usize> = ids
        .iter()
        .map(|&cid| cat.get_by_id(cid).expect("nuclide").z)
        .collect();
    let a_vals: Vec<f64> = ids
        .iter()
        .map(|&cid| cat.get_by_id(cid).expect("nuclide").z_plus_n as f64)
        .collect();
    let eos_off = eos.with_ion_offsets(false).unwrap();
    let mut cfg_off = EosConfig::default();
    cfg_off.skye.skye_use_ion_offsets = false;
    let off_out = run_batch(&eos_off, b);
    let f_off = frozen_eos_out(ids, &cfg_off, b);
    let ns = ids.len();
    for k in 0..b.len() {
        let v = f_off.e.val[k].abs();
        assert!(
            (off_out.e.val[k] - f_off.e.val[k]).abs() <= 1e-12 * v,
            "off e val at {k}"
        );
        assert!(
            (off_out.e.d_ln_rho[k] - f_off.e.d_ln_rho[k]).abs()
                <= 1e-12 * (f_off.e.d_ln_rho[k].abs() + v),
            "off e d_ln_rho at {k}"
        );
        assert!(
            (off_out.e.d_ln_t[k] - f_off.e.d_ln_t[k]).abs()
                <= 1e-12 * (f_off.e.d_ln_t[k].abs() + v),
            "off e d_ln_t at {k}"
        );
        let xa: Vec<f64> = (0..ns).map(|s| b.x.get(s, k)).collect();
        let off =
            spyres_next_eos::skye::linear_ion_offset_from_za(&xa, &zs, &a_vals);
        let want_e = f_off.e.val[k] + routes[k].res[I_FRAC_SKYE] * off;
        assert!(
            (n_out.e.val[k] - want_e).abs() <= 1e-12 * want_e.abs().max(1.0),
            "on e val at {k}: {} vs {want_e}",
            n_out.e.val[k]
        );
    }
}

fn fields(o: &EosOut) -> [&Field; 9] {
    [
        &o.ln_p, &o.e, &o.s, &o.grad_ad, &o.cp, &o.gamma1, &o.chi_rho,
        &o.chi_t, &o.delta,
    ]
}

#[test]
fn new_eos_matches_frozen_within_1e_12_on_a_state_grid() {
    let ids = chem_ids();
    let b = grid_batch();
    let eos = FastEos::new(ids.clone())
        .unwrap()
        .with_phase_mode(SkyePhaseMode::Standard);
    let mut n_out = EosOut::default();
    n_out.resize(b.len());
    eos.eval_batch(
        BatchKey::default(),
        &b,
        &mut n_out,
        &mut (),
        &mut CostCounters::default(),
    )
    .unwrap();
    let f_out = frozen_eos_out(&ids, &EosConfig::default(), &b);
    let routes = eos.eval_zones(&b).unwrap();
    let n_table = routes.iter().filter(|r| r.route == Route::Table).count();
    assert!(
        n_table > b.len() / 4,
        "table route used on {n_table} of {} zones",
        b.len()
    );
    for (nf, ff) in fields_non_e(&n_out).iter().zip(fields_non_e(&f_out)) {
        for k in 0..b.len() {
            let v = ff.val[k].abs();
            assert!((nf.val[k] - ff.val[k]).abs() <= 1e-12 * v, "value at {k}");
            assert!(
                (nf.d_ln_rho[k] - ff.d_ln_rho[k]).abs()
                    <= 1e-12 * (ff.d_ln_rho[k].abs() + v),
                "d_ln_rho at {k}"
            );
            assert!(
                (nf.d_ln_t[k] - ff.d_ln_t[k]).abs()
                    <= 1e-12 * (ff.d_ln_t[k].abs() + v),
                "d_ln_t at {k}"
            );
        }
    }
    fields_e_check(&ids, &b, &eos, &n_out, &routes);
}

#[test]
fn skye_fraction_is_exactly_one_below_the_shortcut_bounds() {
    // The provider assumes alfa_Skye = (1, 0, 0) for log T < 7.3 and
    // log rho < 2.3 (module docs of `fast`); check against the frozen
    // function over compositions from hydrogen to iron-like.
    let ht = HelmTable::builtin().unwrap();
    for (abar, zbar) in [
        (1.0, 1.0),
        (1.3, 1.1),
        (4.0, 2.0),
        (14.0, 7.0),
        (56.0, 26.0),
        (100.0, 40.0),
    ] {
        for i in 0..400 {
            for j in 0..300 {
                let log_rho = -12.0 + 0.0358 * f64::from(i);
                let log_t = 2.0 + 0.0177 * f64::from(j);
                if log_rho < 2.3 - 1e-6 && log_t < 7.3 - 1e-6 {
                    assert_eq!(
                        get_skye_alfa(ht, log_rho, log_t, abar, zbar),
                        (1.0, 0.0, 0.0),
                        "at ({log_rho}, {log_t}) abar {abar} zbar {zbar}"
                    );
                }
            }
        }
    }
}

/// A carbon-oxygen mixture (half and half by mass) on a fine grid across
/// the crystallisation line of a cool, dense white dwarf.
fn white_dwarf_batch() -> (Vec<usize>, ThermoBatch) {
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let ids: Vec<usize> = ["c12", "o16"]
        .iter()
        .map(|n| cat.get_nuclide_index(n).unwrap())
        .collect();
    let ln10 = core::f64::consts::LN_10;
    let (mut ln_rho, mut ln_t) = (Vec::new(), Vec::new());
    for i in 0..13 {
        for j in 0..400 {
            let log_rho = 4.0 + 0.4 * f64::from(i);
            let log_t = 5.0 + 0.006 * f64::from(j);
            ln_rho.push(log_rho * ln10);
            ln_t.push(log_t * ln10);
        }
    }
    let n = ln_t.len();
    let mut x = SpeciesMajor::zeros(2, n);
    for k in 0..n {
        x.set(0, k, 0.5);
        x.set(1, k, 0.5);
    }
    let b = ThermoBatch {
        first_zone: 0,
        ln_rho,
        ln_t,
        abar: vec![1.0; n],
        zbar: vec![1.0; n],
        x,
        eta: Vec::new(),
    };
    (ids, b)
}

fn within_bounds(nf: &Field, ff: &Field, k: usize) -> bool {
    let v = ff.val[k].abs();
    (nf.val[k] - ff.val[k]).abs() <= 1e-12 * v
        && (nf.d_ln_rho[k] - ff.d_ln_rho[k]).abs()
            <= 1e-12 * (ff.d_ln_rho[k].abs() + v)
        && (nf.d_ln_t[k] - ff.d_ln_t[k]).abs()
            <= 1e-12 * (ff.d_ln_t[k].abs() + v)
}

#[test]
#[allow(clippy::float_cmp, clippy::needless_range_loop)] // exact phase values; zone index shared by several arrays
fn skye_liquid_shortcut_is_taken_only_where_the_frozen_phase_is_exactly_liquid_across_white_dwarf_crystallisation(
) {
    let (ids, b) = white_dwarf_batch();
    let cfg = EosConfig::default();
    let eos = FastEos::new(ids.clone())
        .unwrap()
        .with_phase_mode(SkyePhaseMode::Standard);
    let routes = eos.eval_zones(&b).unwrap();
    let frozen = spyres_next_eos::oracle::frozen_zones(&ids, &cfg, &b);
    let (mut shortcut, mut solid, mut blurred, mut crossings) = (0, 0, 0, 0);
    for k in 0..b.len() {
        let phase = frozen[k].res[I_PHASE];
        let fast = matches!(routes[k].route, Route::Skye | Route::SkyeBlend);
        if fast {
            shortcut += 1;
            assert_eq!(
                phase, 0.0,
                "shortcut taken at zone {k} with phase {phase}"
            );
            assert_eq!(
                frozen[k].res[I_LATENT_DDLNT], 0.0,
                "latent heat at {k}"
            );
        }
        if phase == 1.0 {
            solid += 1;
        } else if phase > 0.0 {
            blurred += 1;
        }
        // Neighbours in T on either side of the phase line: the cooler
        // one is not liquid, the hotter one is liquid by the shortcut.
        if k % 400 != 0 && phase == 0.0 && fast {
            let cooler = frozen[k - 1].res[I_PHASE];
            if cooler > 0.0 {
                crossings += 1;
                assert_eq!(
                    routes[k - 1].route,
                    Route::Frozen,
                    "zone {}",
                    k - 1
                );
            }
        }
    }
    assert!(
        shortcut > 0 && solid > 0 && blurred > 0,
        "shortcut {shortcut}, solid {solid}, blurred {blurred}"
    );
    eprintln!("white dwarf grid: {} zones, shortcut {shortcut}, solid {solid}, blurred {blurred}, crossings {crossings}", b.len());
    assert!(crossings >= 5, "phase line crossed {crossings} times");

    let mut n_out = EosOut::default();
    n_out.resize(b.len());
    eos.eval_batch(
        BatchKey::default(),
        &b,
        &mut n_out,
        &mut (),
        &mut CostCounters::default(),
    )
    .unwrap();
    let f_out = frozen_eos_out(&ids, &cfg, &b);
    for (nf, ff) in fields_non_e(&n_out).iter().zip(fields_non_e(&f_out)) {
        for k in 0..b.len() {
            assert!(
                within_bounds(nf, ff, k),
                "zone {k} route {:?}",
                routes[k].route
            );
        }
    }
    fields_e_check(&ids, &b, &eos, &n_out, &routes);
}

#[test]
#[allow(clippy::float_cmp)] // exact phase values
fn default_smooth_freezing_equals_frozen_wherever_a_zone_is_wholly_liquid_or_solid(
) {
    let (ids, b) = white_dwarf_batch();
    let mut cfg = EosConfig::default();
    cfg.skye.skye_use_ion_offsets = false;
    let eos = FastEos::with_config(ids.clone(), cfg).unwrap();
    let mut n_out = EosOut::default();
    n_out.resize(b.len());
    eos.eval_batch(
        BatchKey::default(),
        &b,
        &mut n_out,
        &mut (),
        &mut CostCounters::default(),
    )
    .unwrap();
    let f_out = frozen_eos_out(&ids, &cfg, &b);
    let frozen = spyres_next_eos::oracle::frozen_zones(&ids, &cfg, &b);
    let (mut liquid, mut solid, mut departs) = (0, 0, 0);
    for (k, zone) in frozen.iter().enumerate() {
        let same = fields(&n_out)
            .iter()
            .zip(fields(&f_out))
            .all(|(nf, ff)| within_bounds(nf, ff, k));
        let phase = zone.res[I_PHASE];
        if phase == 0.0 || phase == 1.0 {
            assert!(same, "zone {k} with phase {phase} departs");
            if phase == 0.0 {
                liquid += 1;
            } else {
                solid += 1;
            }
        } else if !same {
            departs += 1;
        }
    }
    eprintln!("liquid {liquid}, solid {solid}, departs {departs}");
    assert!(liquid > 0 && solid > 0, "liquid {liquid}, solid {solid}");
    assert!(departs > 0, "the smooth form differs at the transition");
}

#[test]
fn non_default_skye_phase_controls_send_every_zone_to_the_frozen_cascade_bit_identically(
) {
    // The solid mixing rule is not among them: the fast paths take it
    // (`tests/skye_solid_rule.rs`).
    let (ids, b) = white_dwarf_batch();
    let mut bounds = EosConfig::default();
    bounds.skye.skye_min_gamma_for_solid *= 0.8;
    bounds.skye.skye_max_gamma_for_liquid *= 1.2;
    bounds.skye.skye_use_ion_offsets = false;
    let cfg = bounds;
    let eos = FastEos::with_config(ids.clone(), cfg).unwrap();
    let routes = eos.eval_zones(&b).unwrap();
    assert!(routes.iter().all(|r| r.route == Route::Frozen));
    let frozen = spyres_next_eos::oracle::frozen_zones(&ids, &cfg, &b);
    for (r, f) in routes.iter().zip(&frozen) {
        assert!(r
            .res
            .iter()
            .zip(&f.res)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(r
            .d_dlnd
            .iter()
            .zip(&f.d_dlnd)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(r
            .d_dln_t
            .iter()
            .zip(&f.d_dln_t)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

fn run_batch(eos: &FastEos, b: &ThermoBatch) -> EosOut {
    let mut o = EosOut::default();
    o.resize(b.len());
    eos.eval_batch(
        BatchKey::default(),
        b,
        &mut o,
        &mut (),
        &mut CostCounters::default(),
    )
    .unwrap();
    o
}

#[test]
fn provider_output_is_bit_identical_for_one_two_four_and_eight_threads_on_table_blend_skye_and_frozen_zones(
) {
    let ids = chem_ids();
    let grid = grid_batch();
    let eos = FastEos::new(ids).unwrap();
    let (wd_ids, wd) = white_dwarf_batch();
    let wd_eos = FastEos::new(wd_ids).unwrap();
    let pool = |t: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap()
    };
    let one = pool(1);
    let base =
        one.install(|| (run_batch(&eos, &grid), run_batch(&wd_eos, &wd)));
    for t in [2, 4, 8] {
        let got = pool(t)
            .install(|| (run_batch(&eos, &grid), run_batch(&wd_eos, &wd)));
        for (a, b) in [(&base.0, &got.0), (&base.1, &got.1)] {
            for (fa, fb) in fields(a).iter().zip(fields(b)) {
                for (x, y) in [
                    (&fa.val, &fb.val),
                    (&fa.d_ln_rho, &fb.d_ln_rho),
                    (&fa.d_ln_t, &fb.d_ln_t),
                ] {
                    assert!(
                        x.iter()
                            .zip(y.iter())
                            .all(|(p, q)| p.to_bits() == q.to_bits()),
                        "{t} threads differ from one"
                    );
                }
            }
        }
    }
}
