//! The new opacity against the frozen `kap_get` at identical inputs, on grids
//! of states and compositions that need no captures (#2225).

use spyres_kap::{kap_get, KapConfig, KapEvalOutput};
use spyres_next_kap::conduction::Conduction;
use spyres_next_kap::fast::{FastKap, Routes, Thermo};

/// h1, he3, he4, c12, n14, o16, ne20, mg24 by frozen chemical id.
fn chem_ids() -> Vec<usize> {
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"]
        .iter()
        .map(|n| cat.get_nuclide_index(n).unwrap())
        .collect()
}

/// Mass fractions: solar-like (Z = 0.02), helium-rich, metal-rich, and
/// carbon/oxygen-rich (Type 2).
fn mixtures() -> Vec<[f64; 8]> {
    vec![
        [0.70, 3e-5, 0.27997, 3.4e-3, 1.0e-3, 9.6e-3, 2.0e-3, 4.0e-3],
        [0.0, 0.0, 0.98, 5e-3, 5e-3, 5e-3, 3e-3, 2e-3],
        [0.30, 0.0, 0.50, 0.05, 0.02, 0.10, 0.02, 0.01],
        [0.0, 0.0, 0.10, 0.40, 0.0, 0.45, 0.04, 0.01],
    ]
}

fn cfg() -> KapConfig {
    KapConfig {
        zbase: 0.02,
        ..KapConfig::default()
    }
}

/// Smooth stand-ins for the EOS's `ln free_e` and `eta` (both arms get the
/// same values; only Compton zones use them).
fn thermo(log_rho: f64, log_t: f64) -> Thermo {
    let eta = -8.0 + 1.1 * (log_rho - 3.0 * log_t + 21.0);
    Thermo {
        log_rho,
        log_t,
        lnfree_e: [(-0.15 - 0.01 * log_rho).min(0.0), -0.01, 0.003],
        eta: [eta, 1.1, -3.3],
    }
}

fn frozen(
    x: &[f64],
    t: &Thermo,
) -> Result<KapEvalOutput, spyres_kap::KapError> {
    kap_get(
        &cfg(),
        &chem_ids(),
        x,
        t.log_rho,
        t.log_t,
        t.lnfree_e[0],
        t.lnfree_e[1],
        t.lnfree_e[2],
        t.eta[0],
        t.eta[1],
        t.eta[2],
    )
}

fn grid() -> Vec<([f64; 8], Thermo)> {
    let mut g = Vec::new();
    for x in mixtures() {
        for i in 0..70 {
            for j in 0..55 {
                let log_rho = -12.0 + 0.3 * f64::from(i) + 0.0071;
                let log_t = 3.0 + 0.11 * f64::from(j) + 0.0013;
                g.push((x, thermo(log_rho, log_t)));
            }
        }
    }
    g
}

fn bits(o: &KapEvalOutput) -> Vec<u64> {
    let mut v = vec![
        o.kap.to_bits(),
        o.log10_kap.to_bits(),
        o.dlnkap_dln_rho.to_bits(),
        o.dlnkap_dln_t.to_bits(),
    ];
    v.extend(o.kap_fracs.iter().map(|f| f.to_bits()));
    v
}

/// The registered bound in the engine's units `(kap, d kap/d ln rho,
/// d kap/d ln T)`: `|dv| <= 1e-12 |v|`, `|dd| <= 1e-12 (|d| + |v|)`.
fn within_bound(f: &KapEvalOutput, g: &KapEvalOutput) -> bool {
    let fo = [f.kap, f.kap * f.dlnkap_dln_rho, f.kap * f.dlnkap_dln_t];
    let go = [g.kap, g.kap * g.dlnkap_dln_rho, g.kap * g.dlnkap_dln_t];
    (go[0] - fo[0]).abs() <= 1e-12 * fo[0].abs()
        && (1..3).all(|c| {
            (go[c] - fo[c]).abs() <= 1e-12 * (fo[c].abs() + fo[0].abs())
        })
}

/// Compares the provider with frozen over `states`; returns the route counts.
fn compare(fk: &FastKap, states: &[([f64; 8], Thermo)], exact: bool) -> Routes {
    let mut routes = Routes::default();
    for (x, t) in states {
        let before = routes;
        let g = fk.eval(x, t, &mut routes);
        let f = frozen(x, t);
        let direct = routes.direct > before.direct;
        match (f, g) {
            (Ok(f), Ok(g)) => {
                if exact || !direct {
                    assert_eq!(
                        bits(&f),
                        bits(&g),
                        "at {t:?} {x:?} (direct {direct})"
                    );
                } else {
                    assert!(
                        within_bound(&f, &g),
                        "at {t:?} {x:?}: frozen {f:?} new {g:?}"
                    );
                }
            }
            (Err(_), Err(_)) => {}
            (f, g) => panic!("frozen {f:?} new {g:?} at {t:?} {x:?}"),
        }
    }
    routes
}

#[test]
fn exact_provider_is_bit_identical_to_frozen_kap_get_on_a_state_grid_including_errors(
) {
    let fk = FastKap::new_exact(&cfg(), &chem_ids()).unwrap();
    let r = compare(&fk, &grid(), true);
    assert!(r.direct > 0 && r.frozen > 0, "{r:?}");
}

#[test]
fn provider_is_within_1e_12_of_frozen_and_frozen_route_zones_are_bit_identical_on_a_state_grid(
) {
    let fk = FastKap::new(&cfg(), &chem_ids()).unwrap();
    let r = compare(&fk, &grid(), false);
    assert!(r.direct > 0 && r.frozen > 0, "{r:?}");
}

#[test]
fn zones_across_the_temperature_blend_compton_blend_and_type2_onset_match_frozen_by_route(
) {
    let fk = FastKap::new(&cfg(), &chem_ids()).unwrap();
    let solar = mixtures()[0];
    let mut sweeps: Vec<Vec<([f64; 8], Thermo)>> = Vec::new();
    // Temperature blend (3.80 to 3.88) at logR = -3.
    sweeps.push(
        (0..400)
            .map(|i| {
                let lt = 3.70 + 0.0005 * f64::from(i);
                (solar, thermo(-3.0 + 3.0 * lt - 18.0, lt))
            })
            .collect(),
    );
    // Compton blend in logT (below the CO table's logT_max - 0.01) at logR = -4.
    sweeps.push(
        (0..400)
            .map(|i| {
                let lt = 7.9 + 0.002 * f64::from(i);
                (solar, thermo(-4.0 + 3.0 * lt - 18.0, lt))
            })
            .collect(),
    );
    // Compton blend in logR (above logR_min + 0.01) at logT = 6.
    sweeps.push(
        (0..400)
            .map(|i| {
                let lr = -8.2 + 0.002 * f64::from(i);
                (solar, thermo(lr + 18.0 - 18.0, 6.0))
            })
            .collect(),
    );
    // Type 2 onset: carbon and oxygen added on top of Zbase at X = 0.
    sweeps.push(
        (0..400)
            .map(|i| {
                let dz = 1e-5 * f64::from(i);
                let mut x = [
                    0.0,
                    0.0,
                    0.98 - dz,
                    5e-3 + dz / 2.0,
                    5e-3,
                    5e-3 + dz / 2.0,
                    3e-3,
                    2e-3,
                ];
                x[2] = 1.0 - x.iter().skip(3).sum::<f64>();
                (x, thermo(2.0, 7.5))
            })
            .collect(),
    );
    for (k, s) in sweeps.iter().enumerate() {
        let r = compare(&fk, s, false);
        assert!(r.direct > 0 && r.frozen > 0, "sweep {k}: {r:?}");
    }
}

#[test]
fn eval_zones_is_bit_identical_for_one_two_four_and_eight_threads() {
    let fk = FastKap::new(&cfg(), &chem_ids()).unwrap();
    let states: Vec<_> = grid()
        .into_iter()
        .filter(|(x, t)| frozen(x, t).is_ok())
        .collect();
    let xa: Vec<f64> =
        states.iter().flat_map(|(x, _)| x.iter().copied()).collect();
    let th: Vec<Thermo> = states.iter().map(|s| s.1).collect();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut out = vec![[0.0; 3]; th.len()];
        let r = pool.install(|| fk.eval_zones(&xa, &th, &mut out)).unwrap();
        (out, r)
    };
    let (one, r1) = run(1);
    assert!(r1.direct > 0 && r1.frozen > 0, "{r1:?}");
    for t in [2, 4, 8] {
        let (o, r) = run(t);
        assert_eq!((r.direct, r.frozen), (r1.direct, r1.frozen));
        for (a, b) in one.iter().zip(&o) {
            assert!(
                a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()),
                "{t} threads"
            );
        }
    }
}

#[test]
fn closed_form_conduction_is_within_1e_13_of_the_frozen_blouin_conduction_up_to_white_dwarf_densities(
) {
    let c = Conduction::new().unwrap();
    for zbar in [0.9, 1.0, 1.05, 1.3, 1.99, 2.0, 2.5, 3.0, 6.0, 7.0] {
        for i in 0..200 {
            for j in 0..120 {
                let lr = -8.0 + 0.1 * f64::from(i) + 0.003;
                let lt = 3.0 + 0.06 * f64::from(j) + 0.001;
                let f = spyres_kap::conduction::do_electron_conduction_blouin(
                    zbar, lr, lt,
                )
                .unwrap();
                let n = c.eval_fast(zbar, lr, lt, None).unwrap();
                assert!(
                    (n.0 - f.0).abs() <= 1e-13 * f.0,
                    "kap at {zbar} {lr} {lt}: {f:?} {n:?}"
                );
                assert!(
                    (n.1 - f.1).abs() <= 1e-13 * (1.0 + f.1.abs()),
                    "d rho at {zbar} {lr} {lt}: {f:?} {n:?}"
                );
                assert!(
                    (n.2 - f.2).abs() <= 1e-13 * (1.0 + f.2.abs()),
                    "d T at {zbar} {lr} {lt}: {f:?} {n:?}"
                );
            }
        }
    }
}

#[test]
fn low_z_state_grid_matches_frozen_kap_get_bit_for_bit() {
    let lz_cfg = KapConfig {
        zbase: 0.0001,
        use_type2_opacities: true,
        ..KapConfig::default()
    };
    let ids = chem_ids();
    let fk = FastKap::new_exact(&lz_cfg, &ids).unwrap();
    // Cover low_z's MS evolution: X in [1e-6, 0.76], Z in [1e-4, 1e-3],
    // logT in [3.75, 7.20], logRho in [-7.0, 2.2].
    let lz_mixtures: [[f64; 8]; 4] = [
        [0.7597, 0.0, 0.2402, 2e-5, 1e-5, 5e-5, 1e-5, 1e-5],
        [0.35, 0.0, 0.6499, 2e-5, 1e-5, 5e-5, 1e-5, 1e-5],
        [1e-6, 0.0, 0.999_899, 2e-5, 1e-5, 5e-5, 1e-5, 1e-5],
        [0.7590, 0.0, 0.2400, 2e-4, 1e-4, 5e-4, 1e-4, 1e-4],
    ];
    let mut routes = Routes::default();
    let mut ok_count = 0usize;
    for x in lz_mixtures {
        for i in 0..10 {
            for j in 0..12 {
                let log_rho = -7.0 + (9.2 / 9.0) * f64::from(i);
                let log_t = 3.75 + (3.45 / 11.0) * f64::from(j);
                let t = thermo(log_rho, log_t);
                let g = fk.eval(&x, &t, &mut routes);
                let f = kap_get(
                    &lz_cfg,
                    &ids,
                    &x,
                    t.log_rho,
                    t.log_t,
                    t.lnfree_e[0],
                    t.lnfree_e[1],
                    t.lnfree_e[2],
                    t.eta[0],
                    t.eta[1],
                    t.eta[2],
                );
                match (f, g) {
                    (Ok(f), Ok(g)) => {
                        assert_eq!(bits(&f), bits(&g), "at {t:?} {x:?}");
                        ok_count += 1;
                    }
                    (Err(_), Err(_)) => {}
                    (f, g) => panic!("frozen {f:?} new {g:?} at {t:?} {x:?}"),
                }
            }
        }
    }
    assert!(ok_count > 400, "ok_count={ok_count}");
    assert!(routes.direct > 0 && routes.frozen > 0, "{routes:?}");
}
