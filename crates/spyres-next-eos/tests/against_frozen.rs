//! The new EOS against the frozen `eosDT` blend at identical inputs, on a
//! grid of states and compositions that needs no captures (#2225).

use spyres_eos::{get_skye_alfa, EosConfig, HelmTable};
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, EosOut, Field, Provider, ThermoBatch,
};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_eos::oracle::frozen_eos_out;
use spyres_next_eos::{FastEos, Route};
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
    let eos = FastEos::new(ids.clone()).unwrap();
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
    for (nf, ff) in fields(&n_out).iter().zip(fields(&f_out)) {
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
