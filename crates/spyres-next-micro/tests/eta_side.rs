// SPDX-License-Identifier: GPL-3.0-or-later
//! The degeneracy the network reads (#2205) belongs to the zone state it is
//! asked at: [`OracleEos::fill_eta`] takes it from the EOS side table only
//! where the entry was made at the zone's own `ln rho`, `ln T` and
//! composition, and evaluates the EOS anew otherwise.

use spyres_chem::NuclideCatalog;
use spyres_eos::I_ETA;
use spyres_next_engine::micro::{BatchKey, EosOut, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_micro::OracleEos;
use spyres_next_num::{CostCounters, Exact};

const SPECIES: [&str; 4] = ["h1", "he4", "c12", "o16"];

fn batch(x: &[[f64; 4]], ln_rho: &[f64], ln_t: &[f64]) -> ThermoBatch {
    let n = x.len();
    let mut xs = SpeciesMajor::zeros(4, n);
    for (k, row) in x.iter().enumerate() {
        for (s, v) in row.iter().enumerate() {
            xs.set(s, k, *v);
        }
    }
    ThermoBatch {
        first_zone: 0,
        ln_rho: ln_rho.to_vec(),
        ln_t: ln_t.to_vec(),
        abar: vec![1.0; n],
        zbar: vec![1.0; n],
        x: xs,
        eta: Vec::new(),
    }
}

/// `[eta, d/d ln rho, d/d ln T]` of zone `k` straight from the EOS.
fn direct(eos: &OracleEos, b: &ThermoBatch, k: usize) -> [f64; 3] {
    let x: Vec<f64> = (0..4).map(|s| b.x.get(s, k)).collect();
    let z = eos
        .fast()
        .unwrap()
        .eval_zone(b.ln_rho[k], b.ln_t[k], &x, k)
        .unwrap();
    [z.res[I_ETA], z.d_dlnd[I_ETA], z.d_dln_t[I_ETA]]
}

fn bits(e: [f64; 3]) -> [u64; 3] {
    e.map(f64::to_bits)
}

#[test]
fn eta_follows_the_zone_state_and_a_changed_composition_gives_a_new_eta() {
    let cat = NuclideCatalog::builtin_ref();
    let ids: Vec<usize> = SPECIES
        .iter()
        .map(|s| cat.get_nuclide_index(s).unwrap())
        .collect();
    let eos = OracleEos::new(ids);
    let x = [
        [0.7, 0.28, 0.01, 0.01],
        [0.0, 0.98, 0.01, 0.01],
        [0.0, 0.0, 0.4, 0.6],
    ];
    let ln10 = core::f64::consts::LN_10;
    let ln_rho: Vec<f64> = [2.0, 5.0, 7.0].iter().map(|v| v * ln10).collect();
    let ln_t: Vec<f64> = [7.3, 8.3, 9.2].iter().map(|v| v * ln10).collect();
    let mut b = batch(&x, &ln_rho, &ln_t);
    let (mut out, mut w) = (EosOut::default(), CostCounters::default());
    Provider::<Exact>::eval_batch(
        &eos,
        BatchKey::new(1, 0),
        &b,
        &mut out,
        &mut (),
        &mut w,
    )
    .unwrap();
    eos.fill_eta(&mut b).unwrap();
    assert_eq!(b.eta.len(), 3);
    for k in 0..3 {
        assert_eq!(bits(b.eta[k]), bits(direct(&eos, &b, k)), "zone {k}");
    }
    let before = b.eta.clone();
    // Zone 1 changes composition, with a different electron fraction (at
    // fixed `rho`, `T` the degeneracy follows the electron density, so a
    // change at fixed Ye, such as helium to carbon, leaves it nearly
    // unchanged); zone 2 is heated. The side table still holds the old
    // entries, which no longer belong to these zones.
    let mut c = batch(
        &[x[0], [0.3, 0.68, 0.01, 0.01], x[2]],
        &ln_rho,
        &[ln_t[0], ln_t[1], ln_t[2] + 0.01],
    );
    eos.fill_eta(&mut c).unwrap();
    assert_eq!(bits(c.eta[0]), bits(before[0]), "unchanged zone");
    for k in 1..3 {
        assert_ne!(c.eta[k][0].to_bits(), before[k][0].to_bits(), "zone {k}");
        assert_eq!(bits(c.eta[k]), bits(direct(&eos, &c, k)), "zone {k}");
    }
}
