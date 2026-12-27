// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `non_nuc_neu_factor` on the thermal neutrino loss
//! ([`OracleNeu::factor`], `star/private/neu.f90:67`, `:106`).

use spyres_next_engine::micro::{BatchKey, NeuOut, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_micro::OracleNeu;
use spyres_next_num::{CostCounters, Exact};

/// Three hot, dense zones where every channel adds to the loss.
fn batch() -> ThermoBatch {
    let n = 3;
    let mut x = SpeciesMajor::zeros(1, n);
    for k in 0..n {
        x.set(0, k, 1.0);
    }
    ThermoBatch {
        first_zone: 0,
        ln_rho: [2.0, 6.0, 9.0]
            .iter()
            .map(|v| v * core::f64::consts::LN_10)
            .collect(),
        ln_t: [7.5, 8.5, 9.2]
            .iter()
            .map(|v| v * core::f64::consts::LN_10)
            .collect(),
        abar: vec![12.0; n],
        zbar: vec![6.0; n],
        x,
        eta: Vec::new(),
    }
}

fn loss(neu: OracleNeu) -> NeuOut {
    let mut out = NeuOut::default();
    Provider::<Exact>::eval_batch(
        &neu,
        BatchKey::new(0, 0),
        &batch(),
        &mut out,
        &mut (),
        &mut CostCounters::default(),
    )
    .unwrap();
    out
}

/// A factor multiplies the loss and its partials before they are turned
/// into logarithmic partials (`neu.f90:106-109`); at or below `0` there
/// is no loss (`neu.f90:67`).
#[test]
fn non_nuc_neu_factor_scales_the_loss_and_zero_clears_it() {
    let base = loss(OracleNeu::default());
    let e = &base.eps_neu;
    assert!(e.val.iter().all(|v| *v > 0.0));
    // A factor of 0.5 is exact in binary, so values and partials are
    // exactly half.
    let f = 0.5;
    let s = loss(OracleNeu { factor: f });
    for k in 0..3 {
        for (a, b) in [
            (s.eps_neu.val[k], e.val[k]),
            (s.eps_neu.d_ln_rho[k], e.d_ln_rho[k]),
            (s.eps_neu.d_ln_t[k], e.d_ln_t[k]),
        ] {
            assert_eq!(a.to_bits(), (b * f).to_bits());
        }
    }
    for factor in [0.0, -1.0] {
        let z = loss(OracleNeu { factor });
        assert!(z
            .eps_neu
            .val
            .iter()
            .chain(&z.eps_neu.d_ln_rho)
            .chain(&z.eps_neu.d_ln_t)
            .all(|v| v.to_bits() == 0));
    }
}
