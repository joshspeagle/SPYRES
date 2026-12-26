// SPDX-License-Identifier: GPL-3.0-or-later
//! The frozen arm: the first real star's adapter path (#2222), reproduced
//! for comparisons and timing. Borrowed from the frozen engine (labelled):
//! `spyres-eos::eos_dt_get_zones_with_logs`.

use spyres_eos::{eos_dt_get_zones_with_logs, EosConfig, HelmTable};
use spyres_next_engine::micro::{BatchOutput, EosOut, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_num::{Exact, MathPolicy};

use crate::fast::ZoneEos;
use crate::zones::Zone;

const LN10: f64 = spyres_const::LN10;

/// The adapter path: frozen zone results (rayon over zones, as the adapter
/// calls it) converted to `EosOut` the adapter's way.
///
/// # Panics
///
/// On a frozen error (harness use).
#[must_use]
pub fn frozen_zones(
    chem_id: &[usize],
    cfg: &EosConfig,
    input: &ThermoBatch,
) -> Vec<ZoneEos> {
    let ht = HelmTable::builtin().expect("HELM table");
    let n = input.len();
    let ns = chem_id.len();
    let rho: Vec<f64> = input.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
    let lrho: Vec<f64> = input.ln_rho.iter().map(|&v| v / LN10).collect();
    let t: Vec<f64> = input.ln_t.iter().map(|&v| Exact::exp(v)).collect();
    let lt: Vec<f64> = input.ln_t.iter().map(|&v| v / LN10).collect();
    let mut xa = Vec::with_capacity(n * ns);
    for k in 0..n {
        for s in 0..ns {
            xa.push(input.x.get(s, k));
        }
    }
    eos_dt_get_zones_with_logs(ht, &rho, &lrho, &t, &lt, chem_id, &xa, cfg)
        .expect("frozen eosDT")
        .iter()
        .map(ZoneEos::from_frozen)
        .collect()
}

/// [`frozen_zones`] written into an `EosOut`.
#[must_use]
pub fn frozen_eos_out(
    chem_id: &[usize],
    cfg: &EosConfig,
    input: &ThermoBatch,
) -> EosOut {
    let r = frozen_zones(chem_id, cfg, input);
    let mut out = EosOut::default();
    out.resize(input.len());
    for (k, z) in r.iter().enumerate() {
        write_eos_out_adapter(&mut out, k, input.ln_t[k], z);
    }
    out
}

/// A batch of captured zones.
#[must_use]
pub fn batch(zones: &[Zone]) -> ThermoBatch {
    let n = zones.len();
    let ns = zones.first().map_or(0, |z| z.x.len());
    let mut x = SpeciesMajor::zeros(ns, n);
    for (k, z) in zones.iter().enumerate() {
        for (s, &v) in z.x.iter().enumerate().take(ns) {
            x.set(s, k, v);
        }
    }
    ThermoBatch {
        first_zone: 0,
        ln_rho: zones.iter().map(|z| z.ln_rho).collect(),
        ln_t: zones.iter().map(|z| z.ln_t).collect(),
        abar: vec![1.0; n],
        zbar: vec![1.0; n],
        x,
        eta: Vec::new(),
    }
}

/// The first-star adapter's conversion of one zone to `EosOut`, unchanged
/// (the F arm).
#[allow(clippy::many_single_char_names)]
pub fn write_eos_out_adapter(
    out: &mut EosOut,
    k: usize,
    ln_t: f64,
    r: &ZoneEos,
) {
    use spyres_const::CRAD;
    use spyres_eos::{
        I_CHI_RHO, I_CHI_T, I_CP, I_GAMMA1, I_GRAD_AD, I_LN_E, I_LN_PGAS,
        I_LN_S,
    };
    use spyres_next_engine::micro::Field;
    let set = |f: &mut Field, v: f64, dr: f64, dt: f64| {
        f.val[k] = v;
        f.d_ln_rho[k] = dr;
        f.d_ln_t[k] = dt;
    };
    let t = Exact::exp(ln_t);
    let t2 = t * t;
    let prad = CRAD * t2 * t2 / 3.0;
    let pgas = Exact::exp(r.res[I_LN_PGAS]);
    let p = pgas + prad;
    let fg = pgas / p;
    set(
        &mut out.ln_p,
        Exact::ln(p),
        fg * r.d_dlnd[I_LN_PGAS],
        fg * r.d_dln_t[I_LN_PGAS] + 4.0 * prad / p,
    );
    let e = Exact::exp(r.res[I_LN_E]);
    set(&mut out.e, e, e * r.d_dlnd[I_LN_E], e * r.d_dln_t[I_LN_E]);
    let s = Exact::exp(r.res[I_LN_S]);
    set(&mut out.s, s, s * r.d_dlnd[I_LN_S], s * r.d_dln_t[I_LN_S]);
    for (f, i) in [
        (&mut out.grad_ad, I_GRAD_AD),
        (&mut out.cp, I_CP),
        (&mut out.gamma1, I_GAMMA1),
        (&mut out.chi_rho, I_CHI_RHO),
        (&mut out.chi_t, I_CHI_T),
    ] {
        set(f, r.res[i], r.d_dlnd[i], r.d_dln_t[i]);
    }
    let (cr, ct) = (r.res[I_CHI_RHO], r.res[I_CHI_T]);
    let d = ct / cr;
    set(
        &mut out.delta,
        d,
        (r.d_dlnd[I_CHI_T] - d * r.d_dlnd[I_CHI_RHO]) / cr,
        (r.d_dln_t[I_CHI_T] - d * r.d_dln_t[I_CHI_RHO]) / cr,
    );
}
