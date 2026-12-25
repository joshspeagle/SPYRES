// SPDX-License-Identifier: GPL-3.0-or-later
//! The Ledoux composition term against the frozen engine (`#2225`, P3a).
//!
//! The frozen engine reproduces MESA's `do_brunt_B_MHM_form` and
//! `compute_smoothed_brunt_B` bit for bit (Level 2). Here the frozen
//! routines and this crate's kernels ([`spyres_next_star::ledoux`]) run on
//! the same cells with the same EOS and MESA's elementary functions, and
//! the unsmoothed and smoothed terms must agree in every bit at every face.
//!
//! The cells are a synthetic 10 Msun interior with a hydrogen profile that
//! falls inward over a shell (positive `B`), rises over a thin layer
//! (negative `B`), and is flat elsewhere (faces with bit-identical
//! compositions, `B = 0`), plus one face whose pressure does not fall
//! outward (MESA's hydrostatic denominator). With `SPYRES_STAR_START` set
//! to a capture directory, model `SPYRES_STAR_MODEL` (default 1) of that
//! capture is used instead.

use std::path::Path;

use spyres_chem::NuclideCatalog;
use spyres_const::{CRAD, M_SUN, STANDARD_CGRAV};
use spyres_eos::{I_CHI_RHO, I_CHI_T, I_LN_PGAS};
use spyres_next_num::{Arithmetic, MathPolicy};
use spyres_next_star::ledoux::{brunt_b, composition_term, BruntIn, Smoothing};
use spyres_star::micro::micro::EosZoneContext;
use spyres_star::{StarControls, StarJobControls, StarModel};

/// MESA's elementary functions as the frozen engine calls them (strict
/// mode), so that the kernels can be compared bit for bit.
#[derive(Debug, Clone, Copy, Default)]
struct MesaMath;

impl MathPolicy for MesaMath {
    const ARITHMETIC: Arithmetic = Arithmetic::Exact;

    fn exp(x: f64) -> f64 {
        spyres_math::exp(x)
    }

    fn ln(x: f64) -> f64 {
        spyres_math::log(x)
    }

    fn log10(x: f64) -> f64 {
        spyres_math::log10(x)
    }

    fn pow(x: f64, y: f64) -> f64 {
        spyres_math::pow(x, y)
    }

    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

const NAMES: [&str; 8] =
    ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];

/// Cells, surface first: `(dq, T, rho, r_face, xa)` with `xa` cell-major.
struct Cells {
    dq: Vec<f64>,
    t: Vec<f64>,
    rho: Vec<f64>,
    r: Vec<f64>,
    xa: Vec<f64>,
    xmstar: f64,
}

fn synthetic() -> Cells {
    let nz = 160;
    let mut dq: Vec<f64> = (0..nz)
        .map(|k| 1.0 + 0.5 * ((k * 37) % 11) as f64 / 11.0)
        .collect();
    let sum: f64 = dq.iter().sum();
    for v in &mut dq {
        *v /= sum;
    }
    let mut t = Vec::with_capacity(nz);
    let mut rho = Vec::with_capacity(nz);
    let mut r = Vec::with_capacity(nz);
    let mut xa = Vec::with_capacity(nz * 8);
    for k in 0..nz {
        let s = k as f64 / (nz - 1) as f64;
        t.push(spyres_math::pow(10.0, 6.3 + 1.2 * s));
        rho.push(spyres_math::pow(10.0, -0.5 + 2.2 * s));
        r.push(5e11 * (1.0 - 0.98 * s));
        // Hydrogen: 0.7 outside, falling to 0.35 over 0.5 < s < 0.75, a
        // thin inverted layer at 0.80 < s < 0.83, flat 0.35 inside.
        let h = if s < 0.5 {
            0.7
        } else if s < 0.75 {
            0.7 - 0.35 * (s - 0.5) / 0.25
        } else if (0.80..0.83).contains(&s) {
            0.36
        } else {
            0.35
        };
        let (he3, c12, n14, o16, ne20, mg24) =
            (1e-5, 3e-3, 1e-3 + 0.01 * (0.7 - h), 1e-2, 2e-3, 1e-3);
        let he4 = 1.0 - h - he3 - c12 - n14 - o16 - ne20 - mg24;
        xa.extend([h, he3, he4, c12, n14, o16, ne20, mg24]);
    }
    Cells {
        dq,
        t,
        rho,
        r,
        xa,
        xmstar: 10.0 * M_SUN,
    }
}

fn from_capture(dir: &Path) -> Cells {
    let model = std::env::var("SPYRES_STAR_MODEL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let s = spyres_next_star::run::load_start(dir, model).expect("capture");
    let nz = s.n_zones();
    let xmstar: f64 = s.dm.iter().sum();
    let mut xa = Vec::with_capacity(nz * 8);
    for k in 0..nz {
        xa.extend((0..8).map(|j| s.x.get(j, k)));
    }
    Cells {
        dq: s.dm.iter().map(|v| v / xmstar).collect(),
        t: s.ln_t.iter().map(|v| spyres_math::exp(*v)).collect(),
        rho: s.ln_rho.iter().map(|v| spyres_math::exp(*v)).collect(),
        r: s.ln_r.iter().map(|v| spyres_math::exp(*v)).collect(),
        xa,
        xmstar,
    }
}

/// The frozen model of `c` with its cell EOS, smoothing `sm`, and one face
/// (`flat`) whose pressure does not fall outward.
fn frozen_model(c: &Cells, sm: Smoothing, flat: Option<usize>) -> StarModel {
    let nz = c.dq.len();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = NAMES
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut ctrl = StarControls::default();
    ctrl.mix_wind.num_cells_for_smooth_gradl_composition_term = sm.num_cells;
    ctrl.mix_wind.threshold_for_smooth_gradl_composition_term = sm.threshold;
    let mut m =
        StarModel::new(nz, chem_id.clone(), StarJobControls::default(), ctrl);
    m.nz = nz;
    let ctx = EosZoneContext::new(&chem_id).expect("eos");
    m.dq = c.dq.clone();
    m.t = c.t.clone();
    m.rho = c.rho.clone();
    m.r = c.r.clone();
    m.xa = c.xa.clone();
    m.cgrav = vec![STANDARD_CGRAV; nz];
    let dm: Vec<f64> = c.dq.iter().map(|q| q * c.xmstar).collect();
    m.m = vec![0.0; nz];
    let mut q = 1.0;
    for k in 0..nz {
        m.m[k] = q * c.xmstar;
        q -= c.dq[k];
    }
    m.dm_bar = (0..nz)
        .map(|k| {
            if k == 0 {
                0.5 * dm[0]
            } else {
                0.5 * (dm[k - 1] + dm[k])
            }
        })
        .collect();
    m.peos = vec![0.0; nz];
    m.ln_peos = vec![0.0; nz];
    m.chi_t = vec![0.0; nz];
    m.chi_rho = vec![0.0; nz];
    for k in 0..nz {
        let (t, rho) = (c.t[k], c.rho[k]);
        let o = ctx
            .eval_cell(
                k,
                &c.xa[k * 8..(k + 1) * 8],
                rho,
                spyres_math::log10(rho),
                t,
                spyres_math::log10(t),
                &m.eos_config,
            )
            .expect("cell eos");
        m.peos[k] =
            CRAD * t * t * t * t / 3.0 + spyres_math::exp(o.res[I_LN_PGAS]);
        m.ln_peos[k] = spyres_math::log(m.peos[k]);
        m.chi_t[k] = o.res[I_CHI_T];
        m.chi_rho[k] = o.res[I_CHI_RHO];
    }
    if let Some(k) = flat {
        m.peos[k] = m.peos[k - 1];
        m.ln_peos[k] = m.ln_peos[k - 1];
        assert_ne!(
            c.xa[k * 8..(k + 1) * 8],
            c.xa[(k - 1) * 8..k * 8],
            "the face with the hydrostatic denominator must have B != 0"
        );
    }
    m
}

/// Runs both sides and returns the faces with `B != 0` (unsmoothed).
fn compare(c: &Cells, sm: Smoothing, flat: Option<usize>) -> usize {
    let mut m = frozen_model(c, sm, flat);
    let nz = m.nz;
    spyres_star::hydro::brunt_surf::do_brunt_b(&mut m).expect("frozen brunt_B");
    spyres_star::mix::mixing_state::compute_smoothed_brunt_b(&mut m);
    let want_raw = m.aux.mixing.unsmoothed_brunt_b[..nz].to_vec();
    let want = m.aux.smoothed_brunt_b[..nz].to_vec();

    let ctx = EosZoneContext::new(&m.chem_id).expect("eos");
    let inp = BruntIn {
        dq: &m.dq,
        t: &m.t,
        rho: &m.rho,
        chi_t: &m.chi_t,
        peos: &m.peos,
        ln_peos: &m.ln_peos,
        m: &m.m,
        r: &m.r,
        dm_bar: &m.dm_bar,
        cgrav: STANDARD_CGRAV,
        xa: &m.xa,
        ns: 8,
    };
    let cfg = m.eos_config.clone();
    let raw = brunt_b::<MesaMath, _>(&inp, |rho, t, x| {
        ctx.eval_cell(
            0,
            x,
            rho,
            spyres_math::log10(rho),
            t,
            spyres_math::log10(t),
            &cfg,
        )
        .map(|o| o.res[I_LN_PGAS])
        .map_err(|e| e.to_string())
    })
    .expect("brunt_B");
    let got = composition_term(&raw, sm);
    for k in 0..nz {
        assert_eq!(
            raw[k].to_bits(),
            want_raw[k].to_bits(),
            "unsmoothed B at face {k}: {} vs frozen {}",
            raw[k],
            want_raw[k]
        );
        assert_eq!(
            got[k].to_bits(),
            want[k].to_bits(),
            "smoothed B at face {k}: {} vs frozen {}",
            got[k],
            want[k]
        );
    }
    let nonzero = raw.iter().filter(|v| **v != 0.0).count();
    eprintln!(
        "{nz} faces, {nonzero} with B != 0, smoothing {}:{}, all bits equal",
        sm.num_cells, sm.threshold
    );
    nonzero
}

#[test]
fn composition_term_matches_the_frozen_engine_bit_for_bit() {
    let cells = std::env::var("SPYRES_STAR_START")
        .map_or_else(|_| synthetic(), |d| from_capture(Path::new(&d)));
    // The first face from 60% of the cells inward whose two cells differ
    // in composition, so that the hydrostatic denominator meets B != 0.
    let nz = cells.dq.len();
    let flat = (nz * 6 / 10..nz).find(|&k| {
        cells.xa[k * 8..(k + 1) * 8] != cells.xa[(k - 1) * 8..k * 8]
    });
    assert!(flat.is_some(), "no face with a composition change");
    // MESA's defaults (3 cells, threshold 0), then the smoothing of
    // `16M_predictive_mix` (10 cells, threshold 0.02), then none.
    let mut nonzero = 0;
    for sm in [
        Smoothing::default(),
        Smoothing {
            num_cells: 10,
            threshold: 0.02,
        },
        Smoothing {
            num_cells: 0,
            threshold: 0.0,
        },
    ] {
        nonzero = compare(&cells, sm, flat);
    }
    // The comparison is not vacuous: the composition changes across a
    // good share of the faces.
    assert!(nonzero >= 20, "only {nonzero} faces with B != 0");
}
