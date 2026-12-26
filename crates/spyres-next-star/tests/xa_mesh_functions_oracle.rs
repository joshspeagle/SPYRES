// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's mesh functions of composition (`xa_function_*`, `#2225`)
//! against the frozen engine's `set_mesh_function_data`
//! (`star/private/mesh_functions.f90:94-325`), used as an oracle only:
//! the same cells and slots go to both, with MESA's elementary `log10`
//! on both sides (the remesher itself uses `Exact`, rounded to nearest,
//! where MESA's `crmath` rounds toward zero), and every composition
//! function must agree in number, order and every bit of every cell.
//!
//! The cells are a synthetic TP-AGB envelope over a helium shell on
//! `agb.net`'s 18 species, with a 13C pocket at the base of the
//! envelope. With `SPYRES_STAR_START` set to a capture directory on
//! `agb.net`, model `SPYRES_STAR_MODEL` (default 1) of that capture is
//! used instead.

#![allow(clippy::float_cmp, clippy::cast_precision_loss)]

use std::path::Path;

use spyres_chem::NuclideCatalog;
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::{Arithmetic, MathPolicy};
use spyres_next_star::consts::M_SUN;
use spyres_next_star::remesh::{xa_function_values, XaFunction};
use spyres_next_star::species::Species;
use spyres_star::mesh::functions::{
    num_mesh_functions_with_controls, set_mesh_function_data_with_controls,
};
use spyres_star::{StarControls, StarJobControls, StarModel};

/// `agb.net`'s species in its order (`data/net_data/nets/agb.net`).
const NAMES: [&str; 18] = [
    "neut", "h1", "h2", "he3", "he4", "li7", "be7", "b8", "c12", "c13", "n13",
    "n14", "n15", "o16", "o17", "o18", "f19", "ne22",
];
const A: [f64; 18] = [
    1.0, 1.0, 2.0, 3.0, 4.0, 7.0, 7.0, 8.0, 12.0, 13.0, 13.0, 14.0, 15.0, 16.0,
    17.0, 18.0, 19.0, 22.0,
];
const Z: [f64; 18] = [
    0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0, 7.0, 7.0, 7.0, 8.0, 8.0,
    8.0, 9.0, 10.0,
];

/// MESA's elementary functions as the frozen engine calls them (strict
/// mode).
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

fn species() -> Species {
    Species::new(
        NAMES.iter().map(|s| (*s).to_owned()).collect(),
        A.to_vec(),
        Z.to_vec(),
    )
    .expect("species")
}

/// A smooth step from 0 (outside) to 1 (inside) at `q0` of width `w`.
fn step(q: f64, q0: f64, w: f64) -> f64 {
    1.0 / (1.0 + ((q - q0) / w).exp())
}

/// 400 cells of a 2 Msun star: envelope (H 0.7) outside q = 0.3, a
/// helium shell inside, a 13C pocket (peak 0.05) just inside the
/// envelope base, and traces elsewhere, including exact zeros (`neut`,
/// `b8` outside the shell) so that `log10(param)` is met.
fn synthetic() -> State {
    let nz = 400;
    let dm = vec![2.0 * M_SUN / nz as f64; nz];
    let mut x = SpeciesMajor::zeros(NAMES.len(), nz);
    for k in 0..nz {
        let q = 1.0 - (k as f64 + 0.5) / nz as f64;
        let shell = step(q, 0.3, 0.002);
        let pocket = 0.05 * (-((q - 0.297) / 0.001).powi(2)).exp();
        let mut v = [0.0; 18];
        v[1] = 0.7 * (1.0 - shell);
        v[2] = 1e-17 * (1.0 - shell);
        v[3] = 1e-4 * (1.0 - shell);
        v[7] = 1e-30 * shell;
        v[9] = pocket + 3e-5;
        v[11] = 2e-3 + 1e-2 * shell;
        v[8] = 3e-3 + 0.2 * shell;
        v[13] = 8e-3 + 0.01 * shell;
        v[17] = 1e-3 + 0.02 * shell;
        let rest: f64 = v.iter().sum();
        v[4] = 1.0 - rest;
        for (j, xv) in v.iter().enumerate() {
            x.set(j, k, *xv);
        }
    }
    State {
        ln_rho: vec![0.0; nz],
        ln_t: vec![18.0; nz],
        ln_r: vec![25.0; nz],
        lum: vec![1e37; nz],
        x,
        dm,
        ..State::default()
    }
}

fn cells() -> State {
    std::env::var("SPYRES_STAR_START").map_or_else(
        |_| synthetic(),
        |d| {
            let model = std::env::var("SPYRES_STAR_MODEL")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            spyres_next_star::run::load_start_for(
                Path::new(&d),
                model,
                &species(),
            )
            .expect("an agb.net capture")
        },
    )
}

fn slot(species: &str, weight: f64, param: f64) -> XaFunction {
    XaFunction {
        species: species.to_owned(),
        weight,
        param,
    }
}

/// The frozen engine's composition functions of `s` with slots `xa`
/// (padded to MESA's nine with empty slots), in its order.
fn frozen(s: &State, xa: &[XaFunction]) -> Vec<Vec<f64>> {
    let nz = s.n_zones();
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = NAMES
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut m = StarModel::new(
        nz,
        chem_id,
        StarJobControls::default(),
        StarControls::default(),
    );
    for k in 0..nz {
        for j in 0..NAMES.len() {
            m.cell_xa_mut(k)[j] = s.x.get(j, k);
        }
    }
    let mut mw = m.controls.mix_wind.clone();
    mw.xa_function_species = vec![String::new(); 9];
    mw.xa_function_weight = vec![0.0; 9];
    mw.xa_function_param = vec![0.0; 9];
    for (i, f) in xa.iter().enumerate() {
        mw.xa_function_species[i].clone_from(&f.species);
        mw.xa_function_weight[i] = f.weight;
        mw.xa_function_param[i] = f.param;
    }
    let n = num_mesh_functions_with_controls(&m, &mw).expect("count");
    let d = set_mesh_function_data_with_controls(&m, &mw, n).expect("data");
    (0..n)
        .filter(|&i| d.is_xa_function[i])
        .map(|i| d.column(i, nz).to_vec())
        .collect()
}

fn agree(name: &str, xa: &[XaFunction], expect: usize) {
    let s = cells();
    let sp = species();
    let ours = xa_function_values::<MesaMath>(xa, &sp, &s);
    let theirs = frozen(&s, xa);
    assert_eq!(ours.len(), expect, "{name}: number of functions");
    assert_eq!(theirs.len(), expect, "{name}: frozen number of functions");
    for (i, (o, t)) in ours.iter().zip(&theirs).enumerate() {
        for (k, (a, b)) in o.iter().zip(t).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{name}: function {i} cell {k}"
            );
        }
    }
}

#[test]
fn c13_pocket_s_four_functions_match_the_frozen_engine_bit_for_bit() {
    // inlist_TP_AGB:4-15; slot 1 replaces MESA's default he4.
    agree(
        "c13_pocket",
        &[
            slot("h1", 5.0, 3e-4),
            slot("he4", 5.0, 1e-2),
            slot("c13", 4.0, 1e-3),
            slot("n14", 3.0, 1e-2),
        ],
        4,
    );
}

#[test]
fn mesa_s_default_function_matches_the_frozen_engine() {
    // controls.defaults:6270-6277.
    agree(
        "default",
        &spyres_next_star::remesh::MeshControls::default().xa,
        1,
    );
}

#[test]
fn skipped_slots_and_a_later_slot_of_the_same_name_match_the_frozen_engine() {
    // Slot 2 outside the net, slot 4 an unknown name, slot 5 a negative
    // weight, slot 6 empty: no functions. Slot 3 (weight 0) names he4
    // again and so sets slot 1's function to weight 0; slots 7 and 8 both
    // make an n14 function, each with slot 8's weight and parameter.
    agree(
        "skips and repeats",
        &[
            slot("he4", 30.0, 1e-2),
            slot("fe56", 2.0, 1e-2),
            slot("he4", 0.0, 0.5),
            slot("xx99", 2.0, 1e-2),
            slot("c12", -1.0, 1e-2),
            slot("", 3.0, 1e-2),
            slot("n14", 3.0, 1e-2),
            slot("n14", 7.0, 1e-5),
        ],
        3,
    );
    let s = cells();
    let f = xa_function_values::<MesaMath>(
        &[slot("he4", 30.0, 1e-2), slot("he4", 0.0, 0.5)],
        &species(),
        &s,
    );
    assert!(f[0].iter().all(|v| *v == 0.0), "weight 0 of the later slot");
}
