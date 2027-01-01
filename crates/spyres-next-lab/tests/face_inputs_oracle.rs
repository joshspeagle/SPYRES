// SPDX-License-Identifier: GPL-3.0-or-later
//! The rows' face formula ([`spyres_next_star::physics::face_inputs_of`])
//! against MESA's `get_*_face` (`star/private/star_utils.f90:3785-4018`;
//! weights `alfa = dq(k-1)/(dq(k-1)+dq(k))`, `beta = 1 - alfa`,
//! `:4063-4071`), both fed the frozen engine's cell values of the same
//! solver call (`AUX` `Peos`, opacity, `Cp`, `grada`, `chiRho`, `chiT`, the
//! state's `T` and `rho`), on captured states of `1.3M_ms_high_Z`
//! (`SPYRES_TDC_CAPTURE`) and `20M_pre_ms_to_core_collapse`
//! (`SPYRES_ALPHA_FACES_CAPTURE`, or `SPYRES_LAB_CAPTURES` and
//! `star/20M_pre_ms_to_core_collapse/p1_states`) (`#2225`). MESA takes
//! `chi_rho` and `chi_T` to the face separately and divides there
//! (`turb_support.f90:169-170`).
//!
//! Marks, fixed before the first run, as the largest relative difference
//! over every face `k >= 1` of the first call of every captured model:
//! `T`, `rho`, opacity, `Cp`, `grad_ad`, `chi_rho`, `chi_T` and
//! `chi_T / chi_rho` `<= 1e-15` (the weights are formed as
//! `dm / (dm_out + dm)` against `1 - alfa`: a few ulp); `P` `<= 2e-14`
//! (the rows exponentiate `ln P`: `exp(ln Peos)` loses up to `|ln P| < 45`
//! ulp, `45 * 2^-52 = 1.0e-14`, plus the weights); the scale height by
//! MESA's `get_scale_height_face` (its default `alt_scale_height_flag`) on
//! each side's face `P` and `rho` with the same face mass `<= 2e-14`.
//!
//! Printed, not marked: the engine's own cell microphysics against the
//! frozen cells (another test's subject), and `gradr` against `AUX`
//! `gradr`, whose residue at the centre is the face mass (MESA's is
//! `M_center + q xmstar` with `q` counted down from 1, `:640, 729-733`;
//! the engine sums `dm` from the centre), until `q` is in the capture.

#![allow(clippy::float_cmp)]

use std::path::{Path, PathBuf};

use spyres_next_capture::Capture;
use spyres_next_lab::intake::CaseConfig;
use spyres_next_num::{Exact, MathPolicy, Plain, Real};
use spyres_next_star::consts::G;
use spyres_next_star::physics::{
    face_inputs, face_inputs_of, face_masses, Cell, CellData,
};
use spyres_next_star::run::{load_start, Micro};

fn dir_from(var: &str, fallback: &str) -> Option<PathBuf> {
    if let Ok(d) = std::env::var(var) {
        return Some(PathBuf::from(d));
    }
    if let Ok(root) = std::env::var("SPYRES_LAB_CAPTURES") {
        let d = Path::new(&root).join(fallback);
        if d.is_dir() {
            return Some(d);
        }
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "{var} unset (and no {fallback} under SPYRES_LAB_CAPTURES): set it, \
         or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: {var} unset");
    None
}

const NAMES: [&str; 10] = [
    "T", "rho", "P", "kap", "Cp", "grad_ad", "chi_rho", "chi_T", "delta", "Hp",
];
const BOUNDS: [f64; 10] = [
    1e-15, 1e-15, 2e-14, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 2e-14,
];
/// Cell quantities of the engine's microphysics against the frozen cells.
const EOS: [&str; 6] = ["P", "kap", "Cp", "grad_ad", "chi_rho", "chi_T"];

#[derive(Default)]
struct Worst {
    rel: [f64; 10],
    at: [(u64, usize); 10],
    eos: [f64; 6],
    gradr: (f64, u64, usize),
    faces: usize,
}

impl Worst {
    /// Takes the worst values of `o`, the models after this one's.
    fn merge(&mut self, o: &Self) {
        for i in 0..NAMES.len() {
            if o.rel[i] > self.rel[i] || o.rel[i].is_nan() {
                self.rel[i] = o.rel[i];
                self.at[i] = o.at[i];
            }
        }
        for i in 0..EOS.len() {
            self.eos[i] = self.eos[i].max(o.eos[i]);
        }
        if o.gradr.0 > self.gradr.0 {
            self.gradr = o.gradr;
        }
        self.faces += o.faces;
    }
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn compare(label: &str, header: &Path, dir: &Path) -> Worst {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let case = CaseConfig::read(&inputs.join(header), &inputs).expect("case");
    let micro = Micro::new(&case.config).expect("microphysics");
    let cap = Capture::open(dir).expect("capture");
    let mut models: Vec<(u64, usize)> = Vec::new();
    for e in cap.manifest.snapshots.iter().filter(|e| e.star == 1) {
        match models.iter_mut().find(|(m, _)| *m == e.model) {
            Some(m) => m.1 = m.1.min(e.call),
            None => models.push((e.model, e.call)),
        }
    }
    // The models are independent: four threads, merged in model order.
    let mut w = Worst::default();
    std::thread::scope(|sc| {
        let parts: Vec<_> = models
            .chunks(models.len().div_ceil(4).max(1))
            .map(|m| sc.spawn(|| compare_models(m, dir, &micro)))
            .collect();
        for part in parts {
            w.merge(&part.join().expect("a model's comparison"));
        }
    });
    println!("{label}: {} faces", w.faces);
    for i in 0..NAMES.len() {
        println!(
            "  {:8} max rel {:.3e} (model {}, face {}), bound {:e}",
            NAMES[i], w.rel[i], w.at[i].0, w.at[i].1, BOUNDS[i]
        );
    }
    for i in 0..EOS.len() {
        println!(
            "  cell {:8} ours against frozen: max rel {:.3e}",
            EOS[i], w.eos[i]
        );
    }
    println!(
        "  gradr (engine's own inputs) against AUX: max rel {:.3e} (model {}, face {})",
        w.gradr.0, w.gradr.1, w.gradr.2
    );
    w
}

/// The faces of `models` (model, first solver call) of the capture `dir`.
fn compare_models(models: &[(u64, usize)], dir: &Path, micro: &Micro) -> Worst {
    let cap = Capture::open(dir).expect("capture");
    let mut w = Worst::default();
    for &(model, call) in models {
        let aux = cap
            .snapshot(1, model, call)
            .expect("snapshot")
            .aux()
            .expect("aux");
        let state = load_start(dir, model).expect("state");
        let (d, _) = micro.evaluate(&state).expect("microphysics");
        let data = CellData {
            trial: &state,
            derived: &d,
            net: None,
            eps_neu_start: None,
        };
        let mf = face_masses(&state.dm);
        let nz = state.n_zones();
        let c = |x: f64| Plain::<Exact>::new(x);
        // The frozen engine's cells, in the engine's cell form.
        let frozen = |k: usize| Cell {
            ln_rho: c(state.ln_rho[k]),
            ln_t: c(state.ln_t[k]),
            ln_p: c(Exact::ln(aux.p_eos[k])),
            e: c(0.0),
            grad_ad: c(aux.grad_a[k]),
            cp: c(aux.cp[k]),
            chi_rho: c(aux.chi_rho[k]),
            chi_t: c(aux.chi_t[k]),
            kap: c(aux.opacity[k]),
            eps: c(0.0),
            ln_r: c(state.ln_r[k]),
            lum: c(state.lum[k]),
        };
        for k in 0..nz {
            let p = data.plain::<Exact>(k);
            let ours = [
                p.ln_p.exp().val(),
                p.kap.val(),
                p.cp.val(),
                p.grad_ad.val(),
                p.chi_rho.val(),
                p.chi_t.val(),
            ];
            let mesa = [
                aux.p_eos[k],
                aux.opacity[k],
                aux.cp[k],
                aux.grad_a[k],
                aux.chi_rho[k],
                aux.chi_t[k],
            ];
            for i in 0..EOS.len() {
                w.eos[i] = w.eos[i].max(rel(ours[i], mesa[i]));
            }
        }
        let t: Vec<f64> = state.ln_t.iter().map(|v| Exact::exp(*v)).collect();
        let rho: Vec<f64> =
            state.ln_rho.iter().map(|v| Exact::exp(*v)).collect();
        for k in 1..nz {
            let f = face_inputs_of(
                &frozen(k - 1),
                &frozen(k),
                state.dm[k - 1],
                state.dm[k],
                mf[k],
            );
            let alfa = state.dm[k - 1] / (state.dm[k - 1] + state.dm[k]);
            let beta = 1.0 - alfa;
            let face = |x: &[f64]| alfa * x[k] + beta * x[k - 1];
            let (p, r_f) = (face(&aux.p_eos), face(&rho));
            let (crho, ct) = (face(&aux.chi_rho), face(&aux.chi_t));
            let r = Exact::exp(state.ln_r[k]);
            let grav = G * mf[k] / (r * r);
            let hp =
                |p: f64, rho: f64| (p / (grav * rho)).min((p / G).sqrt() / rho);
            let ours = [
                f.t.val(),
                f.rho.val(),
                f.p.val(),
                f.kap.val(),
                f.cp.val(),
                f.grad_ad.val(),
                f.chi_rho.val(),
                f.chi_t.val(),
                (f.chi_t / f.chi_rho).val(),
                hp(f.p.val(), f.rho.val()),
            ];
            let mesa = [
                face(&t),
                r_f,
                p,
                face(&aux.opacity),
                face(&aux.cp),
                face(&aux.grad_a),
                crho,
                ct,
                ct / crho,
                hp(p, r_f),
            ];
            for i in 0..NAMES.len() {
                let x = rel(ours[i], mesa[i]);
                if x > w.rel[i] || x.is_nan() {
                    w.rel[i] = x;
                    w.at[i] = (model, k);
                }
            }
            // The engine's own face inputs, for gradr against MESA's.
            let g = spyres_next_star::mlt::mlt(
                &face_inputs::<Exact>(&data, k, mf[k]),
                2.0,
            );
            let x = rel(g.grad_rad.val(), aux.grad_r[k]);
            if x > w.gradr.0 {
                w.gradr = (x, model, k);
            }
            w.faces += 1;
        }
    }
    w
}

/// Every quantity of `label`'s faces within its bound; nothing without the
/// capture.
fn check(label: &str, header: &str, dir: Option<PathBuf>) {
    let Some(dir) = dir else {
        return;
    };
    let w = compare(label, Path::new(header), &dir);
    assert!(w.faces > 1000, "{label}: {} faces", w.faces);
    let failed: Vec<String> = (0..NAMES.len())
        .filter(|&i| !(w.rel[i] <= BOUNDS[i]))
        .map(|i| {
            format!("{label} {}: {:e} > {:e}", NAMES[i], w.rel[i], BOUNDS[i])
        })
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn the_face_formula_on_the_frozen_cells_gives_mesas_face_values_at_1_3_msun() {
    check(
        "1.3M_ms_high_Z",
        "star/test_suite/1.3M_ms_high_Z/inlist_1.3M_ms_high_Z_header",
        dir_from("SPYRES_TDC_CAPTURE", "star/1.3M_ms_high_Z/p1_m10-200"),
    );
}

#[test]
fn the_face_formula_on_the_frozen_cells_gives_mesas_face_values_at_20_msun() {
    check(
        "20M_pre_ms_to_core_collapse",
        "star/test_suite/20M_pre_ms_to_core_collapse/inlist_to_cc_header",
        dir_from(
            "SPYRES_ALPHA_FACES_CAPTURE",
            "star/20M_pre_ms_to_core_collapse/p1_states",
        ),
    );
}
