// SPDX-License-Identifier: GPL-3.0-or-later
//! The element-diffusion operator (`#2225`) on captured states of
//! `1.5M_with_diffusion`: conservation, the controlled step against its
//! definition, the edge cases of its controls and columns, the refused
//! faces, and the registered accuracy marks against the converged
//! discretisation and the frozen engine's `do_solve_diffusion`. The study
//! that prints the comparison in full is
//! `examples/diffusion_operator_study.rs`.
//!
//! Needs `SPYRES_DIFFUSION_CAPTURES` (the case's capture directory) and
//! fails without it, unless `SPYRES_REQUIRE_ZERO_SKIPS=0`.
#![allow(clippy::float_cmp, clippy::cast_precision_loss)]

#[path = "support/diffusion_captures.rs"]
mod support;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use spyres_next_num::Exact;
use spyres_next_star::element_diffusion::operator::{
    advance, assemble, class_masses, face_coefficients, step, Column,
    FaceCoefficients, StepControls, StepError,
};
use spyres_next_star::element_diffusion::{
    FaceControls, FaceError, PairCoefficients, Paquette,
};
use support::{captures, case, mark_b, metric, reference, Case};

const NC: usize = 8;

/// The captured states, each loaded and run through MESA's operator once
/// per test binary.
fn cached(window: &str, model: u64) -> Arc<Case> {
    static CASES: OnceLock<Mutex<HashMap<u64, Arc<Case>>>> = OnceLock::new();
    let root = std::env::var(support::CAPTURES_VAR).expect("captures");
    let mut map = CASES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("cases");
    map.entry(model)
        .or_insert_with(|| Arc::new(case(&root, window, model)))
        .clone()
}

fn ctl() -> Arc<FaceControls> {
    Arc::new(FaceControls::mesa_default(NC))
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Guards the conservation of the operator (flux form of `assemble`,
/// the TR-BDF2 stages and the positivity step, which moves mass only
/// within a class): over a controlled step each class's mass changes by
/// no more than round-off.
///
/// The bound: in exact arithmetic every stage keeps `M_i = sum_k dm_k
/// X_ki`. In floating point each stage leaves every `X_ki` with a
/// relative error of a few `u = 2^-53` (each entry is a short sum of
/// products whose terms, in a diagonally dominant system, are not much
/// larger than `X_ki` itself), so a stage changes `M_i` by at most about
/// `c u M_i` with `c` the length of that sum, `3 nc + 2 = 26`. Per
/// accepted sub-call there are `3 s` stages (`s` substeps: one apply and
/// two solves each) and the positivity step, and the mass is summed once
/// more at the end (`n u M_i` for `n` cells, summed in order). Rejected
/// sub-calls leave no trace. The bound is
/// `(26 (3 s + 1) sub_calls + n) u M_i`.
#[test]
fn class_masses_are_conserved_over_a_step_to_round_off() {
    if captures("the operator's conservation").is_none() {
        return;
    }
    let pq = Paquette::<Exact>::new();
    let sc = StepControls::default_controls();
    for (window, model) in [("p1_start", 1), ("p1_mid-ms", 250)] {
        let c = cached(window, model);
        let mut x = c.x0.clone();
        let st = step::<Exact, _>(&c.col, &mut x, c.s.dt, &ctl(), &pq, &sc)
            .expect("step");
        let (m0, m1) = (
            class_masses(&c.col.dm, &c.x0, NC),
            class_masses(&c.col.dm, &x, NC),
        );
        let n = c.col.len() as f64;
        let stages = (26 * (3 * sc.substeps + 1) * st.sub_calls) as f64;
        let bound = (stages + n) * f64::EPSILON / 2.0;
        for i in 0..NC {
            let rel = (m1[i] - m0[i]).abs() / m0[i];
            println!("m{model} class {i}: {rel:.2e} (bound {bound:.2e})");
            assert!(
                rel <= bound,
                "m{model} class {i}: mass changed by {rel:.2e} of itself, \
                 bound {bound:.2e} ({} sub-calls)",
                st.sub_calls
            );
        }
    }
}

/// The controlled step as documented, written out from the public parts:
/// the frozen run over the sub-call, a separate advance over its first
/// half for the predicted midpoint, the midpoint run, and the controller
/// (first sub-call `sc.first` of the step, error floor `sc.scale` times
/// the class's largest start mass fraction).
fn step_as_documented(
    col: &Arc<Column>,
    x: &mut [f64],
    dt: f64,
    sc: &StepControls,
) -> usize {
    let (pq, ctl) = (Paquette::<Exact>::new(), ctl());
    let (n, nc) = (col.len(), NC);
    let sub = sc.substeps.max(2).div_ceil(2) * 2;
    let first = if sc.first > 0.0 && sc.first < 1.0 {
        sc.first
    } else {
        1.0
    };
    let (mut t, mut h, mut passes) = (0.0, first * dt, 0);
    let mut fc0 = None;
    while t < dt {
        h = h.min(dt - t);
        if fc0.is_none() {
            fc0 = Some(
                face_coefficients::<Exact, _>(col, x, &ctl, &pq)
                    .expect("kernel"),
            );
            passes += 1;
        }
        let lin0 = assemble(col, fc0.as_ref().expect("set"), x);
        let mut xf = x.to_vec();
        advance(&lin0, &mut xf, h, sub).expect("advance");
        let mut xh = x.to_vec();
        advance(&lin0, &mut xh, 0.5 * h, sub / 2).expect("advance");
        for k in 0..n {
            let mut sum = 0.0;
            for i in 0..nc {
                let v = &mut xh[k * nc + i];
                *v = v.max(sc.floor * x[k * nc + i]);
                sum += *v;
            }
            for i in 0..nc {
                xh[k * nc + i] /= sum;
            }
        }
        let fch =
            face_coefficients::<Exact, _>(col, &xh, &ctl, &pq).expect("kernel");
        passes += 1;
        let mut xm = x.to_vec();
        advance(&assemble(col, &fch, &xh), &mut xm, h, sub).expect("advance");
        let mut est: f64 = 0.0;
        for i in 0..nc {
            let (mut big, mut diff, mut most) = (0.0_f64, 0.0_f64, 0.0_f64);
            for k in 0..n {
                big = big.max((xm[k * nc + i] - x[k * nc + i]).abs());
                diff = diff.max((xm[k * nc + i] - xf[k * nc + i]).abs());
                most = most.max(x[k * nc + i]);
            }
            est = est.max(diff / big.max(sc.scale * most).max(1e-14));
        }
        if est <= sc.tol {
            x.copy_from_slice(&xm);
            t += h;
            fc0 = None;
            h *= (0.9 * sc.tol / est.max(1e-300)).min(4.0);
        } else {
            h *= (0.9 * sc.tol / est).max(0.2);
        }
    }
    passes
}

/// Guards `step` against its definition: with the midpoint kept from the
/// frozen run instead of a separate half advance, the controlled step is
/// still, bit for bit, the step as documented, on a state with retried
/// sub-calls (model 2 with the change alone, scale 0) and one without
/// (model 250), at the default controls, with the error floor off, and
/// with a first sub-call shorter than the step.
#[test]
fn the_controlled_step_is_its_documented_definition_bit_for_bit() {
    if captures("the controlled step").is_none() {
        return;
    }
    let pq = Paquette::<Exact>::new();
    let d = StepControls::default_controls();
    let variants = [
        ("default", d),
        ("scale 0", StepControls { scale: 0.0, ..d }),
        ("first 0.3", StepControls { first: 0.3, ..d }),
    ];
    for (window, model) in [("p1_start", 2), ("p1_mid-ms", 250)] {
        let c = cached(window, model);
        for (name, sc) in &variants {
            let mut ours = c.x0.clone();
            let st =
                step::<Exact, _>(&c.col, &mut ours, c.s.dt, &ctl(), &pq, sc)
                    .expect("step");
            let mut doc = c.x0.clone();
            let passes = step_as_documented(&c.col, &mut doc, c.s.dt, sc);
            assert_eq!(bits(&ours), bits(&doc), "m{model} {name}");
            assert_eq!(st.passes, passes, "m{model} {name}");
            if model == 2 && *name == "scale 0" {
                assert!(st.rejected > 0, "model 2 retries a sub-call");
            }
        }
    }
}

/// The column's first `n` cells.
fn first_cells(col: &Column, n: usize) -> Column {
    let cut = |v: &[f64]| v[..n].to_vec();
    Column {
        a: col.a.clone(),
        dm: cut(&col.dm),
        dm_bar: cut(&col.dm_bar),
        alfa: cut(&col.alfa),
        t: cut(&col.t),
        rho: cut(&col.rho),
        eta: cut(&col.eta),
        gam: cut(&col.gam),
        r_face: cut(&col.r_face),
        r_mid: cut(&col.r_mid),
        dlnp_dm: cut(&col.dlnp_dm),
        dlnt_dm: cut(&col.dlnt_dm),
        dlnrho_dm: cut(&col.dlnrho_dm),
        grav: cut(&col.grav),
        limit_coeff: cut(&col.limit_coeff),
        xm: cut(&col.xm),
        charge: col.charge[..n * NC].to_vec(),
        star_dt: col.star_dt,
        ad_dm_full_on: col.ad_dm_full_on,
        ad_dm_full_off: col.ad_dm_full_off,
        ad_boost_factor: col.ad_boost_factor,
        upwind_abs_v_limit: col.upwind_abs_v_limit,
        rad_accel: if col.rad_accel.is_empty() {
            Vec::new()
        } else {
            col.rad_accel[..n * NC].to_vec()
        },
    }
}

/// Guards the documented edges of `step`: an odd substep count is
/// rounded up to the next even one (and 1 to 2), and a column of one cell
/// or none has no face, so the composition is left as it is and nothing
/// is counted.
#[test]
fn odd_substeps_round_up_and_columns_without_a_face_are_left_alone() {
    if captures("the operator's edges").is_none() {
        return;
    }
    let pq = Paquette::<Exact>::new();
    let c = cached("p1_mid-ms", 250);
    let run = |col: &Arc<Column>, x0: &[f64], substeps: usize| {
        let sc = StepControls {
            substeps,
            ..StepControls::default_controls()
        };
        let mut x = x0.to_vec();
        let st = step::<Exact, _>(col, &mut x, c.s.dt, &ctl(), &pq, &sc)
            .expect("step");
        (x, st)
    };
    for (odd, even) in [(7, 8), (1, 2)] {
        let (xo, so) = run(&c.col, &c.x0, odd);
        let (xe, se) = run(&c.col, &c.x0, even);
        assert_eq!(bits(&xo), bits(&xe), "{odd} substeps against {even}");
        assert_eq!(so.substeps, se.substeps);
    }
    for n in [0, 1] {
        let col = Arc::new(first_cells(&c.col, n));
        let x0 = c.x0[..n * NC].to_vec();
        let (x, st) = run(&col, &x0, 8);
        assert_eq!(bits(&x), bits(&x0), "{n} cells");
        assert_eq!((st.passes, st.faces, st.sub_calls), (0, 0, 0), "{n} cells");
    }
}

/// A face at plasma coupling 3, the start of MESA's blend into Caplan,
/// Bauer & Freeman's coefficients (`diffusion_support.f90:412-418`, weight
/// 1 on Stanton & Murillo's), gives the coefficients of the face below 3
/// bit for bit; at 40 (Caplan, Bauer & Freeman's alone) it gives others,
/// and the step completes.
#[test]
fn a_face_at_plasma_coupling_three_starts_the_blend_and_forty_leaves_it() {
    if captures("the Caplan face").is_none() {
        return;
    }
    let pq = Paquette::<Exact>::new();
    let c = cached("p1_mid-ms", 250);
    let k = c.col.len() / 2;
    let at = |gam: f64| {
        let mut col = (*c.col).clone();
        col.gam[k] = gam;
        let col = Arc::new(col);
        let fc = face_coefficients::<Exact, _>(&col, &c.x0, &ctl(), &pq)
            .expect("face coefficients");
        (col, fc)
    };
    let face_k = |fc: &FaceCoefficients| {
        let (v, sigma) = fc.parts();
        (
            bits(&v[k * NC..(k + 1) * NC]),
            bits(&sigma[k * NC * NC..(k + 1) * NC * NC]),
        )
    };
    let (_, below) = at(2.999);
    let (_, start) = at(3.0);
    let (col, strong) = at(40.0);
    assert_eq!(face_k(&below), face_k(&start));
    assert_ne!(face_k(&below), face_k(&strong));
    let mut x = c.x0.clone();
    step::<Exact, _>(
        &col,
        &mut x,
        c.s.dt,
        &ctl(),
        &pq,
        &StepControls::default_controls(),
    )
    .expect("step");
    assert!(x.iter().all(|v| v.is_finite()));
}

/// The registered marks of a controlled step at the default controls
/// against the converged reference: mark a, per class our error over
/// MESA's as run (metric 1 of both), and mark b, the largest over the
/// classes of the error over the class's largest change.
fn marks(window: &str, model: u64) -> (Vec<f64>, f64) {
    let pq = Paquette::<Exact>::new();
    let c = cached(window, model);
    let ctl = ctl();
    let rich = reference(&c.col, &c.x0, c.s.dt, &ctl, &pq);
    let mut x = c.x0.clone();
    step::<Exact, _>(
        &c.col,
        &mut x,
        c.s.dt,
        &ctl,
        &pq,
        &StepControls::default_controls(),
    )
    .expect("step");
    let ours = metric(&c.x0, &x, &rich, NC);
    let mesa = metric(&c.x0, &c.xmesa, &rich, NC);
    let a: Vec<f64> = ours.iter().zip(&mesa).map(|(o, m)| o.0 / m.0).collect();
    let b = mark_b(&c.x0, &x, &rich, NC)
        .into_iter()
        .fold(0.0_f64, f64::max);
    println!("m{model}: mark a {a:.3?}, mark b {b:.2e}");
    (a, b)
}

/// Guards the operator's accuracy at the default controls (8 substeps,
/// tolerance 1e-2) on the main-sequence states: mark a (every class's
/// error at most a tenth of MESA's) and mark b (at most 1e-2 of the
/// class's largest change), as registered.
#[test]
fn the_default_step_meets_marks_a_and_b_on_the_main_sequence() {
    if captures("the marks on the main sequence").is_none() {
        return;
    }
    for (window, model) in
        [("p1_mid-ms", 250), ("p1_mid-ms", 290), ("p1_late", 425)]
    {
        let (a, b) = marks(window, model);
        for (i, r) in a.iter().enumerate() {
            assert!(*r <= 0.1, "m{model} mark a, class {i}: {r:.3}");
        }
        assert!(b <= 1e-2, "m{model} mark b: {b:.2e}");
    }
}

/// Guards the first two steps, where the abundance steps are sharpest:
/// mark b on models 1 and 2, and mark a on model 2 (every class at most a
/// tenth of MESA's error; met at 0.04, while one sub-call without error
/// control gives 0.107 and 2 substeps 0.31). Mark a is not asserted on
/// model 1: it is a known miss, h1 0.28 and he4 0.29 of MESA's error
/// against the registered 0.1 (measured at the default controls),
/// recorded as missed (`#2225`).
#[test]
fn the_default_step_meets_mark_b_in_the_first_two_steps_and_mark_a_on_the_second(
) {
    if captures("the marks in the first steps").is_none() {
        return;
    }
    for model in [1, 2] {
        let (a, b) = marks("p1_start", model);
        assert!(b <= 1e-2, "m{model} mark b: {b:.2e}");
        if model == 2 {
            for (i, r) in a.iter().enumerate() {
                assert!(*r <= 0.1, "m2 mark a, class {i}: {r:.3}");
            }
        }
    }
}

/// Guards the non-finite checks of `step`: a NaN in the start composition
/// or in the start coefficients is an error naming the cell or face and
/// the class, and gives no number (without the checks, `f64::max` drops
/// NaN from the error estimate and the sub-call is accepted).
#[test]
fn a_non_finite_start_is_an_error_naming_the_cell_and_class() {
    if captures("the non-finite checks").is_none() {
        return;
    }
    let pq = Paquette::<Exact>::new();
    let sc = StepControls::default_controls();
    let c = cached("p1_mid-ms", 250);
    let (k, i) = (c.col.len() / 2, 3);
    let mut x = c.x0.clone();
    x[k * NC + i] = f64::NAN;
    let r = step::<Exact, _>(&c.col, &mut x, c.s.dt, &ctl(), &pq, &sc);
    match r {
        Err(StepError::NonFinite(m)) => {
            assert!(m.contains(&format!("class {i} at cell {k}")), "{m}")
        }
        other => panic!("expected the start-composition error: {other:?}"),
    }
    let mut col = (*c.col).clone();
    col.grav[k] = f64::NAN;
    let col = Arc::new(col);
    let mut x = c.x0.clone();
    let r = step::<Exact, _>(&col, &mut x, c.s.dt, &ctl(), &pq, &sc);
    match r {
        Err(StepError::NonFinite(m)) => {
            assert!(m.contains(&format!("at face {k}")), "{m}");
        }
        other => panic!("expected the start-coefficient error: {other:?}"),
    }
}

/// Paquette's coefficients, except that calls `bad` (counted from the
/// first) return NaN: a fault in one pass of the face coefficients.
#[derive(Clone)]
struct Faulty {
    inner: Paquette<Exact>,
    calls: Arc<AtomicUsize>,
    bad: std::ops::Range<usize>,
}

impl PairCoefficients for Faulty {
    fn fill(
        &self,
        rho: f64,
        t: f64,
        a: &[f64],
        charge: &[f64],
        nd: &[f64],
        kdiff: &mut [f64],
        zdiff: &mut [f64],
        zdiff1: &mut [f64],
        zdiff2: &mut [f64],
    ) {
        self.inner
            .fill(rho, t, a, charge, nd, kdiff, zdiff, zdiff1, zdiff2);
        if self
            .bad
            .contains(&self.calls.fetch_add(1, Ordering::SeqCst))
        {
            kdiff.fill(f64::NAN);
        }
    }

    fn fill_ion_pairs(
        &self,
        rho: f64,
        t: f64,
        a: &[f64],
        charge: &[f64],
        nd: &[f64],
        kdiff: &mut [f64],
        zdiff: &mut [f64],
        zdiff1: &mut [f64],
        zdiff2: &mut [f64],
    ) {
        self.inner.fill_ion_pairs(
            rho, t, a, charge, nd, kdiff, zdiff, zdiff1, zdiff2,
        );
    }
}

/// Guards what a non-finite midpoint coefficient really does: NaN pair
/// coefficients in the first sub-call's midpoint pass make every face's
/// Burgers system singular (the factorisation refuses a non-finite
/// pivot), so the step fails with the face kernel's error naming the
/// first face, and never reaches the defensive non-finite checks after
/// the kernel.
#[test]
fn a_non_finite_midpoint_coefficient_is_the_singular_face_error() {
    if captures("a non-finite midpoint coefficient").is_none() {
        return;
    }
    let c = cached("p1_mid-ms", 250);
    let col = Arc::new(first_cells(&c.col, 60));
    let x0 = c.x0[..60 * NC].to_vec();
    let pq = Paquette::<Exact>::new();
    // Calls of `fill` per pass of the face coefficients.
    let count = Faulty {
        inner: pq.clone(),
        calls: Arc::new(AtomicUsize::new(0)),
        bad: 0..0,
    };
    face_coefficients::<Exact, _>(&col, &x0, &ctl(), &count).expect("pass");
    let per_pass = count.calls.load(Ordering::SeqCst);
    assert!(per_pass > 0);
    // The second pass is the first sub-call's midpoint coefficients.
    let faulty = Faulty {
        inner: pq,
        calls: Arc::new(AtomicUsize::new(0)),
        bad: per_pass..2 * per_pass,
    };
    let sc = StepControls::default_controls();
    let mut x = x0.clone();
    match step::<Exact, _>(&col, &mut x, c.s.dt, &ctl(), &faulty, &sc) {
        Err(StepError::Face(FaceError(m))) => {
            assert!(m.starts_with("face 1: singular Burgers system"), "{m}");
        }
        other => panic!("expected the singular-face error: {other:?}"),
    }
    assert_eq!(faulty.calls.load(Ordering::SeqCst), 2 * per_pass);
}

/// Guards [`StepControls::first`] and [`StepControls::scale`]: a first
/// sub-call outside `(0, 1)` or not finite is the whole step, bit for
/// bit; a scale so large that every class's error floor exceeds any
/// change accepts the whole step in one sub-call; and the default scale
/// takes no more sub-calls than the change alone (scale 0) on a captured
/// main-sequence step.
#[test]
fn the_first_sub_call_and_the_error_floor_act_as_documented() {
    if captures("the controller's first sub-call and floor").is_none() {
        return;
    }
    let pq = Paquette::<Exact>::new();
    let c = cached("p1_mid-ms", 250);
    let run = |sc: StepControls| {
        let mut x = c.x0.clone();
        let st = step::<Exact, _>(&c.col, &mut x, c.s.dt, &ctl(), &pq, &sc)
            .expect("step");
        (x, st)
    };
    let sc = StepControls::default_controls();
    let (x1, s1) = run(sc);
    for first in [0.0, -1.0, 1.0, 2.5, f64::NAN, f64::INFINITY] {
        let (x, st) = run(StepControls { first, ..sc });
        assert_eq!(bits(&x), bits(&x1), "first {first}");
        assert_eq!((st.sub_calls, st.rejected), (s1.sub_calls, s1.rejected));
    }
    let (_, wide) = run(StepControls { scale: 1e30, ..sc });
    assert_eq!((wide.sub_calls, wide.rejected), (1, 0));
    let (_, plain) = run(StepControls { scale: 0.0, ..sc });
    println!(
        "m250: scale {} {} sub-calls ({} rejected), scale 0 {} ({})",
        sc.scale, s1.sub_calls, s1.rejected, plain.sub_calls, plain.rejected
    );
    assert!(
        s1.sub_calls + s1.rejected <= plain.sub_calls + plain.rejected,
        "the floor added sub-calls"
    );
}
