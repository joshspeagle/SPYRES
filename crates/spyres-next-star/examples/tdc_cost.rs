// SPDX-License-Identifier: GPL-3.0-or-later
//! Cost per face of the TDC kernels and the Henyey kernel (`#2225`, P4,
//! mark f).
//!
//! Rebuilds the faces of a captured window (as the face comparison test
//! does) and times, on one thread, the engine's TDC kernel, the frozen
//! engine's `set_tdc`, and the engine's Henyey mixing-length kernel, each
//! with plain numbers and with the structure partials the engine carries
//! (`NS = 12`). Prints the best of `passes` passes in ns per face, and the
//! TDC cost split by outcome (a root solve, or `radY`).
//!
//! Usage: `tdc_cost <capture_dir> [calls] [passes]`; run it pinned to one
//! core.

#[path = "../tests/support/tdc_capture.rs"]
mod tdc_capture;

use std::hint::black_box;
use std::time::Instant;

use spyres_autodiff::DualOrder1;
use spyres_next_num::{Exact, Real};
use spyres_next_star::dual::Dual;
use spyres_next_star::mlt::{mlt, FaceIn};
use spyres_next_star::tdc::tdc;
use spyres_turb::set_tdc;
use tdc_capture::{faces, Inputs};

const NS: usize = 12;
type V = Dual<Exact, 0>;
type D = Dual<Exact, NS>;

fn henyey_face<R: Real>(x: &Inputs) -> FaceIn<R> {
    let c = R::cst;
    FaceIn {
        t: c(x.t),
        rho: c(x.rho),
        p: c(x.p),
        kap: c(x.kap),
        cp: c(x.cp),
        grad_ad: c(x.grada),
        chi_rho: c(x.chi_rho),
        chi_t: c(x.chi_t),
        m: x.m,
        r: c(x.r),
        lum: c(x.l),
        gradr_factor: c(1.0),
        starspot: None,
        thermo: None,
        cgrav: spyres_next_star::consts::G,
    }
}

/// Best of `passes` timings of `f` over `xs`, in ns per face.
fn time(xs: &[Inputs], passes: usize, f: impl Fn(&Inputs) -> f64) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..passes {
        let t0 = Instant::now();
        let mut acc = 0.0;
        for x in xs {
            acc += f(black_box(x));
        }
        black_box(acc);
        #[allow(clippy::cast_precision_loss)]
        let ns = t0.elapsed().as_nanos() as f64 / xs.len() as f64;
        best = best.min(ns);
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .expect("usage: tdc_cost <capture_dir> [calls] [passes]");
    let calls: usize = args.get(2).map_or(20, |s| s.parse().expect("calls"));
    let passes: usize = args.get(3).map_or(5, |s| s.parse().expect("passes"));
    let all = faces(std::path::Path::new(dir));
    let step = (all.len() / calls).max(1);
    let xs: Vec<Inputs> = all.iter().step_by(step).flatten().copied().collect();
    let k = tdc_capture::CONTROLS;
    let (root, rad): (Vec<Inputs>, Vec<Inputs>) = xs.iter().partition(|x| {
        tdc(&k, &x.step, &x.ours::<V>()).is_ok_and(|o| o.root.is_some())
    });
    println!(
        "{} faces from {} calls ({} with a root solve, {} radY), best of {passes}",
        xs.len(),
        all.len().div_ceil(step),
        root.len(),
        rad.len()
    );
    let ours_v =
        |x: &Inputs| tdc(&k, &x.step, &x.ours::<V>()).map_or(0.0, |o| o.v_c.v);
    let ours_d =
        |x: &Inputs| tdc(&k, &x.step, &x.ours::<D>()).map_or(0.0, |o| o.v_c.v);
    let frozen_v = |x: &Inputs| {
        let (p, i) = x.frozen::<f64>();
        set_tdc(&p, &i).map_or(0.0, |o| o.output.conv_vel)
    };
    let frozen_d = |x: &Inputs| {
        let (p, i) = x.frozen::<DualOrder1<NS>>();
        set_tdc(&p, &i).map_or(0.0, |o| o.output.conv_vel.val)
    };
    let henyey_v = |x: &Inputs| mlt(&henyey_face::<V>(x), k.alpha).v_c.v;
    let henyey_d = |x: &Inputs| mlt(&henyey_face::<D>(x), k.alpha).v_c.v;
    println!(
        "{:28} {:>10} {:>10} {:>10}",
        "ns per face", "all", "root", "radY"
    );
    for (name, f) in [
        ("engine TDC, plain", &ours_v as &dyn Fn(&Inputs) -> f64),
        ("frozen set_tdc, plain", &frozen_v),
        ("engine Henyey, plain", &henyey_v),
        ("engine TDC, 12 partials", &ours_d),
        ("frozen set_tdc, 12 partials", &frozen_d),
        ("engine Henyey, 12 partials", &henyey_d),
    ] {
        println!(
            "{name:28} {:10.1} {:10.1} {:10.1}",
            time(&xs, passes, f),
            time(&root, passes, f),
            time(&rad, passes, f)
        );
    }
}
