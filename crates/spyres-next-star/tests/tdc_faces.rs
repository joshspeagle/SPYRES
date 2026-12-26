// SPDX-License-Identifier: GPL-3.0-or-later
//! The engine's TDC kernel against the frozen engine's (`spyres-turb`,
//! which reproduces MESA `26.4.1`'s TDC rows at 0 ULP) on every face of a
//! captured `1.3M_ms_high_Z` window and on a seeded sweep around those
//! faces (`#2225`, P4, marks d and e, registered before the first run).
//!
//! * d. The same branch on every input: both convective or both not, and
//!   the same sign of `Y`. A flip is reported with its distance to the
//!   switch.
//! * e. `Y` and `gradT` within `1.1 (1e-8 scale / |dQ/dY|) + 1e-12 |Y|`,
//!   the room MESA's stopping rule leaves (`tdc.f90:245`), `v_c` within
//!   that times `dv_c/dY` plus `1e-12 |v_c|`, and `D` within the `v_c`
//!   bound times `alpha Hp / 3`. Without a root (`Y = radY`) the bounds are
//!   `1e-12` of `max(|L / L0|, |gradL|)` for `Y` and `1e-12` relative for
//!   `v_c` and `D`.
//!
//! Each input's path through `get_TDC_solution` is counted; a path no
//! input reaches is reported.

#[path = "support/tdc_capture.rs"]
mod tdc_capture;

use std::collections::BTreeMap;

use spyres_next_num::{Exact, Real};
use spyres_next_star::dual::Dual;
use spyres_next_star::tdc::{
    compute_q, eval_af, eval_xis, safe_tanh, tdc, tdc_terms, TdcPath,
};
use spyres_turb::set_tdc;
use spyres_turb::tdc_support::{compute_q as frozen_q, TdcInfo};

/// The frozen engine's `tdc_info` from our terms, as plain numbers.
fn frozen_info(
    k: &spyres_next_star::tdc::TdcControls,
    dt: f64,
    t: &spyres_next_star::tdc::TdcTerms<V>,
) -> TdcInfo<f64> {
    TdcInfo {
        include_mlt_corr_to_tdc: k.include_mlt_corr,
        use_tdc_enthalpy_flux_limiter: k.use_flux_limiter,
        mixing_length_alpha: k.alpha,
        tdc_alpha_c: k.alpha_c,
        tdc_alpha_s: k.alpha_s,
        tdc_alpha_d: k.alpha_d,
        tdc_alpha_r: k.alpha_r,
        tdc_alpha_pt: k.alpha_pt,
        dt,
        a0: t.a0.v,
        c0: t.c0.v,
        l: t.l.v,
        l0: t.l0.v,
        gradl: t.gradl.v,
        grada: t.grada.v,
        t: t.t.v,
        rho: t.rho.v,
        dv: t.dv.v,
        cp: t.cp.v,
        kap: t.kap.v,
        hp: t.hp.v,
        gamma: t.corr.v / (1.0 - t.corr.v),
        eq_div_w: t.eq_div_w.v,
        h: t.h.v,
    }
}
use spyres_turb::MixingType;
use tdc_capture::{capture_dir, faces, perturb, perturb_wide, Inputs, Rng};

type V = Dual<Exact, 0>;

/// Draws per captured face in the sweep, on every tenth call.
const DRAWS: usize = 8;

#[derive(Default)]
struct Tally {
    n: usize,
    both_err: usize,
    worst: BTreeMap<&'static str, (f64, String)>,
    fails: Vec<String>,
    flips: Vec<String>,
    switch: Vec<String>,
    paths: BTreeMap<String, usize>,
}

impl Tally {
    fn check(
        &mut self,
        what: &'static str,
        at: &str,
        a: f64,
        b: f64,
        tol: f64,
    ) {
        let r = if a == b { 0.0 } else { (a - b).abs() / tol };
        let e = self.worst.entry(what).or_insert((0.0, String::new()));
        if !(r <= e.0) {
            *e = (r, at.to_owned());
        }
        if !(r <= 1.0) {
            self.fails.push(format!(
                "{what} {at}: ours {a:e}, frozen {b:e}, bound {tol:e}"
            ));
        }
    }

    fn compare(&mut self, at: &str, x: &Inputs) {
        self.n += 1;
        let k = x.k;
        let face = x.ours::<V>();
        let ours = tdc(&k, &x.step, &face);
        let (params, inp) = x.frozen::<f64>();
        let frozen = set_tdc(&params, &inp);
        let (o, f) = match (ours, frozen) {
            (Ok(o), Ok(f)) => (o, f.output),
            (Err(_), Err(_)) => {
                self.both_err += 1;
                return;
            }
            (o, f) => {
                self.fails.push(format!(
                    "{at}: ours {:?}, frozen {:?}",
                    o.map(|o| o.path),
                    f.map(|f| f.num_iters)
                ));
                return;
            }
        };
        *self.paths.entry(format!("{:?}", o.path)).or_default() += 1;
        let at = &format!("{at} [{:?}, Y {:e}]", o.path, o.y.v);
        let i = tdc_terms(&k, &x.step, &face);
        let (y, yf) = (o.y.v, f.y_face);
        let rad = (i.l.v - i.l0.v * i.gradl.v) / i.l0.v;
        let rad_scale = (i.l.v / i.l0.v).abs().max(x.grada.abs());
        let by = match o.root {
            Some(r) => {
                1.1 * 1e-8 * x.step.scale / r.dq_dy.abs() + 1e-12 * y.abs()
            }
            None => 1e-12 * rad_scale,
        };
        // Branch: convective or not and the sign of `Y`; a root against
        // `radY` shows as a value outside its bound with the two kernels
        // on different sides of `radY`.
        let frozen_conv = f.mixing_type == MixingType::ConvectiveMixing;
        let xis = eval_xis(&k, x.step.dt, &i, o.y);
        let cancel =
            af_cancel(x.step.dt, i.a0.v, [xis[0].v, xis[1].v, xis[2].v])
                + af_condition(
                    x.step.dt,
                    i.a0.v,
                    [xis[0].v, xis[1].v, xis[2].v],
                );
        // `v_c = sqrt(2/3) Af(Y)`: the room of `Y`, and `1e-12` of `Af`
        // times its cancellation and its condition in its inputs.
        let bv = o
            .root
            .map_or(0.0, |r| r.dvc_dy.abs() * (by - 1e-12 * y.abs()))
            + 1e-12 * o.v_c.v.abs() * cancel;
        let bd = bv * x.hp * k.alpha / 3.0 + 1e-12 * o.d_mix.v.abs();
        let checks = [
            ("Y", y, yf, by),
            ("gradT", o.grad_t.v, f.grad_t, by + 1e-12 * x.grada.abs()),
            ("v_c", o.v_c.v, f.conv_vel, bv),
            ("D", o.d_mix.v, f.d, bd),
        ];
        let outside = checks
            .iter()
            .any(|&(_, a, b, t)| !((a - b).abs() <= t.max(f64::MIN_POSITIVE)));
        let rad_side = |v: f64| (v - rad).abs() > 1e-12 * rad_scale;
        let class_differs = o.convective != frozen_conv
            || (y > 0.0) != (yf > 0.0)
            || (outside && rad_side(y) != rad_side(yf));
        if class_differs {
            // A choice made on `Af(Zlb) == 0` (MESA's `radY` after `Af = 0`
            // at the lowest `|Y|`) sits at the switch when one kernel has
            // exactly 0 and the other a value below `1e-12 A0`.
            let zlb = V::cst(-100.0).exp() * V::cst(-1.0);
            let (_, af_o) = compute_q(&k, x.step.dt, &i, zlb);
            let (_, af_f) = frozen_q(&frozen_info(&k, x.step.dt, &i), zlb.v);
            let a0 = i.a0.v;
            let msg = format!(
                "{at}: frozen Y {yf:e} conv {frozen_conv}, ours conv {}; Af(Zlb) ours {:e}, frozen {af_f:e}, A0 {a0:e}",
                o.convective, af_o.v
            );
            if af_o.v.min(af_f) == 0.0 && af_o.v.max(af_f) <= 1e-12 * a0 {
                self.switch.push(msg);
            } else {
                self.flips.push(msg);
            }
            return;
        }
        for (what, a, b, t) in checks {
            self.check(what, at, a, b, t.max(f64::MIN_POSITIVE));
        }
    }
}

/// `Af`'s relative condition in its inputs `A0, xi0, xi1, xi2`:
/// `sum |d ln Af / d ln x|`, from one dual evaluation.
fn af_condition(dt: f64, a0: f64, xi: [f64; 3]) -> f64 {
    type D4 = Dual<Exact, 4>;
    let seed = |v: f64, i: usize| {
        let mut d = [0.0; 4];
        d[i] = v;
        D4::new(v, d)
    };
    let af = eval_af(
        dt,
        seed(a0, 0),
        [seed(xi[0], 1), seed(xi[1], 2), seed(xi[2], 3)],
    );
    af.d.iter().map(|d| d.abs()).sum::<f64>()
        / af.v.abs().max(f64::MIN_POSITIVE)
}

/// How far `eval_Af`'s sums cancel at `(A0, xi)`: the sum of each
/// cancelling sum's terms over its value, added over the sums
/// (`tdc_support.f90:635-674`), at least 1. The trigonometric branch adds
/// the tangent's sensitivity to its phase, `|phi| (1 + tan^2) / |tan|`:
/// MESA's `tan(Jt4 + atan(y / J))` loses digits as the phase nears
/// `-pi/2`, where the engine's sine-cosine form does not (a sample of
/// such faces against 60-digit arithmetic: ours within `2.2e-16`, MESA's
/// form off by up to `1.4e-11`).
fn af_cancel(dt: f64, a0: f64, [xi0, xi1, xi2]: [f64; 3]) -> f64 {
    let ratio = |terms: &[f64], v: f64| {
        terms.iter().map(|t| t.abs()).sum::<f64>()
            / v.abs().max(f64::MIN_POSITIVE)
    };
    let j2 = xi1 * xi1 - 4.0 * xi0 * xi2;
    let sq = |x: f64| V::cst(x).sqrt().v;
    let c = if j2 > 0.0 {
        let j = sq(j2);
        let th = safe_tanh(V::cst(0.25 * dt * j)).v;
        let num = [th * 2.0 * xi0, th * a0 * xi1, a0 * j];
        let den = [th * xi1, th * 2.0 * a0 * xi2, -j];
        ratio(&num, num.iter().sum())
            + ratio(&den, den.iter().sum())
            + ratio(&[xi1 * xi1, 4.0 * xi0 * xi2], j2)
    } else if j2 < 0.0 {
        let j = sq(-j2);
        let yu = (xi1 + 2.0 * a0 * xi2) / j;
        // Test-side only: the cancellation estimate, not a compared value.
        let phi = 0.25 * dt * j + spyres_math::trig::atan(yu);
        let t = spyres_math::trig::tan(phi);
        ratio(&[-xi1, j * t], -xi1 + j * t)
            + (phi.abs() * (1.0 + t * t) / t.abs().max(f64::MIN_POSITIVE))
            + ratio(&[xi1 * xi1, 4.0 * xi0 * xi2], j2)
            + ratio(&[xi1, 2.0 * a0 * xi2], xi1 + 2.0 * a0 * xi2)
    } else {
        1.0
    };
    c.max(1.0)
}

#[test]
fn tdc_kernel_matches_the_frozen_engine_on_captured_faces_and_a_sweep() {
    let Some(dir) = capture_dir("the TDC face comparison") else {
        return;
    };
    let calls = faces(&dir);
    let mut cap = Tally::default();
    let mut sweep = Tally::default();
    let mut wide = Tally::default();
    let mut recon = Vec::new();
    let mut g = Rng(0x7DC0_2225);
    for (c, call) in calls.iter().enumerate() {
        for (k, x) in call.iter().enumerate() {
            let at = format!("call {c} face {}", k + 1);
            cap.compare(&at, x);
            let (params, inp) = x.frozen::<f64>();
            if let Ok(f) = set_tdc(&params, &inp) {
                recon.push(
                    (f.output.grad_t - x.captured_grad_t).abs()
                        / x.captured_grad_t.abs().max(1e-30),
                );
            }
            if c % 10 == 0 {
                for d in 0..DRAWS {
                    sweep.compare(
                        &format!("{at} draw {d}"),
                        &perturb(x, &mut g),
                    );
                    wide.compare(
                        &format!("{at} wide {d}"),
                        &perturb_wide(x, &mut g),
                    );
                }
            }
        }
    }
    recon.sort_by(f64::total_cmp);
    let q = |p: f64| recon[((recon.len() - 1) as f64 * p) as usize];
    eprintln!(
        "reconstruction (frozen kernel on rebuilt inputs vs captured gradT), relative: median {:e}, 90% {:e}, max {:e}",
        q(0.5),
        q(0.9),
        q(1.0)
    );
    for (name, t) in [
        ("captured faces", &cap),
        ("sweep", &sweep),
        ("wide sweep", &wide),
    ] {
        eprintln!(
            "{name}: {} inputs, {} where both kernels refuse",
            t.n, t.both_err
        );
        eprintln!("  paths {:?}", t.paths);
        for (k, (r, at)) in &t.worst {
            eprintln!("  worst {k:6} {r:9.2e} of its bound at {at}");
        }
        for f in t.flips.iter().take(10) {
            eprintln!("  flip {f}");
        }
        eprintln!("  flips: {}", t.flips.len());
        for f in &t.switch {
            eprintln!("  at the switch: {f}");
        }
    }
    let unreached: Vec<&str> = TdcPath::ALL
        .iter()
        .map(|p| format!("{p:?}"))
        .filter(|p| {
            [&cap, &sweep, &wide]
                .iter()
                .all(|t| !t.paths.contains_key(p))
        })
        .map(|p| Box::leak(p.into_boxed_str()) as &str)
        .collect();
    eprintln!("paths no input reaches: {unreached:?}");
    let fails: Vec<&String> = cap
        .fails
        .iter()
        .chain(&sweep.fails)
        .chain(&wide.fails)
        .collect();
    for f in fails.iter().take(20) {
        eprintln!("FAIL {f}");
    }
    assert!(fails.is_empty(), "{} values outside mark e", fails.len());
    assert!(
        [&cap, &sweep, &wide].iter().all(|t| t.flips.is_empty()),
        "branch flips (mark d)"
    );
}

/// `12M_pre_ms_to_core_collapse`'s `other_alpha_mlt`
/// (`run_star_extras.f90:63-93`, `inlist_common` `x_ctrl(21:23)`): alpha
/// `3.0` at face `k` where cell `k`'s hydrogen mass fraction is at least
/// `0.5`, else `1.5` (`#2225`).
fn alpha_12m(h1: f64) -> f64 {
    if h1 >= 0.5 {
        3.0
    } else {
        1.5
    }
}

/// The TDC kernel with the per-face alpha of `12M_pre_ms_to_core_collapse`
/// against the frozen engine's, on every face of a captured window of that
/// case (`SPYRES_ALPHA_CAPTURE`), under marks d and e as above (`#2225`,
/// `other_alpha_mlt`). The case's other TDC controls are MESA's defaults,
/// as in [`tdc_capture::CONTROLS`]. Not vacuous: both alphas occur on
/// faces where the kernel finds convection.
#[test]
fn tdc_kernel_with_the_per_face_alpha_of_12m_matches_the_frozen_engine() {
    let dir = match std::env::var("SPYRES_ALPHA_CAPTURE") {
        Ok(d) => std::path::PathBuf::from(d),
        Err(_) => {
            let skip = std::env::var("SPYRES_REQUIRE_ZERO_SKIPS")
                .is_ok_and(|v| v == "0");
            assert!(
                skip,
                "SPYRES_ALPHA_CAPTURE unset: set it to a captured \
                 12M_pre_ms_to_core_collapse window, or \
                 SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
            );
            println!("SKIPPED: SPYRES_ALPHA_CAPTURE unset");
            return;
        }
    };
    let calls = tdc_capture::faces_and_h1(&dir);
    assert!(!calls.is_empty(), "no captured call with zones");
    let mut t = Tally::default();
    let mut convective = [0usize; 2];
    for (c, (call, h1)) in calls.iter().enumerate() {
        for (j, x) in call.iter().enumerate() {
            // `call[j]` is face `j + 1`, the outer face of cell `j + 1`.
            let k = j + 1;
            let mut y = *x;
            y.k.alpha = alpha_12m(h1[k]);
            t.compare(&format!("call {c} face {k} alpha {}", y.k.alpha), &y);
            let face = y.ours::<V>();
            if let Ok(o) = tdc(&y.k, &y.step, &face) {
                if o.convective {
                    convective[usize::from(h1[k] >= 0.5)] += 1;
                }
            }
        }
    }
    eprintln!(
        "12M per-face alpha: {} inputs, {} where both refuse; convective \
         faces at alpha 1.5: {}, at 3.0: {}",
        t.n, t.both_err, convective[0], convective[1]
    );
    eprintln!("  paths {:?}", t.paths);
    for (k, (r, at)) in &t.worst {
        eprintln!("  worst {k:6} {r:9.2e} of its bound at {at}");
    }
    for f in t.fails.iter().take(20) {
        eprintln!("FAIL {f}");
    }
    for f in t.flips.iter().take(10) {
        eprintln!("  flip {f}");
    }
    assert!(
        convective[0] > 0 && convective[1] > 0,
        "both alphas on convective faces: {convective:?}"
    );
    assert!(
        t.fails.is_empty(),
        "{} values outside mark e",
        t.fails.len()
    );
    assert!(t.flips.is_empty(), "branch flips (mark d)");
}
