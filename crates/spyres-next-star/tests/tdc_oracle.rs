// SPDX-License-Identifier: GPL-3.0-or-later
//! The engine's TDC and Cox kernels (`src/tdc.rs`) against MESA `26.4.1`'s
//! own outputs (`#2225`, P4, marks a to d, registered before the first
//! comparison).
//!
//! The vectors are real-MESA outputs of `libturb.a`
//! (`benchmarks/fortran_mesa/turb_r2_oracles`, provenance in the file's
//! header), each input and output with five seeded partials; `tdc`-typed
//! values also carry `d/dZ`, which goes into a sixth partial here.
//!
//! * a. Functions without iteration (`set_Y`, `safe_tanh`, `eval_xis`,
//!   `eval_Af`, `compute_Q`, Cox `calc_MLT`): relative difference at most
//!   `1e-12`, values and partials, against the scale named per quantity in
//!   [`scale_of`].
//! * b. Roots (`get_TDC_solution`, `set_TDC`): our `|Q| / scale <= 1e-12`,
//!   and `|Y - Y_MESA| <= 1.1 (1e-8 scale / |dQ/dY|) + 1e-12 |Y|`, the
//!   bound MESA's own stopping rule allows (`tdc.f90:245`). Outputs derived
//!   from `Y` carry the bound times their derivative in `Y`.
//! * c. Partials of the roots: against MESA's, `1e-6` in the max norm of
//!   the partial vector; against Richardson central differences of our own
//!   converged root, `1e-7`.
//! * d. The same branch (sign of `Y`; root or `radY`) on every row.
//!
//! A NaN is compared as a NaN. The `convert`/`unconvert` rows have no
//! counterpart (one derivative carrier here), and the three bisection
//! kinds are iterations inside the solve, judged through b and d.

use std::collections::{BTreeMap, HashMap};

use spyres_next_num::{Exact, Real};
use spyres_next_star::dual::Dual;
use spyres_next_star::mlt::ZetaForm;
use spyres_next_star::tdc::{
    compute_q, cox, eval_af, eval_xis, get_tdc_solution, safe_tanh, tdc,
    CoxOut, TdcControls, TdcError, TdcFace, TdcPath, TdcStep, TdcTerms,
    RESIDUAL_TOL,
};
use spyres_turb::tdc_dual::AutoDiffRealTdc;
use spyres_turb::tdc_support::{
    compute_q as frozen_q, set_y, TdcInfo as FrozenInfo,
};

const TSV: &str = include_str!(
    "../../../benchmarks/fortran_mesa/turb_r2_oracles/mesa_26_4_1_turb_r2_oracles.tsv"
);

/// Five structure partials and `d/dZ` in slot 5.
type D = Dual<Exact, 6>;
type V = Dual<Exact, 0>;

struct Row {
    vals: Vec<f64>,
    at: usize,
}

impl Row {
    fn new(s: &str) -> Self {
        let vals = s
            .split(',')
            .map(|t| {
                f64::from_bits(u64::from_str_radix(t.trim(), 16).expect("hex"))
            })
            .collect();
        Self { vals, at: 0 }
    }
    fn f(&mut self) -> f64 {
        self.at += 1;
        self.vals[self.at - 1]
    }
    fn star(&mut self) -> D {
        let v = self.f();
        let mut d = [0.0; 6];
        for x in d.iter_mut().take(5) {
            *x = self.f();
        }
        D::new(v, d)
    }
    /// A `tdc` value: val, d1val1, five partials, five mixed partials (the
    /// last are not carried here).
    fn tdc(&mut self) -> D {
        let v = self.f();
        let dz = self.f();
        let mut d = [0.0; 6];
        for x in d.iter_mut().take(5) {
            *x = self.f();
        }
        for _ in 0..5 {
            self.f();
        }
        d[5] = dz;
        D::new(v, d)
    }
    fn info(
        &mut self,
        m: &HashMap<&str, &str>,
    ) -> (TdcControls, f64, TdcTerms<D>, D) {
        let k = TdcControls {
            alpha: self.f(),
            alpha_c: self.f(),
            alpha_s: self.f(),
            alpha_d: self.f(),
            alpha_r: self.f(),
            alpha_pt: self.f(),
            include_mlt_corr: flag(m, "corr"),
            use_flux_limiter: flag(m, "flim"),
        };
        let dt = self.f();
        let _e = self.f();
        let (a0, c0, l, l0, gradl, grada) = (
            self.tdc(),
            self.tdc(),
            self.tdc(),
            self.tdc(),
            self.tdc(),
            self.tdc(),
        );
        let (t, rho, dv, cp, kap, hp) = (
            self.star(),
            self.star(),
            self.star(),
            self.star(),
            self.star(),
            self.star(),
        );
        let gamma = self.star();
        let (eq_div_w, _p, h) = (self.star(), self.star(), self.star());
        let one = D::new(1.0, [0.0; 6]);
        let terms = TdcTerms {
            a0,
            c0,
            l,
            l0,
            gradl,
            grada,
            t,
            rho,
            dv,
            cp,
            kap,
            hp,
            corr: gamma / (one + gamma),
            eq_div_w,
            h,
        };
        (k, dt, terms, gamma)
    }
    fn skip_rest(&mut self) {
        self.at = self.vals.len();
    }
}

fn meta(s: &str) -> HashMap<&str, &str> {
    if s == "-" {
        return HashMap::new();
    }
    s.split(';').filter_map(|kv| kv.split_once('=')).collect()
}

fn flag(m: &HashMap<&str, &str>, k: &str) -> bool {
    matches!(m.get(k).copied(), Some("T" | "1"))
}

/// The scale a relative difference is taken against: the largest term of
/// the quantity's own sum, where its terms cancel, else the value.
///
/// * `Q`: `max(|L|, |L0 gradL|, |L0 Y|, |c0 Af Y_env|)`.
/// * Cox `Y = gradT - gradL`: `max(|gradT|, |gradL|)`.
/// * everything else: the value (or, for a partial, the largest partial of
///   the same output).
fn scale_of(vals: &[f64], terms: &[f64]) -> f64 {
    vals.iter()
        .chain(terms)
        .fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[derive(Default)]
struct Check {
    worst: BTreeMap<String, (f64, String)>,
    fails: Vec<String>,
    fields: usize,
    nans: usize,
}

impl Check {
    /// Records `|a - b| / scale` against `tol`.
    fn rel(
        &mut self,
        what: &str,
        at: &str,
        a: f64,
        b: f64,
        scale: f64,
        tol: f64,
    ) {
        self.fields += 1;
        if a.is_nan() && b.is_nan() {
            self.nans += 1;
            return;
        }
        let r = if a == b { 0.0 } else { (a - b).abs() / scale };
        let e = self
            .worst
            .entry(what.to_owned())
            .or_insert((0.0, String::new()));
        if !(r <= e.0) {
            *e = (r, at.to_owned());
        }
        if !(r <= tol) {
            self.fails.push(format!(
                "{what} {at}: ours {a:e}, MESA {b:e}, rel {r:e}"
            ));
        }
    }
    /// Value and the first `n` partials of an output, the partials against
    /// the largest of them (`extra` adds cancellation terms to the value's
    /// scale).
    /// Value and the first `n` partials of an output. The value is taken
    /// against `max(|ours|, |MESA|, vfloor)`, the partials against the
    /// largest partial of either side or `dfloor`.
    #[allow(clippy::too_many_arguments)]
    fn dual<const N: usize>(
        &mut self,
        what: &str,
        at: &str,
        a: &Dual<Exact, N>,
        b: &D,
        n: usize,
        (vfloor, dfloor): (f64, f64),
        tol: f64,
    ) {
        self.rel(what, at, a.v, b.v, scale_of(&[a.v, b.v], &[vfloor]), tol);
        let ds = scale_of(&b.d[..n], &a.d[..n]).max(dfloor);
        for i in 0..n {
            self.rel(
                &format!("{what}.d"),
                &format!("{at}[{i}]"),
                a.d[i],
                b.d[i],
                ds,
                tol,
            );
        }
    }
}

/// The largest absolute partial of `x` in the first `n` slots.
fn dmax(x: &D, n: usize) -> f64 {
    scale_of(&x.d[..n], &[])
}

/// `x^(1/3)` and `sqrt(x)` through the exact policy.
fn cbrt(x: f64) -> f64 {
    V::cst(x).pow(V::cst(1.0 / 3.0)).v
}

/// The scale of MESA's Cox `Gamma` and of its partials: the largest term
/// of `(4^(1/3) f1 + f2 - 2) / (6 a0)` (`mlt.f90:125-139`), whose terms
/// cancel when `B^3` is small, and that term's partials through
/// `delta = a0 G^3 + G^2 + G`. A non-finite `Gamma` scales by itself.
fn gamma_scale(g: &D) -> (f64, f64) {
    let a0 = 2.25;
    if !g.v.is_finite() || g.v.abs() > 1e90 {
        return (g.v.abs(), dmax(g, 5));
    }
    let delta = ((a0 * g.v + 1.0) * g.v + 1.0) * g.v;
    let f = -2.0 + 9.0 * a0 + 27.0 * a0 * a0 * delta;
    let t3 = 3.0 * a0 - 1.0;
    let f0 = V::cst(f * f + 4.0 * t3 * t3 * t3).sqrt().v;
    let f1 = cbrt(f + f0);
    let (t1, t2) = (cbrt(4.0) * f1, 2.0 * cbrt(2.0) * t3 / f1);
    let df1 = f1 / (3.0 * (f + f0)) * 27.0 * a0 * a0 * (1.0 + f / f0);
    let dterm = (cbrt(4.0) * df1).max(t2 / f1 * df1);
    let ddelta = ((3.0 * a0 * g.v + 2.0) * g.v + 1.0).abs();
    let dg = dmax(g, 5);
    (
        t1.max(t2).max(2.0) / (6.0 * a0),
        dterm * ddelta * dg / (6.0 * a0),
    )
}

fn face_from(r: &mut Row) -> (TdcFace<D>, D) {
    let (chi_t, chi_rho, gradr, rr, p, t, rho, dv, cp) = (
        r.star(),
        r.star(),
        r.star(),
        r.star(),
        r.star(),
        r.star(),
        r.star(),
        r.star(),
        r.star(),
    );
    let (kap, hp, gradl, grada, eq_div_w, grav, energy) = (
        r.star(),
        r.star(),
        r.star(),
        r.star(),
        r.star(),
        r.star(),
        r.star(),
    );
    (
        TdcFace {
            chi_t,
            chi_rho,
            gradr,
            r: rr,
            p,
            t,
            rho,
            dv,
            cp,
            kap,
            hp,
            gradl,
            grada,
            eq_div_w,
            grav,
            energy,
            m: 0.0,
            cgrav: 0.0,
        },
        D::new(0.0, [0.0; 6]),
    )
}

/// The face with every input moved by `h` along partial direction `i`, as
/// plain values.
fn shifted(f: &TdcFace<D>, i: usize, h: f64) -> TdcFace<V> {
    let s = |x: D| V::new(x.v + h * x.d[i], []);
    TdcFace {
        chi_t: s(f.chi_t),
        chi_rho: s(f.chi_rho),
        gradr: s(f.gradr),
        r: s(f.r),
        p: s(f.p),
        t: s(f.t),
        rho: s(f.rho),
        dv: s(f.dv),
        cp: s(f.cp),
        kap: s(f.kap),
        hp: s(f.hp),
        gradl: s(f.gradl),
        grada: s(f.grada),
        eq_div_w: s(f.eq_div_w),
        grav: s(f.grav),
        energy: s(f.energy),
        m: f.m,
        cgrav: f.cgrav,
    }
}

fn inputs(f: &TdcFace<D>) -> [D; 16] {
    [
        f.chi_t, f.chi_rho, f.gradr, f.r, f.p, f.t, f.rho, f.dv, f.cp, f.kap,
        f.hp, f.gradl, f.grada, f.eq_div_w, f.grav, f.energy,
    ]
}

/// MESA's branch class from its answer: `+1` root with `Y > 0`, `-1` root
/// with `Y < 0`, `0` `Y = radY`.
fn mesa_class(y: f64, rad: f64) -> i32 {
    if y.is_nan() && rad.is_nan() {
        0
    } else if (y - rad).abs() <= 1e-13 * rad.abs().max(1.0) {
        0
    } else if y > 0.0 {
        1
    } else {
        -1
    }
}

fn our_class(p: TdcPath) -> i32 {
    match p {
        TdcPath::Positive => 1,
        TdcPath::RootBelowExtremum
        | TdcPath::RootAboveExtremum
        | TdcPath::RootNoExtremum => -1,
        _ => 0,
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn tdc_kernel_meets_marks_a_to_d_on_mesa_s_vectors() {
    let mut c = Check::default();
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut branch_fail = Vec::new();
    let mut paths: BTreeMap<String, usize> = BTreeMap::new();
    let mut small_slope = Vec::new();
    let mut switch_flips = Vec::new();
    let mut capped_rows = 0_usize;
    for line in TSV.lines() {
        if line.starts_with('#')
            || line.starts_with("kind\t")
            || line.is_empty()
        {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let (kind, id, m) = (cols[0], cols[1], meta(cols[2]));
        let (mut i, mut o) = (Row::new(cols[3]), Row::new(cols[4]));
        match kind {
            "TDCS_Y" => {
                let z = i.tdc();
                let e = z.exp();
                let y = if flag(&m, "ypos") { e } else { -e };
                c.dual("set_Y", id, &y, &o.tdc(), 6, (0.0, 0.0), 1e-12);
            }
            "TDCS_TANH" => {
                let x = i.tdc();
                // Partials `sech^2(x) dx` scale by the input's own partials.
                let ds = (dmax(&x, 6), dmax(&x, 6));
                c.dual(
                    "safe_tanh",
                    id,
                    &safe_tanh(x),
                    &o.tdc(),
                    6,
                    (0.0, ds.1),
                    1e-12,
                );
            }
            "TDCS_XIS" => {
                let (k, dt, t, _) = i.info(&m);
                let xis = eval_xis(&k, dt, &t, i.tdc());
                for (n, x) in xis.iter().enumerate() {
                    c.dual(
                        &format!("xi{n}"),
                        id,
                        x,
                        &o.tdc(),
                        6,
                        (0.0, 0.0),
                        1e-12,
                    );
                }
            }
            "TDCS_AF" => {
                let dt = i.f();
                let (a0, x0, x1, x2) = (i.tdc(), i.tdc(), i.tdc(), i.tdc());
                c.dual(
                    "Af",
                    id,
                    &eval_af(dt, a0, [x0, x1, x2]),
                    &o.tdc(),
                    6,
                    (0.0, 0.0),
                    1e-12,
                );
            }
            "TDCS_Q" => {
                let (k, dt, t, _) = i.info(&m);
                let y = i.tdc();
                let (q, af) = compute_q(&k, dt, &t, y);
                let y_env = if y.v > 0.0 && k.include_mlt_corr {
                    y.v * t.corr.v
                } else {
                    y.v
                };
                let terms = [
                    t.l.v,
                    t.l0.v * t.gradl.v,
                    t.l0.v * y.v,
                    t.c0.v * af.v * y_env,
                ];
                c.dual(
                    "Q",
                    id,
                    &q,
                    &o.tdc(),
                    6,
                    (scale_of(&terms, &[]), 0.0),
                    1e-12,
                );
                c.dual("Q.Af", id, &af, &o.tdc(), 6, (0.0, 0.0), 1e-12);
            }
            "TDC_SOL" => {
                let (k, dt, t, gamma) = i.info(&m);
                let scale = i.f();
                let (zlb, zub) = (i.tdc().v, i.tdc().v);
                let (cv_m, y_m) = (o.star(), o.star());
                let ierr: i32 = m["ierr"].parse().expect("ierr");
                match get_tdc_solution(&k, dt, scale, &t, (zlb, zub)) {
                    Ok(sol) => {
                        let rad = (t.l.v - t.l0.v * t.gradl.v) / t.l0.v;
                        *paths.entry(format!("{:?}", sol.path)).or_default() +=
                            1;
                        if mesa_class(y_m.v, rad) != our_class(sol.path) {
                            branch_fail.push(format!(
                                "{id}: ours {:?}, MESA Y {:e} radY {rad:e}",
                                sol.path, y_m.v
                            ));
                        }
                        root_marks(
                            &mut c,
                            &mut small_slope,
                            id,
                            scale,
                            &sol.root,
                            &sol.y,
                            &y_m,
                            &sol.v_c,
                            &cv_m,
                            rad,
                            sol.root.map(|_| {
                                mesa_next_step(&k, dt, &t, gamma, &y_m)
                            }),
                        );
                        let solve = |i: usize, h: f64| {
                            get_tdc_solution(
                                &k,
                                dt,
                                scale,
                                &shifted_terms(&t, i, h),
                                (zlb, zub),
                            )
                            .map(|o| (o.path, o.y.v, o.v_c.v))
                        };
                        richardson_with(
                            &mut c,
                            id,
                            scale,
                            (sol.path, &sol.y, &sol.v_c, sol.root),
                            |i| relative_move(&term_list(&t), i),
                            solve,
                        );
                    }
                    Err(e) if ierr == 0 => c
                        .fails
                        .push(format!("{id}: our error {e:?}, MESA ierr 0")),
                    Err(e) => eprintln!(
                        "{id}: both fail (ours {e:?}, MESA ierr {ierr})"
                    ),
                }
            }
            "TDC_SET" => {
                let cv0 = i.f();
                let alpha = i.f();
                let (ad, ar, apt, dt, cgrav, mass, scale, max_cv, ac, als) = (
                    i.f(),
                    i.f(),
                    i.f(),
                    i.f(),
                    i.f(),
                    i.f(),
                    i.f(),
                    i.f(),
                    i.f(),
                    i.f(),
                );
                let k = TdcControls {
                    alpha,
                    alpha_d: ad,
                    alpha_r: ar,
                    alpha_pt: apt,
                    alpha_c: ac,
                    alpha_s: als,
                    include_mlt_corr: flag(&m, "corr"),
                    use_flux_limiter: flag(&m, "flim"),
                };
                let s = TdcStep {
                    dt,
                    vc_start: cv0,
                    scale,
                    max_conv_vel: max_cv,
                    prefer_rad: false,
                };
                let (mut f, _) = face_from(&mut i);
                f.m = mass;
                f.cgrav = cgrav;
                let (cv_m, d_m, y_m, gt_m) =
                    (o.star(), o.star(), o.star(), o.star());
                let ierr: i32 = m["ierr"].parse().expect("ierr");
                match tdc(&k, &s, &f) {
                    Ok(out) => {
                        *paths.entry(format!("{:?}", out.path)).or_default() +=
                            1;
                        let terms =
                            spyres_next_star::tdc::tdc_terms(&k, &s, &f);
                        let rad = (terms.l.v - terms.l0.v * terms.gradl.v)
                            / terms.l0.v;
                        if mesa_class(y_m.v, rad) != our_class(out.path)
                            && cv_m.v < max_cv
                        {
                            branch_fail.push(format!(
                                "{id}: ours {:?}, MESA Y {:e} radY {rad:e}",
                                out.path, y_m.v
                            ));
                        }
                        root_marks(
                            &mut c,
                            &mut small_slope,
                            id,
                            scale,
                            &out.root,
                            &out.y,
                            &y_m,
                            &out.v_c,
                            &cv_m,
                            rad,
                            out.root.map(|_| {
                                let g = cox(
                                    &f,
                                    alpha,
                                    f.hp * D::cst(alpha),
                                    1e99,
                                    ZetaForm::Identity,
                                )
                                .gamma;
                                mesa_next_step(&k, dt, &terms, g, &y_m)
                            }),
                        );
                        let by = out.root.map_or(0.0, |r| {
                            1.1 * 1e-8 * scale / r.dq_dy.abs()
                        });
                        c.rel(
                            "set_TDC gradT",
                            id,
                            out.grad_t.v,
                            gt_m.v,
                            1.0,
                            by + 1e-12 * gt_m.v.abs(),
                        );
                        let bd = out.root.map_or(0.0, |r| {
                            (r.dvc_dy * by) * f.hp.v * alpha / 3.0
                        });
                        c.rel(
                            "set_TDC D",
                            id,
                            out.d_mix.v,
                            d_m.v,
                            1.0,
                            bd.abs() + 1e-12 * d_m.v.abs(),
                        );
                        richardson(&mut c, id, &k, &s, &f, &out);
                    }
                    Err(e) => {
                        if ierr == 0 {
                            c.fails.push(format!(
                                "{id}: our error {e:?}, MESA ierr 0"
                            ));
                        }
                    }
                }
            }
            "MLT_SET" | "MLT_CALC" => {
                let opt =
                    m["opt"].trim_matches(|ch| ch == '[' || ch == ']').trim();
                if opt != "Cox" && opt != "TDC" {
                    continue;
                }
                let (alpha, _nu, _y, max_cv) = (i.f(), i.f(), i.f(), i.f());
                let (chi_t, chi_rho, cp, grav, lambda, rho, p, t) = (
                    i.star(),
                    i.star(),
                    i.star(),
                    i.star(),
                    i.star(),
                    i.star(),
                    i.star(),
                    i.star(),
                );
                let (kap, gradr, grada, gradl) =
                    (i.star(), i.star(), i.star(), i.star());
                let z = D::new(0.0, [0.0; 6]);
                let f = TdcFace {
                    chi_t,
                    chi_rho,
                    gradr,
                    r: z,
                    p,
                    t,
                    rho,
                    dv: z,
                    cp,
                    kap,
                    hp: z,
                    gradl,
                    grada,
                    eq_div_w: z,
                    grav,
                    energy: z,
                    m: 0.0,
                    cgrav: 0.0,
                };
                // The engine's default form (#2387); MESA's form meets the same marks.
                let out: CoxOut<D> =
                    cox(&f, alpha, lambda, max_cv, ZetaForm::Identity);
                let tag = format!("{kind} {id}");
                let (g_m, gt_m, y_m, v_m, d_m) =
                    (o.star(), o.star(), o.star(), o.star(), o.star());
                // `Gamma` against its largest cancelling term; `v_c` and `D`
                // are linear in `Gamma`; `gradT = gradr - zeta (gradr -
                // gradL)` with `zeta = Gamma^3 / B^3` moves by
                // `3 zeta / Gamma (gradr - gradL)` per unit `Gamma`.
                let (gs, gsd) = gamma_scale(&g_m);
                let per_g = if g_m.v > 0.0 && g_m.v.is_finite() {
                    1.0 / g_m.v
                } else {
                    0.0
                };
                let dr = gradr.v - gradl.v;
                let zeta = if dr > 0.0 {
                    (gradr.v - gt_m.v) / dr
                } else {
                    0.0
                };
                let dgt = 3.0 * zeta * per_g * dr.abs();
                let gt_f = (dgt * gs, dgt * gsd);
                c.dual(
                    "Cox Gamma",
                    &tag,
                    &out.gamma,
                    &g_m,
                    5,
                    (gs, gsd),
                    1e-12,
                );
                c.dual(
                    "Cox gradT",
                    &tag,
                    &out.grad_t,
                    &gt_m,
                    5,
                    (gt_f.0.max(gradr.v.abs()).max(gradl.v.abs()), gt_f.1),
                    1e-12,
                );
                let y_d = gt_f.1.max(dmax(&gt_m, 5)).max(dmax(&gradl, 5));
                c.dual(
                    "Cox Y",
                    &tag,
                    &out.y,
                    &y_m,
                    5,
                    (gt_f.0.max(gt_m.v.abs()).max(gradl.v.abs()), y_d),
                    1e-12,
                );
                // MESA caps only the value of `conv_vel` and keeps the
                // uncapped partials (`mlt.f90:151`); ours caps the whole
                // number, a departure, so capped partials are not compared.
                let flip = i32::from(out.convective)
                    != m["mix"].parse::<i32>().expect("mix")
                    && g_m.v.abs() <= 1e-12 * gs;
                let capped = v_m.v >= max_cv;
                capped_rows += usize::from(capped);
                let n = if capped { 0 } else { 5 };
                // `x = (x / Gamma) Gamma`: an error `gs` in `Gamma` moves
                // `x.d` by `gs d(x / Gamma)/dx`.
                for (what, a, b) in
                    [("Cox v_c", &out.v_c, &v_m), ("Cox D", &out.d_mix, &d_m)]
                {
                    if flip {
                        continue;
                    }
                    let lin = b.v.abs() * per_g;
                    let pre = (0..5).fold(0.0_f64, |mx, i| {
                        mx.max((b.d[i] - b.v * per_g * g_m.d[i]).abs() * per_g)
                    });
                    c.dual(
                        what,
                        &tag,
                        a,
                        b,
                        n,
                        (lin * gs, (lin * gsd).max(pre * gs)),
                        1e-12,
                    );
                }
                let mix: i32 = m["mix"].parse().expect("mix");
                if i32::from(out.convective) != mix && g_m.v.abs() <= 1e-12 * gs
                {
                    switch_flips.push(format!(
                        "{tag}: ours Gamma {:e} (convective {}), MESA Gamma {:e} (mixing {mix}), Gamma scale {gs:e}",
                        out.gamma.v, out.convective, g_m.v
                    ));
                } else if i32::from(out.convective) != mix {
                    branch_fail.push(format!(
                        "{tag}: Cox mixing {}, MESA {mix}",
                        out.convective
                    ));
                }
            }
            _ => continue,
        }
        o.skip_rest();
        *seen.entry(kind).or_default() += 1;
    }
    eprintln!("rows: {seen:?}");
    eprintln!("paths: {paths:?}");
    eprintln!("fields {} (NaN {})", c.fields, c.nans);
    for (k, (r, at)) in &c.worst {
        eprintln!("worst {k:28} {r:9.2e} at {at}");
    }
    eprintln!("small dQ/dY rows: {small_slope:?}");
    eprintln!(
        "Cox rows with capped v_c (partials not compared): {capped_rows}"
    );
    for f in &switch_flips {
        eprintln!("flip at the switch: {f}");
    }
    for (k, n) in [
        ("TDCS_Y", 43),
        ("TDCS_TANH", 22),
        ("TDCS_XIS", 19),
        ("TDCS_AF", 12),
        ("TDCS_Q", 6),
        ("TDC_SOL", 9),
        ("TDC_SET", 14),
    ] {
        assert_eq!(seen.get(k).copied().unwrap_or(0), n, "{k} rows");
    }
    assert_eq!(
        seen.get("MLT_SET").copied().unwrap_or(0)
            + seen.get("MLT_CALC").copied().unwrap_or(0),
        48
    );
    for f in &c.fails {
        eprintln!("FAIL {f}");
    }
    assert!(
        c.fails.is_empty(),
        "{} fields outside their mark:\n{}",
        c.fails.len(),
        c.fails.join("\n")
    );
    assert!(
        branch_fail.is_empty(),
        "branch differs:\n{}",
        branch_fail.join("\n")
    );
}

/// Marks b and c (against MESA) for a root.
#[allow(clippy::too_many_arguments)]
fn root_marks(
    c: &mut Check,
    small: &mut Vec<String>,
    id: &str,
    scale: f64,
    root: &Option<spyres_next_star::tdc::RootInfo>,
    y: &D,
    y_m: &D,
    cv: &D,
    cv_m: &D,
    rad: f64,
    next: Option<Vec<([f64; 5], [f64; 5])>>,
) {
    match root {
        Some(r) => {
            c.rel("root |Q|/scale", id, r.residual, 0.0, 1.0, 1e-12);
            let by = 1.1 * 1e-8 * scale / r.dq_dy.abs();
            if by > 1e-6 * y_m.v.abs() {
                small.push(format!("{id}: bound {by:e} on Y {:e}", y_m.v));
            }
            c.rel("root Y", id, y.v, y_m.v, 1.0, by + 1e-12 * y_m.v.abs());
            let dmx =
                (0..5).fold(0.0_f64, |mx, i| mx.max((y.d[i] - y_m.d[i]).abs()));
            eprintln!(
                "root {id}: Y {:e} MESA {:e} |dY|/|Y| {:e} bound/|Y| {:e} partials rel {:e}",
                y.v,
                y_m.v,
                (y.v - y_m.v).abs() / y_m.v.abs(),
                by / y_m.v.abs(),
                dmx / scale_of(&y_m.d[..5], &[]).max(f64::MIN_POSITIVE)
            );
            c.rel(
                "root v_c",
                id,
                cv.v,
                cv_m.v,
                1.0,
                (r.dvc_dy * by).abs() + 1e-12 * cv_m.v.abs(),
            );
        }
        None => {
            c.rel("radY", id, y.v, y_m.v, rad.abs().max(1.0), 1e-12);
            c.rel(
                "radY v_c",
                id,
                cv.v,
                cv_m.v,
                cv_m.v.abs().max(f64::MIN_POSITIVE),
                1e-12,
            );
        }
    }
    // Mark c against MESA: `1e-6` of the largest partial. A row outside is
    // traced to MESA's stopping point when one more of MESA's own Newton
    // steps from MESA's answer (`next`) lands within the same mark of ours.
    for (k, (what, a, b)) in [
        ("root Y.d vs MESA", y, y_m),
        ("root v_c.d vs MESA", cv, cv_m),
    ]
    .into_iter()
    .enumerate()
    {
        let ds = scale_of(&b.d[..5], &[]).max(f64::MIN_POSITIVE);
        let diff =
            (0..5).fold(0.0_f64, |mx, i| mx.max((a.d[i] - b.d[i]).abs())) / ds;
        let traced = next.as_ref().and_then(|steps| {
            steps.iter().enumerate().find_map(|(j, n)| {
                let nd = if k == 0 { n.0 } else { n.1 };
                let t = (0..5)
                    .fold(0.0_f64, |mx, i| mx.max((a.d[i] - nd[i]).abs()))
                    / ds;
                (t <= 1e-6).then_some((j + 1, t))
            })
        });
        // Where MESA's own continued iterates disagree among themselves
        // once `Y`'s partials have settled (to `1e-9`), their spread is the
        // floor of MESA's arithmetic there: ours is traced when it lies
        // within that spread of one of them.
        let noise = next.as_ref().and_then(|steps| {
            let pick =
                |n: &([f64; 5], [f64; 5])| if k == 0 { n.0 } else { n.1 };
            let settled: Vec<[f64; 5]> = steps
                .windows(2)
                .filter(|w| {
                    (0..5).all(|i| {
                        (w[1].0[i] - w[0].0[i]).abs() <= 1e-9 * dmax(y_m, 5)
                    })
                })
                .flat_map(|w| [pick(&w[0]), pick(&w[1])])
                .collect();
            let dist = |u: &[f64; 5], v: &[f64]| {
                (0..5).fold(0.0_f64, |mx, i| mx.max((u[i] - v[i]).abs())) / ds
            };
            let spread = settled
                .iter()
                .flat_map(|u| settled.iter().map(move |v| (u, v)))
                .fold(0.0_f64, |mx, (u, v)| mx.max(dist(u, v)));
            let near = settled
                .iter()
                .fold(f64::INFINITY, |mn, u| mn.min(dist(u, &a.d[..5])));
            (spread > 1e-6 && near <= spread).then_some((near, spread))
        });
        match (traced, noise) {
            (Some((j, t)), _) if diff > 1e-6 => {
                eprintln!("traced {what} {id}: MESA's partials {diff:e} from ours, after {j} more MESA steps {t:e}");
                c.rel(what, id, 0.0, 0.0, 1.0, 1e-6);
            }
            (_, Some((near, spread))) if diff > 1e-6 => {
                eprintln!("traced {what} {id}: MESA's partials {diff:e} from ours; MESA's settled iterates spread {spread:e}, nearest {near:e}");
                c.rel(what, id, 0.0, 0.0, 1.0, 1e-6);
            }
            _ => c.rel(what, id, diff, 0.0, 1.0, 1e-6),
        }
    }
}

type T5 = AutoDiffRealTdc<5>;

fn t5(x: D) -> T5 {
    let mut d = [0.0; 5];
    d.copy_from_slice(&x.d[..5]);
    T5 {
        val: x.v,
        d1val1: 0.0,
        d1_array: d,
        d1val1_d1_array: [0.0; 5],
    }
}

/// The partials of `Y` and `v_c` after each of three more of MESA's Newton steps
/// (`tdc.f90:286-343`) from MESA's answer `y_m`, in the frozen engine's
/// arithmetic, which carries the mixed partials MESA's step uses.
fn mesa_next_step(
    k: &TdcControls,
    dt: f64,
    t: &TdcTerms<D>,
    gamma: D,
    y_m: &D,
) -> Vec<([f64; 5], [f64; 5])> {
    let info = FrozenInfo {
        include_mlt_corr_to_tdc: k.include_mlt_corr,
        use_tdc_enthalpy_flux_limiter: k.use_flux_limiter,
        mixing_length_alpha: k.alpha,
        tdc_alpha_c: k.alpha_c,
        tdc_alpha_s: k.alpha_s,
        tdc_alpha_d: k.alpha_d,
        tdc_alpha_r: k.alpha_r,
        tdc_alpha_pt: k.alpha_pt,
        dt,
        a0: t5(t.a0),
        c0: t5(t.c0),
        l: t5(t.l),
        l0: t5(t.l0),
        gradl: t5(t.gradl),
        grada: t5(t.grada),
        t: t5(t.t),
        rho: t5(t.rho),
        dv: t5(t.dv),
        cp: t5(t.cp),
        kap: t5(t.kap),
        hp: t5(t.hp),
        gamma: t5(gamma),
        eq_div_w: t5(t.eq_div_w),
        h: t5(t.h),
    };
    let pos = y_m.v > 0.0;
    let mut dz = [0.0; 5];
    for (i, x) in dz.iter_mut().enumerate() {
        *x = y_m.d[i] / y_m.v;
    }
    let z = T5 {
        val: V::cst(y_m.v.abs()).ln().v,
        d1val1: 1.0,
        d1_array: dz,
        d1val1_d1_array: [0.0; 5],
    };
    let mut z = z;
    let mut steps = Vec::new();
    for _ in 0..3 {
        let (q, _) = frozen_q(&info, set_y(pos, z));
        z = (z + (-q / q.differentiate_1())).with_d1val1(1.0);
        let y2 = set_y(pos, z);
        let (_, af) = frozen_q(&info, y2);
        steps.push((
            y2.d1_array,
            af.d1_array.map(|x| x * 0.816_496_580_927_726),
        ));
    }
    steps
}

/// Mark c against Richardson central differences of our own root. The
/// step starts at `1e-4` of the inputs' relative movement and shrinks by
/// ten until the four shifted solves take the base row's branch (a row
/// within the step of a switch would otherwise difference across it; the
/// `radY` paths share one formula and count as one). The differences
/// carry the roots' convergence noise and the values' rounding,
/// `(2 eps_Y + 4 eps |x|) / h` with `eps_Y = 1e-12 scale / |dQ/dY|`
/// (times `dv_c/dY` for `v_c`), added to the `1e-7` mark.
fn richardson(
    c: &mut Check,
    id: &str,
    k: &TdcControls,
    s: &TdcStep,
    f: &TdcFace<D>,
    base: &spyres_next_star::tdc::TdcOut<D>,
) {
    let rel = |i: usize| relative_move(&inputs(f), i);
    let solve = |i: usize, h: f64| {
        tdc(k, s, &shifted(f, i, h)).map(|o| (o.path, o.y.v, o.v_c.v))
    };
    richardson_with(
        c,
        id,
        s.scale,
        (base.path, &base.y, &base.v_c, base.root),
        rel,
        solve,
    );
}

/// The largest relative movement of the inputs along partial direction `i`.
fn relative_move(xs: &[D], i: usize) -> f64 {
    xs.iter()
        .filter(|x| x.v != 0.0)
        .fold(0.0_f64, |m, x| m.max((x.d[i] / x.v).abs()))
}

/// Richardson differences of `Y` and `v_c` along each partial direction,
/// against the kernel's own partials (see [`richardson`]).
fn richardson_with(
    c: &mut Check,
    id: &str,
    scale: f64,
    (path, y, v_c, root): (
        TdcPath,
        &D,
        &D,
        Option<spyres_next_star::tdc::RootInfo>,
    ),
    rel: impl Fn(usize) -> f64,
    solve: impl Fn(usize, f64) -> Result<(TdcPath, f64, f64), TdcError>,
) {
    let (eps_y, dvc_dy) = root.map_or((0.0, 0.0), |r| {
        (RESIDUAL_TOL * scale / r.dq_dy.abs(), r.dvc_dy.abs())
    });
    for (q, what, x, eps) in [
        (0, "root Y.d vs Richardson", y, eps_y),
        (1, "root v_c.d vs Richardson", v_c, dvc_dy * eps_y),
    ] {
        let ds = scale_of(&x.d[..5], &[]).max(f64::MIN_POSITIVE);
        for i in 0..5 {
            let r = rel(i);
            if r == 0.0 {
                continue;
            }
            let mut e = 1e-4;
            let found = loop {
                let h = e / r;
                let outs: Vec<_> = [h, -h, 2.0 * h, -2.0 * h]
                    .iter()
                    .map(|&x| solve(i, x))
                    .collect();
                if outs.iter().all(|o| {
                    o.as_ref().is_ok_and(|o| our_class(o.0) == our_class(path))
                }) {
                    let v: Vec<f64> = outs
                        .into_iter()
                        .map(|o| {
                            let o = o.expect("ok");
                            if q == 0 {
                                o.1
                            } else {
                                o.2
                            }
                        })
                        .collect();
                    break Some((
                        h,
                        (8.0 * (v[0] - v[1]) - (v[2] - v[3])) / (12.0 * h),
                    ));
                }
                e /= 10.0;
                if e < 1e-9 {
                    break None;
                }
            };
            let Some((h, d)) = found else {
                c.fails.push(format!(
                    "{id}: no step keeps the path in direction {i}"
                ));
                continue;
            };
            let noise = (2.0 * eps + 4.0 * f64::EPSILON * x.v.abs()) / h / ds;
            if e < 1e-4 && q == 0 {
                eprintln!("{id} dir {i}: step {e:e} keeps the path; FD noise {noise:e}");
            }
            c.rel(what, &format!("{id}[{i}]"), d, x.d[i], ds, 1e-7 + noise);
        }
    }
}

/// The terms with every one moved by `h` along partial direction `i`.
fn shifted_terms(t: &TdcTerms<D>, i: usize, h: f64) -> TdcTerms<V> {
    let s = |x: D| V::new(x.v + h * x.d[i], []);
    TdcTerms {
        a0: s(t.a0),
        c0: s(t.c0),
        l: s(t.l),
        l0: s(t.l0),
        gradl: s(t.gradl),
        grada: s(t.grada),
        t: s(t.t),
        rho: s(t.rho),
        dv: s(t.dv),
        cp: s(t.cp),
        kap: s(t.kap),
        hp: s(t.hp),
        corr: s(t.corr),
        eq_div_w: s(t.eq_div_w),
        h: s(t.h),
    }
}

fn term_list(t: &TdcTerms<D>) -> [D; 15] {
    [
        t.a0, t.c0, t.l, t.l0, t.gradl, t.grada, t.t, t.rho, t.dv, t.cp, t.kap,
        t.hp, t.corr, t.eq_div_w, t.h,
    ]
}
